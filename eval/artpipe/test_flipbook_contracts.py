"""Flipbook conversion boundaries and TexturePacker delivery."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import flipbook


def atlas_document():
    return {
        "meta": {"image": "atlas.png", "size": {"w": 4, "h": 1},
                 "alpha": "premultiplied", "blend": "screen", "padding": 2, "loop": False},
        "frames": [{"filename": "spark.png", "frame": {"x": 1, "y": 0, "w": 1, "h": 1},
                    "duration": 125, "pivot": {"x": 1., "y": .25}}],
    }


class FlipbookContracts(unittest.TestCase):
    def test_convert_preserves_single_pixel_edges_and_playback(self):
        result = flipbook.convert(atlas_document(), origin="bottom-left")
        self.assertEqual({key: result[key] for key in ("alpha", "blend", "padding", "loop", "pivot", "frame_size")},
                         {"alpha": "premultiplied", "blend": "screen", "padding": 2, "loop": False,
                          "pivot": [1., .75], "frame_size": [1, 1]})
        self.assertEqual(result["uvs"], [[.25, 0., .5, 1.]])
        self.assertEqual(result["timeline"], {
            "unit": "ms", "count": 1, "fps": 8., "duration_ms": 125, "duration_s": .125,
            "uniform": True, "durations_ms": [125], "starts_ms": [0], "ends_ms": [125],
        })
        self.assertEqual(flipbook.sample(result, 125), (0, [.25, 0., .5, 1.]))
        bad = atlas_document()
        bad["frames"][0]["pivot"]["x"] = 1.1
        with self.assertRaisesRegex(ValueError, r"^frames\[0\].pivot.x must be <= 1\.0$"):
            flipbook.convert(bad)

    def test_packed_rotation_trim_and_page_metadata_are_explicit(self):
        doc = atlas_document()
        doc["meta"].update(size={"w": 1, "h": 3}, pages=[{"image": "atlas.png", "size": {"w": 1, "h": 3}}])
        doc["frames"][0]["frame"] = {"x": 0, "y": 0, "w": 1, "h": 2}
        clean = flipbook.convert(doc)
        self.assertNotIn("source_offsets", clean)
        self.assertNotIn("rotated", clean)
        self.assertEqual(clean["page_indices"], [0])
        rotated = deepcopy(doc)
        rotated["frames"][0].update(
            rotated=True, sourceSize={"w": 2, "h": 1},
            spriteSourceSize={"x": 0, "y": 0, "w": 2, "h": 1},
        )
        converted = flipbook.convert(rotated)
        self.assertEqual((converted["frame_size"], converted["rotated"], converted["rotation"]), ([2, 1], [True], "cw90"))
        self.assertNotIn("trimmed", converted)
        trimmed = deepcopy(rotated)
        trimmed["frames"][0]["sourceSize"]["h"] = 3
        converted = flipbook.convert(trimmed)
        self.assertEqual((converted["source_sizes"], converted["source_offsets"], converted["trimmed"]),
                         ([[2, 3]], [[0, 0]], [False]))
        for key, value, detail in (
            ("spriteSourceSize", {"x": 0, "y": 0, "w": 1, "h": 1}, "spriteSourceSize does not match frame and sourceOffset"),
            ("sourceSize", {"w": 1, "h": 1}, r"trimmed frame \(0, 0, 2, 1\) exceeds sourceSize 1x1"),
        ):
            changed = deepcopy(rotated)
            changed["frames"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, detail):
                flipbook.convert(changed)
        with self.assertRaisesRegex(ValueError, r"^atlas PNG atlas.png dimensions 2x3 do not match meta.pages\[0\].size 1x3$"):
            flipbook.convert(doc, actual_page_sizes=[(2, 3)])
        with self.assertRaisesRegex(ValueError, "^meta.image must match"):
            flipbook.convert({"meta": dict(doc["meta"], image="other.png"), "frames": doc["frames"]})
        del doc["meta"]["image"]
        self.assertEqual(flipbook.convert(doc)["image"], "atlas.png")

    def test_validation_errors_name_the_field_and_accepted_values(self):
        blends = "blend must be one of normal, additive-src-alpha, additive, premultiplied, multiply, screen"
        for job, detail in (
            ({"blend": "none"}, blends),
            ({"texturepacker": "unknown"}, "texturepacker must be one of ['hash', 'array', 'both']"),
        ):
            with self.subTest(job=job):
                with self.assertRaises(ValueError) as caught:
                    flipbook.validate(job)
                self.assertEqual(str(caught.exception), detail)
        flipbook.validate({"blend": "screen", "texturepacker": "array"})
        for data, options, detail in (
            ([], {}, r"^atlas.json must be a JSON object$"),
            (atlas_document(), {"name": " "}, "^name must be a non-empty string$"),
            (atlas_document(), {"blend": "bogus"}, f"^{blends}$"),
        ):
            with self.subTest(data=data, options=options), self.assertRaisesRegex(ValueError, detail):
                flipbook.convert(data, **options)
        for field, value, detail in (
            ("image", " atlas.png", "^meta.image must be a sibling PNG filename, found ' atlas.png'$"),
            ("image", "@atlas.png", "^meta.image must be a sibling PNG filename, found '@atlas.png'$"),
            ("size", {"w": 0, "h": 1}, "^meta.size.w must be an integer >= 1$"),
            ("alpha", "bogus", "^meta.alpha must be one of straight, premultiplied$"),
            ("blend", "bogus", "^meta.blend must be one of"),
            ("loop", "yes", "^meta.loop must be a boolean$"),
            ("extrude", -1, "^meta.extrude must be an integer >= 0$"),
            ("fps", 0, "^meta.fps must be positive$"),
        ):
            doc = atlas_document()
            doc["meta"][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, detail):
                flipbook.convert(doc)
        for field, value, detail in (("filename", "", "filename must be a non-empty string"),
                                     ("frame", [], "frame must be an object")):
            doc = atlas_document()
            doc["frames"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, detail):
                flipbook.convert(doc)

    def test_entry_point_verifies_png_and_writes_both_texturepacker_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            atlas = root / "atlas.json"
            atlas.write_text(json.dumps(atlas_document()))
            image = root / "atlas.png"
            image.mkdir()
            with self.assertRaisesRegex(ValueError, r"^atlas image is not a file: atlas.png$"):
                flipbook.resolve_image(atlas, image.name, Path)
            image.rmdir()
            Image.new("RGBA", (5, 2)).save(image)
            with self.assertRaisesRegex(ValueError, r"^atlas PNG dimensions 5x2 do not match meta.size 4x1$"):
                flipbook.flipbook({"input": atlas.name}, out, root.joinpath, None)
            Image.new("RGBA", (4, 1)).save(image)
            result = flipbook.flipbook({"input": atlas.name, "texturepacker": "both", "name": "spark"},
                                       out, root.joinpath, None)
            self.assertEqual(result.name, "flipbook.json")
            self.assertEqual((out / "atlas.png").read_bytes(), image.read_bytes())
            self.assertEqual(json.loads(result.read_text())["uvs"], [[.25, 0., .5, 1.]])
            hashed = json.loads((out / "flipbook.tp.json").read_text())
            array = json.loads((out / "flipbook.tp-array.json").read_text())
            self.assertEqual(hashed["frames"]["spark.png"]["frame"], {"x": 1, "y": 0, "w": 1, "h": 1})
            self.assertEqual(array["frames"][0]["filename"], "spark.png")

    def _decode_document(self):
        return {
            "atlas_size": [4, 4],
            "image": "atlas.png",
            "uvs": [[0., 0., .5, .5], [.5, .5, 1., 1.]],
            "pivots": [[.5, .5], [.5, .5]],
            "page_indices": [0, 0],
            "rotated": [False, False],
            "trimmed": [False, False],
            "source_sizes": [[2, 2], [2, 2]],
            "source_offsets": [[0, 0], [0, 0]],
            "frame_names": ["0000.png", "0001.png"],
        }

    def test_decode_sheet_rejects_mismatched_frame_lists(self):
        fields = ("pivots", "page_indices", "rotated", "trimmed",
                  "source_sizes", "source_offsets", "frame_names")
        for field in fields:
            for length in (1, 3):
                doc = self._decode_document()
                if field == "pivots":
                    values = [[.5, .5] for _ in range(length)]
                elif field in ("rotated", "trimmed"):
                    values = [False for _ in range(length)]
                elif field == "page_indices":
                    values = [0 for _ in range(length)]
                elif field == "source_sizes":
                    values = [[2, 2] for _ in range(length)]
                elif field == "source_offsets":
                    values = [[0, 0] for _ in range(length)]
                else:
                    values = [f"{i}.png" for i in range(length)]
                doc[field] = values
                with self.subTest(field=field, length=length):
                    with self.assertRaises(ValueError) as caught:
                        flipbook.decode_sheet(doc)
                    self.assertEqual(
                        str(caught.exception),
                        f"{field} length ({length}) must match uvs length (2)",
                    )

    def test_decode_sheet_rejects_missing_or_invalid_pages(self):
        cases = []
        missing_image = self._decode_document()
        del missing_image["image"]
        cases.append(("missing image", missing_image))
        for pages in ([], None, {}, "not-a-list"):
            doc = self._decode_document()
            doc["pages"] = pages
            del doc["image"]
            cases.append((f"invalid pages {pages!r}", doc))
        malformed = self._decode_document()
        malformed["pages"] = [{"image": "atlas.png"}]
        cases.append(("page without size", malformed))
        for name, doc in cases:
            with self.subTest(name=name), self.assertRaises(ValueError):
                flipbook.decode_sheet(doc)

    def test_decode_sheet_copies_source_size(self):
        doc = self._decode_document()
        _, frames = flipbook.decode_sheet(doc)
        frames[0]["source_size"][0] = 99
        self.assertEqual(doc["source_sizes"][0], [2, 2])
        self.assertIsNot(frames[0]["source_size"], doc["source_sizes"][0])

    def test_decode_sheet_rejects_degenerate_or_outside_uv_rectangles(self):
        for uv in ([0., 0., 0., .5], [0., 0., .5, 0.], [.02, .02, .03, .03], [.9, .5, 1.1, 1.]):
            doc = self._decode_document()
            doc["uvs"][0] = uv
            with self.subTest(uv=uv), self.assertRaisesRegex(ValueError, r"uvs\[0\]"):
                flipbook.decode_sheet(doc)


    def test_decode_sheet_rejects_a_crop_that_would_clip_at_rest(self):
        for key, value in (("source_offsets", [1, 0]), ("source_sizes", [2.1, 2]), ("source_sizes", [2])):
            doc = self._decode_document()
            doc[key][0] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "source_"):
                flipbook.decode_sheet(doc)
