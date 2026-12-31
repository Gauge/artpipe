import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import registry
from capabilities.mapatlas import run

SCRATCH = ROOT / "data/artpipe/tmp"


def temp_dir():
    SCRATCH.mkdir(exist_ok=True, parents=True)
    return tempfile.TemporaryDirectory(dir=SCRATCH)


def pack(folder, **options):
    """Pack the images already written in folder and return the atlas document."""
    root = Path(folder)
    step = registry.normalize(dict(kind="mapatlas", **options))
    return json.loads(run.run(step, root, root.joinpath, None).read_text())


class MapAtlasTest(unittest.TestCase):
    def test_mixed_normals_keep_alpha(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            colors = [(128, 128, 255), (96, 128, 240, 41)]
            for i, color in enumerate(colors):
                Image.new(("RGB", "RGBA")[i], (5, 4), color).save(root / f"{i}.png")
            step = registry.normalize(dict(kind="mapatlas", albedo=["0.png"]*2,
                                           normal=["0.png", "1.png"]))
            path = run.run(step, root, root.joinpath, None)
            record = run.asset(step, path, {})
            self.assertEqual(len(record["pages"]), 1)
            with Image.open(root / record["pages"][0]["maps"]["normal"]["path"]) as image:
                for frame, color in zip(record["frames"], [(*colors[0], 255), colors[1]]):
                    self.assertEqual(image.getpixel(tuple(frame["rect"][:2])), color)

    def test_registered_depth_and_border(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            dest = Path(folder)
            image = Image.new("RGBA", (9, 6))
            image.paste("white", (2, 1, 8, 5))
            image.save(dest / "a.png")
            depth = Image.new("I;16", image.size, 500)
            depth.putpixel((2, 1), 41763)
            depth.save(dest / "d.png")
            step = registry.normalize(dict(kind="mapatlas", albedo=["a.png"]*2,
                                           depth=["d.png"]*2, max_size=[12, 12]))
            registry.validate(step)
            path = run.run(step, dest, lambda p: dest / p, None)
            record = run.asset(step, path, {})
            self.assertEqual(len(record["pages"]), 2)
            for frame in record["frames"]:
                self.assertEqual(frame["offset"], [2, 1])
                self.assertEqual(frame["rect"], [3, 3, 6, 4])
                page = record["pages"][frame["page"]]
                with Image.open(dest / page["maps"]["depth"]["path"]) as atlas:
                    self.assertEqual(atlas.getpixel((1, 1)), 41763)
                    self.assertEqual(atlas.getpixel((4, 3)), 500)
            self.assertEqual(json.loads(path.read_text())["frames"][0]["uv"][0], 3/12)
            with self.assertRaises(ValueError):
                registry.validate(dict(step, depth=["d.png"]))
            Image.new("L", (2, 6)).save(dest / "small.png")
            retry = dest / "retry"
            retry.mkdir()
            with self.assertRaisesRegex(ValueError, "dimensions"):
                run.run(dict(step, depth=["small.png"]*2), retry, lambda p: dest / p, None)

    def test_depth_accepts_8_bit_grayscale(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            depth = Image.new("L", (4, 4), 7)
            depth.putpixel((0, 0), 200)
            depth.save(root / "d.png")
            doc = pack(root, albedo=["a.png"], depth=["d.png"])
            path = doc["meta"]["pages"][0]["maps"]["depth"]["path"]
            with Image.open(root / path) as sheet:
                self.assertEqual(sheet.mode, "L")
                self.assertEqual(sheet.getpixel((1, 1)), 200)
                self.assertEqual(sheet.getpixel((5, 5)), 7)

    def test_depth_rejects_a_colour_source(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            Image.new("RGB", (4, 4), (1, 2, 3)).save(root / "d.png")
            step = registry.normalize(dict(kind="mapatlas", albedo=["a.png"], depth=["d.png"]))
            with self.assertRaisesRegex(ValueError, "8 or 16 bit grayscale"):
                run.run(step, root, root.joinpath, None)

    def test_normal_maps_declare_tangent_space(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            Image.new("RGBA", (4, 4), (128, 128, 255, 0)).save(root / "n.png")
            Image.new("RGB", (4, 4), (200, 100, 50)).save(root / "o.png")
            doc = pack(root, albedo=["a.png"], normal=["n.png"], orm=["o.png"], normal_y="down")
            maps = doc["meta"]["pages"][0]["maps"]
            self.assertEqual(maps["normal"]["space"], "tangent")
            self.assertEqual(maps["normal"]["y"], "down")
            self.assertNotIn("space", maps["orm"])
            self.assertNotIn("y", maps["orm"])

    def test_emissive_is_srgb_and_other_maps_are_linear(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            Image.new("L", (4, 4), 90).save(root / "e.png")
            Image.new("RGB", (4, 4), (200, 100, 50)).save(root / "o.png")
            doc = pack(root, albedo=["a.png"], emissive=["e.png"], orm=["o.png"])
            maps = doc["meta"]["pages"][0]["maps"]
            self.assertEqual(maps["emissive"]["color_space"], "srgb")
            self.assertEqual(maps["orm"]["color_space"], "linear")

    def test_grayscale_map_page_is_written_as_rgb(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            Image.new("L", (4, 4), 90).save(root / "e.png")
            doc = pack(root, albedo=["a.png"], emissive=["e.png"])
            path = doc["meta"]["pages"][0]["maps"]["emissive"]["path"]
            with Image.open(root / path) as sheet:
                self.assertEqual(sheet.mode, "RGB")
                self.assertEqual(sheet.getpixel((5, 5)), (90, 90, 90))

    def test_rgba_map_page_keeps_its_alpha(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            Image.new("RGBA", (4, 4), (200, 100, 50, 0)).save(root / "o.png")
            doc = pack(root, albedo=["a.png"], orm=["o.png"])
            path = doc["meta"]["pages"][0]["maps"]["orm"]["path"]
            with Image.open(root / path) as sheet:
                self.assertEqual(sheet.mode, "RGBA")
                self.assertEqual(sheet.getpixel((5, 5)), (200, 100, 50, 0))

    def test_pages_hold_only_the_packed_images(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            pack(root, albedo=["a.png"])
            self.assertEqual(sorted(name.name for name in (root / "pages").iterdir()), ["atlas.png"])

    def test_pages_and_frames_are_recorded_by_delivered_path(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "first.png")
            Image.new("RGBA", (2, 2), (1, 2, 3, 4)).save(root / "second.png")
            doc = pack(root, albedo=["first.png", "second.png"])
            self.assertEqual(doc["meta"]["image"], "pages/atlas.png")
            self.assertEqual(doc["meta"]["pages"][0]["image"], "pages/atlas.png")
            self.assertTrue((root / doc["meta"]["pages"][0]["image"]).is_file())
            self.assertEqual([frame["filename"] for frame in doc["frames"]], ["0000.png", "0001.png"])

    def test_uv_bounds_are_normalised_by_the_page_size(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            doc = pack(root, albedo=["a.png"])
            self.assertEqual(doc["meta"]["size"], {"w": 10, "h": 10})
            self.assertEqual(doc["frames"][0]["uv"], [0.3, 0.3, 0.7, 0.7])

    def test_pack_copies_named_channels(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            Image.new("RGB", (4, 4), (200, 100, 50)).save(root / "o.png")
            doc = pack(root, albedo=["a.png"], orm=["o.png"],
                       pack=["orm.r", "albedo.a", 1], pack_space="srgb")
            page = doc["meta"]["pages"][0]
            self.assertEqual(doc["meta"]["packed_channels"], ["orm.r", "albedo.a", 1])
            self.assertEqual(page["maps"]["packed"],
                             {"path": "pages/packed-0.png", "color_space": "srgb"})
            with Image.open(root / page["maps"]["packed"]["path"]) as sheet:
                self.assertEqual(sheet.mode, "RGB")
                self.assertEqual(sheet.getpixel((5, 5)), (200, 40, 255))
                self.assertEqual(sheet.getpixel((0, 0)), (0, 0, 255))

    def test_pack_inverts_a_bang_prefixed_channel(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            Image.new("RGB", (4, 4), (200, 100, 50)).save(root / "o.png")
            doc = pack(root, albedo=["a.png"], orm=["o.png"], pack=["!orm.r", "orm.g", "albedo.a"])
            path = doc["meta"]["pages"][0]["maps"]["packed"]["path"]
            with Image.open(root / path) as sheet:
                self.assertEqual(sheet.getpixel((5, 5)), (55, 100, 40))

    def test_pack_of_constants_uses_the_albedo_page(self):
        with temp_dir() as folder:
            root = Path(folder)
            Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(root / "a.png")
            doc = pack(root, albedo=["a.png"], pack=[1, 0, 0.5])
            path = doc["meta"]["pages"][0]["maps"]["packed"]["path"]
            with Image.open(root / path) as sheet:
                self.assertEqual(sheet.size, (10, 10))
                self.assertEqual(sheet.getpixel((0, 0)), (255, 0, 128))
