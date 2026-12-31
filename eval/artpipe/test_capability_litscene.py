from pathlib import Path
import json
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import asset25d
import registry
from capabilities.litscene.run import _card, geometry

PAGE = (8, 8)
OPAQUE = (200, 100, 50, 255)
NORMAL = (10, 200, 30)
PROVENANCE = {"kind": "litscene", "seed": 1, "code_sha256": "a" * 64, "inputs": [], "models": []}


def _page(colour=OPAQUE, size=PAGE):
    return Image.new("RGBA", size, colour)


def _sprite(box=(2, 0, 10, 8), size=(12, 8)):
    """A still image with empty margins around one opaque block."""
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    image.paste(OPAQUE, box)
    return image


def _normal_map(y="up", space="tangent"):
    return {"path": "normal.png", "color_space": "linear", "space": space, "y": y}


def _package(folder, frames, images=(), *, name="25d.json", size=PAGE, alpha="straight",
             maps=None, pivot=None, ppu=None):
    """Write a one-page 25d.json package and the images it references."""
    folder.mkdir(parents=True, exist_ok=True)
    for filename, image in images.items():
        image.save(folder / filename)
    record = {"schema": asset25d.VERSION,
              "pages": [{"image": "page.png", "size": list(size), "alpha": alpha, "maps": maps or {}}],
              "frames": frames, "directions": [], "clips": [], "pivot": pivot,
              "pixels_per_unit": ppu, "provenance": PROVENANCE}
    (folder / name).write_text(json.dumps(record), encoding="utf-8")
    return folder / name


class LitSceneTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def card(self, row, source, folder="card"):
        """Build one card's textures the way run() does, resolving names as plain paths."""
        dest = self.root / folder
        dest.mkdir(parents=True, exist_ok=True)
        return _card(dict(row, yaw=0), source, dest, Path)

    def test_pivot_and_preview(self):
        pose = geometry({}, [80, 120], [9, 12, 60, 96], [0.5, 0.9], 100)
        self.assertEqual(pose, {"left": -0.31, "bottom": 0, "width": 0.6, "height": 0.96})
        step = dict(kind="litscene", input="a.png", pivot=[.5, 1])
        registry.validate(step)
        self.assertIn("unshadowed.png", registry.outputs(step))
        with self.assertRaises(ValueError):
            registry.validate(dict(step, pivot=[1, 2]))

    def test_size_must_be_a_positive_integer_pair(self):
        step = dict(kind="litscene", input="a.png")
        registry.validate(dict(step, size=[64, 48]))
        for size, message in [([0, 48], "^Invalid size,"), ([-64, 48], "^Invalid size,"),
                              ([64.5, 48], "^size\\[0\\] must be int")]:
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, message):
                registry.validate(dict(step, size=size))

    def test_describe_publishes_nested_field_types_and_conditions(self):
        info = registry.detail(registry.PLUGINS["litscene"])
        self.assertEqual(info["nested"], {
            "placements": [{"at?": "num[3]", "height?": "num", "yaw?": "num", "snap?": "bool",
                            "cast?": "bool", "frame?": "int", "normal?": "int", "proxy?": "int",
                            "decal?": "int", "decal_size?": "num[2]", "pivot?": "num[2]"}],
            "floor": "num[2]", "camera": "num[3]", "target": "num[3]", "light": "num[3]", "size": "int[2]",
        })
        self.assertEqual(info["conditions"], {"placements": "one per sprite", "proxy": "requires cast",
                                              "decal_size": "requires decal"})

    def test_the_bottom_offset_scales_with_the_card(self):
        quad = geometry({"height": .5}, [8, 8], [0, 0, 4, 4], [.5, 1], 8)
        self.assertEqual(quad, {"width": .5, "height": .5, "left": -.5, "bottom": .5})

    def test_the_frame_field_selects_a_package_frame(self):
        page = _page()
        page.paste((*NORMAL, 255), (0, 4, 8, 8))
        frames = [{"page": 0, "rect": [0, 0, 4, 4]}, {"page": 0, "rect": [0, 4, 8, 4]}]
        package = _package(self.root / "frames", frames, {"page.png": page}, pivot=[.5, 1], ppu=4)
        first = self.card({}, package, "first")
        self.assertEqual(first, {"width": 1, "height": 1, "left": -.5, "bottom": 0,
                                 "texture": "card.png", "yaw": 0})
        self.assertEqual(Image.open(self.root / "first" / "card.png").getpixel((0, 0)), OPAQUE)
        second = self.card({"frame": 1}, package, "second")
        self.assertEqual(second, {"width": 2, "height": 1, "left": -1, "bottom": 0,
                                  "texture": "card.png", "yaw": 0})
        self.assertEqual(Image.open(self.root / "second" / "card.png").getpixel((0, 0)), (*NORMAL, 255))

    def test_a_package_must_be_named_25d_json(self):
        package = _package(self.root / "rig", [{"page": 0, "rect": [0, 0, 4, 4]}],
                           {"page.png": _page()}, name="rig.json", pivot=[.5, 1], ppu=4)
        with self.assertRaisesRegex(ValueError, "^Use the original 25d.json package name$"):
            self.card({}, package)

    def test_a_premultiplied_page_or_a_separate_alpha_map_is_rejected(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4]}]
        premultiplied = _package(self.root / "premultiplied", frames, {"page.png": _page()},
                                 alpha="premultiplied", pivot=[.5, 1], ppu=4)
        alpha_map = _package(self.root / "alpha-map", frames,
                             {"page.png": _page(), "alpha.png": _page()},
                             maps={"alpha": {"path": "alpha.png", "color_space": "linear"}},
                             pivot=[.5, 1], ppu=4)
        for name, package in (("premultiplied", premultiplied), ("alpha map", alpha_map)):
            with self.subTest(name), self.assertRaisesRegex(
                    ValueError, "^Supply opaque or straight RGBA pages with embedded alpha$"):
                self.card({}, package)

    def test_a_rotated_frame_is_turned_a_quarter_turn(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 8], "source_size": [8, 8]},
                  {"page": 0, "rect": [0, 0, 4, 8], "source_size": [8, 8], "rotated": True}]
        package = _package(self.root / "rotation", frames, {"page.png": _page()}, pivot=[.5, 1], ppu=4)
        upright = self.card({"frame": 0}, package, "upright")
        self.assertEqual(upright, {"width": 1, "height": 2, "left": -1, "bottom": 0,
                                   "texture": "card.png", "yaw": 0})
        turned = self.card({"frame": 1}, package, "turned")
        self.assertEqual(turned, {"width": 2, "height": 1, "left": -1, "bottom": 1,
                                  "texture": "card.png", "yaw": 0})

    def test_a_trimmed_frame_keeps_its_offset_within_the_source_size(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4], "offset": [2, 3], "source_size": [8, 8]}]
        package = _package(self.root / "trimmed", frames, {"page.png": _page()}, pivot=[.5, 1], ppu=4)
        card = self.card({}, package)
        self.assertEqual(card, {"width": 1, "height": 1, "left": -.5, "bottom": .25,
                                "texture": "card.png", "yaw": 0})

    def test_a_frame_pivot_overrides_the_package_pivot(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4], "source_size": [8, 8], "pivot": [0, 0]}]
        package = _package(self.root / "frame-pivot", frames, {"page.png": _page()},
                           pivot=[.5, 1], ppu=4)
        card = self.card({}, package)
        self.assertEqual(card, {"width": 1, "height": 1, "left": 0, "bottom": -1,
                                "texture": "card.png", "yaw": 0})

    def test_a_package_without_a_pivot_is_grounded_at_the_bottom_centre(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4]}]
        package = _package(self.root / "no-pivot", frames, {"page.png": _page()}, ppu=4)
        card = self.card({}, package)
        self.assertEqual(card, {"width": 1, "height": 1, "left": -.5, "bottom": 0,
                                "texture": "card.png", "yaw": 0})

    def test_an_embedded_tangent_normal_is_written_beside_the_card(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4]}]
        package = _package(self.root / "normal", frames,
                           {"page.png": _page(), "normal.png": Image.new("RGB", PAGE, NORMAL)},
                           maps={"normal": _normal_map()}, pivot=[.5, 1], ppu=4)
        card = self.card({}, package)
        self.assertEqual(card, {"width": 1, "height": 1, "left": -.5, "bottom": 0, "texture": "card.png",
                                "yaw": 0, "normal": "normal.png"})
        written = Image.open(self.root / "card" / "normal.png")
        self.assertEqual((written.size, written.getbands()), ((4, 4), ("R", "G", "B")))
        self.assertEqual(written.getpixel((0, 0)), NORMAL)

    def test_a_down_facing_normal_map_flips_its_green_channel(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4]}]
        for y, green in (("up", 200), ("down", 55)):
            package = _package(self.root / f"y-{y}", frames,
                               {"page.png": _page(), "normal.png": Image.new("RGB", PAGE, NORMAL)},
                               maps={"normal": _normal_map(y)}, pivot=[.5, 1], ppu=4)
            self.card({}, package, y)
            written = Image.open(self.root / y / "normal.png")
            self.assertEqual(written.getpixel((0, 0)), (10, green, 30))

    def test_a_non_tangent_normal_map_is_rejected(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4]}]
        package = _package(self.root / "view-space", frames,
                           {"page.png": _page(), "normal.png": Image.new("RGB", PAGE, NORMAL)},
                           maps={"normal": _normal_map(space="view")}, pivot=[.5, 1], ppu=4)
        with self.assertRaisesRegex(ValueError, "^Use a tangent-space normal for a lit card$"):
            self.card({}, package)

    def test_a_step_normal_replaces_the_package_normal(self):
        frames = [{"page": 0, "rect": [0, 0, 4, 4]}]
        # The package map is view space on purpose: a step normal is used as it stands, so the
        # embedded map must never be read or checked.
        package = _package(self.root / "override", frames,
                           {"page.png": _page(), "normal.png": Image.new("RGB", PAGE, NORMAL)},
                           maps={"normal": _normal_map(space="view")}, pivot=[.5, 1], ppu=4)
        supplied = self.root / "step.png"
        Image.new("RGB", (4, 4), (240, 30, 10)).save(supplied)
        card = self.card({"normal": str(supplied)}, package)
        self.assertEqual(card["normal"], "normal.png")
        written = Image.open(self.root / "card" / "normal.png")
        self.assertEqual((written.size, written.getpixel((0, 0))), ((4, 4), (240, 30, 10)))

    def test_a_step_normal_is_cropped_to_the_sprite_of_a_still_image(self):
        sprite = self.root / "sprite.png"
        _sprite().save(sprite)
        supplied = self.root / "step.png"
        Image.new("RGB", (12, 8), (240, 30, 10)).save(supplied)
        card = self.card({"normal": str(supplied)}, sprite)
        self.assertEqual(card["normal"], "normal.png")
        written = Image.open(self.root / "card" / "normal.png")
        self.assertEqual((written.size, written.getpixel((0, 0))), ((8, 8), (240, 30, 10)))

    def test_a_normal_must_match_the_source_sprite(self):
        sprite = self.root / "sprite.png"
        _sprite().save(sprite)
        supplied = self.root / "step.png"
        Image.new("RGB", (6, 6), (240, 30, 10)).save(supplied)
        with self.assertRaisesRegex(ValueError, "^Normal must match the source sprite$"):
            self.card({"normal": str(supplied)}, sprite)

    def test_a_fully_transparent_sprite_is_rejected(self):
        sprite = self.root / "clear.png"
        _page((0, 0, 0, 0), (4, 4)).save(sprite)
        with self.assertRaisesRegex(ValueError, "^Transparent sprite$"):
            self.card({}, sprite)

    def test_a_still_image_only_has_frame_zero(self):
        sprite = self.root / "sprite.png"
        _sprite().save(sprite)
        with self.assertRaisesRegex(ValueError, "^A still image only has frame 0$"):
            self.card({"frame": 1}, sprite)

    def test_a_still_sprite_is_grounded_under_its_pivot(self):
        sprite = self.root / "sprite.png"
        _sprite().save(sprite)
        card = self.card({}, sprite)
        self.assertEqual(card, {"width": 1, "height": 1, "left": -.5, "bottom": 0,
                                "texture": "card.png", "yaw": 0})