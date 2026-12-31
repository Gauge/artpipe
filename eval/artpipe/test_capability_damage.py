import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
import registry
from capabilities.damage import run


def damage_step(**extra):
    """One valid facing: a single albedo role, part, pivot and worn stamp."""
    base = dict(kind="damage", images=["base.png"], roles=["albedo"], decals=["decal.png"],
                parts=[[0, 0, 8, 8]], pivots=[[.5, .5]],
                stamps=[dict(state="worn", uv=[0, 0, .5, .5], paint={"albedo": 0})])
    return registry.normalize({**base, **extra})


class DamageTests(unittest.TestCase):
    def test_cumulative_and_registration(self):
        for size in [(16, 16), (19, 23)]:
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)
                Image.new("RGBA", size, (10, 20, 30, 128)).save(dest / "base.png")
                Image.new("RGB", size, "#888888").save(dest / "map.png")
                Image.new("RGBA", (3, 3), "red").save(dest / "decal.png")
                step = registry.normalize(dict(
                    kind="damage", images=["base.png", "map.png"] * 2, roles=["albedo", "roughness"],
                    parts=[[0, 0, 8, 8], [8, 0, 8, 8]], pivots=[[.25, 1], [.75, 1]], decals=["decal.png"],
                    stamps=[dict(state="worn", paint={"albedo": 0}, uv=[0, 0, .5, .5]),
                            dict(state="broken", erase=0, uv=[.5, .5, .5, .5])]))
                registry.validate(step)
                path = run.run(step, dest, dest.joinpath, None)
                rows = json.loads(path.read_text())["sets"]
                self.assertTrue(all(run.measure(step, path).values()))
                for face in (0, 1):
                    offset = face * 8
                    for row in rows[3*face:3*face+3]:
                        with Image.open(dest / row["files"]["albedo"]) as im:
                            self.assertEqual(im.getpixel((offset, 0))[0], 10 if row["state"] == "intact" else 255)
                            self.assertEqual(im.getpixel((offset+7, 7))[3], 0 if row["state"] == "broken" else 128)
                            self.assertEqual(im.getpixel((15-offset, 7)), (10, 20, 30, 128))
                rows[2]["outside"]["albedo"] = 1
                rows[2]["pivot"] = [0, 0]
                path.write_text(json.dumps(dict(sets=rows)))
                with self.assertRaisesRegex(acceptance.Rejected, "untouched, registered"):
                    acceptance.Gates(step, {}).measure(registry.PLUGINS["damage"], run, path)
                with self.assertRaises(ValueError):
                    registry.validate({**step, "roles": ["albedo", "../path"]})


class DamagePlanTests(unittest.TestCase):
    def test_accepts_every_documented_role(self):
        roles = ["albedo", "normal", "height", "ao", "roughness", "orm", "emissive", "rim"]
        registry.validate(damage_step(roles=roles, images=[f"base{i}.png" for i in range(len(roles))],
                                      normal_y="up"))

    def test_roles_start_with_albedo_and_are_distinct(self):
        for roles in (["roughness", "albedo"], ["albedo", "albedo"]):
            with self.subTest(roles=roles), self.assertRaisesRegex(ValueError, "distinct roles"):
                registry.validate(damage_step(roles=roles, images=["a.png", "b.png"]))

    def test_normal_role_needs_normal_y(self):
        with self.assertRaisesRegex(ValueError, "normal_y"):
            registry.validate(damage_step(roles=["albedo", "normal"], images=["a.png", "b.png"]))

    def test_parts_need_one_four_entry_rectangle_per_facing(self):
        for parts in ([[0, 0, 8, 8], [8, 0, 8, 8]], [[0, 0, 8]]):
            with self.subTest(parts=parts), self.assertRaisesRegex(ValueError, "Expected 1 parts with 4 entries"):
                registry.validate(damage_step(parts=parts))

    def test_pivots_need_one_two_entry_pair_per_facing(self):
        with self.assertRaisesRegex(ValueError, "Expected 1 pivots with 2 entries each"):
            registry.validate(damage_step(pivots=[[.5, .5, .5]]))

    def test_pivots_must_be_normalized_numbers(self):
        for pivot in ([1.5, .5], [True, .5]):  # a bool fails the float-or-int type test
            with self.subTest(pivot=pivot), self.assertRaisesRegex(ValueError, "Pivots must be normalized"):
                registry.validate(damage_step(pivots=[pivot]))

    def test_part_rectangles_stay_inside_the_image(self):
        for part in ([-1, 0, 8, 8], [0, 0, 8, -1]):
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, "Invalid part rectangle"):
                registry.validate(damage_step(parts=[part]))

    def test_part_dimensions_may_be_one_pixel(self):
        registry.validate(damage_step(parts=[[0, 0, 8, 1]]))

    def test_stamps_are_required(self):
        with self.assertRaisesRegex(ValueError, "Expected stamps"):
            registry.validate(damage_step(stamps=[]))

    def test_stamp_keys_are_state_uv_and_paint_or_erase(self):
        with self.assertRaisesRegex(ValueError, "Expected worn or broken stamp"):
            registry.validate(damage_step(
                stamps=[dict(state="worn", uv=[0, 0, .5, .5], paint={"albedo": 0}, tint=1)]))

    def test_stamp_state_is_worn_or_broken(self):
        with self.assertRaisesRegex(ValueError, "Expected worn or broken stamp"):
            registry.validate(damage_step(
                stamps=[dict(state="intact", uv=[0, 0, .5, .5], paint={"albedo": 0})]))

    def test_uv_is_a_list_of_four_numbers(self):
        for uv in ((0, 0, .5, .5), [0, 0, .5, .5, .5]):
            with self.subTest(uv=uv), self.assertRaisesRegex(ValueError, "uv must be"):
                registry.validate(damage_step(stamps=[dict(state="worn", uv=uv, paint={"albedo": 0})]))

    def test_uv_dimensions_are_positive(self):
        for uv in ([0, 0, 0, .5], [0, 0, .5, 0]):
            with self.subTest(uv=uv), self.assertRaisesRegex(ValueError, "uv must be"):
                registry.validate(damage_step(stamps=[dict(state="worn", uv=uv, paint={"albedo": 0})]))
