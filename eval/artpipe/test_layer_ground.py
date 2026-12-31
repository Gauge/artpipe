"""Planes and light from a depth map: a drawn floor, wall and posts whose geometry is known. No model."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_ground  # noqa: E402

H, W, F = 240, 320, 320
UP = np.array([0, -np.cos(.15), -np.sin(.15)])       # the eye looks 8.6 degrees down on a floor 1 below it


def inverse(normal, at):
    """1/distance of a plane at every pixel."""
    y, x = np.mgrid[:H, :W]
    ray = layer_ground.rays(np.c_[x.ravel(), y.ravel()], (H, W), F)
    return (-(ray@normal)/at).reshape(H, W)


def scene(zero=0., wall=False):
    """Rows and map of a floor under sky or before a wall; the map's value at infinity is `zero`."""
    floor = inverse(UP, 1.)
    back = inverse(np.array([0, np.sin(.15), -np.cos(.15)]), 4.) if wall else np.zeros((H, W))
    seen = floor > np.maximum(back, 1e-6)
    near = np.where(seen, floor, back)
    top = near.max()
    rows = [{"name": "floor", "role": "scene", "mask": seen}, {"name": "back", "role": "scene", "mask": ~seen}]
    return rows, (near/top*(1-zero)+zero).astype(np.float32)


def off(a, b):
    return float(np.degrees(np.arccos(np.clip(a@b, -1, 1))))


class GroundTest(unittest.TestCase):
    def test_floor_under_the_sky_is_measured(self):
        rows, depth = scene()
        found = layer_ground.planes(rows, depth, F)
        self.assertEqual(list(found), ["floor"])
        self.assertLess(off(found["floor"]["normal"], UP), 1)

    def test_wall_square_on_the_floor_tells_where_infinity_is(self):
        rows, depth = scene(wall=True)
        depth = (depth-.15)/(1-.15)                     # a room: its far end is no infinity
        self.assertLess(off(layer_ground.planes(rows, depth, F)["floor"]["normal"], UP), 1)
        self.assertEqual(layer_ground.planes(rows[:1], depth, F), {})   # no wall, no sky: nothing tells

    def test_plane_is_a_rectangle_the_format_takes(self):
        import layer_tree
        rows, depth = scene()
        plane = layer_ground.planes(rows, depth, F)["floor"]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H,
                "parts": [{"name": "floor", "role": "scene", "plane": plane["plane"], "size": plane["size"]}]}
        self.assertEqual(layer_tree.problems(tree), [])

    def throw(self, light, feet):
        rows, depth = scene()
        found = layer_ground.planes(rows, depth, F)
        for n, (x, y, tall) in enumerate(feet):
            post = np.zeros((H, W), bool)
            post[y-tall:y, x-4:x+5] = True
            shadow = layer_ground.thrown(post, (x, y-1), light, found["floor"]["normal"], found["floor"]["at"], F, 1.) & rows[0]["mask"] & ~post
            rows += [{"name": f"post_{n}", "role": "object", "mask": post}, {"name": f"shadow_{n}", "role": "shadow", "of": f"post_{n}", "on": "floor", "mask": shadow}]
        return layer_ground.light(rows, found, F)

    def test_line_does_not_supply_a_plane_rectangle(self):
        line = np.zeros((H, W), bool)
        line[130:131, 40:270] = True
        self.assertIsNone(layer_ground._rectangle(np.array([0., 0., -1.]), 1., line, F))

    def test_shadow_fitting_skips_a_canvas_too_thin_to_sample(self):
        ground = np.ones((1, 1200), dtype=bool)
        caster, shadow = np.zeros_like(ground), np.zeros_like(ground)
        caster[:, 100:130] = True
        shadow[:, 130:160] = True
        plane = {"normal": UP, "at": 1., "level": True}
        self.assertIsNone(layer_ground._fit([("post", caster, shadow)], ground, plane, 1200))

    def test_two_posts_tell_the_light_and_one_does_not(self):
        light = np.array([.6, -.65, -.45])
        light /= np.linalg.norm(light)
        two = self.throw(light, [(120, 170, 50), (200, 150, 40)])
        self.assertLess(off(np.array(two["dir"]), light), 8)
        self.assertIsNone(self.throw(light, [(120, 170, 50)]))


if __name__ == "__main__":
    unittest.main()
