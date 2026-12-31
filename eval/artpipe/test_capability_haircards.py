from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.haircards import plan, run


class Hair(unittest.TestCase):
    def test_taper_flow_and_overlap(self):
        for count in (3, 9):
            t = np.linspace(0, 1, count)
            guide = run.sample([[0, 0, 0], [0, .2, 0], [0, 1, 0]], t)
            widths = .4-.3*t
            ribbon, tangent, offsets = run.ribbon(guide[None], [0, 0, 1], widths)
            self.assertTrue(np.allclose(np.linalg.norm(ribbon[:, 1]-ribbon[:, 0], axis=1), widths))
            strip, flow = run.texture(tangent, offsets, 9, 21)
            self.assertEqual(strip.size, flow.size)
            self.assertTrue((np.asarray(flow)[:, :, 1] == 255).all())
            with TemporaryDirectory() as folder:
                for shift in (0, .7):
                    cards = np.stack([ribbon, ribbon+[shift, 0, 0]])
                    view, = run.coverage(cards, [0], Path(folder))
                    self.assertEqual(view["overdraw"], 0 if shift else 1)
                    self.assertEqual(view["gap"] > 0, bool(shift))

    def test_strips_take_the_hair_colour_with_varied_strands(self):
        t = np.linspace(0, 1, 5)
        ribbon, tangent, offsets = run.ribbon(run.sample([[0, 0, 0], [0, 1, 0]], t)[None], [0, 0, 1], .2+0*t)
        plain = np.asarray(run.texture(tangent, offsets, 30, 40)[0])
        strip = np.asarray(run.texture(tangent, offsets, 30, 40, "#603010", "#c09050")[0])
        np.testing.assert_array_equal(strip[..., 3], plain[..., 3])
        np.testing.assert_allclose(strip[0, :, :3].mean(0), [0x60, 0x30, 0x10], rtol=.08)
        np.testing.assert_allclose(strip[-1, :, :3].mean(0), [0xc0, 0x90, 0x50], rtol=.08)
        self.assertGreater(len(np.unique(strip[0, :, 0])), 5)
        base = {"cards": 1, "width": .1, "taper": .1, "strip": [8, 8], "angles": [0], "normal": [0, 0, 1], "guides": []}
        for bad in ({"color": "brown"}, {"tip_color": "#ffffff"}):
            with self.assertRaisesRegex(ValueError, "color"):
                plan.validate({**base, **bad})

    def test_strips_around_a_head_face_away_from_its_middle(self):
        import trimesh
        side = lambda a: [[np.sin(a), y, np.cos(a)] for y in (.5, 0, -.5)]
        with TemporaryDirectory() as folder:
            step = registry.normalize(dict(kind="haircards", seed=1, cards=8, width=.3, around=[0, 0, 0],
                                           guides=[side(a) for a in np.arange(8)*np.pi/4]))
            registry.validate(step)
            mesh = trimesh.load(run.run(step, Path(folder), None, None), force="mesh", process=False)
            out = mesh.triangles_center * [1, 0, 1]
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            self.assertGreater(abs((mesh.face_normals * out).sum(axis=1)).min(), .95)
        with self.assertRaisesRegex(ValueError, "around"):
            registry.validate(dict(step, around=[0, 1]))

    def test_shared_edges(self):
        for n in (2, 4, 7):
            center = np.array([[0., 0, 0], [.1, -.5, .1], [.2, -1, .2]])
            strip, _, _ = run.ribbon(center[None], [0, 0, 1], np.array([.15, .1, .01]))
            for sign in (-1, 1):
                cards = np.array([strip + [sign*i*.2, 0, 0] for i in range(n)])
                original = cards.copy()
                run.join_edges(cards)
                side = int(sign > 0)
                np.testing.assert_array_equal(cards[:-1, :, side], cards[1:, :, 1-side])
                np.testing.assert_array_equal(cards[0, :, 1-side], original[0, :, 1-side])
            with self.assertRaisesRegex(ValueError, "Order guides"):
                run.join_edges(np.stack([strip, strip]))


class HairCardPlanTests(unittest.TestCase):
    def setUp(self):
        self.step = {"cards": 2, "width": .01, "taper": .02, "strip": [2, 3], "angles": [-15, 0, 33.5], "normal": [0, 0, 1]}
        self.guides = [[[0, 0, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 1]]]

    def test_join_accepts_two_ordered_guides_or_generated_cards(self):
        self.assertIsNone(plan.validate(self.step | {"guides": self.guides, "join": True}))
        self.assertIsNone(plan.validate(self.step | {"input": "groom.glb", "join": True}))
        self.assertIsNone(plan.validate(self.step | {"guides": self.guides[:1], "cards": 1, "join": False}))
        for settings, message in [
            ({}, "Supply guides or input exclusively"),
            ({"guides": self.guides, "input": "groom.glb"}, "Supply guides or input exclusively"),
            ({"guides": self.guides[:1], "cards": 1, "join": True}, "join needs at least two cards and one ordered guide per card"),
            ({"guides": self.guides[:1], "join": True}, "join needs at least two cards and one ordered guide per card"),
        ]:
            with self.subTest(settings=settings), self.assertRaises(ValueError) as raised:
                plan.validate(self.step | settings)
            self.assertEqual(str(raised.exception), message)

    def test_size_angles_and_normal_are_independently_checked_at_the_boundaries(self):
        step = self.step | {"input": "groom.glb"}
        for change, message in [
            ({"width": 0}, "width and taper must be positive"),
            ({"taper": 0}, "width and taper must be positive"),
            ({"strip": [2]}, "strip needs width and height >=2"),
            ({"strip": [2, 3, 4]}, "strip needs width and height >=2"),
            ({"strip": [1, 3]}, "strip needs width and height >=2"),
            ({"strip": [2, 3.]}, "strip needs width and height >=2"),
            ({"angles": []}, "Supply numeric angles and a nonzero xyz normal"),
            ({"angles": [False]}, "Supply numeric angles and a nonzero xyz normal"),
            ({"angles": [float("inf")]}, "Supply numeric angles and a nonzero xyz normal"),
            ({"normal": [0, 1]}, "Supply numeric angles and a nonzero xyz normal"),
            ({"normal": [0, 0, 0]}, "Supply numeric angles and a nonzero xyz normal"),
            ({"normal": [0, True, 1]}, "Supply numeric angles and a nonzero xyz normal"),
            ({"normal": [0, 1, float("nan")]}, "Supply numeric angles and a nonzero xyz normal"),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError) as raised:
                plan.validate(step | change)
            self.assertEqual(str(raised.exception), message)
