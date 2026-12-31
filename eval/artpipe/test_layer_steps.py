"""The layering steps as files (layer_steps), the shadow split, model-fill plumbing and the import check.
No model runs: element masks come from a small answer key and the GPU steps are replaced."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))

import layer_discover  # noqa: E402
import layer_fill_model  # noqa: E402
import layer_import  # noqa: E402
import layer_matte  # noqa: E402
import layer_scenes  # noqa: E402
import layer_motion
import layer_steps  # noqa: E402
import layerset  # noqa: E402
import registry  # noqa: E402
from test_layer_build import _rows_from_truth  # noqa: E402


class StepFiles(unittest.TestCase):
    @staticmethod
    def _front_group(folder, source, layers, rows, **more):
        """(set, order.json) of `rows` put in front of the set made of `layers`"""
        root = Path(folder)

        def saved(name, image):
            Image.fromarray(image).save(root / f"{name}.png")
            return str(root / f"{name}.png")

        behind = layerset.LayerSet(source.shape[1], source.shape[0])
        for name, image, how in layers:
            behind.add(name, image, **how)
        step = dict(kind="layerorder", input=saved("source", source), behind=saved("plate", behind.composite()), layerset=str(behind.save(root / "behind")),
                    front_group=[{**row, "image": saved(row["name"], row["image"])} for row in rows], **more)
        out = layerset.load(layer_steps.run_front_group(step, root / "new" / "out", Path))
        return out, json.loads((root / "new/out/order.json").read_text())

    @staticmethod
    def _boxes(*boxes, on=None):
        image = np.zeros((200, 200, 4), np.uint8) if on is None else on.copy()
        for x0, y0, x1, y1, colour in boxes:
            image[y0:y1, x0:x1, :3], image[y0:y1, x0:x1, 3] = colour, 255
        return image

    def test_what_the_picture_shows_stays_and_the_draft_counts_only_beneath_the_arm(self):
        ground, cloth, red = (225, 215, 200), (205, 200, 190), (190, 60, 60)        # cloth nearly as pale as the ground
        wall = self._boxes((0, 0, 200, 200, ground))
        seen, arm = self._boxes((60, 40, 130, 190, cloth)), self._boxes((30, 50, 62, 150, red))
        source = self._boxes((60, 40, 130, 190, cloth), (30, 50, 62, 150, red), on=wall)
        row = [dict(name="arm", image=arm, parent="body", pivot=[52, 66], round_root=True)]
        for name, drawn in (("narrower", (60, 40, 105, 190, cloth)), ("wider", (60, 40, 150, 190, cloth)), ("wider beneath", (45, 40, 130, 190, cloth))):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                Image.fromarray(np.where((seen[..., 3:] > 0) | (arm[..., 3:] > 0), source, 0).astype(np.uint8)).save(Path(folder) / "figure.png")
                out, order = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes(drawn), {})], row,
                                               places={"ALL": "draft"}, figure=str(Path(folder) / "figure.png"))
                np.testing.assert_array_equal(out.composite(), source)
                body = out.get("body").alpha >= 128
                away = arm[..., 3] == 0
                away[:, 24:68] = False                              # the border of the arm has rules of its own
                np.testing.assert_array_equal(body[away], (seen[..., 3] > 0)[away])
                for way in ("minus", "plus"):
                    turned = np.asarray(Image.open(Path(folder) / f"new/out/front-poses/arm_{way}15.png").convert("RGB"))
                    np.testing.assert_array_equal(turned[20:195, 100:195], source[20:195, 100:195, :3])
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "figure needs"):
            Image.fromarray(source[..., :3]).save(Path(folder) / "figure.png")
            self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", seen, {})], row, figure=str(Path(folder) / "figure.png"))

    PALE, SHIRT, RED, DARK = (225, 215, 200), (205, 200, 190), (190, 60, 60), (60, 42, 38)

    def _dressed(self, folder, *over, draft=(60, 40, 108, 192), figure=None, layers=(), **row):
        """(set, order.json, source): a red arm before a shirt as pale as the wall, whose draft is too narrow. `over` boxes lie over both, `figure` changes the outline."""
        wall = self._boxes((0, 0, 200, 200, self.PALE))
        shapes = [(60, 40, 132, 192, self.SHIRT), (32, 52, 64, 152, self.RED), *over]
        source, whole = self._boxes(*shapes, on=wall), self._boxes(*shapes)
        if figure is not None:
            source, whole = figure(source, whole)
        Image.fromarray(whole).save(Path(folder) / "figure.png")
        arm = [dict(name="arm", image=self._boxes((32, 52, 64, 152, self.RED)), parent="body", pivot=[52, 68], round_root=True, **row)]
        out, order = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes((*draft, self.SHIRT)), {}), *layers],
                                       arm, places={"ALL": "drop"}, figure=str(Path(folder) / "figure.png"))
        np.testing.assert_array_equal(out.composite(), source)
        return out, order, source

    def test_what_lies_over_the_joint_only_ever_owns_its_own_paint(self):
        for name, boxes in (("strap", [(52, 56, 116, 64), (104, 56, 116, 124)]), ("collar", [(56, 44, 100, 60)]), ("cloak", [(50, 40, 90, 80)]), ("pole", [(54, 20, 60, 180)])):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                boxes = [(*box, self.DARK) for box in boxes]
                thing = self._boxes(*boxes)
                out, _, source = self._dressed(folder, *boxes, layers=[(name, thing, {})], root_under=name)
                np.testing.assert_array_equal(out.get(name).rgba, thing)
                shirt = (source[..., :3] == self.SHIRT).all(axis=2)
                self.assertGreater(int(shirt.sum()), 8000)
                np.testing.assert_array_equal(out.get("body").alpha[shirt], 255)
        with self.subTest("drawn wider"), tempfile.TemporaryDirectory() as folder:      # the draft drew it wider than the picture shows it
            strap = self._boxes((52, 56, 116, 64, self.DARK), (104, 56, 116, 124, self.DARK))
            out, _, source = self._dressed(folder, (52, 56, 116, 64, self.DARK), (104, 56, 116, 124, self.DARK), draft=(60, 40, 132, 192),
                                           layers=[("strap", self._boxes((104, 56, 126, 124, self.DARK), on=strap), {})], root_under="strap")
            shown = (source[..., :3] == self.DARK).all(axis=2)
            np.testing.assert_array_equal(out.get("strap").alpha[:, 70:] >= 128, shown[:, 70:])

    def test_nothing_of_the_arm_sticks_out_beside_it_when_it_turns_in(self):
        with tempfile.TemporaryDirectory() as folder:
            self._dressed(folder)
            turned = np.asarray(Image.open(Path(folder) / "new/out/front-poses/arm_plus15.png").convert("RGB")).astype(int)
        red, last = (turned[..., 0] > 150) & (turned[..., 1] < 120), 200
        for y in range(56, 140):
            xs = np.nonzero(red[y])[0]
            self.assertEqual(xs[-1] - xs[0] + 1, len(xs), y)        # one piece
            self.assertLessEqual(xs[-1], last + 1, y)               # its inner edge runs straight on, without a nub
            last = xs[-1]

    def _put_together(self, folder, wall, bodies, arms, over=()):
        """(set, order.json, source): arms [(name, body, colour box, pivot, root_under)] before `bodies` and beneath `over`, [(name, boxes)] both, with the figure of all"""
        everything = [box for _, boxes in bodies for box in boxes] + [arm[2] for arm in arms] + [box for _, boxes in over for box in boxes]
        source = self._boxes(*everything, on=wall)
        Image.fromarray(self._boxes(*everything)).save(Path(folder) / "figure.png")
        rows = [dict(name=name, image=self._boxes(box), parent=body, pivot=pivot, round_root=True, **({"root_under": under} if under else {})) for name, body, box, pivot, under in arms]
        out, order = self._front_group(folder, source, [("ground", wall, dict(role="background")), *((name, self._boxes(*boxes), {}) for name, boxes in [*bodies, *over])],
                                       rows, places={"ALL": "drop"}, figure=str(Path(folder) / "figure.png"))
        np.testing.assert_array_equal(out.composite(), source)
        return out, order, source

    def test_two_arms_of_one_body_and_of_two_figures_go_into_one_group(self):
        wall, blue = self._boxes((0, 0, 200, 200, self.PALE)), (52, 123, 180)
        with self.subTest("two arms"), tempfile.TemporaryDirectory() as folder:
            out, _, _ = self._put_together(folder, wall, [("body", [(58, 30, 142, 186, self.SHIRT)])],
                                           [("left", "body", (30, 48, 72, 149, self.RED), [64, 62], "body"), ("right", "body", (128, 48, 170, 149, blue), [136, 62], "body")])
            under = out.get("body_under")
            self.assertTrue((under.alpha[60:140, 60:70] == 255).all() and (under.alpha[60:140, 130:140] == 255).all())     # one piece holds what lies beneath both
            self.assertEqual([part["name"] for part in out.tree["parts"]].count("body_under"), 1)
            for side, colour, away in (("left", self.RED, "minus"), ("right", blue, "minus"), ("left", self.RED, "plus"), ("right", blue, "plus")):
                turned = np.asarray(Image.open(Path(folder) / f"new/out/front-poses/{side}_{away}15.png").convert("RGB"))
                _, count = ndimage.label(np.abs(turned.astype(int) - colour).max(axis=2) < 12)
                self.assertEqual(count, 1, (side, away))            # no corner of the arm stays behind
        with self.subTest("two figures"), tempfile.TemporaryDirectory() as folder:
            out, _, _ = self._put_together(folder, wall, [("one", [(30, 40, 80, 190, self.SHIRT)]), ("two", [(130, 40, 180, 190, blue)])],
                                           [("one_arm", "one", (10, 52, 38, 130, self.RED), [34, 64], "one"), ("two_arm", "two", (110, 52, 138, 130, self.DARK), [134, 64], "two")])
            self.assertLessEqual({"one_under", "two_under", "one_arm", "two_arm"}, out.names())
            self.assertFalse(out.get("one").alpha[:, 90:].any() or out.get("two").alpha[:, :90].any())

    def test_a_cover_in_the_colour_of_the_body_keeps_what_the_picture_shows(self):
        wall, cover = self._boxes((0, 0, 200, 200, self.PALE)), (46, 54, 154, 70, self.SHIRT)
        source = self._boxes((58, 30, 142, 186, self.SHIRT), (30, 48, 72, 149, self.RED), cover, on=wall)
        arm = self._boxes((30, 48, 72, 149, self.RED), (54, 54, 72, 70, self.SHIRT))          # the finder gave the arm a piece of the cover
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(self._boxes((58, 30, 142, 186, self.SHIRT), (30, 48, 72, 149, self.RED), cover)).save(Path(folder) / "figure.png")
            out, _ = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes((58, 30, 142, 186, self.SHIRT)), {}), ("cover", self._boxes(cover), {})],
                                       [dict(name="arm", image=arm, parent="body", root_under="cover", pivot=[64, 62], round_root=True)], places={"ALL": "drop"}, figure=str(Path(folder) / "figure.png"))
        np.testing.assert_array_equal(out.composite(), source)
        np.testing.assert_array_equal(out.get("cover").rgba, self._boxes(cover))

    def test_an_opening_that_the_draft_changed_is_no_fault_of_the_outline(self):
        wall = self._boxes((0, 0, 200, 200, self.PALE), (0, 100, 200, 200, (120, 150, 90)))
        shapes = [(80, 40, 150, 192, self.SHIRT), (40, 52, 90, 80, self.RED), (40, 80, 56, 150, self.RED), (40, 130, 90, 150, self.RED)]          # an arm on the hip
        source = self._boxes(*shapes, on=wall)
        drawn = self._boxes((0, 0, 200, 200, self.PALE), (0, 116, 200, 200, (120, 150, 90)))     # the draft moved the edge in the ground
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(self._boxes(*shapes)).save(Path(folder) / "figure.png")
            _, order = self._front_group(folder, source, [("ground", drawn, dict(role="background")), ("body", self._boxes(shapes[0]), {})],
                                         [dict(name="arm", image=self._boxes(*shapes[1:]), parent="body", pivot=[84, 66], round_root=True)], places={"ALL": "drop"}, figure=str(Path(folder) / "figure.png"))
        self.assertNotIn("figure_notes", order)

    def test_a_stiff_member_keeps_every_pixel_of_its_edge(self):
        frame, door = (120, 100, 90), (150, 60, 40)
        wall = self._boxes((0, 0, 200, 200, self.PALE))
        post = self._boxes((20, 20, 80, 190, frame))
        leaf = self._boxes((60, 40, 150, 180, door))
        leaf[90:110:3, 60:63] = 0                                   # a ragged edge, as from a finder
        source = np.where(leaf[..., 3:] > 0, leaf, self._boxes((20, 20, 80, 190, frame), on=wall)).astype(np.uint8)
        whole = np.where((post[..., 3:] > 0) | (leaf[..., 3:] > 0), source, 0).astype(np.uint8)
        for given in ({}, {"figure": whole}):
            with self.subTest(list(given)), tempfile.TemporaryDirectory() as folder:
                if given:
                    Image.fromarray(whole).save(Path(folder) / "figure.png")
                    given = dict(figure=str(Path(folder) / "figure.png"))
                out, _ = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("post", post, {})],
                                           [dict(name="door", image=leaf, parent="post", pivot=[62, 110], round_root=True, bend=False)], places={"ALL": "drop"}, **given)
                np.testing.assert_array_equal(out.composite(), source)
                held = np.maximum(out.get("door").alpha, out.get("door_root").alpha if "door_root" in out.names() else 0)
                np.testing.assert_array_equal(held[leaf[..., 3] > 0], 255)

    def test_an_outline_that_leaves_out_or_takes_in_too_much_is_told_with_place_and_size(self):
        def hole(source, whole):
            whole[84:120, 110:124] = 0
            return source, whole

        def second(source, whole):
            for picture in (source, whole):
                picture[44:92, 132:160] = picture[112:160, 152:176] = (*self.SHIRT, 255)
            return source, whole

        for name, change, draft, told in (("as it is", None, (60, 40, 132, 192), []),
                                          ("hole", hole, (60, 40, 108, 192), [("left out", [110, 84, 124, 120], 504), ("added", [108, 40, 132, 192], 3072 + 72)]),
                                          ("two", second, (60, 40, 132, 192), [("apart", [152, 112, 176, 160], 1152), ("added", [132, 44, 160, 92], 1344)])):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                out, order, _ = self._dressed(folder, draft=draft, figure=change)
                got = [(row["what"], row["at"], row["px"]) for row in order.get("figure_notes", [])]
                self.assertEqual([row[:2] for row in got], [row[:2] for row in told])
                for (*_, px), (*_, wanted) in zip(got, told):
                    self.assertAlmostEqual(px, wanted, delta=80)
                self.assertEqual(len(order.get("warnings", [])), len(told))
                self.assertEqual((Path(folder) / "new/out/places/figure.png").is_file(), bool(told))
                if name == "hole":                                  # it is told, not mended: the caller decides
                    self.assertFalse(out.get("body").alpha[84:120, 110:124].any())
                    self.assertEqual([row["at"] for row in order["seen_on_ground"]], [[110, 84, 124, 120]])

    def test_a_figure_that_is_empty_or_missing_is_a_plain_sentence(self):
        def empty(source, whole):
            return source, np.zeros_like(whole)

        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "figure.png is empty"):
            self._dressed(folder, figure=empty)
        with self.assertRaisesRegex(ValueError, "there is no file nowhere.png"):
            layer_steps.whole_figure("nowhere.png", Path, (200, 200))

    def test_shirt_that_no_part_holds_is_told_without_a_figure_too(self):
        wall = self._boxes((0, 0, 200, 200, self.PALE))
        source = self._boxes((60, 40, 132, 192, self.SHIRT), (32, 52, 64, 152, self.RED), on=wall)
        arm = [dict(name="arm", image=self._boxes((32, 52, 64, 152, self.RED)), parent="body", pivot=[52, 68], round_root=True)]
        with tempfile.TemporaryDirectory() as folder:
            _, order = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes((60, 40, 108, 192, self.SHIRT)), {})], arm, places={"ALL": "drop"})
        self.assertEqual(order["seen_on_ground"], [{"at": [108, 40, 132, 192], "px": 3648}])

    def test_a_narrow_gap_of_ground_beside_the_arm_never_becomes_body(self):
        ground, cloth, red, mixed = (225, 215, 200), (190, 60, 60), (150, 30, 30), (205, 150, 140)      # it is too narrow for a clean colour
        wall = self._boxes((0, 0, 200, 200, ground))
        shown = [(60, 40, 130, 190, cloth), (30, 50, 60, 150, red), (54, 110, 60, 150, mixed)]       # 6 px of ground open below the armpit
        source = self._boxes(*shown, on=wall)
        arm = self._boxes((30, 50, 60, 110, red), (30, 110, 54, 150, red))
        cut = source.copy()
        cut[(source[..., :3] == ground).all(axis=2) | (source[..., :3] == mixed).all(axis=2)] = 0
        row = [dict(name="arm", image=arm, parent="body", pivot=[48, 66], round_root=True)]
        for name, left in (("as shown", 60), ("wider", 57), ("over the gap", 48)):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                Image.fromarray(cut).save(Path(folder) / "figure.png")
                out, _ = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes((left, 40, 130, 190, cloth)), {})],
                                           row, places={"ALL": "draft"}, figure=str(Path(folder) / "figure.png"))
                np.testing.assert_array_equal(out.composite(), source)
                self.assertFalse((out.get("body").alpha[114:146, 55:59] >= 128).any())

    def test_an_arm_that_bends_leaves_no_stump_and_opens_no_gap(self):
        ground, cloth, red = (120, 160, 90), (60, 90, 150), (190, 60, 60)
        wall = self._boxes((0, 0, 200, 200, ground))
        for name, arm, pivot in (("hangs", (36, 45, 62, 175, red), [49, 60]), ("reaches out", (4, 60, 62, 84, red), [50, 72])):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                limb = self._boxes(arm)
                source = self._boxes((60, 40, 140, 190, cloth), arm, on=wall)
                out, _ = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes((60, 40, 140, 190, cloth)), {})],
                                           [dict(name="arm", image=limb, parent="body", pivot=pivot, round_root=True)], places={"ALL": "draft"})
                self.assertGreater(int((out.get("arm").alpha >= 128).sum()), .98*int((limb[..., 3] > 0).sum()))
                for piece in ("body", "arm_root"):                  # ground is never paint of the body
                    if piece in out.names():
                        rgba = out.get(piece).rgba
                        self.assertFalse(((rgba[..., 3] >= 128) & (np.abs(rgba[..., :3].astype(int) - ground).max(axis=2) <= 2)).any())
                for turn in (-15, 15):
                    turned = out.composite() if not turn else __import__("joint_under").render_pose(out, out.tree, {"arm": turn})
                    x, y = pivot
                    seam = turned[y - 6:y + 7, 56:66, :3].astype(int)     # where arm and body meet beside the joint
                    self.assertFalse((np.abs(seam - ground).max(axis=2) <= 40).any())

    def test_a_draft_with_the_shoulder_elsewhere_is_said_with_a_number_and_a_picture(self):
        ground, cloth, red = (120, 160, 90), (60, 90, 150), (190, 60, 60)
        wall, arm = self._boxes((0, 0, 200, 200, ground)), self._boxes((40, 30, 62, 150, red))
        source = self._boxes((60, 30, 140, 190, cloth), (40, 30, 62, 150, red), on=wall)
        for top, off in ((30, False), (80, True)):
            with self.subTest(top=top), tempfile.TemporaryDirectory() as folder:
                _, order = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes((60, top, 140, 190, cloth)), {})],
                                             [dict(name="arm", image=arm, parent="body", pivot=[51, 45], round_root=True)], places={"ALL": "draft"})
                self.assertEqual(order["draft_shoulder_off_px"]["arm"] > 20, off)
                self.assertEqual(any("shoulder" in line for line in order.get("warnings", ())), off)
                self.assertEqual((Path(folder) / "new/out/places/shoulder.png").is_file(), off)

    def test_a_draft_that_still_shows_the_arm_is_told_before_a_set_is_built(self):
        ground, cloth, red = (120, 160, 90), (60, 90, 150), (190, 60, 60)
        wall, whole = self._boxes((0, 0, 200, 200, ground)), [(60, 30, 140, 190, cloth), (30, 40, 62, 170, red)]
        source, coat = self._boxes(*whole, on=wall), (60, 30, 140, 190, cloth)
        row = [dict(name="arm", image=self._boxes(whole[1]), parent="body", pivot=[46, 55], round_root=True)]
        for name, drawn, told in (("gone", [coat], False), ("shoulder only", [coat, (30, 40, 62, 44, red)], False),
                                  ("short sleeve", [coat, (30, 40, 62, 90, red)], True), ("hand", [coat, (30, 130, 62, 170, red)], True)):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                Image.fromarray(self._boxes(*whole)).save(Path(folder) / "figure.png")
                out, order = self._front_group(folder, source, [("ground", wall, dict(role="background")), ("body", self._boxes(*drawn), {})], row,
                                               front_review=True, figure=str(Path(folder) / "figure.png"))
                self.assertNotIn("arm", out.names())
                self.assertEqual("still_in_draft" in order, told)
                self.assertEqual("still shows it" in " ".join(order.get("warnings", ())[:1]), told)
                self.assertEqual((Path(folder) / "new/out/places/still_there.png").is_file(), told)
                if told:
                    x0, y0, x1, y1 = order["still_in_draft"]["arm"]
                    self.assertTrue(28 <= x0 < x1 <= 62 and drawn[1][1] - 3 <= y0 < y1 <= drawn[1][3] + 3)

    def test_a_cover_over_the_arm_is_no_arm_left_in_the_draft(self):
        with tempfile.TemporaryDirectory() as folder:
            cloak = (30, 40, 90, 80, self.DARK)
            _, order, _ = self._dressed(folder, cloak, layers=[("cloak", self._boxes(cloak), {})], root_under="cloak")
            self.assertNotIn("still_in_draft", order)

    def test_shade_that_the_arm_throws_on_the_clothes_leaves_only_by_its_number(self):
        ground, cloth, dark, red = (120, 160, 90), (190, 180, 160), (110, 95, 80), (190, 60, 60)
        wall, limb = self._boxes((0, 0, 200, 200, ground)), (34, 40, 64, 180, red)
        source = self._boxes((60, 30, 150, 190, cloth), (64, 110, 69, 180, dark), limb, on=wall)
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(np.where((source[..., :3] == ground).all(axis=2)[..., None], 0, source).astype(np.uint8)).save(Path(folder) / "figure.png")
            layers = [("ground", wall, dict(role="background")), ("body", self._boxes((60, 30, 150, 190, cloth)), {})]
            row, figure = [dict(name="arm", image=self._boxes(limb), parent="body", pivot=[49, 55], round_root=True)], str(Path(folder) / "figure.png")
            _, order = self._front_group(folder, source, layers, row, front_review=True, figure=figure)
            (place,) = [one for one in order["review"] if one["kind"] == layer_steps.SHADE]
            self.assertTrue(place["at"][0] <= 66 and place["at"][2] >= 68 and place["at"][1] > 60)            # none of it at the shoulder
            for answer, colour in (("draft", cloth), ("keep", dark)):
                out, order = self._front_group(folder, source, layers, row, figure=figure, places={"ALL": "draft", place["id"]: answer, "sheet": place["sheet"]})
                np.testing.assert_array_equal(out.composite(), source)
                np.testing.assert_array_equal(out.get("body").rgba[130:170, 66:68], np.broadcast_to((*colour, 255), (40, 2, 4)), answer)

    def test_shade_over_a_seam_that_the_draft_moves_is_asked_by_its_number(self):
        ground, cloth, dark, red, seam = (120, 160, 90), (190, 180, 160), (110, 95, 80), (190, 60, 60), (20, 20, 20)
        wall, limb = self._boxes((0, 0, 200, 200, ground)), (34, 40, 64, 180, red)
        source = self._boxes((60, 30, 150, 190, cloth), (64, 110, 76, 180, dark), (64, 140, 150, 143, seam), limb, on=wall)
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(np.where((source[..., :3] == ground).all(axis=2)[..., None], 0, source).astype(np.uint8)).save(Path(folder) / "figure.png")
            layers = [("ground", wall, dict(role="background")), ("body", self._boxes((60, 30, 150, 190, cloth), (60, 148, 150, 151, seam)), {})]
            row, more = [dict(name="arm", image=self._boxes(limb), parent="body", pivot=[49, 55], round_root=True)], dict(figure=str(Path(folder) / "figure.png"), pixel_art=False)
            _, order = self._front_group(folder, source, layers, row, front_review=True, **more)
            asked = [one for one in order["review"] if "why" in one]
            self.assertTrue(asked and all(one["kind"] == layer_steps.SHADE and "ALL does not answer" in one["why"] for one in asked))
            sheet = np.asarray(Image.open(next(Path(folder).rglob("places/group.png"))).convert("RGB")).astype(int)
            self.assertTrue(((sheet[..., 0] > 240) & (sheet[..., 1:] < 12).all(axis=2)).any())
            with self.assertRaisesRegex(ValueError, f"Answer places {asked[0]['id']}.*may break at"):
                self._front_group(folder, source, layers, row, places={"ALL": "draft"}, **more)
            out, _ = self._front_group(folder, source, layers, row, places={"ALL": "draft", **{one["id"]: "keep" for one in asked}, "sheet": asked[0]["sheet"]}, **more)
            np.testing.assert_array_equal(out.get("body").rgba[140:143, 70:76, :3], np.full((3, 6, 3), 20))

    def test_review_without_places_still_shows_a_sheet_and_tells_of_a_joint_far_off(self):
        ground = self._boxes((0, 0, 200, 200, (225, 215, 200)))
        coat, arm = (125, 20, 190, 175, (120, 112, 98)), self._boxes((74, 42, 130, 48, (190, 60, 60)), (53, 29, 76, 69, (190, 60, 60)))
        source = self._boxes(coat, on=ground)
        source[arm[..., 3] > 0] = arm[arm[..., 3] > 0]
        for more in (dict(front_review=True), {}):
            with self.subTest(more), tempfile.TemporaryDirectory() as folder:
                out, order = self._front_group(folder, source, [("ground", ground, dict(role="background")), ("body", self._boxes(coat), {})],
                                               [dict(name="arm", image=arm, parent="body", pivot=[127, 45], round_root=True)], **more)
                self.assertRegex(" ".join(order["warnings"]), r"arm: no joint was found near its pivot \[127, 45\]")
                self.assertEqual(order["review"], [])
                self.assertEqual(len(list(Path(folder).rglob("places/group.png"))), 1)
                if not more:
                    self.assertEqual(next(p for p in out.tree["parts"] if p["name"] == "arm")["motion"]["kind"], "turn")

    def test_paint_left_on_the_ground_lies_above_a_shade_there(self):
        ground = self._boxes((0, 0, 200, 200, (120, 100, 80)))
        shade, arm = self._boxes((10, 10, 25, 25, (128, 128, 128))), self._boxes((100, 50, 130, 150, (190, 60, 60)))
        behind = layerset.LayerSet(200, 200)
        behind.add("ground", ground, role="background")
        behind.add("shade", shade, blend="multiply", role="shadow")
        source = self._boxes((100, 50, 130, 150, (190, 60, 60)), (10, 10, 25, 25, (250, 240, 230)), on=behind.composite())
        with tempfile.TemporaryDirectory() as folder:
            out, _ = self._front_group(folder, source, [("ground", ground, dict(role="background")), ("shade", shade, dict(blend="multiply", role="shadow"))],
                                       [dict(name="arm", image=arm, pivot=[115, 60])], places={"ALL": "drop"})
        np.testing.assert_array_equal(out.composite(), source)
        out.get("arm").visible = False
        self.assertEqual(out.composite()[15, 15, :3].tolist(), [250, 240, 230])      # it is no part of the arm

    def test_touching_arms_keep_their_paint_and_each_cover_gets_its_own(self):
        ground, coat = self._boxes((0, 0, 200, 200, (120, 100, 80))), (60, 40, 140, 190, (60, 90, 150))
        red, green = (70, 60, 100, 170, (190, 60, 60)), (100, 60, 130, 170, (60, 190, 60))
        layers = [("ground", ground, dict(role="background")), ("body", self._boxes(coat), {})]
        rows = [dict(name="one", image=self._boxes(red), parent="body", pivot=[85, 65], round_root=True),
                dict(name="two", image=self._boxes(green), parent="body", pivot=[115, 65], round_root=True)]
        source = self._boxes(coat, red, green, on=ground)
        with tempfile.TemporaryDirectory() as folder:
            out, _ = self._front_group(folder, source, layers, rows)
        np.testing.assert_array_equal(out.composite(), source)
        for name, colour in (("one", red[4]), ("two", green[4])):
            arm = out.get(name).rgba                                # it bends, so it keeps all of its paint and none of the other's
            self.assertEqual({tuple(c) for c in arm[arm[..., 3] > 0][:, :3].tolist()}, {colour})
            self.assertGreater(int((arm[..., 3] > 0).sum()), .98*int((self._boxes(red if name == "one" else green)[..., 3] > 0).sum()))      # its corners are evened
            self.assertFalse(f"{name}_root" in out.names() and (out.get(f"{name}_root").rgba[..., :3] == colour).all(axis=2)[
                self._boxes(green if name == "one" else red)[..., 3] > 0].any())
        # A low turning point cuts a wide shoulder off the first arm, right beside the second.
        rows = [{**rows[0], "pivot": [85, 80]}, {**rows[1], "pivot": [115, 80]}]
        with tempfile.TemporaryDirectory() as folder:
            out, _ = self._front_group(folder, source, layers, rows)
        for name, colour in (("one", red[4]), ("two", green[4])):
            arm = out.get(name).rgba                                # it bends, so it keeps all of its paint and none of the other's
            self.assertEqual({tuple(c) for c in arm[arm[..., 3] > 0][:, :3].tolist()}, {colour})
            self.assertGreater(int((arm[..., 3] > 0).sum()), .98*int((self._boxes(red if name == "one" else green)[..., 3] > 0).sum()))      # its corners are evened
            self.assertFalse(f"{name}_root" in out.names() and (out.get(f"{name}_root").rgba[..., :3] == colour).all(axis=2)[
                self._boxes(green if name == "one" else red)[..., 3] > 0].any())
        # One arm goes beneath a vest, the other lies on the body. The body came back too narrow beside the one with the vest.
        vest, narrow = (60, 40, 140, 60, (20, 20, 20)), (60, 40, 130, 190, (60, 90, 150))
        red, green = (70, 60, 95, 170, (190, 60, 60)), (108, 60, 128, 170, (60, 190, 60))
        source = self._boxes(coat, vest, red, green, on=ground)
        rows = [dict(name="one", image=self._boxes(red), parent="body", pivot=[82, 65], round_root=True),
                dict(name="two", image=self._boxes(green), parent="body", root_under="vest", pivot=[118, 65], elbow=[118, 120])]
        with tempfile.TemporaryDirectory() as folder:
            out, order = self._front_group(folder, source, [layers[0], ("body", self._boxes(narrow), {}), ("vest", self._boxes(vest), {})], rows, places={"ALL": "drop"})
        np.testing.assert_array_equal(out.composite(), source)
        self.assertGreater(order["body_side"]["body"]["body_px"], 1000)
        self.assertTrue((out.get("body").rgba[70:185, 132:140] == (60, 90, 150, 255)).all())

    def test_a_turning_point_between_pixels_or_off_the_sleeve_and_a_review_without_places(self):
        ground, coat = self._boxes((0, 0, 200, 200, (120, 100, 80))), (60, 40, 140, 190, (60, 90, 150))
        layers, small = [("ground", ground, dict(role="background")), ("body", self._boxes(coat), {})], (95, 80, 101, 92, (190, 60, 60))
        source = self._boxes(coat, small, on=ground)
        for pivot in ([10.5, 10.5], [98.5, 82.5], [199.6, 199.6]):
            with self.subTest(pivot=pivot), tempfile.TemporaryDirectory() as folder:
                out, _ = self._front_group(folder, source, layers, [dict(name="arm", image=self._boxes(small), parent="body", pivot=pivot, round_root="whole")])
                np.testing.assert_array_equal(out.composite(), source)
        with tempfile.TemporaryDirectory() as folder:
            _, order = self._front_group(folder, source, layers, [dict(name="arm", image=self._boxes(small), parent="body")], front_review=True)
            self.assertEqual(order["review"], [])
            self.assertTrue((Path(folder) / "new/out/front-group.png").is_file())

    def test_an_arm_bends_below_its_joint_and_stays_joined_with_the_shoulder(self):
        ground, coat, red = self._boxes((0, 0, 200, 200, (120, 100, 80))), (60, 40, 140, 190, (60, 90, 150)), (190, 60, 60)
        layers = [("ground", ground, dict(role="background")), ("body", self._boxes(coat), {})]
        for name, arm, way in (("hangs", (30, 45, 60, 170, red), (0, 1)), ("is stretched out", (5, 50, 75, 80, red), (-1, 0)),
                               ("is raised", (40, 2, 70, 70, red), (0, -1))):
            source, pivot = self._boxes(coat, arm, on=ground), [55, 60]
            for bend in (None, [[50, 60], [50 + 40*way[0], 60 + 40*way[1]]], False):
                with self.subTest(name, bend=bend), tempfile.TemporaryDirectory() as folder:
                    out, _ = self._front_group(folder, source, layers, [dict(name="arm", image=self._boxes(arm), parent="body", pivot=pivot,
                                                                             round_root=True, **({} if bend is None else {"bend": bend}))])
                    np.testing.assert_array_equal(out.composite(), source)
                    row = next(r for r in out.tree["parts"] if r["name"] == "arm")
                    self.assertEqual(row["motion"]["kind"], "turn" if bend is False else "bend")
                    if bend is False:
                        continue
                    line = np.array(row["motion"]["line"], float)
                    if bend:
                        self.assertEqual(line.tolist(), bend)
                    self.assertGreater((line[1] - line[0]) @ way, 0)
                    start, end = layer_motion.points(out.tree, "arm", {"arm": 15}, line)
                    np.testing.assert_allclose(start, line[0], atol=1e-6)
                    self.assertGreater(np.linalg.norm(end - line[1]), 1)

    def test_an_arm_too_short_for_a_line_turns_about_its_joint(self):
        ground, coat, blue = self._boxes((0, 0, 160, 160, (190, 170, 146))), (25, 20, 60, 85, (35, 57, 118)), (45, 75, 140)
        layers = [("ground", ground, dict(role="background")), ("body", self._boxes(coat), {})]
        for name, arm, pivot in (("the pivot lies on the body", (60, 46, 75, 54, blue), [57, 50]), ("one pixel", (60, 49, 61, 50, blue), [60, 49])):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                source = self._boxes(coat, arm, on=ground)
                out, report = self._front_group(folder, source, layers, [dict(name="arm", image=self._boxes(arm), parent="body", pivot=pivot, round_root=True)],
                                                places={"ALL": "drop"})
                np.testing.assert_array_equal(out.composite(), source)
                row = next(r for r in out.tree["parts"] if r["name"] == "arm")
                self.assertEqual((row["motion"], [row["joint"][k] for k in "xy"]), ({"kind": "turn", "range": [-40, 40]}, pivot))
                self.assertRegex(" ".join(report["warnings"]), "arm: no line .* turns stiffly")

    def test_a_number_stays_only_with_most_of_its_paint(self):
        y, x = np.mgrid[:60, :60]
        box = (x >= 18) & (x < 43) & (y >= 18) & (y < 43)
        falls, rises, thicker = box & (abs(x - y) <= 1), box & (abs(x + y - 60) <= 1), box & (abs(x - y) <= 2)
        with tempfile.TemporaryDirectory() as folder:
            def number(step, mask):
                offer = dict(at=[18, 18, 43, 43], kind="drawn differently", mask=layer_matte.place_mask(mask, [18, 18, 43, 43]))
                (dest := Path(folder) / "run" / step / "places").mkdir(parents=True)
                layer_steps.lasting_numbers(dest.parent, "group", [offer])
                (dest / "sheet.json").write_text(json.dumps(layer_steps.sheet_note("group", "group", [offer])))
                return offer["id"]

            self.assertEqual([number("first", falls), number("same", falls), number("thicker", thicker)], ["P1"] * 3)
            self.assertEqual([number("crosses", rises), number("again", rises)], ["P2"] * 2)       # the same box, and other paint
            old = Path(folder) / "run/old/places/sheet.json"
            old.parent.mkdir(parents=True)
            old.write_text(json.dumps(dict(group="group", sheet="group", places=[dict(id="P3", at=[18, 18, 43, 43], kind="drawn differently")])))
            self.assertEqual(number("whole", box), "P4")                        # a sheet that does not say the pixels gives no number

    def test_a_bend_is_a_line_on_a_member_with_a_pivot(self):
        from capabilities.layerorder.plan import validate

        for bend, pivot in (([[1, 2]], [1, 2]), ([[1, 2], [1, 2]], [1, 2]), ([[1, 2], [3, "4"]], [1, 2]), (True, [1, 2]), ([[1, 2], [3, 4]], None)):
            member = dict(name="arm", image="a.png", parent="body", bend=bend, **({"pivot": pivot} if pivot else {}))
            with self.subTest(bend=bend), self.assertRaisesRegex(ValueError, "bend is a line"):
                validate(dict(behind="b.png", layerset="b", front_group=[member]))

    def test_an_old_job_with_front_answers_is_told_the_new_field(self):
        import contract

        with self.assertRaisesRegex(ValueError, "front_answers.*now in places"):
            contract.step({"kind": "layerorder", "id": "a", "input": "a.png", "front_answers": {"1": "arm"}}, set(), {})

    def test_review_assigns_a_missing_hand_and_refills_a_closed_mark(self):
        plate = np.full((40, 52, 4), (120, 100, 80, 255), np.uint8)
        source = plate.copy()
        source[8:27, 11:27, :3] = (200, 160, 45)
        source[17:25, 27:40, :3] = (180, 120, 90)
        member = dict(name="arm", rgba=np.zeros_like(plate))
        member["rgba"][8:27, 11:27] = source[8:27, 11:27]
        member["rgba"][14:20, 17:22] = 0
        with mock.patch("layer_fill_shared.also_gone", return_value=[{"box": [27, 17, 40, 25], "pixels": 104}]):
            review = layer_steps.review_front_paint(source, plate, [member], {"1": "arm"})
        self.assertEqual(review[0]["answer"], "arm")
        self.assertEqual(int(member["rgba"][17, 19, 3]), 255)
        self.assertEqual(int(member["rgba"][21, 32, 3]), 255)
        self.assertFalse(member["rgba"][17:25, 40:, 3].any())

    def test_second_front_stage_keeps_its_own_stationary_paint(self):
        plate = np.full((40, 52, 4), (120, 100, 80, 255), np.uint8)
        source = plate.copy()
        source[11:30, 24:40, :3] = (185, 100, 10)
        arm = np.zeros_like(plate)
        arm[8:26, 9:22] = (30, 90, 210, 255)
        members = [dict(name="arm", rgba=arm)]
        with mock.patch("layer_fill_shared.also_gone", return_value=[{"box": [24, 11, 40, 30], "pixels": 304}]):
            layer_steps.review_front_paint(source, plate, members, {"1": "keep"}, reserved={"retained_paint"})
        self.assertEqual([m["name"] for m in members], ["retained_paint_2", "arm"])      # still paint lies beneath the arm
        np.testing.assert_array_equal(members[0]["rgba"][20, 30], source[20, 30])

    def test_ground_answer_adds_nothing_to_the_group(self):
        plate = np.full((40, 52, 4), (120, 100, 80, 255), np.uint8)
        source = plate.copy()
        source[11:30, 24:40, :3] = (185, 100, 10)
        arm = np.zeros_like(plate)
        arm[8:26, 9:22] = (30, 90, 210, 255)
        members = [dict(name="arm", rgba=arm.copy())]
        with mock.patch("layer_fill_shared.also_gone", return_value=[{"box": [24, 11, 40, 30], "pixels": 304}]):
            review = layer_steps.review_front_paint(source, plate, members, {"1": "drop"})
        self.assertEqual(review[0]["answer"], "drop")
        self.assertEqual(len(members), 1)
        np.testing.assert_array_equal(members[0]["rgba"], arm)

    def test_ground_opened_between_fingers_leaves_nothing_of_the_picture_behind(self):
        plate = np.full((60, 60, 4), (120, 100, 80, 255), np.uint8)
        source = plate.copy()
        source[10:50, 10:50, :3] = (220, 170, 140)
        source[20:40, 28:31, :3] = (40, 30, 25)                          # shade between two fingers
        arm = np.zeros_like(plate)
        arm[10:50, 10:50] = source[10:50, 10:50]
        arm[20:40, 28:31] = 0
        opened = np.zeros((60, 60), bool)
        opened[20:40, 28:31] = True
        gone, grounded = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
        layer_steps.review_front_paint(source, plate, [dict(name="arm", rgba=arm, opened=opened)], {}, gone=gone, grounded=grounded)
        np.testing.assert_array_equal(gone, opened)
        self.assertFalse(grounded.any())

    def test_shade_asked_as_missing_paint_takes_the_draft(self):
        plate = np.full((40, 52, 4), (120, 100, 80, 255), np.uint8)
        source = plate.copy()
        source[11:30, 24:40, :3] = (85, 70, 55)
        arm = np.zeros_like(plate)
        arm[8:26, 9:22] = (30, 90, 210, 255)
        gone, shapes = np.zeros((40, 52), bool), {}
        with mock.patch("layer_fill_shared.also_gone", return_value=[{"box": [24, 11, 40, 30], "pixels": 304}]):
            review = layer_steps.review_front_paint(source, plate, [dict(name="arm", rgba=arm)], {"1": "draft"}, gone=gone, shapes=shapes)
        self.assertEqual(review[0]["answer"], "draft")
        self.assertEqual(int(gone.sum()), 304)
        np.testing.assert_array_equal(shapes[review[0]["id"]], gone)         # the sheet shows both answers there

    def test_divided_front_arm_obeys_root_cover_and_requires_review_answers(self):
        from layer_move import Stack

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plate = np.full((72, 80, 4), (95, 110, 130, 255), np.uint8)
            cover = np.zeros_like(plate)
            cover[13:43, 12:38] = (95, 60, 40, 255)
            source = plate.copy()
            source[cover[..., 3] > 0] = cover[cover[..., 3] > 0]
            arm = np.zeros_like(plate)
            arm[20:61, 29:43] = (35, 110, 210, 255)
            arm[55:63, 40:59] = (35, 110, 210, 255)
            arm[7:10, 58:62] = (200, 200, 200, 255)
            source[arm[..., 3] > 0] = arm[arm[..., 3] > 0]
            for name, rgba in (("p0", source), ("p1", source.copy()), ("arm", arm)):
                if name == "p1":
                    rgba = plate.copy()
                    rgba[cover[..., 3] > 0] = cover[cover[..., 3] > 0]
                Image.fromarray(rgba).save(root / f"{name}.png")
            ordered = layerset.LayerSet(80, 72)
            ordered.add("ground", plate, role="background")
            ordered.add("vest", cover)
            state = ordered.save(root / "ordered")
            step = dict(kind="layerorder", input=str(root / "p0.png"), behind=str(root / "p1.png"),
                        layerset=str(state), front_group=[dict(name="arm", image=str(root / "arm.png"),
                        root_under="vest", parent="ground", pivot=[36, 25], elbow=[36, 54])])
            dest = root / "review"
            dest.mkdir()
            with self.assertRaisesRegex(ValueError, "Answer places"):
                layer_steps.run_front_group(step, dest, Path)
            self.assertFalse((dest / "layerset.json").exists())
            review = json.loads((dest / "order.json").read_text())["review"]
            self.assertEqual([r["kind"] for r in review], ["detached piece"])
            step["places"] = {review[0]["id"]: "drop"}
            out = layerset.load(layer_steps.run_front_group(step, dest, Path))
            names = [l.name for l in out.ordered()]
            self.assertLess(names.index("arm"), names.index("vest"))
            self.assertLess(names.index("vest"), names.index("arm_forearm"))
            self.assertIn("arm_forearm", Stack(out).carried("arm"))
            self.assertEqual(int(out.get("arm").alpha[8, 59]), 0)
            np.testing.assert_array_equal(out.composite(), source)

    def test_shoulder_paint_belongs_to_the_body_and_dropped_paint_to_the_ground(self):
        import joint_under
        import layer_rounds

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plate = np.full((140, 160, 4), (225, 220, 210, 255), np.uint8)
            body = np.zeros_like(plate)
            body[20:130, 30:80] = (40, 60, 130, 255)
            lamp = np.zeros_like(plate)
            lamp[4:12, 4:12] = (200, 40, 40, 255)
            shown = plate.copy()
            for paint in (body, lamp):
                shown[paint[..., 3] > 0] = paint[paint[..., 3] > 0]
            arm = np.zeros_like(plate)
            arm[24:110, 70:96] = (50, 75, 150, 255)
            source = shown.copy()
            source[arm[..., 3] > 0] = arm[arm[..., 3] > 0]
            source[60:72, 140:152] = (120, 200, 120, 255)            # ground that was drawn anew far from the arm
            for name, rgba in (("p0", source), ("p1", shown), ("arm", arm)):
                Image.fromarray(rgba).save(root / f"{name}.png")
            behind = layerset.LayerSet(160, 140)
            behind.add("ground", plate, role="background")
            behind.add("body", body, group=("hero", "torso"))
            behind.add("lamp", lamp)
            step = dict(kind="layerorder", input=str(root / "p0.png"), behind=str(root / "p1.png"), layerset=str(behind.save(root / "behind")),
                        places={"P1": "drop"},
                        front_group=[dict(name="arm", parent="body", image=str(root / "arm.png"), pivot=[83, 34], round_root="whole")])
            dest = root / "put"
            dest.mkdir()
            out = layerset.load(layer_steps.run_front_group(step, dest, Path))
            np.testing.assert_array_equal(out.composite(), source)
            self.assertEqual(out.pieces(), {"arm_root": "body"})
            self.assertEqual(out.folders()["arm_root"], ("hero", "torso"))
            out.get("body").made = np.where(arm[..., 3] > 0, 1, 0).astype(np.uint8)
            self.assertEqual([n for n, _ in layer_rounds.redo_fronts(out, out.get("body"))], ["arm"])
            self.assertNotIn("arm_root", sum(joint_under._classify_covered_layers(out, out.tree, "arm"), []))
            turned = joint_under.render_pose(out, out.tree, {"arm": 15})
            np.testing.assert_array_equal(turned[60:72, 140:152], source[60:72, 140:152])

            shaded = source.copy()
            shaded[70:90, 50:70] = (28, 42, 91, 255)                  # the shade of the arm on the body
            shaded[75:85, 10:20] = (120, 115, 110, 255)             # and on the ground
            Image.fromarray(shaded).save(root / "shaded.png")
            for name, box in (("stays", None), ("leaves", [5, 64, 70, 96])):
                cast = root / name
                cast.mkdir()
                put = layerset.load(layer_steps.run_front_group(
                    {**step, "input": str(root / "shaded.png"), "places": {"ALL": "drop"}, **({"goes_too": [box]} if box else {})}, cast, Path))
                np.testing.assert_array_equal(put.composite(), shaded)
                said = json.loads((cast / "order.json").read_text())
                # A box changes only the ground. What the picture shows of the body stays, and the result says so.
                self.assertEqual(said.get("goes_too_from_draft_px"), None if box is None else 100)
                self.assertEqual("goes_too_kept_px" in said, box is not None)
                self.assertEqual(any("goes_too" in line for line in said.get("warnings", ())), box is not None)
                away = joint_under.render_pose(put, put.tree, {"arm": -40})
                self.assertEqual(away[80, 60].tolist(), shaded[80, 60].tolist())
                self.assertEqual(away[80, 15].tolist(), (shaded if box is None else shown)[80, 15].tolist())
            look = root / "look"
            look.mkdir()
            layer_steps.run_front_group({**{k: v for k, v in step.items() if k != "places"}, "front_review": True}, look, Path)
            self.assertTrue((look / "places" / "clothes.png").is_file())
            with self.assertRaisesRegex(ValueError, "reaches out"):
                layer_steps.run_front_group({**step, "goes_too": [[0, 0, 900, 9]]}, look, Path)

            sheet = json.loads((dest / "order.json").read_text())["review"][0]["sheet"]
            for number, sign in enumerate(("0000aaaa", sheet)):
                step["places"] = {"sheet": sign, "P1": "drop"}
                again = root / f"again{number}"
                again.mkdir()
                if sign == sheet:
                    layer_steps.run_front_group(step, again, Path)
                    continue
                with self.assertRaisesRegex(ValueError, f"older sheet. Answer places P1 from .*group.png .sheet {sheet}"):
                    layer_steps.run_front_group(step, again, Path)
                self.assertTrue((again / "places" / "group.png").is_file())

    def test_what_the_caller_opened_in_a_cutout_stays_open_in_the_group(self):
        ground = self._boxes((0, 0, 200, 200, (120, 100, 80)))
        layers = [("ground", self._boxes((0, 0, 200, 200, (80, 60, 40))), dict(role="background"))]      # the draft is 40 levels off
        arm = self._boxes((60, 50, 120, 150, (190, 60, 60)))
        source = self._boxes((60, 50, 120, 150, (190, 60, 60)), (75, 80, 105, 115, (120, 100, 80)), on=ground)
        arm[80:115, 75:105] = 0
        rows = [dict(name="arm", image=arm)]
        for opened in (True, False):
            with self.subTest(opened=opened), tempfile.TemporaryDirectory() as folder:
                if opened:
                    (Path(folder) / "places").mkdir()
                    mask = np.zeros((200, 200), np.uint8)
                    mask[82:113, 77:103] = 255                                  # its edge lies a little inside the gap
                    Image.fromarray(mask).save(Path(folder) / "places/opened.png")
                out, order = self._front_group(folder, source, layers, rows, front_review=True)
                self.assertFalse([p for p in order["review"] if p["at"][0] >= 70 and p["at"][2] <= 110])
                out, order = self._front_group(folder + "/", source, layers, rows, places={"ALL": "drop"} if order["review"] else {})
                self.assertEqual(int((out.get("arm").alpha[80:115, 75:105] > 0).sum()), 0 if opened else 35 * 30)
                np.testing.assert_array_equal(out.composite(), source)

    def test_a_number_and_the_sign_of_a_group_last_as_long_as_the_picture(self):
        ground = self._boxes((0, 0, 200, 200, (120, 100, 80)))
        spot, arms = (10, 10, 25, 25, (250, 240, 230)), {"left": (60, 50, 90, 150, (190, 60, 60)), "right": (120, 50, 150, 150, (60, 190, 60))}
        source = self._boxes(spot, *arms.values(), on=ground)
        moved = self._boxes((0, 0, 200, 200, (120, 100, 80)), (10, 10, 25, 16, (250, 240, 230)))

        def run(folder, step, who, behind=ground, **more):
            rows = [dict(name=who, image=self._boxes(arms[who]))]
            plate = behind.copy()
            for name, box in arms.items():
                if name != who:
                    plate = self._boxes(box, on=plate)
            (root := Path(folder) / "run" / step).mkdir(parents=True)
            for name, image in (("source", source), ("plate", plate), (who, rows[0]["image"])):
                Image.fromarray(image).save(root / f"{name}.png")
            held = layerset.LayerSet(200, 200)
            held.add("ground", plate, role="background")
            job = dict(kind="layerorder", input=str(root / "source.png"), behind=str(root / "plate.png"), layerset=str(held.save(root / "behind")),
                       front_group=[{**rows[0], "image": str(root / f"{who}.png")}], **more)
            (out := Path(folder) / "out" / "run" / step).mkdir(parents=True)
            layer_steps.run_front_group(job, out, Path)
            return json.loads((out / "order.json").read_text())["review"]

        with tempfile.TemporaryDirectory() as folder:
            first, other = (run(folder, f"look_{who}", who, front_review=True)[0] for who in arms)
            self.assertEqual(first["at"], other["at"])
            self.assertNotEqual(first["sheet"], other["sheet"])                # the same spot, asked for two groups
            self.assertEqual(run(folder, "put", "left", places={"P1": "drop"})[0]["answer"], "drop")
            again = run(folder, "look_again", "left", moved, front_review=True)     # another draft shows most of it
            self.assertEqual([(p["id"], p["sheet"]) for p in again], [("P1", first["sheet"])])
            self.assertEqual(run(folder, "put_old", "left", moved, places={"sheet": first["sheet"], "P1": "drop"})[0]["answer"], "drop")
            self.assertEqual(run(folder, "settled", "left", places={"sheet": first["sheet"], "P1": "drop"}, goes_too=[[5, 5, 30, 30]]), [])
            with self.assertRaisesRegex(ValueError, "no place P7"):
                run(folder, "never", "left", places={"P7": "drop"})
            for step in ("one", "two"):                                             # two sheets made at the same time
                at = [100*("one", "two").index(step), 180, 100*("one", "two").index(step) + 20, 200]
                sheet = Path(folder) / "out/run" / step / "places/sheet.json"
                sheet.parent.mkdir(parents=True)
                sheet.write_text(json.dumps(dict(group=first["sheet"], sheet=first["sheet"], places=[
                    dict(id="P5", at=at, kind="missing paint", mask=layer_matte.place_mask(np.ones((20, 20), bool)))])))
            with self.assertRaisesRegex(ValueError, "P5 stood for two places"):
                run(folder, "clash", "left", places={"P5": "drop"})

    def test_a_front_member_leaves_room_for_its_shoulder_paint(self):
        from capabilities.layerorder.plan import validate

        member = dict(name="a" * 60, image="a.png", parent="body", pivot=[1, 2], round_root=True)
        step = dict(behind="b.png", layerset="b", front_group=[member])
        with self.assertRaisesRegex(ValueError, "_root"):
            validate(step)
        member.update(name="arm", root_under="vest", elbow=[1, 9], round_root=False)
        validate(step)
        del member["parent"]
        with self.assertRaisesRegex(ValueError, "body layer as parent"):
            validate(step)

    def test_whole_restores_cover_without_editing_freshly_found_plate(self):
        from capabilities.layerwork.run import run

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plate = np.full((28, 34, 4), (80, 110, 140, 255), np.uint8)
            plate[7:18, 10:24, :3] = (30, 62, 80)
            source = plate.copy()
            source[8:12, 13:21, :3] = (180, 50, 30)
            source[12:14, 14:19, :3] -= 10
            target = np.zeros_like(plate)
            target[7:18, 10:24] = plate[7:18, 10:24]
            cover = np.zeros_like(plate)
            cover[8:12, 13:21] = source[8:12, 13:21]
            for which, picture in (("source", source), ("plate", plate)):
                Image.fromarray(picture).save(root / f"{which}.png")
            behind = layerset.LayerSet(34, 28)
            behind.add("ground", plate, id="L10", role="background")
            behind.add("cabinet", target, id="L11")
            original = layerset.LayerSet(34, 28)
            # A target first found on P1 need not have a row in P0's set.
            original.add("original_ground", source, id="L1")
            original.add("cover", cover, id="L2")
            step = dict(kind="layerwork", do="whole", layer="cabinet", covers=["cover"], input=str(root / "source.png"),
                        behind=str(root / "plate.png"), piece=str(behind.save(root / "piece")),
                        layerset=str(original.save(root / "original")))
            registry.validate(step)
            dest = root / "put"
            dest.mkdir()
            result = layerset.load(run(step, dest, Path, None))
            report = json.loads((dest / "work.json").read_text())
            self.assertEqual(report["front"], ["cover"])
            self.assertEqual(report["corrections"]["cover"]["pixels"], 10)
            self.assertEqual(result.get("cabinet").id, "L11")
            np.testing.assert_array_equal(result.get("cabinet").rgba, target)
            np.testing.assert_array_equal(result.composite(), source)
            for name in ("cover", report["corrections"]["cover"]["layer"]):
                result.get(name).visible = False
            np.testing.assert_array_equal(result.composite(), plate)

    def test_front_group_preserves_plate_and_ignores_a_small_difference_in_review(self):
        from layer_move import Stack

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plate = np.full((24, 36, 4), (70, 99, 141, 255), np.uint8)
            source = plate.copy()
            source[3:8, 5:12, :3] = 180
            source[10:15, 16:21, :3] = 55
            source[8:18, 27:28, :3] = 220  # Paint below the shared review's size floor.
            source[3:4, 5:12, :3] = 170
            tree = {"schema": "artpipe.parttree/1", "width": 36, "height": 24,
                    "parts": [{"name": "body", "id": "L5", "role": "object", "word": "coat"}]}
            behind = layerset.LayerSet(36, 24, tree=tree)
            behind.add("body", plate.copy(), id="L5", role="element")
            path = behind.save(root / "behind")
            Image.fromarray(plate).save(root / "plate.png")
            Image.fromarray(source).save(root / "source.png")
            specs = []
            for name, area, value in (("left", np.s_[3:8, 5:12], 180), ("right", np.s_[10:15, 16:21], 75)):
                rgba = np.zeros_like(source)
                rgba[area] = (value, value, value, 255)
                image = root / f"{name}.png"
                Image.fromarray(rgba).save(image)
                specs.append(dict(name=name, image=str(image), parent="body", pivot=[8, 5]))
            step = dict(kind="layerorder", input=str(root / "source.png"), behind=str(root / "plate.png"),
                        layerset=str(path), front_group=specs)
            registry.validate(step)
            self.assertEqual([spec["image"] for spec in specs],
                             [owner[key] for owner, key, _ in registry.inputs(step) if key == "image"])
            dest = root / "put-front"
            dest.mkdir()
            result = layerset.load(layer_steps.run_front_group(step, dest, Path))
            report = json.loads((dest / "order.json").read_text())
            self.assertEqual(report["unasked"], [])
            self.assertEqual(set(report["corrections"]), {"left", "right"})
            np.testing.assert_array_equal(result.composite(), source)
            np.testing.assert_array_equal(result.get("body").rgba, behind.get("body").rgba)
            self.assertEqual(result.tree["parts"][0], tree["parts"][0])
            stack = Stack(result)
            for name in stack.gone(stack.carried("left") + stack.carried("right")):
                result.get(name).visible = False
            np.testing.assert_array_equal(result.composite(), plate)

    def test_unnamed_shadow_leaves_with_the_arm_beside_a_stationary_strap(self):
        from layer_build import put_front

        plate = np.full((20, 24, 4), 255, np.uint8)
        source = plate.copy()
        source[5:7, 6:8, :3] = 80
        source[5:7, 18:20, :3] = 140
        source[10:13, 17:20, :3] = 190
        behind = layerset.LayerSet(24, 20)
        behind.add("case", plate.copy(), id="L1")
        arm, strap = (np.zeros_like(plate) for _ in range(2))
        arm[5:7, 6:8] = source[5:7, 6:8]
        strap[5:7, 18:20] = source[5:7, 18:20]
        out, facts = put_front(source, plate, behind, [
            dict(name="strap", rgba=strap, parent="case"),
            dict(name="arm", rgba=arm, pivot=[7, 6]),
        ])
        self.assertEqual(set(facts["corrections"]), {"arm"})
        self.assertEqual(facts["corrections"]["arm"]["pixels"], 9)
        np.testing.assert_array_equal(out.composite(), source)

    def test_one_changed_place_goes_whole_to_one_member_and_stays_beneath_the_moved_one(self):
        from layer_build import put_front
        from layer_move import Stack

        plate = np.full((60, 90, 4), (90, 120, 160, 255), np.uint8)
        source = plate.copy()
        cut = {}
        for name, at in (("left", np.s_[10:50, 10:20]), ("right", np.s_[10:50, 70:80])):
            cut[name] = np.zeros_like(plate)
            cut[name][at] = (200, 70, 40, 255)
            source[at] = (200, 70, 40, 255)
        source[25:35, 21:65, :3] = (20, 30, 40)         # joined to the left member, but reaching the right one's half
        behind = layerset.LayerSet(90, 60)
        behind.add("ground", plate.copy())
        out, facts = put_front(source, plate, behind, [
            dict(name="left", rgba=cut["left"], pivot=[15, 10]), dict(name="right", rgba=cut["right"], pivot=[75, 10])])
        self.assertEqual(set(facts["corrections"]), {"left"})
        np.testing.assert_array_equal(out.composite(), source)
        # Where a moved member lies over the corrected place it keeps its own paint.
        turned = Stack(out).stack({}, [0, 0, 90, 60], {"right": (-25, 0)})[..., :3] * 255
        over = np.abs(turned - (200, 70, 40)).max(axis=2) < 3
        self.assertTrue(over[25:35, 46:54].all())

    def test_shoulder_preview_names_a_short_sleeve(self):
        from capabilities.layeredge.run import run as run_edge

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = np.full((30, 40, 4), 255, np.uint8)
            mask = np.zeros((30, 40), np.uint8)
            mask[14:24, 10:22] = 255
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(mask).save(root / "mask.png")
            step = dict(kind="layeredge", input=str(root / "source.png"), mask=str(root / "mask.png"),
                        engine="none", shoulder=[17, 8])
            run_edge(step, root, Path, None)
            report = json.loads((root / "edges.json").read_text())
            self.assertFalse(report["shoulder"]["inside"])
            self.assertTrue((root / "outline-preview.png").is_file())

    def test_layeredge_carries_full_proposal_metadata_to_layerorder(self):
        import hashlib
        from capabilities.layeredge.run import run as run_edge

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = np.full((32, 40, 4), (40, 132, 170, 255), np.uint8)
            source[9:21, 9:19] = (201, 94, 50, 255)
            image = root / "source.png"
            Image.fromarray(source).save(image)
            sha = hashlib.sha256(image.read_bytes()).hexdigest()
            known = [{"name": "hand", "role": "object", "id": "L1", "parent": "coat", "side": "r",
                      "say": "right hand"}, {"name": "coat", "role": "object", "id": "L2", "say": "coat"}]
            mask = source[..., 0] == 201
            layer_discover.save_elements([{**row, "role": "element", "mask": pixels, "order": 2-i}
                                          for i, (row, pixels) in enumerate(zip(known, (mask, ~mask)))],
                                         root, size=(40, 32), source=image.name,
                                         extra={"tree": "tree.json", "source_sha256": sha})
            (root / "tree.json").write_text(json.dumps({"schema": "artpipe.parttree/1", "width": 40, "height": 32,
                                                        "parts": known, "source_sha256": sha}))
            out = root / "edges"
            out.mkdir()
            result = run_edge({"kind": "layeredge", "input": str(image), "elements": str(root / "elements.json"),
                               "engine": "hard"}, out, Path, None)
            _, doc = layer_discover.load_elements(result)
            self.assertEqual(doc["source_sha256"], sha)
            self.assertEqual(json.loads((out / doc["tree"]).read_text())["parts"], known)
            ordered = root / "ordered"
            ordered.mkdir()
            final = layer_steps.run_order({"input": str(image), "elements": str(result), "cue": "none"}, ordered, Path)
            tree = layerset.load(final).tree
            hand = next(row for row in tree["parts"] if row["name"] == "hand")
            self.assertEqual((hand["id"], hand["parent"], hand["side"]), ("L1", "coat", "r"))

    def setUp(self):
        """Layers always take depth into account; a flat map stands for the model."""
        def flat(files, **_):
            return [np.zeros(layer_steps.load_source(f).shape[:2], np.float32) for f in files]
        depth = mock.patch("layer_depth.estimate", side_effect=flat)
        depth.start()
        self.addCleanup(depth.stop)

    def test_layerise_reports_detached_scene_regions_without_removing_them(self):
        source = np.full((64, 96, 4), (100, 90, 80, 255), np.uint8)
        mask = np.zeros(source.shape[:2], np.float32)
        mask[10:28, 12:28] = 1
        mask[40:49, 60:70] = 1
        source[mask > 0, :3] = (25, 120, 65)
        rows = [{"name": "leaves", "role": "element", "kind": "scene", "mask": mask, "score": .9}]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(layer_steps, "find", return_value=(rows, {})):
            root = Path(folder)
            Image.fromarray(source).save(root / "source.png")
            result = layer_steps.run_layerise(
                {"kind": "layerise", "profile": "coarse", "input": "source.png", "matte": "none", "depth": False,
                 "fill": "cpu", "shadows": "none", "formats": ["png"]}, root, lambda p: root / p)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["detached_regions"], [
                {"layer": "leaves", "regions": [{"area_px": 288, "box": [12, 10, 28, 28]},
                                                {"area_px": 90, "box": [60, 40, 70, 49]}]},
            ])
            stack = layerset.load(result)
            self.assertEqual(int(stack.get("leaves").alpha[44, 65]), 255)
            np.testing.assert_array_equal(stack.composite(), source)

    def test_no_discovered_elements_warns_about_background_only(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_steps, "find", return_value=([], {})):
            tmp = Path(tmp)
            Image.fromarray(self.src).save(tmp / "src.png")
            layer_steps.run_layerise({"kind": "layerise", "profile": "coarse", "input": "src.png", "depth": False, "matte": "none", "fill": "cpu",
                                      "formats": ["png"]}, tmp, lambda p: tmp / p)
            self.assertIn("No elements", " ".join(layer_steps.warnings(tmp)))

    def test_layerfill_warnings_are_reported_once_by_main_run(self):
        import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layers = layerset.LayerSet(32, 32)
            layers.add("back", np.full((32, 32, 4), 255, np.uint8))
            layers.add("front", np.full((32, 32, 4), 200, np.uint8))
            layers.save(root / "ls")
            out = root / "output/artpipe"
            out.mkdir(parents=True)
            warning = "Draft back could not be verified."

            def fake_fill(step, dest, resolve, render=None):
                target = layers.save(dest)
                (dest / "fill.json").write_text(json.dumps({"warnings": [warning]}), encoding="utf-8")
                return target

            with (mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", out),
                  mock.patch.object(layer_steps, "run_fill", side_effect=fake_fill),
                  mock.patch.object(main, "event")):
                res = main.run({"steps": [{"id": "fill", "kind": "layerfill",
                                           "layerset": "ls/layerset.json", "engine": "cpu"}]})
            self.assertTrue(res["ok"])
            self.assertEqual(res["warnings"]["fill"], [warning])

    def test_invalid_discovery_masks_are_not_exported(self):
        for mask in (np.ones((1, 1)), np.zeros((64, 96))):
            with self.subTest(shape=mask.shape), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "mask"):
                    layer_discover.save_elements([dict(self.rows[0], mask=mask)], tmp, size=(96, 64))

    def test_one_layer_has_no_hidden_pixels_to_draw(self):
        import main
        import steer
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "ROOT", Path(tmp)), \
                mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []}):
            layers = layerset.LayerSet(64, 64)
            layers.add("paper", np.full((64, 64, 4), 255, np.uint8))
            layers.save(Path(tmp) / "one")
            job = {"steps": [dict(kind="layerfill", id="a", layerset="one/layerset.json")]}
            plan = main.plan(job)
            self.assertEqual(plan["needs"], ["cpu"])
            self.assertEqual(plan["download_bytes"], 0)
            for engine in ("auto", "shared", "source"):
                raw = dict(job["steps"][0], engine=engine, check="off")
                self.assertEqual(main.plan({"steps": [raw]})["needs"], ["cpu"])
            layers.add("ink", np.full((64, 64, 4), 255, np.uint8))
            layers.save(Path(tmp) / "one")
            self.assertIn("comfy/klein", steer.resources(main.validate(job)["steps"]))

    def test_corrupt_layerset_fails_planning_instead_of_silent_fallback(self):
        from capabilities.layerclean import plan as lc_plan
        from capabilities.layerfill import plan as lf_plan
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{corrupt json", encoding="utf-8")
            missing = Path(tmp) / "missing.json"
            self.assertFalse(lf_plan.no_hidden_pixels({"layerset": str(missing)}, lambda p: Path(p)))
            with self.assertRaisesRegex(ValueError, "unreadable layerset"):
                lf_plan.no_hidden_pixels({"layerset": str(bad)}, lambda p: Path(p))
            with mock.patch("paths.code_root", Path(tmp)), mock.patch("paths.runtime_home", Path(tmp)):
                self.assertEqual(lc_plan.layerset_info({"layerset": "missing.json"}), (None, None))
                with self.assertRaisesRegex(ValueError, "unreadable layerset"):
                    lc_plan.layerset_info({"layerset": "bad.json"})

    def test_cpu_layer_steps_do_not_list_comfy(self):
        import steer
        for step in (dict(kind="layerfill", engine="cpu"), dict(kind="layershadow", engine="cpu"),
                     dict(kind="relight", shape="bevel")):
            self.assertEqual(steer.resources([step]), ["cpu"])
        self.assertIn("comfy/klein", steer.resources([dict(kind="layerfill", engine="auto")]))

    def test_layerfill_explains_conditional_draws_only_for_model_engines(self):
        from capabilities.layerfill import plan
        self.assertIn("engine=cpu", " ".join(plan.plan_notes({"engine": "auto"})))
        self.assertFalse(plan.plan_notes({"engine": "cpu"}))

    def test_grey16_preserves_midtones(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gradient.png"
            Image.fromarray(np.array([[64, 128, 192]], dtype=np.uint16) * 257).save(path)
            self.assertEqual(layer_steps.load_source(path)[0, :, 0].tolist(), [64, 128, 192])

    def test_reject_mismatched_canvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (1, 1)).save(tmp / "source.png")
            layer_discover.save_elements(self.rows, tmp / "find", size=(96, 64))
            self.truth.save(tmp / "stack")
            for run, options in [(layer_steps.run_order, {"elements": "find/elements.json"}),
                                 (layer_steps.run_clean, {"layerset": "stack/layerset.json"})]:
                with self.subTest(run=run), self.assertRaisesRegex(ValueError, "canvas"):
                    run({"input": "source.png", **options}, tmp, lambda name: tmp / name)

    @classmethod
    def setUpClass(cls):
        cls.truth = layer_scenes.scene_case(3, size=(96, 64), style="flat", background="gradient", edge="hard").truth
        cls.src = cls.truth.composite()
        cls.rows = [r for r in _rows_from_truth(cls.truth) if r["role"] != "effect"]

    def test_elements_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = layer_discover.save_elements(self.rows, tmp, size=(96, 64))
            rows, doc = layer_discover.load_elements(path)
        self.assertEqual([r["name"] for r in rows], [r["name"] for r in self.rows])
        self.assertLessEqual(float(np.abs(rows[0]["mask"] - self.rows[0]["mask"]).max()), 1 / 255 + 1e-6)

    def test_automatic_bow_and_worn_bag_stay_in_the_figure_cutout(self):
        import numpy as np
        import layer_steps
        shape = (400, 400)
        box = lambda x0, y0, x1, y1: np.pad(np.ones((y1 - y0, x1 - x0), np.float32), ((y0, 400 - y1), (x0, 400 - x1)))  # noqa: E731
        row = lambda name, role, mask, **more: {"name": name, "role": role, "kind": role, "mask": mask, "score": 0.9,  # noqa: E731
                                                "figure": None, "segment_layer": 0, "box": None, **more}
        arm, hand, bow, bag = box(200, 120, 260, 140), box(260, 118, 285, 142), box(282, 40, 292, 260), box(130, 110, 150, 240)
        rock, ball = box(350, 300, 390, 390), box(20, 300, 60, 340)
        rows = [row("figure", "figure", np.maximum.reduce([box(150, 60, 200, 380), arm, hand])),
                row("arm_l", "part", arm, figure="figure", part="arm_l"), row("hand_l", "part", hand, figure="figure", part="hand_l"),
                row("rock", "element", rock), row("bow", "element", bow.copy())]
        found = {"hand": [(0.9, hand > 0)], "held object": [(0.8, bow > 0), (0.8, ball > 0)], "bag": [(0.9, (bag > 0) | (box(140, 70, 190, 110) > 0))]}

        class Still:
            missing = None
            points = staticmethod(lambda rgb, mask: {})
        source = np.full((*shape, 4), 200, np.uint8)
        report = layer_steps.carried("x.png", source, rows, "unused", finder=lambda image, mask: found, pose=Still)
        self.assertEqual({t["name"] for t in report["things"]}, {"held", "worn"})
        whole = rows[0]["mask"] > 0.5
        self.assertTrue(whole[45:115, 284:290].all())      # bow beyond the figure's original silhouette
        self.assertTrue(whole[150:238, 133:148].all())    # bag shoulders and silhouette belong to the figure
        self.assertFalse(whole[ball > 0].any() or whole[rock > 0].any())     # no hand touches these
        self.assertEqual([r["name"] for r in rows], ["figure", "arm_l", "hand_l", "rock", "held"])
        self.assertFalse(any(r.get("carried_mask") for r in rows))
        layers, _ = layer_steps.order(source, rows, depth=False)
        names = [la.name for la in layer_steps.under_hands(layers).ordered()]
        self.assertTrue(layers.get("figure_body").alpha[150:238, 133:148].all())
        self.assertEqual(layers.get("held").group, layers.get("figure_body").group)
        self.assertLess(names.index("arm_l"), names.index("held"))
        self.assertLess(names.index("held"), names.index("hand_l"))
        counter, scales, bush = box(200, 142, 400, 260), box(262, 90, 300, 142), box(200, 20, 390, 280)
        self.assertEqual(layer_steps.stands_on(scales > 0, [row("counter", "element", counter)]), "counter")
        self.assertIsNone(layer_steps.stands_on(bow > 0, [row("bush", "element", bush)]))
        self.assertIsNone(layer_steps.stands_on(bow > 0, [row("rock", "element", rock)]))
        cat = [row("cat", "figure", whole.astype(np.float32)), row("paw_l", "part", hand, figure="cat")]
        self.assertEqual(layer_steps.carried("x.png", source, cat, "unused", pose=Still)["things"], [])

    def test_named_carried_part_only_claims_confirmed_pixels(self):
        import numpy as np
        import layer_fill
        import layer_steps
        shape = (96, 96)
        person, cloth, foliage, fingers = [np.zeros(shape, np.float32) for _ in range(4)]
        person[32:80, 24:44] = 1
        cloth[38:56, 36:67] = 1
        fingers[42:49, 38:42] = 1
        foliage[28:58, 58:89] = 1
        foliage[72:79, 65:76] = 1
        rows = [{"name": name, "role": role, "mask": mask, "alpha": mask.copy(), "score": 0.9, **extra}
                for name, role, mask, extra in (("figure", "figure", person, {}),
                    ("hand_l", "part", fingers, {"figure": "figure", "part": "hand_l"}),
                    ("plant", "element", foliage, {}), ("cloth", "element", cloth, {"source": "caller"}))]
        source = np.full((*shape, 4), 255, np.uint8)
        source[..., :3] = np.arange(96)[None, :, None]
        pose = mock.Mock(missing=None)
        pose.points.return_value = {}
        missing = layer_steps.carried("x.png", source, rows, "unused", requested={"sash": "figure"},
                                      finder=lambda *_: {}, pose=pose)
        self.assertIn("no confirmed mask", missing["findings"][0])
        for row, mask in zip(rows, (person, fingers, foliage, cloth)):
            np.testing.assert_array_equal(row["mask"], mask)
        finder = mock.Mock(side_effect=FileNotFoundError("no automatic finder"))
        report = layer_steps.carried("x.png", source, rows, "unused", requested={"cloth": "figure"},
                                     finder=finder, pose=pose)
        self.assertEqual([r["name"] for r in report["things"]], ["cloth"])
        self.assertIn("finder for held and worn items is unavailable", report["findings"][0])
        layers, _ = layer_steps.order(source, rows, depth=False)
        claimed = (cloth > 0) & (fingers == 0)
        self.assertTrue((layers.get("cloth").alpha[claimed] == 255).all())
        for name in ("background", "figure_body", "plant", "hand_l"):
            self.assertFalse(layers.get(name).alpha[claimed].any())
        self.assertTrue(layers.get("plant").alpha[72:79, 65:76].all())
        self.assertTrue(layers.get("hand_l").alpha[fingers > 0].all())
        cover = layer_fill.subject_cover(layers)
        self.assertTrue(cover[claimed].all())
        np.testing.assert_array_equal(layers.composite(), source)

    def test_requested_cloth_does_not_skip_the_automatic_bag_or_produce_a_second_cloth(self):
        shape = (400, 400)

        def box(x0, y0, x1, y1):
            mask = np.zeros(shape, np.float32)
            mask[y0:y1, x0:x1] = 1
            return mask

        arm, hand = box(200, 120, 260, 140), box(260, 118, 285, 142)
        cloth = box(282, 40, 292, 260)
        generic_cloth = box(279, 39, 294, 261)
        bag = box(130, 110, 150, 240) + box(140, 70, 190, 110)
        person = np.maximum.reduce([box(150, 60, 200, 380), arm, hand])
        source = np.full((*shape, 4), 255, np.uint8)
        found = {"hand": [(0.9, hand > 0)], "held object": [(0.8, generic_cloth > 0)], "bag": [(0.9, bag > 0)]}
        for confirmed in (True, False):
            with self.subTest(confirmed=confirmed):
                rows = [
                    {"name": "figure", "role": "figure", "mask": person.copy(), "score": 0.9},
                    {"name": "arm_l", "role": "part", "part": "arm_l", "mask": arm.copy(), "figure": "figure"},
                    {"name": "hand_l", "role": "part", "part": "hand_l", "mask": hand.copy(), "figure": "figure"},
                    {"name": "cloth", "role": "element", "mask": cloth.copy(), "source": "caller",
                     "score": 0.9 if confirmed else 0.25},
                ]
                pose = mock.Mock(missing=None)
                pose.points.return_value = {}
                finder = mock.Mock(return_value=found)
                report = layer_steps.carried("x.png", source, rows, "unused", requested={"cloth": "figure"},
                                             finder=finder, pose=pose)
                self.assertIn("worn", [thing["name"] for thing in report["things"]])
                finder.assert_called_once()
                self.assertEqual([thing["name"] for thing in report["things"]], ["cloth", "worn"] if confirmed else ["worn"])
                self.assertTrue(rows[0]["mask"][150:238, 133:148].all())
                self.assertEqual([r["name"] for r in rows], ["figure", "arm_l", "hand_l", "cloth"])
                cut = rows[-1]
                self.assertEqual(cut["role"], "part" if confirmed else "element")
                if confirmed:
                    self.assertEqual(report["findings"], [])
                    np.testing.assert_array_equal(cut["mask"], cloth * (1 - hand))
                    self.assertFalse(rows[0]["mask"][cut["mask"] > 0].any())
                else:
                    self.assertIn("no confirmed mask", report["findings"][0])
                    np.testing.assert_array_equal(cut["mask"], cloth)

    def test_chain_through_files_recomposites(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(self.src).save(tmp / "src.png")
            layer_discover.save_elements(self.rows, tmp / "find", size=(96, 64))
            (tmp / "pivots.json").write_text(json.dumps({"pivots": {"background": {"x": 3, "y": 4}, "nobody": {"x": 1, "y": 1}}}))
            resolve = lambda p: tmp / p  # noqa: E731
            for kind, func, step in [
                ("order", layer_steps.run_order, {"input": "src.png", "elements": "find/elements.json", "depth": False}),
                ("shadow", lambda *a: registry.run_module("layershadow").run(*a, None),
                 {"input": "src.png", "layerset": "order/layerset.json", "elements": "find/elements.json",
                  "engine": "support"}),
                ("fill", layer_steps.run_fill, {"layerset": "shadow/layerset.json", "input": "src.png", "engine": "cpu"}),
                ("clean", layer_steps.run_clean, {"layerset": "fill/layerset.json", "input": "src.png"}),
                ("export", lambda *a: registry.run_module("layerexport").run(*a, None),
                 {"layerset": "clean/layerset.json", "formats": ["png", "psd", "parts"], "pivots": "pivots.json"}),
            ]:
                (tmp / kind).mkdir()
                func(step, tmp / kind, resolve)
            out = layerset.load(tmp / "clean/layerset.json")
            comp = out.composite().astype(int)
            self.assertLessEqual(int(np.abs(comp[..., :3] - self.src[..., :3].astype(int)).max()), 2)
            self.assertEqual(int(out.get("background").alpha.min()), 255)
            export = json.loads((tmp / "export/export.json").read_text())
            self.assertEqual(set(export["files"]), {"layerset", "psd", "parts", "tree", "masks"})
            for name in export["files"].values():
                self.assertTrue((tmp / "export" / name).exists(), name)
            self.assertTrue((tmp / "export/layers.psd").is_file())
            self.assertEqual(export["pivots"], {"used": ["background"], "unknown": ["nobody"], "skipped": []})
            parts = {r["name"]: r for r in json.loads((tmp / "export/parts_export/parts.json").read_text())["parts"]}
            self.assertEqual(parts["background"]["pivot"]["source"], "supplied")

    def test_layerise_asks_for_the_card_memory_of_the_fill_it_runs(self):
        import job_fit
        need = lambda **step: job_fit.declarations({"kind": "layerise", "id": "a", **step}, "comfy/klein")[1]
        self.assertEqual(need(), 6000)                       # the default fill is placed by ComfyUI, SAM 3 needs this
        self.assertEqual(need(fill="source"), 6000)          # saved job naming source routes to shared fill

    def test_removed_fill_engines_give_plain_migration_messages(self):
        for old in ("qwen_layered", "sdxl", "clean_plate", "subject_alone", "layerdiffuse"):
            with self.assertRaisesRegex(ValueError, f"Fill engine '{old}' was removed.*'auto'.*'cpu'"):
                layer_steps.check_fill({"fill": old}, "fill")
            with self.assertRaisesRegex(ValueError, f"Fill engine '{old}' was removed.*'auto'.*'cpu'"):
                layer_steps.check_fill({"engine": old}, "engine")
        from capabilities.layerfill import plan as lf_plan
        from capabilities.layerise import plan as li_plan
        notes = lf_plan.plan_notes({"kind": "layerfill", "engine": "source", "layerset": "x"})
        self.assertIn(layer_fill_model.SOURCE_ALIAS_NOTE, notes)
        notes_l = li_plan.plan_notes({"kind": "layerise", "fill": "source", "input": "x"})
        self.assertIn(layer_fill_model.SOURCE_ALIAS_NOTE, notes_l)

    def test_layerise_chain_with_steps_replaced(self):
        def fake_find(src_path, workdir, **kw):
            return [dict(r) for r in self.rows], {"engine": "test"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_steps, "find", fake_find):
            tmp = Path(tmp)
            Image.fromarray(self.src).save(tmp / "src.png")
            layer_steps.run_layerise({"kind": "layerise", "profile": "coarse", "input": "src.png", "matte": "none", "depth": False, "fill": "cpu",
                                      "formats": []}, tmp, lambda p: tmp / p)
            report = json.loads((tmp / "report.json").read_text())
            self.assertEqual(report["export"]["files"], {"layerset": "layerset.json"})
            self.assertLessEqual(report["recomposite_max"], 2)
            self.assertIn("fill", report["licences"])
            self.assertTrue((tmp / "steps/find/elements.json").is_file())

    def test_an_engine_that_crashes_stops_the_step(self):
        def fake_find(src_path, workdir, **kw):
            return [dict(r) for r in self.rows], {"engine": "test"}

        def crash(jobs, *args, **kwargs):
            raise ValueError("prompt required")

        with (tempfile.TemporaryDirectory() as folder, mock.patch.object(layer_steps, "find", fake_find),
              mock.patch.object(layer_fill_model, "_shared", crash)):
            tmp = Path(folder)
            Image.fromarray(self.src).save(tmp / "src.png")
            step = {"kind": "layerise", "profile": "coarse", "input": "src.png", "matte": "none", "depth": False, "formats": ["png"]}
            for name, fields in (("default", {}), ("source", {"fill": "source"})):
                (tmp / name).mkdir()
                with self.subTest(name), self.assertRaisesRegex(RuntimeError, r"fill engine shared failed.*prompt required.*fill=cpu"):
                    registry.run_module("layerise").run({**step, **fields}, tmp / name, lambda p: tmp / p, render=None)

    def test_the_pictures_of_offers_go_into_files_so_that_the_tree_can_be_saved(self):
        import layer_tree

        label = np.zeros((6, 8), np.uint8)
        label[2:4, 2:5] = 1
        tree = {"schema": "artpipe.parttree/1", "width": 8, "height": 6, "parts": [], "offers": [{"id": "S1", "kind": "split", "label": label}, {"id": "J1", "kind": "join"}]}
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            layer_steps.offers_to_files(tree, dest / "steps/offers", dest)
            layer_steps.offers_to_files(tree, dest / "steps/offers", dest)
            saved = json.loads(Path(layer_tree.save(tree, dest)).read_text())
            self.assertEqual("steps/offers/S1.png", saved["offers"][0]["label"])
            with Image.open(dest / saved["offers"][0]["label"]) as kept:
                np.testing.assert_array_equal(label, np.asarray(kept))

    def test_numbered_openings_stand_on_a_sheet_and_the_order_is_told_before_paint(self):
        import contextlib
        import io
        import layer_matte
        import layer_rounds

        gaps = np.zeros((60, 80), bool)
        gaps[20:30, 20:30] = gaps[20:30, 50:60] = True
        layers = layerset.LayerSet(80, 60, profile="scene")
        layers.add("grille", np.full((60, 80, 4), 255, np.uint8), z=0.0)
        may_p = layer_matte.gap_places(gaps)
        layers.tree = {"parts": [{"name": "grille", "role": "object", "open": [layer_rounds.may_open(may_p)]}]}
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            self.assertEqual({"grille": "openings/grille.png"}, layer_steps.openings_sheets(np.zeros((60, 80, 3), np.uint8), layers, dest))
            with Image.open(dest / "openings/grille.png") as sheet:
                self.assertGreater(sheet.width, 80)
                self.assertGreaterEqual(sheet.height, 200)
            # Close places share one crop (>= 600 px wide or >= 200 px per place), sorted by size, none omitted across pages
            big_mask = np.zeros((1024, 1024), bool)
            # 25 tassel-like places along one edge (close to each other) + 15 far-apart places (forces multi-page, 40 total)
            for ti in range(25):
                x0 = 100 + ti * 14
                big_mask[700:725 + (ti % 4) * 3, x0:x0 + 9] = True
            for fi in range(15):
                fx = 50 + (fi % 3) * 320
                fy = 40 + (fi // 3) * 120
                big_mask[fy:fy + 16, fx:fx + 16] = True
            places_40 = layer_matte.gap_places(big_mask, least=30)
            self.assertEqual(len(places_40), 40)
            self.assertEqual([p["pixels"] for p in places_40], sorted((p["pixels"] for p in places_40), reverse=True))
            offers_40 = [{"id": p["id"], "box": p["at"], "pixels": p["pixels"], "local_mask": layer_matte.gap_local_mask(p, (1024, 1024))[1]} for p in places_40]
            grouped = layer_steps._group_openings_crops(offers_40, 1024, 1024)
            covered_ids = {o["id"] for g, _ in grouped for o in g}
            self.assertEqual(covered_ids, {p["id"] for p in places_40})
            self.assertLess(len(grouped), 40)                   # close tassels share crops
            for g, (_box, pw, ph, scale) in grouped:
                self.assertGreaterEqual(ph, 200)
                if len(g) > 1:
                    self.assertTrue(pw >= 600 or all((o["box"][3] - o["box"][1]) * scale >= 200 for o in g))
            pages = layer_steps.render_openings_sheet(np.full((1024, 1024, 3), 120, np.uint8), np.full((1024, 1024, 3), 80, np.uint8), offers_40, dest / "openings/many.png", sheet_id="abcd1234")
            self.assertGreaterEqual(len(pages), 1)
            for pp in pages:
                self.assertTrue(pp.is_file())
            # Ordering with cutout coverage: cov < 0.35 first (largest first), then cov >= 0.35 (largest first) after divider line
            omask = np.zeros((200, 200), bool)
            omask[10:20, 10:20] = True     # 100 px, cov=0.1 -> P2
            omask[10:25, 40:55] = True     # 225 px, cov=0.1 -> P1
            omask[80:110, 10:40] = True    # 900 px, cov=0.9 -> P3 (cutout_solid, larger than P1 yet ordered second!)
            omask[80:95, 60:75] = True     # 225 px, cov=0.5 -> P4 (cutout_solid)
            cov = np.full((200, 200), 0.1, np.float32)
            cov[80:110, 10:40] = 0.9
            cov[80:95, 60:75] = 0.5
            ordered_p = layer_matte.gap_places(omask, least=30, coverage=cov)
            self.assertEqual([(p["id"], p["pixels"], bool(p.get("cutout_solid"))) for p in ordered_p],
                             [("P1", 225, False), ("P2", 100, False), ("P3", 900, True), ("P4", 225, True)])
            mo = layer_rounds.may_open(ordered_p, has_cutout=True)
            self.assertEqual(mo["cutout_solid_from"], "P3")
            self.assertIn("From P3 on a cutout shows the thing itself here. About one in eight is an opening all the same.", mo["say"])
            self.assertIn("About one in seven before P3", mo["say"])
            # Without a cutout: "About half" stands in say
            mo_nocut = layer_rounds.may_open(layer_matte.gap_places(omask, least=30), has_cutout=False)
            self.assertIn("About half", mo_nocut["say"])
            self.assertNotIn("cutout_solid_from", mo_nocut)
            # Sheet draws divider line and keeps both groups separate
            from PIL import ImageDraw
            drawn = []
            real_text = ImageDraw.ImageDraw.text
            def spy(self_d, xy, text, *a, **kw):
                drawn.append(str(text))
                return real_text(self_d, xy, text, *a, **kw)
            ls_ord = layerset.LayerSet(200, 200, profile="scene")
            ls_ord.add("bg", np.full((200, 200, 4), 100, np.uint8), z=0.0, role="background")
            ls_ord.add("thing", np.full((200, 200, 4), 200, np.uint8), z=1.0)
            ls_ord.tree = {"parts": [{"name": "bg", "role": "scene"}, {"name": "thing", "role": "object", "open": [mo]}]}
            with unittest.mock.patch.object(ImageDraw.ImageDraw, "text", spy):
                layer_steps.openings_sheets(np.full((200, 200, 3), 180, np.uint8), ls_ord, dest / "ord")
            self.assertTrue(any("From P3 on a cutout shows the thing itself here. About one in eight is an opening all the same." in t for t in drawn), drawn)
            self.assertTrue(any("Before P3: about one in seven" in t for t in drawn), drawn)
            tree = {"parts": [{"name": n, "role": "object"} for n in ("belt", "coat", "tag")],
                    "orders": [{"front": "belt", "behind": "coat", "by": "outline", "sure": .99, "at": [0, 0, 9, 9]},
                               {"front": "coat", "behind": "tag", "by": "whole depth", "sure": .7, "at": [0, 0, 9, 9]}]}
            report, heard = {}, io.StringIO()
            with contextlib.redirect_stderr(heard):
                notes = layer_steps.order_told({"id": "cut"}, tree, dest, report)
            self.assertEqual(["belt in front of coat (by the outlines)", "coat in front of tag (nothing in the picture showed it clearly)"], report["order"]["taken"])
            self.assertEqual(report["order"]["taken"][1:], report["order"]["assumed"])
            self.assertIn("coat in front of tag", notes[0])
            self.assertIn('"front": ["THE NEARER", "THE FARTHER"]', notes[0])
            self.assertEqual(report["order"]["taken"], json.loads(heard.getvalue())["order"])
            self.assertIn(notes[0], (dest / "order.txt").read_text())
            self.assertEqual([], layer_steps.order_told({}, {"parts": []}, dest, {}))


class ModelFillPlumbing(unittest.TestCase):
    def test_targets_are_fully_hidden_completed_pixels(self):
        truth = layer_scenes.scene_case(3, size=(96, 64), style="flat", background="gradient", edge="hard").truth
        import layer_fill
        start = layer_fill.strip_hidden(truth, keep_extent=True)
        filled, _ = layer_fill.fill_layers(start, method="auto", extent="given")
        hidden = filled.hidden_masks(threshold=layer_fill_model.FULL)
        for name, mask in layer_fill_model.targets(filled, min_pixels=1).items():
            self.assertFalse(np.any(mask & ~hidden[name]))

    def test_failed_engine_keeps_the_cpu_fill(self):
        truth = layer_scenes.scene_case(3, size=(96, 64), style="flat", background="gradient", edge="hard").truth
        import layer_fill
        filled, _ = layer_fill.fill_layers(layer_fill.strip_hidden(truth, keep_extent=True), method="auto", extent="given")
        before = {la.name: la.rgba.copy() for la in filled.layers}
        failing = lambda steps, seed: ({s["id"]: {"state": "error", "error": "x"} for s in steps}, {})  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            job = layer_fill_model.refine([{"layers": filled, "source": truth.composite()}], engine="shared",
                                          code_root=tmp, runner=failing)[0]
        for la in filled.layers:
            self.assertTrue(np.array_equal(la.rgba, before[la.name]))
        self.assertTrue(all("error" in r for r in job["report"].values()))

    def test_shared_engine_uses_layer_fill_shared(self):
        truth = layer_scenes.scene_case(3, size=(96, 64), style="flat", background="gradient", edge="hard").truth
        import layer_fill
        filled, _ = layer_fill.fill_layers(layer_fill.strip_hidden(truth, keep_extent=True), method="auto", extent="given")
        seen = []
        capture = lambda steps, seed: (seen.extend(steps), ({}, {}))[1]  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            layer_fill_model.refine([{"layers": filled, "source": truth.composite()}], engine="shared",
                                    code_root=tmp, runner=capture, seed=5)
        self.assertTrue(seen)
        self.assertTrue(all(s["kind"] == "edit" and s["engine"] == "klein" for s in seen))
        self.assertEqual({s["seed"] for s in seen}, {5, 6})

    def test_cached_runner_reuses_outputs(self):
        calls = []

        def inner(steps, seed):
            calls.append([s["id"] for s in steps])
            dirs = {}
            for s in steps:
                d = Path(tmp) / "run" / s["id"]
                d.mkdir(parents=True)
                (d / "out.png").write_bytes(b"x")
                dirs[s["id"]] = d
            return {s["id"]: {"state": "ok"} for s in steps}, dirs
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "in.png").write_bytes(b"pixels")
            steps = [{"id": "a", "kind": "repaint", "input": str(Path(tmp) / "in.png"), "prompt": "p"}]
            run = layer_fill_model.cached_runner(inner, Path(tmp) / "cache")
            first = run(steps, 1)
            second = run([dict(steps[0], id="b")], 1)
            self.assertEqual(calls, [["a"]])
            self.assertTrue((second[1]["b"] / "out.png").is_file() and first[0]["a"]["state"] == "ok")

    def test_registered_engine_is_listed_and_called(self):
        truth = layer_scenes.scene_case(3, size=(96, 64), style="flat", background="gradient", edge="hard").truth
        import layer_fill
        filled, _ = layer_fill.fill_layers(layer_fill.strip_hidden(truth, keep_extent=True), method="auto", extent="given")
        seen = {}

        def paint(jobs, *, engine, seed=17, recipe=None, runner=None, code_root=None, keep=False):
            seen.update(engine=engine, seed=seed, recipe=recipe)
            for job in jobs:
                for name, mask in job["targets"].items():
                    job["layers"].get(name).rgba[mask, :3] = 7
                    job["report"][name] = {"engine": engine, "pixels": int(mask.sum())}
            return jobs

        def broken(jobs, **kw):
            raise RuntimeError("no server")
        row = {"license": "test", "commercial_use": "no"}
        try:
            layer_fill_model.register("t_paint", refine=paint, licence=row, needs=lambda step: "comfy/sdxl",
                                      requires_recipe=True)
            layer_fill_model.register("t_broken", refine=broken, licence=row)
            self.assertIn("t_paint", layer_fill_model.engines())
            self.assertEqual(layer_fill_model.needs("t_paint"), {"group": "comfy/sdxl"})
            self.assertEqual(layer_fill_model.licence("t_paint")["license"], "test")
            self.assertEqual(layer_steps.licences({"kind": "layerfill", "engine": "t_paint"})["fill"]["engine"], "t_paint")
            with self.assertRaisesRegex(ValueError, "needs a recipe"):
                layer_steps.check_fill({"engine": "t_paint"}, "engine")
            layer_steps.check_fill({"engine": "t_paint", "recipe": {"prompt": "x"}}, "engine")
            job = layer_fill_model.refine([{"layers": filled, "source": truth.composite()}],
                                          recipe={"engine": "t_paint", "prompt": "x", "seed": 4})[0]
            self.assertEqual((seen["engine"], seen["seed"]), ("t_paint", 4))
            self.assertTrue(job["report"] and all(r["engine"] == "t_paint" for r in job["report"].values()))
            before = {la.name: la.rgba.copy() for la in filled.layers}
            job = layer_fill_model.refine([{"layers": filled, "source": truth.composite()}], engine="t_broken")[0]
            self.assertTrue(all("no server" in r["error"] for r in job["report"].values()))
            self.assertTrue(all(np.array_equal(la.rgba, before[la.name]) for la in filled.layers))
        finally:
            layer_fill_model._REGISTERED.pop("t_paint", None)
            layer_fill_model._REGISTERED.pop("t_broken", None)

    def test_recipe_checks(self):
        check = layer_fill_model.check_recipe
        self.assertIsNone(check(None))
        self.assertIsNone(check({"prompt": "x"}, "shared"))
        self.assertIn("was removed", check({"prompt": "x"}, "qwen_layered"))
        self.assertIn("was removed", check({"prompt": "x"}, "sdxl"))
        self.assertIn("unknown keys", check({"lora": "a"}, "shared"))
        self.assertIn("model fill engine", check({"prompt": "x"}, "cpu"))
        self.assertIsNone(check({"loras": [{"file": "a"}, {"name": "b", "weight": 0.5}]}, "shared"))
        self.assertIn("weights must be numbers", check({"loras": [{"file": "a", "weight": "x"}]}, "shared"))
        self.assertIsNone(check({"image_engine": "klein", "size": [1024, 1536]}, "shared"))
        self.assertIn("image_engine", check({"image_engine": "flux"}, "shared"))
        self.assertIn("size", check({"size": [1024]}, "shared"))


class DiscoveryFallback(unittest.TestCase):
    """A subject outside the vocabulary: the vocabulary pass finds nothing, the generic pass finds it."""

    def _fake_pass(self, found_by):
        size = (64, 48)
        flower = np.zeros((48, 64), np.float32)
        flower[10:40, 20:44] = 1.0
        calls = []

        def run(images, per_parts, out_root, **kw):
            calls.append(sorted(per_parts[0]))
            out = []
            for parts in per_parts:
                hit = [k for k in parts if k in found_by]
                doc = {"size": list(size), "parts": [{"name": k, "found": k in hit, "confidence": 0.9, "layer": 0}
                                                     for k in parts]}
                out.append((doc, {k: flower for k in hit}))
            return out
        return run, flower, calls

    def test_generic_pass_finds_an_unknown_subject(self):
        run, flower, calls = self._fake_pass({"g.subject"})
        with mock.patch.object(layer_discover, "_segment_pass", run):
            res = layer_discover.discover(["x.png"], out_root="/nonexistent", salient=lambda imgs, wd, **kw: [flower])[0]
        self.assertEqual([(r["name"], r["source"]) for r in res["elements"]], [("subject", "generic")])
        self.assertEqual(res["discovery"]["fallback"]["reason"], "no element found")
        self.assertEqual(res["discovery"]["fallback"]["unexplained_after"], 0.0)
        self.assertEqual(len(calls), 2)

    def test_saliency_covers_what_generic_phrases_miss(self):
        run, flower, calls = self._fake_pass(set())
        with mock.patch.object(layer_discover, "_segment_pass", run):
            res = layer_discover.discover(["x.png"], out_root="/nonexistent", salient=lambda imgs, wd, **kw: [flower])[0]
        self.assertEqual([(r["name"], r["source"]) for r in res["elements"]], [("subject", "saliency")])

    def test_vision_nouns_join_the_first_pass(self):
        run, flower, calls = self._fake_pass({"v.sunflower"})
        nouns = lambda imgs: [(["sunflower", "tree"], {"status": "ok"})]  # noqa: E731
        with mock.patch.object(layer_discover, "_segment_pass", run):
            res = layer_discover.discover(["x.png"], out_root="/nonexistent", vision=True, nouns=nouns,
                                          salient=lambda imgs, wd, **kw: [flower])[0]
        self.assertIn("v.sunflower", calls[0])
        self.assertNotIn("v.tree", calls[0])            # already in the vocabulary
        self.assertEqual([(r["name"], r["source"]) for r in res["elements"]], [("sunflower", "vision")])
        self.assertEqual(len(calls), 1)                 # explained: no fallback pass
        self.assertEqual(res["discovery"]["vision"]["nouns"], ["sunflower"])

    def test_a_faint_torn_mask_is_no_layer_unless_the_caller_named_it(self):
        faint = np.full((40, 80), .45, np.float32)
        faint[5:9, ::9] = .95                                 # sure only of a few crumbs
        soft = np.zeros((40, 80), np.float32)
        soft[10:30, 10:40] = .7
        soft[12:28, 14:32] = .9                               # leaves: a soft edge round a sure middle
        row = lambda name, mask, source: {"name": name, "role": "element", "kind": "scene", "mask": mask, "source": source, "score": .44}
        rows = [row("building", faint, "vocabulary"), row("plant", soft, "vocabulary"), row("shop", faint, "caller")]
        facts = layer_discover._drop_uncertain(rows)
        self.assertEqual([r["name"] for r in rows], ["plant", "shop"])
        self.assertEqual([f["name"] for f in facts], ["building"])
        walls = np.full((40, 80), .7, np.float32)              # half sure, all round the picture
        walls[:, :44] = .95
        frame = np.where(walls > .9, walls, .95).astype(np.float32)
        rows = [{"name": n, "role": "element", "kind": "scene", "mask": m} for n, m in (("walls", walls), ("frame", frame))]
        rows.append({"name": "house", "role": "element", "kind": "scene", "mask": np.where(np.arange(80) < 70, walls, 0).astype(np.float32)})
        layer_discover._drop_uncertain(rows)
        self.assertEqual([r["name"] for r in rows], ["frame", "house"])

    def test_separate_pieces_split_but_an_occluded_one_stays_whole(self):
        plant = np.zeros((40, 80), np.float32)
        plant[5:15, 5:15] = plant[5:15, 60:70] = 1           # two plants far apart
        tree = np.zeros((40, 80), np.float32)
        tree[20:35, 10:30] = tree[20:35, 40:60] = 1           # one tree behind the figure
        fig = np.zeros((40, 80), np.float32)
        fig[18:38, 30:40] = 1
        rows = [{"name": "plant", "role": "element", "kind": "scene", "mask": plant},
                {"name": "tree", "role": "element", "kind": "scene", "mask": tree},
                {"name": "figure", "role": "figure", "kind": "scene", "mask": fig}]
        facts = layer_discover._split_instances(rows)
        self.assertEqual(facts, [{"name": "plant", "pieces": 2}])
        self.assertEqual([r["name"] for r in rows], ["plant_1", "plant_2", "tree", "figure"])

    def test_a_tail_the_figure_phrase_missed_joins_the_figure(self):
        fig = np.zeros((40, 40), np.float32)
        fig[5:35, 5:20] = 1
        fg = fig.copy()
        fg[18:34, 20:38] = 1                                   # the tail, salient and unexplained
        fg[0:4, 30:40] = 1                                     # something else, not touching
        rows = [{"name": "figure", "role": "figure", "kind": "scene", "mask": fig.copy()}]
        facts = layer_discover._complete_figures(rows, fg)
        self.assertEqual([f["figure"] for f in facts], ["figure"])
        self.assertEqual(float(rows[0]["mask"][27, 35]), 1.0)
        self.assertEqual(float(rows[0]["mask"][1, 35]), 0.0)

    def test_an_animal_gets_paws_not_hands(self):
        _, kinds = layer_discover.vocabulary("coarse", None, True)
        body = np.zeros((60, 60), np.float32)
        body[10:50, 10:50] = 1
        paw = np.zeros((60, 60), np.float32)
        paw[42:50, 12:20] = 1

        def run(scores):
            doc = {"size": [60, 60], "parts": [{"name": k, "found": True, "confidence": v, "layer": 0}
                                               for k, v in scores.items()]}
            masks = {k: (paw if k == "p.hand" else body) for k in scores}
            return layer_discover.assemble(doc, masks, kinds, profile="coarse", size=(60, 60))

        dog = run({"s.animal": 0.9, "p.hand": 0.9})
        self.assertEqual(dog[0]["figure_type"], "animal")
        self.assertEqual([r["name"] for r in dog if r["role"] == "part"], ["paw_r"])                 # image left is the figure's right
        # SAM 3 also calls chibi and cat-eared people animals: close scores keep a person.
        kid = run({"s.animal": 0.84, "s.figure": 0.82, "p.hand": 0.9})
        self.assertEqual((kid[0]["name"], kid[0]["figure_type"]), ("figure", "person"))
        self.assertEqual([r["name"] for r in kid if r["role"] == "part"], ["hand_r"])
        # The scores of three robots.
        for animal, person in ((0.954, 0.904), (0.956, 0.904), (0.909, 0.766)):
            robot = run({"s.animal": animal, "s.figure": person, "p.hand": 0.9})
            self.assertEqual([r["name"] for r in robot], ["figure", "hand_r"])

    def test_a_request_with_the_old_name_of_a_robot_finds_its_figure(self):
        def follow(*names):
            return layer_steps.follow_figure({"flag": "animal", "hat": "figure_2"}, [{"name": n, "role": "figure"} for n in names])
        self.assertEqual(follow("figure"), {"flag": "figure", "hat": "figure_2"})
        self.assertEqual(follow("figure", "animal")["flag"], "animal")
        self.assertEqual(follow("figure_0", "figure_1")["flag"], "animal")

    def test_tile_pass_adds_what_only_the_enlarged_tiles_show(self):
        def run(images, per_parts, out_root, **kw):
            out = []
            for image, parts in zip(images, per_parts):
                key = min((k for k in parts if k.startswith("s.")), default=None)
                found = key is not None and "_t" in Path(image).name     # only the tiles show it
                m = np.zeros((48, 64), np.float32)
                m[20:30, 26:38] = 1.0
                doc = {"size": [64, 48], "parts": [{"name": k, "found": found and k == key, "confidence": 0.9,
                                                    "layer": 0} for k in parts]}
                out.append((doc, {key: m} if found else {}))
            return out
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_discover, "_segment_pass", run):
            Image.new("RGB", (64, 48), (90, 120, 60)).save(Path(tmp) / "x.png")
            res = layer_discover.discover([str(Path(tmp) / "x.png")], out_root=tmp, tiles=True,
                                          salient=lambda imgs, wd, **kw: [np.zeros((48, 64), np.float32)] * len(imgs))[0]
        tiled = [r for r in res["elements"] if str(r.get("source")).startswith("tile:")]
        self.assertEqual(len(tiled), 4)                       # one small thing in the middle of each tile
        self.assertEqual(sorted(res["discovery"]["tiles"]["added"]), sorted(r["name"] for r in tiled))

    def test_tiles_add_small_things_once_and_leave_large_and_cut_ones(self):
        w, h = 140, 140
        boxes = layer_discover.tile_boxes(w, h)
        self.assertEqual(boxes[0], (0, 0, 80, 80))
        self.assertEqual(boxes[3], (60, 60, 140, 140))

        def canvas(y0, y1, x0, x1):
            m = np.zeros((h, w), np.float32)
            m[y0:y1, x0:x1] = 1
            return m

        def on_tile(mask, box):                 # a canvas mask as a tile pass would see it (tile enlarged)
            x0, y0, x1, y1 = box
            return np.asarray(Image.fromarray(mask[y0:y1, x0:x1]).resize((w, h), Image.NEAREST))
        big = canvas(0, 100, 0, 140)
        rows = [{"name": "house", "role": "element", "mask": big}]
        lamp = canvas(64, 74, 64, 74)            # inside all four tiles' overlap
        cut = canvas(20, 30, 50, 100)            # wider than the overlap: cut by an inner edge in every tile
        res = [{"elements": [{"name": "lamp", "role": "element", "mask": on_tile(lamp, b), "score": 0.9},
                             {"name": "house", "role": "element", "mask": on_tile(big, b), "score": 0.9},
                             {"name": "post", "role": "element", "mask": on_tile(cut, b), "score": 0.9}]}
               for b in boxes]
        added = layer_discover.merge_tiles(rows, res, boxes, (w, h))
        self.assertEqual(added, ["lamp"])
        lamp_row = [r for r in rows if r["name"] == "lamp"][0]
        self.assertTrue(lamp_row["source"].startswith("tile:"))
        self.assertGreater(layer_discover._iou(lamp_row["mask"], lamp), 0.8)

    def test_instances_make_one_row_per_thing_and_parts_follow_their_figure(self):
        _, kinds = layer_discover.vocabulary("coarse", None, True)
        left, right = np.zeros((60, 80), np.float32), np.zeros((60, 80), np.float32)
        left[10:55, 5:35] = 1
        right[10:55, 40:75] = 1
        hand_l, hand_r = np.zeros((60, 80), np.float32), np.zeros((60, 80), np.float32)
        hand_l[40:48, 8:16] = 1
        hand_r[40:48, 60:68] = 1
        doc = {"size": [80, 60], "parts": [{"name": k, "found": True, "confidence": 0.9, "layer": 0}
                                           for k in ("s.figure", "p.hand")]}
        masks = {"s.figure": np.maximum(left, right), "p.hand": np.maximum(hand_l, hand_r)}
        merged = layer_discover.assemble(doc, masks, kinds, profile="coarse", size=(80, 60))
        self.assertEqual(sum(r["role"] == "figure" for r in merged), 1)
        rows = layer_discover.assemble(doc, masks, kinds, profile="coarse", size=(80, 60),
                                       instances={"s.figure": [(left, 0.9), (right, 0.8)],
                                                  "p.hand": [(hand_l, None), (hand_r, None)]})
        figs = [r["name"] for r in rows if r["role"] == "figure"]
        self.assertEqual(len(figs), 2)
        self.assertEqual(sorted(r["figure"] for r in rows if r["role"] == "part"), sorted(figs))
        # Another word that found the pair as one merged thing is a group: dropped, so it types nobody.
        doc["parts"].append({"name": "s.animal", "found": True, "confidence": 0.99, "layer": 0})
        masks["s.animal"] = np.maximum(left, right)
        rows = layer_discover.assemble(doc, masks, kinds, profile="coarse", size=(80, 60),
                                       instances={"s.figure": [(left, 0.9), (right, 0.8)]})
        self.assertEqual([r.get("figure_type") for r in rows if r["role"] == "figure"], ["person", "person"])
        # Two shadows of one word: the one away from any feet is dropped (rows compare equal up to their masks).
        near, far = np.zeros((60, 80), np.float32), np.zeros((60, 80), np.float32)
        near[52:60, 0:5] = 1
        far[0:6, 36:40] = 1
        doc["parts"].append({"name": "s.cast_shadow", "found": True, "confidence": 0.9, "layer": 0})
        masks["s.cast_shadow"] = np.maximum(near, far)
        rows = layer_discover.assemble(doc, masks, kinds, profile="coarse", size=(80, 60),
                                       instances={"s.figure": [(left, 0.9), (right, 0.8)],
                                                  "s.cast_shadow": [(near, 0.9), (far, 0.9)]})
        self.assertEqual(sum(r["role"] == "shadow" for r in rows), 1)

    def test_same_side_human_parts_do_not_claim_the_same_rig_slot(self):
        _, kinds = layer_discover.vocabulary("rig", None, False)
        for stem in ("hand", "leg"):
            key = "p." + stem
            doc = {"parts": [{"name": k, "found": True} for k in ("s.figure", key)]}
            a, b = np.zeros((100, 100), np.float32), np.zeros((100, 100), np.float32)
            a[30:44, 10:22] = 1
            b[60:74, 27:39] = 1
            masks = {"s.figure": np.ones_like(a), key: a + b}
            rows = layer_discover.assemble(doc, masks, kinds, size=(100, 100), profile="rig",
                                           instances={key: [(a, .9), (b, .8)]})
            parts = [r for r in rows if r["role"] == "part"]
            self.assertEqual([r["name"] for r in parts], [stem + "_side_unsure", stem + "_side_unsure_2"])
            for row, mask in zip(parts, (a, b)):
                self.assertIsNone(row["side"])
                self.assertIsNone(row["part"])
                self.assertIsNotNone(row["rank"])       # either side has the same place
                np.testing.assert_array_equal(row["mask"], mask)

    def test_unsure_sides_keep_the_place_and_the_word_of_the_part(self):
        import layer_build
        import layerset
        import part_own

        for stem in ("leg", "arm", "hand"):
            rank = layerset.schema_rank(stem)
            sure = layer_build._rank({"name": f"figure_{stem}_r", "figure": "figure", "rank": rank})
            self.assertIsNotNone(sure)
            for name in (f"figure_{stem}_side_unsure", f"figure_{stem}_side_unsure_2"):
                with self.subTest(name=name):
                    self.assertEqual(layer_build._rank({"name": name, "figure": "figure", "part": None, "rank": rank}), sure)
                    self.assertEqual(part_own.base_word(name, "figure"), stem)

    def test_seated_leg_pair_uses_relative_attachment_for_both_mask_shapes(self):
        _, kinds = layer_discover.vocabulary("rig", None, False)
        doc = {"parts": [{"name": key, "found": True, "confidence": .9}
                         for key in ("s.figure", "p.leg")]}
        for i, (inner_x, outer_x, rise, separate, mirror) in enumerate([
            (51, 66, 0, False, False), (48, 64, 4, True, False),
            (54, 72, 2, False, True), (50, 62, 7, True, True),
        ]):
            with self.subTest(case=i):
                body, inner, outer = np.zeros((96, 96), np.float32), np.zeros((96, 96), np.float32), np.zeros((96, 96), np.float32)
                body[7:58, 12:83] = 1
                inner[43:79, inner_x:inner_x + 8] = 1
                inner[70:79, inner_x - 5:inner_x] = 1
                outer[43 + rise:82, outer_x:outer_x + 9] = 1
                outer[74:82, outer_x + 9:outer_x + 13] = 1
                if mirror:
                    inner, outer = inner[:, ::-1], outer[:, ::-1]
                body = np.maximum(body, np.maximum(inner, outer))
                masks = {"s.figure": body, "p.leg": np.maximum(inner, outer)}
                instances = {"p.leg": [(outer, .83), (inner, .91)]} if separate else None
                rows = layer_discover.assemble(doc, masks, kinds, profile="rig", size=(96, 96), instances=instances)
                legs = {r["side"]: r["mask"] for r in rows if r["role"] == "part"}
                self.assertEqual(set(legs), {"l", "r"})
                np.testing.assert_array_equal(legs["l"], inner if mirror else outer)
                np.testing.assert_array_equal(legs["r"], outer if mirror else inner)

    def test_shreds_of_a_part_fall_back_to_the_body(self):
        m = np.zeros((40, 40), np.float32)
        m[5:25, 5:25] = 1                                      # the hand
        m[35:37, 35:37] = 1                                    # a shred far away
        kept, fact = layer_discover._drop_shreds(m)
        self.assertEqual(fact, {"pieces": 1, "px": 4})
        self.assertEqual(float(kept[36, 36]), 0.0)
        self.assertEqual(float(kept[10, 10]), 1.0)
        self.assertEqual(layer_discover._drop_shreds(kept)[1], None)

    def test_parse_nouns(self):
        self.assertEqual(layer_discover.parse_nouns("1. A sunflower, the garden gnome.\n- watering can; sky blue thing x2"),
                         ["sunflower", "garden gnome", "watering can"])


class PartSplitStep(unittest.TestCase):
    """layerfind with within and parts: the found elements are kept and their parts follow, with the report."""

    def test_named_words_inside_a_part_deliver_masks_without_requiring_a_tree(self):
        step = {"kind": "layerfind", "input": "p.png", "within": "found/elements.json",
                "element": "cart", "parts": {"wheel": "cart wheel"}}
        registry.validate(step)
        outputs = registry.outputs(step)
        self.assertIn("masks", outputs)
        self.assertTrue(outputs["tree.json"]["optional"])
        self.assertFalse(registry.outputs({"kind": "layerfind", "engine": "ming"})["tree.json"].get("optional"))

    def test_ming_doctor_uses_the_selected_card_tier(self):
        import job_fit

        step = {"kind": "layerfind", "engine": "ming", "input": "p.png", "elements": ["head"]}
        self.assertEqual(job_fit.declarations(step, "comfy/minglayer", device_vram_mib=24047),
                         ("ming", 23052, 19500))
        self.assertEqual(job_fit.declarations(step, "comfy/minglayer", device_vram_mib=16384),
                         ("ming", 14441, 24000))
        self.assertIsNone(job_fit.search_job(step))
        self.assertEqual(job_fit.declarations({**step, "within": "elements.json"}, "cpu",
                                              device_vram_mib=24047), ("ming", 0, 4096))

    def test_within_adds_parts_and_reports_missing(self):
        import functools
        import part_split
        from test_part_split import COLOURS, by_colour

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            img = np.full((120, 200, 3), 235, np.uint8)
            img[40:80, 30:110] = (60, 90, 160)
            img[70:86, 40:56] = img[70:86, 84:100] = COLOURS["wheel"]
            Image.fromarray(img).save(tmp / "p.png")
            mask = np.zeros((120, 200), np.float32)
            mask[40:86, 30:110] = 1
            cart = {"name": "cart", "role": "element", "kind": "element", "mask": mask, "source": "vocabulary"}
            layer_discover.save_elements([cart], tmp / "found", size=(200, 120))
            real = functools.partial(part_split.split_parts, predictor=by_colour)
            with mock.patch.object(part_split, "split_parts", real):
                out = layer_steps.run_find({"input": "p.png", "within": "found/elements.json",
                                            "parts": ["wheel", "lamp"]}, tmp / "out", lambda r: tmp / r)
            rows, _ = layer_discover.load_elements(out)
            report = json.loads((tmp / "out/find.json").read_text())
        self.assertEqual([r["name"] for r in rows], ["cart", "cart_wheel_1", "cart_wheel_2"])
        self.assertEqual(rows[1]["parent"], "cart")
        self.assertEqual(rows[1]["clipped"]["px"], 0)
        self.assertGreater(rows[1]["area"], 0)
        self.assertEqual(report["missing"], [{"part": "lamp", "parent": "cart"}])
        self.assertEqual(report["sources"]["cart_wheel_2"], "part_split")
        self.assertEqual(report["joined"], [])


class ExportOutputs(unittest.TestCase):
    def test_declared_outputs_follow_formats(self):
        psd_only = layer_steps.export_outputs(["psd"], verify=True)
        self.assertEqual(set(psd_only), {"export.json", "layers.psd", "import.json"})
        self.assertIn("parts_export", layer_steps.export_outputs(layer_steps.FORMATS))
        with self.assertRaisesRegex(ValueError, "formats"):
            layer_steps.check_formats(["tiff"])
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            registry.validate({"kind": "layerfind", "input": "a.png", "elements": []})


class ExportFiles(unittest.TestCase):
    def test_layerise_empty_formats_plan_and_export_only_the_png_stack(self):
        from capabilities.layerise import plan

        picture = np.full((48, 72, 3), (60, 100, 160), dtype=np.uint8)
        mask = np.zeros(picture.shape[:2], dtype=np.uint8)
        mask[12:32, 20:48] = 255
        before = picture.copy()
        before[mask > 0] = (210, 120, 40)
        step = {"kind": "layerise", "input": "before.png", "behind": "after.png", "mask": "mask.png",
                "formats": [], "verify": True}
        plan.validate(step)
        outputs = plan.outputs(step)
        self.assertTrue({"layerset.json", "composite.png", "layers"} <= outputs.keys())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, image in (("before", before), ("after", picture), ("mask", mask)):
                Image.fromarray(image).save(root / f"{name}.png")
            dest = root / "out"
            layer_steps.run_layerise(step, dest, lambda p: root / p)
            for name in ("layerset.json", "composite.png", "layers"):
                self.assertTrue((dest / name).exists(), name)
            for name in ("layers.psd", "layers.ora", "parts_export", "import.json"):
                self.assertNotIn(name, outputs)
                self.assertFalse((dest / name).exists(), name)

    def test_written_files_are_the_declared_ones(self):
        truth = layer_scenes.scene_case(3, size=(48, 32), style="flat", background="flat", edge="hard").truth
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_import, "importers", lambda: {}):
            for formats in (["png"], ["parts"], ["png", "psd"], ["ora"]):
                with self.subTest(formats=formats):
                    dest = Path(tmp) / "-".join(formats)
                    registry.run_module("layerexport").export(truth, dest, formats=formats, verify=True)
                    declared = layer_steps.export_outputs(formats, verify=True)
                    self.assertEqual({name for name in declared if not (dest / name).exists()}, set())
                    self.assertEqual((dest / "import.json").exists(), "import.json" in declared)
                    declared_dirs = {name for name, rule in declared.items() if rule["type"] == "directory"}
                    written = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
                    undeclared = {
                        leaf for leaf in written
                        if leaf not in declared and not any(leaf.startswith(d + "/") for d in declared_dirs)
                    }
                    self.assertEqual(undeclared, set())

    def test_a_set_with_a_tree_and_made_pixels_writes_only_what_the_block_declares(self):
        truth = layer_scenes.scene_case(3, size=(48, 32), style="flat", background="flat", edge="hard").truth
        truth.tree = {"parts": [{"name": layer.name, "role": "object"} for layer in truth.layers]}
        truth.layers[0].made = np.full(truth.layers[0].rgba.shape[:2], 65535, np.uint16)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_import, "importers", lambda: {}):
            for formats in (["psd"], ["ora"], ["png", "psd"]):
                with self.subTest(formats=formats):
                    dest = Path(tmp) / "-".join(formats)
                    registry.run_module("layerexport").export(truth, dest, formats=formats)
                    declared = registry.outputs({"kind": "layerexport", "layerset": "a", "formats": formats})
                    written = {p.relative_to(dest).parts[0] for p in dest.rglob("*") if p.is_file()}
                    self.assertIn("tree.json", written)
                    self.assertIn("masks", written)
                    self.assertEqual(written - set(declared), set())


class ImportCheck(unittest.TestCase):
    def test_no_importer_is_a_fact(self):
        truth = layer_scenes.scene_case(3, size=(48, 32), style="flat", background="flat", edge="hard").truth
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_import, "importers", lambda: {}):
            psd = truth.export_psd(Path(tmp) / "a.psd")
            out = layer_import.verify(psd, truth, workdir=Path(tmp) / "w")
        self.assertEqual(out["status"], "no importer available")
        self.assertEqual(out["readers"]["gimp"], {"available": False})

    def test_importer_env_drops_qt_paths(self):
        with mock.patch.dict("os.environ", {"QT_QPA_PLATFORM_PLUGIN_PATH": "/x", "HOME_X": "1"}):
            env = layer_import._env()
        self.assertNotIn("QT_QPA_PLATFORM_PLUGIN_PATH", env)
        self.assertEqual(env["HOME_X"], "1")

    def test_compare_flags_blend_and_order_changes(self):
        truth = layer_scenes.scene_case(3, size=(48, 32), style="flat", background="flat", edge="hard").truth
        leaves = [{"name": la.name, "group": la.group, "x": 0, "y": 0, "mode": "normal", "opacity": 1, "visible": True}
                  for la in truth.ordered()][::-1]
        tree = {"width": 48, "height": 32, "leaves": leaves, "groups": []}
        facts = layer_import.compare("gimp", truth, tree, truth.composite(), offsets=False)
        self.assertFalse(facts["names_in_order"])
        self.assertEqual(facts["projection"]["max"], 0)


    def test_compare_uses_exported_shadow_labels(self):
        import xml.etree.ElementTree as ET
        from zipfile import ZipFile

        layers = layerset.LayerSet(3, 2)
        rgba = np.full((2, 3, 4), 255, np.uint8)
        layers.add("ground", rgba.copy())
        layers.add("resting cast", rgba.copy(), role="shadow", blend="multiply", extra={"rest_only": True})
        layers.add("moving cast", rgba.copy(), role="shadow", blend="multiply",
                   visible=False, extra={"moved_only": True})
        with tempfile.TemporaryDirectory() as tmp:
            path = layers.export_ora(tmp)
            with ZipFile(path) as archive:
                root = ET.fromstring(archive.read("stack.xml"))

        leaves = [{"name": node.get("name"), "group": (), "mode": node.get("composite-op")}
                  for node in reversed(list(root.iter("layer")))]
        tree = {"width": 3, "height": 2, "leaves": leaves}
        self.assertEqual([r["name"] for r in leaves],
                         ["ground", "resting cast (rest only)", "moving cast (when moved)"])
        facts = layer_import.compare("krita", layers, tree, layers.composite(), offsets=False)
        self.assertTrue(facts["names_in_order"])
        self.assertEqual((facts["missing"], facts["extra"], facts["blend_changes"]), ([], [], []))
        leaves[-1]["mode"] = "svg:src-over"
        facts = layer_import.compare("krita", layers, tree, layers.composite(), offsets=False)
        self.assertEqual(facts["blend_changes"][0]["layer"], "moving cast")

    def test_krita_linear_dodge_is_add(self):
        truth = layer_scenes.scene_case(3, size=(48, 32), style="flat", background="flat", edge="hard").truth
        top = truth.ordered()[-1]
        top.blend = "add"
        leaves = [{"name": la.name, "group": la.group, "x": 0, "y": 0, "opacity": 1, "visible": True,
                   "mode": {"add": "krita:linear_dodge"}.get(la.blend, layer_import.BLENDS["krita"].get(la.blend))}
                  for la in truth.ordered()]
        tree = {"width": 48, "height": 32, "leaves": leaves, "groups": []}
        self.assertEqual(layer_import.compare("krita", truth, tree, truth.composite(), offsets=False)["blend_changes"], [])
        leaves[-1]["mode"] = "svg:screen"
        self.assertEqual(len(layer_import.compare("krita", truth, tree, truth.composite(), offsets=False)["blend_changes"]), 1)


class LayersWalkMends(unittest.TestCase):
    def test_route_split_layers_order_and_guides(self):
        import main
        import steer

        split = list(steer.route(None, main.KINDS, main.ROUTE)["blocks"]["split layers"])
        self.assertLess(split.index("layerfind"), split.index("layerise"))
        self.assertLess(split.index("layerwork"), split.index("layerfill"))
        self.assertTrue({"partsplit", "segment", "layeredge", "layerorder", "layerclean", "layerexport"} <= set(split))
        self.assertEqual(steer.route(None, main.KINDS, main.ROUTE)["blocks"]["split layers"]["layerise"],
                         "split all layers in one go")
        for kind in ("layerise", "layerfind", "layerorder", "layerwork", "layerfill", "partsplit"):
            self.assertIn("docs/artpipe/LAYERS.md", steer.route(kind, main.KINDS, main.ROUTE)["guides"])

    def test_resource_declarations_and_diorama_reason(self):
        import job_fit
        import steer
        from segment import SAM3_RAM_MIB

        base = {"input": "a.png"}
        cases = [
            *[("layeredge", {"engine": engine, "mask": "m.png"}, "cpu", 0)
              for engine in ("hard", "outline_cpu", "trimap_cpu", "given", "none")],
            ("layeredge", {"engine": "vitmatte_base"}, "cuda", 3500),
            ("layerorder", {}, "cpu", 0), ("layerorder", {"depth": True}, "cuda", 1500),
            ("segment", {}, "cuda", 6000), ("segment", {"device": "cpu"}, "cpu", 0),
            ("layerfind", {}, "cuda", 6000), ("partsplit", {"body": "person"}, "cuda", 6000),
            ("layerfind", {"engine": "ming", "within": "elements.json"}, "cpu", 0),
            ("layerfind", {"engine": "ming", "takes_from": "takes.json"}, "cpu", 0),
            ("partsplit", {}, "cpu", 0), ("layerise", {"fill": "cpu"}, "cuda", 6000),
        ]
        for kind, options, group, vram in cases:
            step = {**base, "kind": kind, **options}
            self.assertEqual(steer.resources([step]), [group], step)
            self.assertEqual(job_fit.declarations(step, group)[1], vram, step)
        self.assertEqual(steer.resources([{**base, "kind": "layerise"}]), ["comfy/klein"])
        for settings, ram in (({}, SAM3_RAM_MIB), ({"proposal": "m.png"}, 8192)):
            shadow = {**base, **settings, "kind": "layershadow", "ground": "rebuild"}
            self.assertEqual(job_fit.declarations(shadow, steer.backend(shadow))[2], ram)
        host = {"devices": [], "ram_mib": 32768, "ram_available_mib": 16384}
        dio_in = {"id": "d1", "kind": "diorama", "input": "a.png", "fill": "inpaint", "preview": False}
        dio_proj = {"id": "d2", "kind": "diorama", "input": "a.png", "mode": "projection", "proxies": [{"type": "card", "distance": 5}], "preview": False}
        rows = job_fit.rows([dio_in, dio_proj], host, (), steer.backend)
        self.assertTrue(rows[0]["vram_mib"])
        self.assertEqual(steer.resources([dio_in]), ["cpu", "comfy/depth", "comfy/sdxl"])
        self.assertEqual(rows[1]["reason"], "CPU step")

    def test_fill_auto_reports_klein_engine_and_visible_plan_notes(self):
        from capabilities.layerfill import plan as lf_plan
        from capabilities.layerise import plan as li_plan

        self.assertEqual(layer_steps.licences({"kind": "layerise", "input": "missing.png"})["fill"]["engine"], "klein")
        self.assertEqual(layer_steps.licences({"kind": "layerfill", "layerset": "missing.json"})["fill"]["engine"], "klein")
        self.assertEqual(layer_steps.drawn_licence("klein")["engine"], "klein")
        self.assertIn("FLUX.2 Klein", " ".join(lf_plan.plan_notes({"engine": "auto"})))
        self.assertIn("FLUX.2 Klein", " ".join(li_plan.plan_notes({"kind": "layerise", "input": "missing.png"})))

    def test_segment_parts_json_feeds_layer_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "masks").mkdir()
            src = np.full((32, 48, 4), (40, 80, 120, 255), np.uint8)
            src[6:24, 10:30, :3] = (200, 50, 40)
            Image.fromarray(src).save(p / "pic.png")
            mask = np.zeros((32, 48), np.uint8)
            mask[6:24, 10:30] = 255
            Image.fromarray(mask).save(p / "masks/box.png")
            seg_doc = {
                "schema": "artpipe.segment/1",
                "image": "pic.png",
                "size": [48, 32],
                "parts": [
                    {"name": "box", "found": True, "mask": "masks/box.png", "box": [10, 6, 30, 24], "area_px": 360, "layer": 0, "confidence": 0.9, "stratum": "front"},
                    {"name": "missing", "found": False, "mask": None},
                ],
            }
            (p / "parts.json").write_text(json.dumps(seg_doc), encoding="utf-8")
            rows, doc = layer_discover.load_elements(p / "parts.json")
            self.assertEqual([(r["name"], r["stratum"], r["source"]) for r in rows], [("box", "front", "segment")])
            self.assertEqual((doc["width"], doc["height"]), (48, 32))
            ls_path = layer_steps.run_order({"input": "pic.png", "elements": "parts.json"}, p / "order", lambda k: p / k)
            out = layerset.load(ls_path)
            self.assertIn("box", out.names())

    def test_segment_import_validates_canvas_names_and_relative_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask = Image.new("L", (13, 9))
            mask.paste(127, (2, 3, 7, 6))
            mask.save(root / "mask.png")
            path = root / "parts.json"
            row = {"name": "車輪", "mask": "mask.png", "found": True, "area_px": 7.47, "side": "left"}
            doc = {"schema": "artpipe.segment/1", "size": [13, 9], "parts": [row, {"found": False}]}
            path.write_text(json.dumps(doc))
            rows, _ = layer_discover.load_elements(path)
            self.assertEqual((rows[0]["name"], rows[0]["side"], rows[0]["area"]), ("車輪", "l", 7.47))
            for changes, message in (
                ({"size": [13.5, 9]}, "canvas"),
                ({"parts": [row, row]}, "duplicate"),
                ({"parts": [{**row, "mask": "../mask.png"}]}, "relative"),
                ({"parts": [{**row, "mask": None}]}, "mask"),
            ):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps({**doc, **changes}))
                    with self.assertRaisesRegex(ValueError, message):
                        layer_discover.load_elements(path)

    def test_layerise_hard_and_outline_cpu_and_clean_settings(self):
        from capabilities.layerise import plan as li_plan

        li_plan.validate({"input": "a.png", "matte": "hard"})
        li_plan.validate({"input": "a.png", "matte": "outline_cpu", "unmix": False, "bleed": 0})
        for matte in ("hard", "outline_cpu"):
            cfg = layer_steps.clean_settings({"matte": matte})
            self.assertEqual((cfg["leftovers"], cfg["unmix"], cfg["specks"], cfg["bleed"]), (False, False, False, 0))
        override = layer_steps.clean_settings({"matte": "hard", "bleed": 1, "specks": True})
        self.assertEqual((override["leftovers"], override["unmix"], override["specks"], override["bleed"]), (False, False, True, 1))
        soft_cfg = layer_steps.clean_settings({"matte": "feynobg"})
        self.assertEqual((soft_cfg["leftovers"], soft_cfg["unmix"], soft_cfg["specks"], soft_cfg["bleed"]), (True, True, True, 2))

    def test_a_mark_beside_the_place_is_on_the_look_sheet(self):
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            picture = np.full((300, 400, 3), 120, np.uint8)
            Image.fromarray(picture).save(dest / "one.png")
            thing = {"id": "tin", "at": [20, 20, 60, 60], "drawings": [{"drawing": "whole_1", "file": "one.png", "marks": [{"word": "ball", "at": [300, 200, 340, 240]}]}]}
            sheets = layer_steps.drafts_sheet(picture, [thing], dest / "looks", dest, 3)
            with Image.open(dest / sheets["tin"]) as im:
                sheet = np.asarray(im.convert("RGB"))
        self.assertTrue((sheet == (255, 0, 255)).all(axis=2).any())

    def test_a_question_whose_shade_is_on_the_picture_of_before(self):
        import layer_stops
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            picture = np.full((300, 400, 3), 120, np.uint8)
            Image.fromarray(picture).save(dest / "one.png")
            thing = {"id": "tin", "things": ["tin"], "at": [20, 20, 60, 60], "drawings": [{"drawing": "whole_1", "file": "one.png"}], "shade": [{"at": [300, 200, 340, 240], "say": "whose"}]}
            shade = np.zeros((300, 400), bool)
            shade[200:240, 300:340] = True
            marks = layer_stops.shade_marks([thing], {"tin": shade}, [], [], {})
            with Image.open(dest / layer_steps.drafts_sheet(picture, [thing], dest / "looks", dest, 3, marks)["tin"]) as im:
                blue = (np.asarray(im.convert("RGB")) == (0, 0, 255)).all(axis=2)
        self.assertTrue(blue[:, :blue.shape[1] // 2].any())
        self.assertFalse(blue[:, blue.shape[1] // 2:].any())

    def test_a_moved_thing_shows_a_speck_on_the_ground_and_a_scrap_that_goes_along(self):
        import layerset
        import numpy as np
        from PIL import Image

        def look(folder, speck=False, scrap=False):
            layers = layerset.LayerSet(400, 300)
            plate = lambda box, colour: np.dstack([np.full((300, 400, 3), colour, np.uint8), np.where(cover(box), 255, 0).astype(np.uint8)])  # noqa: E731
            cover = lambda b: (np.indices((300, 400))[0] >= b[1]) & (np.indices((300, 400))[0] < b[3]) & (np.indices((300, 400))[1] >= b[0]) & (np.indices((300, 400))[1] < b[2])  # noqa: E731
            ground = plate((0, 0, 400, 300), (120, 120, 120))
            if speck:
                ground[110:114, 105:109, :3] = 255, 255, 0
            layers.add("wall", ground)
            layers.add("cat", plate((90, 170, 130, 200), (0, 90, 0)))
            layers.add("man_shadow", plate((100, 190, 180, 210), (128, 128, 128)), blend="multiply", role="shadow", extra={"rest_only": True})
            layers.add("tub", plate((90, 150, 125, 180), (0, 0, 200)))
            man = plate((100, 100, 140, 200), (200, 0, 0))
            if scrap:
                man[150:154, 142:146] = 0, 255, 0, 255
            layers.add("man", man)
            layers.add("hat", plate((105, 80, 135, 100), (90, 0, 90)))                  # it left a round before
            layers.add("lamp", plate((112, 110, 122, 140), (0, 200, 200)))              # before the man, and still in the picture
            layers.add("man_rim_rest", plate((98, 98, 100, 200), (255, 255, 255)), extra={"rest_only": True, "seen_of": "man"})
            row = lambda n, **more: {"name": n, "role": "object", "parent": None, "over": [], **more}  # noqa: E731
            tree = {"schema": "artpipe.parttree/1", "width": 400, "height": 300, "parts": [
                row("wall", role="scene"), row("cat"), row("man"), row("tub", parent="man"), row("hat"), row("lamp"), row("man_shadow", role="shadow", of="man", rest_only=True)],
                    "rounds": [{"round": 1, "lifted": ["hat"]}, {"round": 2, "lifted": ["man"]}, {"round": 3, "lifted": ["lamp"]}]}
            files = layer_steps.moved_sheets(layers, tree, ["man"], folder / "looks", folder, 2)
            return {n: np.asarray(Image.open(folder / f).convert("RGB")).astype(int) for n, f in files.items()}

        has = lambda picture, colour: int((np.abs(picture - colour).max(axis=2) < 40).sum())  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            clean, dirty = look(Path(tmp) / "a"), look(Path(tmp) / "b", True, True)
            self.assertEqual(set(clean), {"man", "tub"})                                # each part once more alone
            self.assertGreater(has(clean["man"], (200, 0, 0)), 4 * 3900)                # at 200 %
            self.assertGreater(has(clean["man"], (0, 90, 0)), 4 * 200)                  # what stays stands there
            self.assertGreater(has(clean["man"], (0, 200, 200)), 4 * 200)
            for colour in ((255, 255, 0), (0, 255, 0), (255, 255, 255), (90, 0, 90)):    # no speck, no resting edge or shade, no hat
                self.assertEqual(has(clean["man"], colour), 0, colour)
            self.assertLess(has(clean["man"], (60, 60, 60)), 400)                       # edges only; the shade alone is 4 * 1300
            self.assertGreater(has(dirty["man"], (255, 255, 0)), 20)
            self.assertGreater(has(dirty["man"], (0, 255, 0)), 20)
            self.assertEqual((has(clean["tub"], (200, 0, 0)), has(clean["tub"], (0, 0, 200)) > 4 * 900), (0, True))

    def test_part_find_plan_note_names_manual_install(self):
        import part_find

        with mock.patch.object(part_find, "find_weights", side_effect=FileNotFoundError("missing")):
            note = part_find.plan_note({"input": "a.png", "body": "person"})
        self.assertIn("installed by hand", note)
        self.assertIn("not by ./art install", note)
        self.assertIn("shitagaki-lab/see-through", note)


if __name__ == "__main__":
    unittest.main()
