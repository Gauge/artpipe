"""What hands held is whole once it leaves. Small drawn figures, dressed; colours stand for the finder."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(Path(__file__).resolve().parent)]

import layer_held  # noqa: E402
import layer_paint  # noqa: E402
import layer_rounds  # noqa: E402
from test_layer_hands import ARM, OPEN, POLE, SKIN, SLEEVE, STICK, box, close, figure, flat  # noqa: E402
from test_layer_rounds import H, W, Model, thing, wall  # noqa: E402

FINGERS = box(108, 150, 146, 184)                            # they close over the pole
BEHIND = figure(OPEN)
SOURCE = flat(thing(BEHIND, POLE, STICK), FINGERS, SKIN)
ALONE = thing(wall("brick"), POLE, STICK)                       # the scene without the person
HELD = thing(figure(OPEN), POLE, STICK)                         # a drawing in which a hand is still there
OTHER = thing(wall("brick"), box(40, 150, 220, 166), STICK)     # another pole, across


class Eyes:
    def __init__(self):
        self.asked = []

    def __call__(self, picture):
        return []

    def _of(self, picture, words):
        return [{"word": w, "score": .9, "mask": m.astype(np.float32)} for w, c in (("hand", SKIN), ("sleeve", SLEEVE), ("pole", STICK))
                for m in [np.abs(picture.astype(int) - c).max(axis=2) < (40 if w == "pole" else 14)] if w in words and m.sum() > 60]

    def find(self, pictures, words):
        self.asked.append(list(words))
        return [self._of(p, words) for p in pictures]

    def search(self, picture, words):
        return self._of(picture, words)

    def hands(self, pictures):
        return [[(f["word"], f["score"], f["mask"] > .5) for f in self._of(p, ("hand", "sleeve"))] for p in pictures]


class Drawer:
    """One drawing after the other for the thing alone, in the crop as it was asked; everything else goes to `model`."""

    seen = POLE & ~layer_paint.grown(FINGERS, .01)

    def __init__(self, folder, drawings, model=None):
        self.folder, self.drawings, self.model, self.asked = Path(tempfile.mkdtemp(dir=folder)), list(drawings), model, []
        self.batches = []

    def __call__(self, steps, seed):
        if not steps[0]["id"].startswith("held_"):
            return self.model(steps, seed)
        self.batches.append(steps)
        reports, dirs = {}, {}
        for s in steps:
            path = s["files"][0] if s["kind"] == "comfygraph" else s["input"]
            with Image.open(path) as im:
                self.asked.append({**s, "view": np.asarray(im.convert("RGB"))})
                size = im.size
            drawn = self.drawings[min(len(self.asked), len(self.drawings)) - 1]
            if drawn is None:
                reports[s["id"]] = {"state": "error", "error": "no card"}
                continue
            (x0, y0, x1, y1), _ = layer_held.crop(self.seen, drawn.shape[:2])
            folder = self.folder / str(len(self.asked))
            folder.mkdir()
            Image.fromarray(drawn[y0:y1, x0:x1]).resize(size, Image.Resampling.LANCZOS).save(folder / "pass-01.png")
            reports[s["id"]], dirs[s["id"]] = {"state": "ok"}, folder
        return reports, dirs


class Complete(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def ran(self, *drawings, mask=POLE & ~FINGERS, picks=None, stood=("pole",), hands=FINGERS | OPEN & ~POLE):
        rec, drawer = {"edits": 0, "tries": [], "ways": []}, Drawer(self.tmp.name, drawings)
        item = {"name": "pole", "rgba": np.dstack([SOURCE, mask.astype(np.uint8) * 255])}
        before = item["rgba"].copy()
        told = layer_held.complete(SOURCE, [item], hands, ARM & ~FINGERS, rec, drawer, Eyes().find, seed=5, number=2, words={"pole": "pole"}, picks=picks, stood=stood, first_way=3)
        return item, told, rec, drawer, before

    def test_the_hidden_stretch_comes_from_the_drawing_and_the_rest_is_the_pictures(self):
        for mask in (POLE & ~FINGERS, POLE | FINGERS):          # also where the cutout took the fingers for the pole
            item, told, rec, drawer, before = self.ran(ALONE, ALONE, mask=mask)
            alpha = item["rgba"][..., 3] > 127
            self.assertGreater((alpha & POLE).sum() / POLE.sum(), .98)
            self.assertLess((alpha & ~POLE).sum(), .03 * POLE.sum())
            self.assertGreater(close(item["rgba"][..., :3], ALONE)[POLE].mean(), .97)
            far = ~layer_paint.grown(FINGERS | OPEN, .01)
            np.testing.assert_array_equal(item["rgba"][far], before[far])
            self.assertTrue(item["matte_rim"][(item["rgba"] != before).any(axis=2)].all())
            self.assertEqual({0, 4}, set(np.unique(item["made"]).tolist()))
            self.assertEqual((2, 1), (len(drawer.asked), len(rec["ways"])))
            self.assertEqual(("held", "H2.1", True), tuple(told["pole"][k] for k in ("check", "id", "hint")))
            self.assertIn(f"{int((item['made'] > 0).sum())} pixels", told["pole"]["say"])
            self.assertIn('"take": "seen"', told["pole"]["say"])

    def test_a_drawing_with_the_hand_or_with_another_thing_does_not_count(self):
        item, told, rec, drawer, _ = self.ran(HELD, ALONE)
        self.assertEqual([False, True], [t["taken"] for t in rec["tries"]])
        item, told, rec, drawer, _ = self.ran(HELD, OTHER, OTHER, ALONE)
        self.assertEqual([False] * 3 + [True], [t["taken"] for t in rec["tries"]])
        self.assertIn("plain grey ground", drawer.asked[2]["prompt"])
        view = drawer.asked[2]["view"]                          # there the hand reaches no further than the seen pieces
        self.assertLess((np.abs(view.astype(int) - SKIN).max(axis=2) < 25).mean(), (np.abs(drawer.asked[0]["view"].astype(int) - SKIN).max(axis=2) < 25).mean())

    def test_a_drawing_that_runs_out_of_its_crop_comes_after_one_that_ends_in_it(self):
        """The hand is at the lower end of a stick. Drawn on to the border of the crop, it would end in a straight cut."""
        above, short = POLE & box(0, 0, W, 150), POLE & box(0, 0, W, 168)
        source = flat(thing(BEHIND, above, STICK), FINGERS, SKIN)
        with mock.patch.object(sys.modules[__name__], "SOURCE", source), mock.patch.object(Drawer, "seen", above & ~layer_paint.grown(FINGERS, .01)):
            for drawn in ((ALONE, thing(wall("brick"), short, STICK)), (thing(wall("brick"), short, STICK), ALONE)):
                item, told, rec, *_ = self.ran(*drawn, mask=above)
                self.assertEqual([d is not ALONE for d in drawn], [t["taken"] for t in rec["tries"]])
        self.assertFalse(layer_held.cut_off(POLE, POLE, (0, 0, W, H), (H, W)))

    def test_a_thing_held_with_it_leaves_no_bite(self):
        pen = box(100, 184, 152, 196)                           # it hangs from the fingers across the pole
        picture = flat(SOURCE, pen, (210, 160, 40))
        alpha = (POLE & ~FINGERS & ~pen).astype(np.uint8) * 255
        rgba, _, changed = layer_held.laid(picture, np.dstack([picture, alpha]), layer_paint.grown(FINGERS, .006), ALONE, POLE)
        full = rgba[..., 3] > 127
        self.assertGreater(full[POLE & pen].mean(), .97)
        self.assertGreater(close(rgba[..., :3], ALONE)[POLE & pen].mean(), .94)
        self.assertTrue(changed[(rgba[..., 3] != alpha)].all())

    def test_what_the_picture_shows_keeps_colour_opacity_and_mark(self):
        """Also beside the fingers, in the shade they throw and where the drawing is paler: only beneath them is anything made up."""
        shade = POLE & (box(118, 138, 134, 150) | box(118, 184, 134, 198))
        dim = flat(SOURCE, shade, tuple(int(c * .6) for c in STICK))
        pale = flat(ALONE, POLE, tuple(min(255, int(c * 1.3)) for c in STICK))
        cut = np.dstack([dim, (POLE & ~FINGERS).astype(np.uint8) * 255])
        cut[100:104, 118:134, 3], cut[60:80, 112:118, 3] = 120, 60      # what the cut left soft away from the hands stays so too
        out, made, changed = layer_held.laid(dim, cut, FINGERS, pale, POLE)
        np.testing.assert_array_equal(out[~FINGERS], cut[~FINGERS])
        self.assertFalse((made | changed)[~FINGERS].any())
        self.assertTrue(made[FINGERS & POLE].all())
        item, *_, before = self.ran(ALONE, hands=FINGERS)
        np.testing.assert_array_equal(item["rgba"][~FINGERS], before[~FINGERS])
        self.assertFalse((item["made"] > 0)[~FINGERS].any())

    def test_the_line_round_a_drawn_hand_and_its_soft_edge_are_the_hands(self):
        line, soft = layer_paint.grown(FINGERS, .006) & ~FINGERS, layer_paint.grown(FINGERS, .003) & ~FINGERS
        for zone, colour in ((line, (18, 14, 12)), (soft, tuple((np.array(SKIN) + STICK) // 2))):
            picture = flat(SOURCE, zone & POLE, colour)
            out, made, _ = layer_held.laid(picture, np.dstack([picture, (POLE & ~FINGERS).astype(np.uint8) * 255]), FINGERS, ALONE, POLE)
            self.assertGreater(close(out[..., :3], ALONE)[zone & POLE].mean(), .97)
            self.assertTrue(made[zone & POLE].all())
            far = POLE & ~layer_paint.grown(FINGERS, .02)
            self.assertFalse(made[far].any())

    def test_a_hand_that_only_is_near_hides_nothing(self):
        near = box(136, 220, 152, 243)
        for hands in (near, [near], FINGERS | near, [FINGERS, near]):
            item, told, _, drawer, before = self.ran(ALONE, hands=hands, stood={"pole": POLE & ~FINGERS})
            np.testing.assert_array_equal(item["rgba"][200:260], before[200:260])
            self.assertEqual(isinstance(hands, list) and len(hands) > 1 or hands is not near and not isinstance(hands, list), bool(drawer.asked))

    def test_what_an_earlier_drawing_made_beyond_the_crop_goes(self):
        mask, below = POLE & (np.arange(H)[:, None] < 184), FINGERS | box(100, 184, 152, 300)     # seen above the fingers only
        with mock.patch.object(Drawer, "seen", mask & ~layer_paint.grown(below, .01)):
            item, told, *_ = self.ran(ALONE, mask=mask | box(118, 260, 134, 290), hands=below)
        self.assertIn("made up", told["pole"]["say"])
        self.assertEqual(0, item["rgba"][240:, :, 3].max())
        self.assertTrue(item["matte_rim"][262:288, 120:132].all())

    def test_the_dark_side_of_the_thing_is_no_shade_of_the_fingers_in_a_paler_drawing(self):
        low, dark = POLE & box(126, 0, 134, 320), tuple(int(c * .6) for c in STICK)
        pale = lambda c: tuple(min(255, int(v * 1.3)) for v in c)  # noqa: E731
        drawing, picture = flat(thing(wall("brick"), POLE, pale(STICK)), low, pale(dark)), flat(flat(SOURCE, low, dark), FINGERS, SKIN)
        rgba = np.dstack([picture, (POLE & ~FINGERS).astype(np.uint8) * 255])
        _, made, _ = layer_held.laid(picture, rgba, layer_paint.grown(FINGERS, .006), drawing, POLE)
        self.assertLess((made & ~layer_paint.grown(FINGERS, .02)).sum(), 40)

    def test_without_a_drawing_that_counts_it_stays_and_says_so(self):
        for drawings in ((OTHER,), (None,)):
            item, told, rec, _, before = self.ran(*drawings)
            np.testing.assert_array_equal(item["rgba"], before)
            self.assertNotIn("matte_rim", item)
            self.assertEqual(([], None), (rec["ways"], told["pole"].get("hint")))
            self.assertIn("gaps", told["pole"]["say"])

    def test_the_caller_chooses_or_turns_it_off(self):
        key = ("pole", "itself")
        self.assertEqual("alone_2", self.ran(ALONE, ALONE, picks={key: "alone_2"})[2]["ways"][0]["drawing"])
        for more in ({"picks": {key: "seen"}}, {"stood": ()}, {"hands": box(300, 20, 330, 50)}):     # or no hand is on it
            item, told, _, drawer, before = self.ran(ALONE, **more)
            np.testing.assert_array_equal(item["rgba"], before)
            self.assertEqual(({}, []), (told, drawer.asked))

    def test_the_word_leaves_the_hands_out(self):
        for name, word in (("object in the hands", "object"), ("lamp held in both hands", "lamp"), ("cup in her left hand", "cup"), ("hand drill", "hand drill"), ("box from Rome", "box from Rome")):
            self.assertEqual(word, layer_held.word_for(name))


class CoveredPlaces(unittest.TestCase):
    def test_cover_paint_keeps_whole_cells_inside_its_boundary(self):
        from pixel_layers import Cells

        grid = Cells({"cell": 4, "grid_size": 4, "grid_x": 0, "grid_y": 0, "palette_rgb": [[0, 0, 0], [255, 255, 255]]}, (24, 24))
        cover = np.zeros(grid.shape, bool)
        cover[5:19, 6:18] = True
        at = np.nonzero(cover)
        pixels = np.column_stack([at[0], at[1], at[1], np.full(len(at[0]), 255)]).astype(np.uint8)
        at, pixels, made, under = layer_held._cover_cells(
            grid, at, pixels, np.ones(len(at[0]), bool), at[1] > 10)
        result = np.zeros((*grid.shape, 4), np.uint8)
        result[at] = pixels
        self.assertTrue(made.any())
        self.assertTrue(cover[at].all())
        np.testing.assert_array_equal(result, result[::4, ::4].repeat(4, 0).repeat(4, 1))
        rim = np.zeros(grid.shape, bool)
        rim[at] = under
        self.assertTrue(rim.any())
        np.testing.assert_array_equal(rim, rim[::4, ::4].repeat(4, 0).repeat(4, 1))

    def test_later_cover_patch_rests_below_the_earlier_garment(self):
        from layerset import LayerSet

        source = np.full((24, 24, 4), 255, np.uint8)
        outer = np.zeros_like(source)
        outer[5:13, 5:13] = [40, 80, 120, 255]
        prior = LayerSet(24, 24, tree={"parts": [{"name": "background", "role": "scene"}, {"name": "jacket", "role": "object"}]})
        prior.add("background", source.copy(), z=0, role="background")
        prior.add("jacket", outer, z=1)
        cover = np.zeros(source.shape[:2], bool)
        cover[8:16, 8:16] = True
        at = np.nonzero(cover)
        paint = np.tile([80, 30, 20, 255], (len(at[0]), 1)).astype(np.uint8)
        patches = [("shirt", at, paint, np.ones(len(at[0]), bool), {"way": "saved", "drawing": "alone_1"}, np.zeros(len(at[0]), bool))]
        tree = {"parts": [{"name": "background", "role": "scene"}, {"name": "shirt", "role": "object"}]}
        shirt = np.zeros_like(source)
        shirt[4:20, 4:20] = 255
        shirts = {"name": "shirt", "rgba": shirt, "role": "element", "row": tree["parts"][1]}
        ground = {"name": "background", "rgba": source.copy(), "role": "background", "row": tree["parts"][0]}
        layers, _ = layer_rounds.finish_stack(source, [shirts, ground], tree, prior_set=prior, cover_paint=patches)
        np.testing.assert_array_equal(layers.get("jacket").rgba, outer)
        np.testing.assert_array_equal(layers.composite(), prior.composite())
        self.assertEqual("jacket", layers.ordered()[-1].name)
        np.testing.assert_array_equal(layers.get("shirt").rgba[at], paint)

    def test_unoutlined_draft_requires_a_pick_and_only_changes_the_covered_cloth(self):
        from layerset import LayerSet

        body = POLE & ~FINGERS
        rgba = np.dstack([SOURCE, body.astype(np.uint8) * 255])
        take = {"id": "alone_1", "drawn": ALONE, "shape": None, "cover": None, "way": {"engine": "flux3-klein"}}
        for pick, pixel_art in ((None, True), ({"P1": "alone_1"}, True), ("alone_1", False)):
            item, rec = {"name": "pole"}, {"ways": []}
            rows = layer_held._place_paint(SOURCE, item, rgba, body, body, [("hand", FINGERS)],
                                           np.s_[:, :], [take], take, pick, rec, 0, pixel_art, None)
            self.assertEqual("No outline found", rows[0]["drafts"][0]["mark"])
            if pick is None:
                self.assertEqual("seen", rows[0]["take"])
                self.assertNotIn("cover_paint", rec)
            else:
                self.assertEqual("alone_1", rows[0]["take"])
                source = np.dstack([SOURCE, np.full(body.shape, 255, np.uint8)])
                layers = LayerSet(W, H, tree={"parts": [{"name": "pole", "role": "object"}]})
                layers.add("background", source.copy(), z=0, role="background")
                pole = layers.add("pole", rgba.copy(), z=1)
                layer_held.apply_cover_paint(layers, source, rec["cover_paint"])
                np.testing.assert_array_equal(pole.rgba[~FINGERS], rgba[~FINGERS])
                np.testing.assert_array_equal(layers.composite(), source)
                completed = pole.made > 0
                self.assertGreater(completed[POLE & FINGERS].mean(), .9)
                self.assertFalse((completed & ~FINGERS).any())
                if pixel_art:
                    np.testing.assert_array_equal(pole.rgba[completed, :3], ALONE[completed])

    def test_the_donor_cut_finds_the_free_edge_inside_the_finder_mask(self):
        # The finder took background beside the narrow part under the cover.
        donor = POLE & (~FINGERS | box(125, 0, W, H))
        found = POLE
        body = POLE & ~FINGERS
        item = {"name": "pole"}
        rgba = np.dstack([SOURCE, body.astype(np.uint8) * 255])
        painted = thing(BEHIND, donor, STICK)
        take = {"id": "alone_1", "drawn": painted, "shape": found, "cover": donor.astype(np.float32),
                "cut_rgb": painted, "finds": [], "way": {"engine": "flux3-klein"}}
        rec = {"ways": []}
        rows = layer_held._place_paint(SOURCE, item, rgba, body, body, [("hand", FINGERS)],
                                       np.s_[:, :], [take], take, {"P1": "alone_1"}, rec, 0, False, None)
        self.assertGreater(rows[0]["made"], 0)
        [(_, at, pixels, _, _, under)] = rec["cover_paint"]
        self.assertTrue(FINGERS[at][~under].all())
        self.assertTrue((pixels[:, 3] == 255).all())
        self.assertTrue(donor[at].all())

    def test_donor_continues_under_soft_and_hard_seen_edges(self):
        from layerset import LayerSet

        height, width = 56, 96
        yy, xx = np.indices((height, width))
        cloth = (yy >= 12) & (yy < 44)
        cover = (xx >= 28) & (xx < 64) & (yy >= 15) & (yy < 41)
        between = (xx >= 44) & (xx < 47) & (yy >= 22) & (yy < 32)
        cover &= ~between
        donor = cloth & ~((yy == 33) & (xx >= 25) & (xx < 29))
        seen = cloth & ~cover & ~((xx >= 23) & (xx < 28) | (xx >= 64) & (xx < 67))
        notch = (yy >= 35) & (yy < 39) & (xx >= 13) & (xx < 28)
        seen &= ~(notch | between)
        source = np.full((height, width, 4), [65, 110, 160, 255], np.uint8)
        rgb = np.full((height, width, 3), [110, 50, 30], np.uint8)
        for soft in (False, True):
            with self.subTest(soft=soft):
                alpha = seen.astype(np.uint8) * 255
                if soft:
                    alpha[18:30, 24] = 128
                rgba = np.dstack([source[..., :3], alpha])
                rows = {"ways": []}
                take = {"id": "alone_1", "drawn": rgb, "shape": donor, "cover": donor.astype(np.float32),
                        "cut_rgb": rgb, "finds": [], "way": {"engine": "klein-4b"}}
                layer_held._place_paint(source[..., :3], {"name": "coat"}, rgba, seen, seen,
                                       [("hand", cover)], np.s_[:, :], [take], take, "alone_1", rows, 0, False, None)
                layers = LayerSet(width, height, tree={"parts": [{"name": "coat", "role": "object"}]})
                layers.add("background", source.copy(), z=0, role="background")
                garment = layers.add("coat", rgba.copy(), z=1)
                layer_held.apply_cover_paint(layers, source, rows["cover_paint"])
                self.assertTrue((garment.alpha[18:30, 23:68] == 255).all())
                self.assertTrue((garment.alpha[33, 25:29] == 0).all())
                self.assertTrue((garment.alpha[notch & (xx < 22)] == 0).all())
                self.assertTrue((garment.alpha[notch & (xx == 27)] == 255).all())
                self.assertTrue((garment.alpha[7, :] == 0).all())
                np.testing.assert_array_equal(garment.rgba[seen], rgba[seen])
                np.testing.assert_array_equal(layers.composite(), source)
                if soft:
                    back = garment.rgba[20, 25, :3].astype(np.uint16)
                    expected = (source[20, 24, :3].astype(np.uint16) * 128 + back * 127 + 127) // 255
                    np.testing.assert_array_equal(garment.rgba[20, 24, :3], expected)

    def test_touching_notches_and_tails_take_donor_cloth_but_enclosed_armhole_stays(self):
        from layerset import LayerSet

        height, width = 80, 120
        yy, xx = np.indices((height, width))
        cloth = (yy >= 15) & (yy < 65) & (xx >= 15) & (xx < 105)
        cover = (xx >= 50) & (xx < 75) & (yy >= 18) & (yy < 42)
        notch = (yy >= 20) & (yy < 28) & (xx >= 30) & (xx < 50)
        notch_71 = (yy >= 25) & (yy < 29) & (xx >= 75) & (xx < 93)
        notch_71[28, 92] = False
        tail_gap = (xx >= 56) & (xx < 62) & (yy >= 40) & (yy < 65) & ~cover
        armhole = (yy >= 30) & (yy < 35) & (xx >= 44) & (xx < 49)
        openings = notch | notch_71 | tail_gap | armhole
        seen = cloth & ~cover & ~openings
        source = np.full((height, width, 4), [220, 220, 220, 255], np.uint8)
        source[seen] = [40, 80, 160, 255]
        source[cover] = [200, 40, 40, 255]
        rgba = np.dstack([source[..., :3], seen.astype(np.uint8) * 255])
        for outlined, donor_keeps_open in ((True, False), (True, True), (False, False), (False, True)):
            with self.subTest(outlined=outlined, donor_keeps_open=donor_keeps_open):
                donor = cloth & ~openings if donor_keeps_open else cloth
                drawn = np.full_like(source[..., :3], [220, 220, 220])
                drawn[donor] = [40, 80, 160]
                take = {"id": "alone_1", "drawn": drawn, "shape": donor if outlined else None, "cover": None,
                        "finds": [], "way": {"engine": "klein-4b"}}
                rec = {"ways": []}
                with mock.patch.object(layer_held, "_continued_outline", wraps=layer_held._continued_outline) as continued:
                    layer_held._place_paint(source[..., :3], {"name": "coat"}, rgba, seen, seen, [("hand", cover)],
                                           np.s_[:, :], [take], take, "alone_1", rec, 0, False, None)
                if not outlined:
                    np.testing.assert_array_equal(continued.call_args.args[1], cover)
                layers = LayerSet(width, height, tree={"parts": [{"name": "coat", "role": "object"}]})
                layers.add("background", source.copy(), z=0, role="background")
                garment = layers.add("coat", rgba.copy(), z=1)
                layer_held.apply_cover_paint(layers, source, rec["cover_paint"])
                self.assertGreater((garment.alpha[cover] == 255).mean(), .8)
                for name, opening in (("collar notch", notch), ("71-pixel notch", notch_71),
                                      ("scarf tails", tail_gap)):
                    self.assertEqual(bool(garment.alpha[opening].any()), not donor_keeps_open, name)
                self.assertFalse(garment.alpha[armhole].any(), "5x5 armhole enclosed by seen cloth")
                self.assertFalse(garment.alpha[notch & (xx < 44)].any())
                self.assertFalse(garment.alpha[tail_gap & (yy >= 48)].any())
                np.testing.assert_array_equal(garment.rgba[seen], rgba[seen])
                np.testing.assert_array_equal(layers.composite(), source)

    def test_cover_strip_reaches_across_six_pixels_to_seen_cloth(self):
        from layer_held import _cover_rim

        alpha = np.zeros((36, 36), np.uint8)
        cover = np.zeros_like(alpha, bool)
        cover[8:26, 8:16] = True
        alpha[8:26, 22:30] = 255
        rim = _cover_rim(cover, cover, alpha, 6)
        self.assertTrue(rim[9:25, 16:22].all())
        self.assertFalse(rim[:, 22:].any())

    def test_cover_connectivity_uses_the_settled_alpha(self):
        from layerset import LayerSet

        source = np.full((12, 12, 4), [40, 80, 120, 255], np.uint8)
        rgba = source.copy()
        rgba[6, [2, 3, 4, 6], 3] = 0
        at = (np.full(5, 6), np.arange(2, 7))
        pixels = np.tile([110, 50, 30, 255], (5, 1)).astype(np.uint8)
        under = np.array([False, True, True, True, True])
        layers = LayerSet(12, 12, tree={"parts": [{"name": "coat", "role": "object"}]})
        layers.add("background", source.copy(), z=0, role="background")
        garment = layers.add("coat", rgba, z=1)
        layer_held.apply_cover_paint(layers, source, [("coat", at, pixels, np.ones(5, bool), {"way": "saved"}, under)])
        self.assertTrue((garment.alpha[6, 2:5] == 255).all())
        np.testing.assert_array_equal(garment.rgba[6, 5], source[6, 5])
        self.assertEqual(0, garment.alpha[6, 6])
        np.testing.assert_array_equal(layers.composite(), source)

    def test_pixel_cover_joins_across_whole_cells_without_touching_seen_cells(self):
        from layerset import LayerSet

        height, width = 56, 96
        yy, xx = np.indices((height, width))
        donor = (yy >= 16) & (yy < 40)
        cover = donor & (xx >= 25) & (xx < 52)
        cell_hole = (yy >= 24) & (yy < 28) & (xx >= 20) & (xx < 24)
        touching_cell = (yy >= 24) & (yy < 28) & (xx >= 52) & (xx < 56)
        seen = donor & ((xx < 24) | (xx >= 52)) & ~(cell_hole | touching_cell)
        source = np.full((height, width, 4), [40, 80, 120, 255], np.uint8)
        paint = np.full((height, width, 3), [110, 50, 30], np.uint8)
        rgba = np.dstack([source[..., :3], seen.astype(np.uint8) * 255])
        style = {"cell": 4, "grid_size": 4, "grid_x": 0, "grid_y": 0, "palette_rgb": [[40, 80, 120], [110, 50, 30]]}
        take = {"id": "alone_1", "drawn": paint, "shape": donor, "cover": None, "finds": [], "way": {"engine": "klein-4b"}}
        rec = {"ways": []}
        with mock.patch("pixel_layers.measured", return_value=style):
            layer_held._place_paint(source[..., :3], {"name": "coat"}, rgba, seen, seen, [("hand", cover)],
                                   np.s_[:, :], [take], take, "alone_1", rec, 0, True, None)
        layers = LayerSet(width, height, tree={"parts": [{"name": "coat", "role": "object"}]})
        layers.add("background", source.copy(), z=0, role="background")
        garment = layers.add("coat", rgba.copy(), z=1)
        layer_held.apply_cover_paint(layers, source, rec["cover_paint"])
        self.assertTrue((garment.alpha[donor & ~cell_hole] == 255).all())
        self.assertFalse(garment.alpha[cell_hole].any())
        np.testing.assert_array_equal(garment.rgba[seen], rgba[seen])
        np.testing.assert_array_equal(garment.rgba, garment.rgba[::4, ::4].repeat(4, 0).repeat(4, 1))
        np.testing.assert_array_equal(layers.composite(), source)

class Rounds(unittest.TestCase):
    def ran(self, first="pole", drawn=(BEHIND, wall("brick")), cells=1, **more):
        from test_layer_hands import BODY

        whole = lambda a: a[cells // 2::cells, cells // 2::cells].repeat(cells, 0).repeat(cells, 1)  # noqa: E731
        man, pole, source = whole((BODY | ARM | OPEN) & ~(POLE & ~FINGERS)), whole(POLE & ~FINGERS), whole(SOURCE)
        masks = [("wall", "scene", ~man & ~pole, {}), ("man", "object", man, {"person": True}), ("pole", "object", pole, {"gripped": True})]
        rows = [{"name": n, "word": n, "role": role, "mask": m, "parent": None, "depth": [.1, .2], "score": 1.0, **x} for n, role, m, x in masks]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "signs": True,
                "parts": [{"over": [], "say": r["word"], **{k: v for k, v in r.items() if k not in ("mask", "score")}} for r in rows],
                "orders": [{"front": a, "behind": b, "at": [100, 140, 150, 190], "by": "test", "sure": .9} for a, b in (("pole", "wall"), ("man", "wall"), ("pole", "man") if first == "pole" else ("man", "pole"))]}
        with tempfile.TemporaryDirectory() as tmp:
            eyes, drawer = Eyes(), Drawer(tmp, [whole(ALONE)], Model(tmp, [whole(d) for d in drawn]))
            layers, tree = layer_rounds.run(source, rows, tree, runner=drawer, look=eyes, search=eyes.search, **more)
        np.testing.assert_allclose(layers.composite()[..., :3], source, atol=1)
        self.layers = layers
        return layers.get("pole"), tree, drawer

    def test_a_held_thing_is_whole_as_a_layer_and_the_picture_stays(self):
        pole, tree, drawer = self.ran()
        self.assertGreater((pole.alpha[POLE] > 127).mean(), .98)
        self.assertGreater(close(np.asarray(pole.rgba)[..., :3], ALONE)[POLE & box(121, 0, 131, H)].mean(), .98)      # its rim keeps the opacity of the cut
        self.assertTrue((pole.made[FINGERS & POLE] > 0).mean() > .9)
        said = [o for p in tree["parts"] if p["name"] == "pole" for o in p.get("open") or () if o["check"] == "held"]
        self.assertEqual(["H1.1"], [o["id"] for o in said])

    def test_also_when_the_person_left_before_it(self):
        """Its hands are gone from the picture then, but the source still has them. The drawing without the man lost the hidden stretch."""
        torn = thing(wall("brick"), POLE & ~FINGERS, STICK)
        pole, tree, drawer = self.ran("man", (torn, wall("brick")))
        self.assertEqual([["man"], ["pole"]], [r["lifted"] for r in tree["rounds"]])
        self.assertGreater((pole.alpha[POLE] > 127).mean(), .98)

    def test_in_pixel_art_it_comes_in_whole_cells_and_the_hand_rests_on_it(self):
        pole, *_ = self.ran(cells=4, pixel_art=True)
        self.assertGreater((pole.alpha[box(118, 30, 132, 288)] == 255).mean(), .99)
        self.assertIn("pole", [self.layers.rest_patch_carrier(la) for la in self.layers.layers])
        for la in self.layers.layers:
            if not self.layers.rest_patch_carrier(la):
                shown = np.where(la.alpha[..., None] > 0, np.asarray(la.rgba), 0)
                np.testing.assert_array_equal(shown, shown[::4, ::4].repeat(4, 0).repeat(4, 1), la.name)

    def test_turned_off_it_keeps_its_gap(self):
        pole, _, drawer = self.ran(whole_held=False)
        self.assertEqual([], drawer.asked)
        self.assertLess((pole.alpha[FINGERS & POLE] > 127).mean(), .3)

    def test_rounds_use_the_selected_editor_for_held_paint(self):
        import layer_fill_shared

        build = layer_fill_shared._build_edit_step

        def draft(sid, path, prompt, seed, edit_model, folder, **size):
            return build(sid, path, prompt, seed, "klein-4b", folder, **size)

        with mock.patch.object(layer_fill_shared, "_build_edit_step", side_effect=draft) as calls:
            self.ran(edit_model="flux3-klein")
        held_editors = [call.args[4] for call in calls.call_args_list if call.args[0].startswith("held_")]
        self.assertEqual(["flux3-klein", "flux3-klein"], held_editors)


class Options(unittest.TestCase):
    def test_a_choice_for_the_thing_itself_stands_beside_the_one_for_what_lies_behind_it(self):
        import layer_steps

        rows = [{"round": 1, "thing": "cup", "take": "whole_1"}, {"round": 1, "thing": "cup", "take": "alone_1"}, {"round": 1, "thing": "strap", "take": "apart"}]
        got = layer_steps.inherit_round_settings({"picks": [{"round": 1, "thing": "cup", "take": "seen"}, {"round": 1, "thing": "strap", "take": "joined"}]}, {"picks": rows, "whole_held": False})
        self.assertEqual(["whole_1", "seen", "joined"], [p["take"] for p in got["picks"]])
        self.assertIs(False, got["whole_held"])

    def test_it_is_on_unless_told_otherwise_and_a_figure_profile_never_hears_of_it(self):
        import registry

        step = registry.normalize({"id": "a", "kind": "layerise", "input": "x.png", "profile": "coarse"})
        self.assertIsNone(step.get("whole_held"))

    def test_the_step_takes_these_choices_and_no_others(self):
        import re
        from capabilities.layerise.plan import PICK

        self.assertEqual([True] * 5 + [False] * 3, [bool(re.fullmatch(PICK, t)) for t in ("alone_1", "seen", "apart", "joined", "tight_2_own", "alone_9", "alone", "seen_1")])


if __name__ == "__main__":
    unittest.main()
