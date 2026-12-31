"""A thing that every draft broke off beneath another one is joined again. Straight bars on a flat ground; colours stand for the finder."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(Path(__file__).resolve().parent)]

import layer_paint  # noqa: E402
import layer_rounds  # noqa: E402
import layer_torn  # noqa: E402
from test_layer_rounds import H, W, Model, thing, wall  # noqa: E402

LOWER, UPPER = (120, 70, 30), (60, 90, 170)


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


STRAP, COVER = box(60, 150, 390, 172), box(200, 60, 226, 270)      # one runs across, the other lies over it


def flat(rgb, *parts):
    out = rgb.copy()
    for mask, colour in parts:
        out[mask] = colour
    return out


GROUND = wall("brick")
WHOLE = flat(GROUND, (STRAP, LOWER))
SOURCE = flat(WHOLE, (COVER, UPPER))
TORN = flat(GROUND, (STRAP & ~COVER, LOWER))


def search(picture, words):
    """Each connected bar of its colour is a find of its own."""
    from scipy import ndimage

    ids, n = ndimage.label(ndimage.binary_opening(np.abs(picture.astype(int) - LOWER).max(axis=2) < 25, iterations=2), np.ones((3, 3)))
    return [{"word": "strap", "mask": (ids == k).astype(np.float32), "score": .9} for k in range(1, n + 1) if (ids == k).sum() > 100] if "strap" in words else []


class Mend(unittest.TestCase):
    def mend(self, *drawings, picture=TORN, seen=STRAP & ~COVER, **more):
        asked = []

        def draw(prompt, image, number):
            asked.append(prompt)
            return drawings[number] if number < len(drawings) else None
        out = layer_torn.mend(picture, COVER, [{"name": "strap", "word": "strap", "mask": seen}], draw, search, margin=layer_paint.MARGIN, **more)
        return *out, asked

    def test_the_pieces_are_joined_and_the_rest_stays(self):
        near = layer_paint.grown(COVER, .01)
        for seen in (STRAP & ~COVER, STRAP & box(0, 0, 200, H)):    # also where only one of the pieces was known
            out, mended, torn, asked = self.mend(TORN, WHOLE, seen=seen)
            self.assertEqual((["strap"], []), ([m["name"] for m in mended], torn))
            self.assertLess(np.abs(out[STRAP].astype(int) - LOWER).max(), 12)
            np.testing.assert_array_equal(out[~near], TORN[~near])
            self.assertGreater((mended[0]["mask"] & STRAP).sum() / STRAP.sum(), .97)
            self.assertIn("one piece to the other", asked[0])

    def test_no_edit_is_asked_for_what_goes_on_or_never_did(self):
        self.assertEqual(([], []), tuple(self.mend(picture=WHOLE)[k] for k in (1, 3)))
        for other in (box(226, 40, 250, 280), box(300, 150, 390, 172), box(226, 150, 390, 230)):       # across, too far away, much broader
            picture = flat(GROUND, (STRAP & box(0, 0, 200, H), LOWER), (other, LOWER))
            self.assertEqual(([], []), tuple(self.mend(picture=picture, seen=STRAP & box(0, 0, 200, H))[k] for k in (1, 3)))

    def test_what_no_edit_joins_stays_as_it_was_and_is_named(self):
        for drawings in ((TORN, TORN), ()):
            out, mended, torn, asked = self.mend(*drawings)
            self.assertEqual(([], [("strap", [])], layer_torn.SEEDS), (mended, torn, len(asked)))
            np.testing.assert_array_equal(out, TORN)

    def test_pieces_that_differ_are_two_things_until_the_caller_says_otherwise(self):
        """Every find is called strap, and the drawing shows one bar across the place: only what the two pieces look like tells them apart."""
        left, right = STRAP & box(0, 0, 200, H), STRAP & box(226, 0, W, H)
        rows = np.indices((H, W))[0]
        striped = np.where((rows % 4 < 2)[..., None], np.array(LOWER) - 24, np.array(LOWER) + 24).astype(np.uint8)
        bar = lambda *parts: [{"word": "strap", "mask": m.astype(np.float32), "score": .9} for m in parts]  # noqa: E731
        shaded = flat(TORN, (right, tuple(int(c * .55) for c in LOWER)))
        for differs, picture, two, named in (("colour", flat(TORN, (right, (60, 90, 40))), right, ()), ("weave", np.where(right[..., None], striped, TORN), right, ()),
                                             ("width", flat(TORN, (box(226, 146, 390, 178), LOWER)), box(226, 146, 390, 178), ()),
                                             ("name", TORN, right, [("other", right)]), (None, TORN, right, ()), (None, shaded, right, ())):
            with self.subTest(differs=differs):
                find = lambda image, words, p=picture, t=two: bar(left, t) if image is p else bar(left | t | STRAP)  # noqa: E731
                call = lambda told=None, p=picture, f=find, o=named: layer_torn.mend(p, COVER, [{"name": "strap", "word": "strap", "mask": left}], lambda *_: WHOLE, f,  # noqa: E731
                                                                                     margin=layer_paint.MARGIN, others=o, told=told)
                out, mended, torn = call()
                if differs:
                    self.assertEqual(([], "strap"), (mended, torn[0][0]))
                    self.assertIn(differs, torn[0][1])
                    np.testing.assert_array_equal(out, picture)
                else:
                    self.assertEqual((["strap"], []), ([m["name"] for m in mended], torn))
                self.assertEqual(["strap"], [m["name"] for m in call({"strap": layer_torn.JOINED})[1]])
                self.assertEqual(([], []), call({"strap": layer_torn.APART})[1:])

    def test_the_new_piece_goes_from_the_light_of_one_side_to_that_of_the_other(self):
        """Left in the sun, right in shade, and the drawing darker than both: no step at either end, and even between them."""
        ramp = np.clip(1.25 - .55 * (np.indices((H, W))[1] >= 213), 0, 2)[..., None]
        real = np.where(STRAP[..., None], np.clip(np.array((150, 110, 70)) * ramp, 0, 255), GROUND).astype(np.uint8)
        picture = np.where(COVER[..., None], GROUND, real).astype(np.uint8)
        find = lambda image, words: [{"word": "strap", "score": .9, "mask": m.astype(np.float32)} for m in  # noqa: E731
                                     ((STRAP & box(0, 0, 200, H), STRAP & box(226, 0, W, H)) if image is picture else (STRAP,))]
        dip = 1 - .5 * np.exp(-((np.indices((H, W))[1] - 208) / 9.) ** 2)[..., None]       # a drawing that puts a shade of its own there
        for drawn in (np.array((75, 50, 30)) * np.ones((H, W, 1)), np.array((150, 110, 70)) * dip):
            drawing = np.where(STRAP[..., None], drawn, GROUND).astype(np.uint8)
            out, mended, _ = layer_torn.mend(picture, COVER, [{"name": "strap", "word": "strap", "mask": STRAP & ~COVER}], lambda *_: drawing, find,
                                             margin=layer_paint.MARGIN)
            line = out[155:167].astype(float).mean(axis=(0, 2))[196:231]
            self.assertTrue(mended)
            self.assertLess(np.abs(np.diff(line)).max(), 8)
            self.assertLess(np.diff(line).max(), 3)


class Rounds(unittest.TestCase):
    def test_the_lower_strap_is_whole_as_a_layer_and_the_upper_one_gives_the_picture_back(self):
        half = STRAP & box(0, 0, 200, H)                    # the finder knew one half, the man held the other
        man = box(30, 20, 420, 300)
        masks = [("wall", "scene", ~man, {}), ("man", "object", man & ~half & ~COVER, {"person": True}), ("strap", "item", half, {"worn": "over", "parent": "man"}),
                 ("cover", "item", COVER, {"worn": "over", "parent": "man"})]
        rows = [{"name": n, "word": n, "role": role, "mask": m, "parent": None, "depth": [.1, .2], "score": 1.0, "source": "caller", **more} for n, role, m, more in masks]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "signs": True,
                "parts": [{"over": [], "say": r["word"], "found": "caller", **{k: v for k, v in r.items() if k not in ("mask", "score", "source")}} for r in rows],
                "orders": [{"front": a, "behind": b, "at": [190, 140, 236, 180], "by": "test", "sure": .9}
                           for a, b in (("cover", "strap"), ("cover", "man"), ("strap", "man"), ("man", "wall"))]}
        with tempfile.TemporaryDirectory() as tmp:
            model = Model(tmp, [TORN, WHOLE, WHOLE, GROUND, GROUND])
            layers, tree = layer_rounds.run(SOURCE, rows, tree, runner=model, look=lambda picture: [], search=search)
        self.assertEqual(layer_torn.SEEDS, sum("is torn where" in s["prompt"] for s in model.asked))
        self.assertGreater((layers.get("strap").alpha[STRAP] > 127).mean(), .95)
        np.testing.assert_allclose(layers.composite()[..., :3], SOURCE, atol=1)
        said = [o for p in tree["parts"] for o in p.get("open") or () if o["check"] == "torn"]
        self.assertEqual("T1.1", said[0]["id"])
        self.assertIn("joined the two pieces", said[0]["say"])


if __name__ == "__main__":
    unittest.main()
