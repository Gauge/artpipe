"""A garment is what is seen of it and, where something lay in front, a picture without that thing."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_whole
from layer_cleanup import rest_error

SHAPE = 240, 200
CLOTHS = {"pale": (190, 205, 210), "dark": (62, 58, 60), "red": (50, 45, 150)}


def cloth(colour, warp=0.):
    """A cloth with soft folds, as a full picture."""
    y, x = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(np.float32)
    light = 1+.12*np.sin((x+warp+8*np.sin(y/40))/9)
    return np.clip(np.array(colour, np.float32)*light[..., None], 0, 255).astype(np.uint8)


def box(x0, y0, x1, y1):
    mask = np.zeros(SHAPE, bool)
    mask[y0:y1, x0:x1] = True
    return mask


THINGS = {"panel": box(70, 20, 130, 160), "band": box(20, 100, 180, 130),
          "round": np.hypot(*(np.mgrid[:SHAPE[0], :SHAPE[1]]-np.array([150, 60])[:, None, None])) < 35}


class Whole(unittest.TestCase):
    def scene(self, name, thing, shift=0, light=1.):
        garment, front = box(30, 30, 170, 210), THINGS[thing]
        true = cloth(CLOTHS[name])
        picture = np.full((*SHAPE, 3), 200, np.uint8)
        picture[garment] = true[garment]
        near = cv.distanceTransform((~front).astype(np.uint8), cv.DIST_L2, 5)
        shade = np.clip(near/5, .3, 1)[..., None]           # the thing throws a narrow shade
        picture = np.where(garment[..., None], picture*shade, picture).astype(np.uint8)
        picture[front] = (30, 60, 90)
        take = np.full((*SHAPE, 3), round(200*light), np.uint8)       # a drawing is lighter or darker as a whole
        moved = np.roll(garment, shift, 1)
        take[moved] = np.roll(np.clip(true*light, 0, 255).astype(np.uint8), shift, 1)[moved]
        return garment, front, true, picture, take, moved

    def test_the_hidden_part_is_made_and_the_seen_part_stays(self):
        for name, thing in (("pale", "panel"), ("dark", "band"), ("red", "round")):
            with self.subTest(name=name):
                garment, front, true, picture, take, shape = self.scene(name, thing, light=.9)
                ways = {way: rest for way, *rest in item_whole.joins(picture, garment & ~front, take, shape, front, one=1.)}       # a piece of a figure 1000 high
                self.assertEqual(set(ways), {"wide", "close"})
                inside = item_whole._shrink(garment, 3)
                for result, said in ways.values():
                    self.assertGreater((result[inside, 3] == 255).mean(), .998)     # the drawing is fitted as a whole, by parts of a pixel
                    self.assertFalse((result[~item_whole._grow(garment, 2), 3] > 0).any())
                    self.assertLess(np.abs(result[inside][:, :3].astype(int)-true[inside]).mean(), 4.)
                    self.assertLess(said["follows_front"], 1.5)
                result, said = ways["close"]        # the seam of the shared join is up to a twelfth of a small picture wide
                far = inside & ~item_whole._grow(front, 20)
                np.testing.assert_array_equal(result[far][:, :3], picture[far])
                self.assertGreaterEqual(said["stays"], ways["wide"][1]["stays"])

    def test_another_garment_in_the_drawing_is_offered_and_said(self):
        for name in CLOTHS:
            with self.subTest(name=name):
                garment, front, _, picture, take, shape = self.scene(name, "panel")
                other = np.where(shape[..., None], 255-take, take).astype(np.uint8)
                ways = item_whole.joins(picture, garment & ~front, other, shape, front, one=1.)
                self.assertEqual([way for way, *_ in ways], ["close", "wide"])
                self.assertTrue(all(any("agrees little" in note for note in item_whole.notes(said)) for *_, said in ways))

    def test_a_take_that_stands_a_little_aside_is_bent_back(self):
        for shift in (3, 6):
            with self.subTest(shift=shift):
                garment, front, true, picture, take, shape = self.scene("pale", "round", shift=shift)
                result, said = item_whole.whole(picture, garment & ~front, take, shape, front, one=1.)       # a piece of a figure 1000 high
                self.assertAlmostEqual(-said["whole_draft_shift_xy_px"][0], shift, delta=2.)
                middle = item_whole._shrink(garment & front, 6)
                self.assertLess(np.abs(result[middle][:, :3].astype(int)-true[middle]).mean(), 6.)

    def test_a_figure_twice_as_large_gives_the_same_garment(self):
        garment, front, true, picture, take, shape = self.scene("red", "panel", light=.9)
        large = lambda x: np.asarray(x).repeat(2, 0).repeat(2, 1)
        one, _ = item_whole.whole(picture, garment & ~front, take, shape, front, one=1.)
        two, _ = item_whole.whole(large(picture), large(garment & ~front), large(take), large(shape), large(front), one=2.)
        inside = item_whole._shrink(garment, 6)
        self.assertLess(np.abs(two[1::2, 1::2][inside].astype(int)-one[inside]).mean(), 3.)

    def test_a_soft_edge_gives_the_paint_of_the_cloth_and_the_picture_back(self):
        for wide in (1, 3, 10):
            for name, colour in CLOTHS.items():
                with self.subTest(wide=wide, name=name):
                    behind = np.full((*SHAPE, 3), (120, 170, 60), np.uint8)
                    away = np.arange(SHAPE[1])-100
                    alpha = np.broadcast_to(np.clip(1-(away+1)/(wide+1), 0, 1), SHAPE)
                    front = np.full((*SHAPE, 3), colour, np.uint8)
                    picture = (front*alpha[..., None]+behind*(1-alpha[..., None])).round().astype(np.uint8)
                    paint = item_whole.edge_colour(picture, alpha, alpha > .5)
                    clear = alpha > .25         # below that whole levels of the picture tell little of the front
                    self.assertLessEqual(np.abs(paint.astype(int)-front)[clear].max(), 3)
                    layers = SimpleNamespace(composite=lambda: np.dstack([paint*alpha[..., None]+behind*(1-alpha[..., None]), np.full(SHAPE, 255)]))
                    self.assertTrue(rest_error(layers, picture)["ok"])

    def test_a_hard_edge_keeps_its_paint(self):
        for name, colour in CLOTHS.items():
            picture = np.full((*SHAPE, 3), (120, 170, 60), np.uint8)
            solid = box(40, 40, 160, 200)
            picture[solid] = colour
            alpha = cv.GaussianBlur(solid.astype(np.float32), (0, 0), 1.2)
            paint = item_whole.edge_colour(picture, np.where(item_whole._shrink(solid, 2), 1., alpha), solid)
            np.testing.assert_array_equal(paint[solid], picture[solid])

    def test_the_take_that_shows_the_same_garment_wins(self):
        for name, other in (("pale", "red"), ("dark", "pale"), ("red", "dark")):
            with self.subTest(name=name):
                garment, front, _, picture, take, shape = self.scene(name, "panel")
                wrong = np.where(shape[..., None], cloth(CLOTHS[other], 40), take)
                short = shape & box(0, 0, 200, 150)
                seen = garment & ~front
                best = item_whole.agrees(picture, seen, take, shape)["score"]
                self.assertGreater(best, .75)
                self.assertGreater(best, item_whole.agrees(picture, seen, wrong, shape)["score"]+.2)
                self.assertGreater(best, item_whole.agrees(picture, seen, take, short)["score"]+.2)

    def test_an_outline_of_the_thing_in_the_made_part_is_found(self):
        for thing in THINGS:
            with self.subTest(thing=thing):
                garment, front, _, picture, take, shape = self.scene("pale", thing)
                ghost = take.copy()
                ghost[item_whole._grow(front, 1) & ~item_whole._shrink(front, 1) & garment] = 90
                hidden = garment & item_whole._grow(front, 8)
                self.assertGreater(item_whole.trace(ghost, hidden, front), 2.)
                self.assertLess(item_whole.trace(take, hidden, front), 1.4)


class Ledge(unittest.TestCase):
    """A step along the outline of the thing that lay there is found and goes. Folds and seams are none."""

    def garment(self, k, name):
        big = lambda m: np.kron(m, np.ones((k, k), bool))
        solid, front = box(30, 10, 170, 230), THINGS["panel"] if name == "panel" else box(10, 10, 190, 130)
        y, x = np.mgrid[:SHAPE[0]*k, :SHAPE[1]*k].astype(np.float32)/k
        light = 1+.12*np.sin((x+8*np.sin(y/40))/9)+.06*np.sin((y+x)/17)
        return big(solid), big(front), light[..., None]

    def test_a_wider_and_lighter_take_meets_the_seen_edges_and_leaves_no_line(self):
        for n in (400, 1000):
            one = n/1000
            y, x = np.mgrid[:n, :n]/n
            for name, paint, half, more in (("trousers", (80, 76, 74), .12, .018), ("sleeve", (200, 210, 215), .06, .012), ("skirt", (120, 60, 150), .2, .02)):
                with self.subTest(name=name, n=n):
                    seen_wide, front = np.abs(x-.5) < half, (y > .2) & (y < .55) & (np.abs(x-.5) < half+.08)
                    inside = (y > .25) & (y < .9)
                    seen, shape = seen_wide & inside & ~front, (np.abs(x-.5) < half+more) & inside
                    # The cover throws a shadow on what is seen right below it.
                    shade = 1-.45*np.exp(-np.maximum(y-.55, 0)/.03)
                    picture = np.full((n, n, 3), 220, np.uint8)
                    picture[seen] = (np.array(paint)*shade[..., None])[seen]
                    picture[front] = 40, 60, 110
                    take = np.full((n, n, 3), 220, np.uint8)
                    take[shape] = np.array(paint)*1.12
                    image, said = item_whole.whole(picture, seen, take, shape, front, one=one)
                    solid = image[..., 3] >= 128
                    width = solid.sum(1).astype(float)
                    row = round(.55*n)
                    band = width[row-round(.02*n):row+round(.03*n)]
                    self.assertLess(band.max()-band.min(), 2+.35*2*more*n, said)
                    light = image[:, n//2, :3].astype(float).mean(1)[row-round(.03*n):row+round(.02*n)]
                    self.assertLess(np.abs(np.diff(light)).max(), .06*np.mean(paint)*max(1, 400/n)+1.5)
                    # Far from the join it has its own width and light again.
                    self.assertAlmostEqual(width[round(.3*n)]/n, 2*(half+more), delta=.012)

    def test_a_hem_along_the_outline_is_found(self):
        for k in (1, 2):
            for name, colour in CLOTHS.items():
                for thing in ("panel", "broad"):
                    with self.subTest(k=k, name=name, thing=thing):
                        solid, front, light = self.garment(k, thing)
                        made = solid & front
                        paint = lambda extra: np.dstack([np.clip(np.array(colour)*light*extra, 0, 255), solid*255.]).round().astype(np.uint8)
                        calm = paint(np.ones((*solid.shape, 1)))
                        self.assertLessEqual(item_whole.ledge(calm, front, k, made=made)[0], 1.)
                        step = paint(np.where(front, .72, 1.)[..., None])
                        strength, line = item_whole.ledge(step, front, k, made=made)
                        self.assertGreater(strength, 1.)
                        self.assertTrue((line & item_whole._grow(front, 6*k)).any())


if __name__ == "__main__":
    unittest.main()
