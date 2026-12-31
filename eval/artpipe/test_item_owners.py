"""Every seen pixel ends in exactly one layer."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_isolate
import item_owners
import item_profile

SHAPE = 80, 120
NAVY, PALE, SKIN = (30, 40, 90), (205, 205, 210), (190, 130, 100)


def box(x0, y0, x1, y1):
    m = np.zeros(SHAPE, bool)
    m[y0:y1, x0:x1] = True
    return m


TALL = 1000         # the scenes are a part of a figure that is so many pixels high


class Owners(unittest.TestCase):
    size = 1

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.layers = [{"id": "cape"}, {"id": "robe"}]

    def large(self, image):
        """A scene as a piece of a whole figure, at the size under test."""
        image = np.asarray(image)
        full = np.zeros((TALL, *image.shape[1:]), image.dtype)
        full[:SHAPE[0]] = image
        return full.repeat(self.size, 0).repeat(self.size, 1)

    def shrunk(self, image):
        return image[self.size//2::self.size, self.size//2::self.size][:SHAPE[0]]

    def small(self, path):
        return self.shrunk(np.asarray(Image.open(path)))

    def pixels(self, found):
        """Counts at the size of the scenes."""
        return {k: self.pixels(v) if isinstance(v, dict) else v//self.size**2 for k, v in found.items() if k != "at_rest"}

    def stage(self, picture, marks, cuts):
        labels = self.root/"2-layers/_work/00-dressed/labels/000"
        labels.mkdir(parents=True)
        (self.root/"1-sheet").mkdir()
        leg = np.zeros((TALL, SHAPE[1]), bool)
        leg[SHAPE[0]:, :6] = True
        leg = leg.repeat(self.size, 0).repeat(self.size, 1)
        full = self.large(picture)
        full[leg] = 60
        Image.fromarray(full).save(self.root/"1-sheet/view_000.png")
        marks = {name: self.large(mark) for name, mark in marks.items()}
        if "figure" in marks:
            marks.update(figure=marks["figure"] | leg, leg=leg)
        for name, mark in marks.items():
            Image.fromarray(mark.astype("uint8")*255).save(labels/f"{name}.png")
        for name, cut in cuts.items():
            rgba = np.dstack([full, self.large(cut).astype("uint8")*255])
            for path in (self.root/f"2-layers/{name}/_work/style_000.png", self.root/f"out/{name}/object_000.png"):
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgba).save(path)

    def count(self, drawn=True):
        return self.pixels(item_owners.ledger(self.root/"2-layers", self.layers, self.root/"out" if drawn else None)["000"])

    def test_mark_without_a_drawing_still_counts(self):
        panel, pouch = box(10, 10, 53, 70), box(78, 25, 100, 50)
        picture = np.full((*SHAPE, 3), 128, np.uint8)
        picture[panel], picture[pouch] = (40, 170, 155), (144, 55, 190)
        self.stage(picture, {"figure": panel | pouch, "cape": panel, "robe": pouch}, {"cape": panel})
        result = self.count()
        self.assertEqual(result["before"]["unowned_by_layer"], {"robe": 550})
        self.assertEqual(result["missing_drawings"], {"robe": 550})
        self.assertEqual(result["rest_pixels"], 550)

    def test_what_a_layer_gives_up_goes_whole_to_its_neighbour(self):
        for hem, edge in ((40, 44), (55, 58), (30, 35)):
            with self.subTest(hem=hem):
                self.setUp()
                picture = np.zeros((*SHAPE, 3), np.uint8)+128
                picture[box(10, 10, edge, 70)] = NAVY
                picture[box(edge, 10, 110, 70)] = PALE
                figure = box(10, 10, 110, 70)
                # The robe's mark runs over the hem, and a seam of one pixel has no mark at all.
                marks = {"figure": figure, "cape": box(10, 10, hem-1, 70), "robe": box(hem, 10, 110, 70)}
                self.stage(picture, marks, {"cape": marks["cape"], "robe": box(edge, 10, 110, 70)})
                found = self.count()
                self.assertEqual(found["before"]["unowned_pixels"], (edge-hem+1)*60)
                self.assertEqual((found["unowned_pixels"], found["shared_pixels"]), (0, 0))
                self.assertEqual(found["given_pixels"], {"cape": (edge-hem+1)*60})
                cape = self.small(self.root/"out/cape/object_000.png")
                np.testing.assert_array_equal(cape[..., 3] > 0, box(10, 10, hem-1, 70))
                self.assertEqual(found["rest_pixels"], (edge-hem+1)*60)      # so narrow it would only fray the outline
                self.assertEqual(item_owners.words({"000": found}), ({}, []))

    def test_skin_goes_to_the_body_and_a_double_claim_to_one(self):
        picture = np.zeros((*SHAPE, 3), np.uint8)+128
        picture[box(10, 10, 60, 70)], picture[box(60, 10, 110, 40)], picture[box(60, 40, 110, 70)] = NAVY, SKIN, PALE
        marks = {"figure": box(10, 10, 110, 70), "cape": box(10, 10, 64, 40) | box(10, 40, 63, 70),
                 "face": box(64, 10, 110, 40), "robe": box(57, 40, 110, 70)}
        self.stage(picture, marks, {"cape": box(10, 10, 60, 40) | box(10, 40, 63, 70), "robe": box(57, 40, 110, 70)})
        found = self.count(False)
        self.assertGreater(found["before"]["shared_pixels"], 0)
        self.assertGreater(found["body_pixels"], 100)
        self.assertEqual((found["unowned_pixels"], found["shared_pixels"]), (0, 0))

    def test_a_wide_patch_of_other_paint_does_not_come_back(self):
        for length in (30, 60):
            with self.subTest(length=length):
                self.setUp()
                picture = np.zeros((*SHAPE, 3), np.uint8)+128
                arm, robe = box(50, 30, 50+length, 48), box(10, 10, 50, 70)
                picture[robe], picture[arm] = PALE, SKIN
                self.stage(picture, {"figure": robe | arm, "robe": robe | arm}, {"robe": robe})
                found = self.count()
                self.assertEqual((found["unowned_pixels"], found["body_pixels"]), (0, int(arm.sum())))
                drawn = self.small(self.root/"out/robe/object_000.png")[..., 3] > 0
                np.testing.assert_array_equal(drawn, robe)
                self.assertIn("left to the body", item_owners.words({"000": found})[0]["robe"][0])

    def test_what_each_layer_leaves_to_the_other_is_the_smallest_thing_named_there(self):
        picture = np.zeros((*SHAPE, 3), np.uint8)+128
        belt, pouch = box(10, 30, 110, 50), box(40, 26, 64, 54)
        picture[belt], picture[pouch] = NAVY, SKIN
        self.layers = [{"id": "cape"}, {"id": "robe"}]
        self.stage(picture, {"figure": belt | pouch, "cape": belt | pouch, "robe": pouch},
                   {"cape": belt & ~pouch, "robe": box(40, 26, 42, 54)})
        found = self.count()
        self.assertEqual((found["unowned_pixels"], found["shared_pixels"], found["body_pixels"]), (0, 0, 0))
        drawn = self.small(self.root/"out/robe/object_000.png")
        self.assertLessEqual(((drawn[..., 3] >= 128) ^ pouch).sum(), 4)
        np.testing.assert_array_equal(drawn[pouch][:, :3], picture[pouch])

    def test_a_contact_line_has_an_owner_and_does_not_show(self):
        for wide, dark in ((1, 5), (3, 12), (5, 20)):
            with self.subTest(wide=wide):
                self.setUp()
                picture = np.zeros((*SHAPE, 3), np.uint8)+128
                cape, line, robe = box(10, 10, 50, 70), box(50, 10, 50+wide, 70), box(50+wide, 10, 110, 70)
                picture[cape], picture[line], picture[robe] = NAVY, dark, PALE
                self.stage(picture, {"figure": cape | line | robe, "cape": cape | line, "robe": robe}, {"cape": cape, "robe": robe})
                found = self.count()
                self.assertEqual((found["unowned_pixels"], found["shared_pixels"], found["rest_pixels"]), (0, 0, int(line.sum())))
                for name, own in (("cape", cape), ("robe", robe)):
                    drawn = self.small(self.root/f"out/{name}/object_000.png")
                    np.testing.assert_array_equal(drawn[..., 3] >= 128, own)
                rest = self.small(self.root/"out/rest_000.png")[..., 3] > 0
                np.testing.assert_array_equal(rest, line)

    def test_shade_drawn_into_a_cloth_edge_takes_the_paint_beside_it(self):
        for x, wide in ((60, 4), (45, 6)):
            with self.subTest(x=x):
                self.setUp()
                picture = np.zeros((*SHAPE, 3), np.uint8)+128
                cape, line, robe = box(10, 10, x, 70), box(x-wide, 10, x, 70), box(x, 10, 110, 70)
                picture[cape], picture[line], picture[robe] = NAVY, 4, PALE
                picture[box(10, 10, 12, 70)] = 4         # its edge against the background is its own
                self.stage(picture, {"figure": cape | robe, "cape": cape, "robe": robe}, {"cape": cape, "robe": robe})
                self.count()
                drawn = self.small(self.root/"out/cape/object_000.png").astype(int)
                np.testing.assert_array_equal(drawn[..., 3] >= 128, cape)
                self.assertLess(abs(drawn[line][:, :3]-NAVY).max(), 6)
                self.assertEqual(drawn[40, 10, 0], 4)

    def test_dark_lines_of_the_thing_itself_stay_at_its_edge(self):
        for step in (8, 12):
            with self.subTest(step=step):
                self.setUp()
                cape, robe = box(10, 5, 70, 75), box(70, 5, 110, 75)
                picture = np.zeros((*SHAPE, 3), np.uint8)+128
                picture[cape], picture[robe] = (120, 80, 50), PALE
                for y in range(8, 72, step):
                    picture[box(10, y, 70, y+2)] = 4
                self.stage(picture, {"figure": cape | robe, "cape": cape, "robe": robe}, {"cape": cape, "robe": robe})
                self.count()
                drawn = self.small(self.root/"out/cape/object_000.png")
                np.testing.assert_array_equal(drawn[cape][:, :3], picture[cape])

    def test_a_thing_marked_inside_a_larger_one_is_given_up_by_it(self):
        for kind, inner in (("robe", box(12, 12, 50, 68)), ("robe", box(60, 30, 80, 50)), ("cuffs", box(90, 10, 108, 68))):
            with self.subTest(inner=int(inner.sum()), kind=kind):
                self.setUp()
                large = box(10, 10, 110, 70)
                layers = {"cape": {"id": "cape"}, "robe": {"id": "robe"}}
                middle = box(80, 10, 110, 70)
                marks = {"cape": large, kind: inner} if kind == "robe" else {"cape": large, "robe": middle, kind: inner}
                self.stage(np.zeros((*SHAPE, 3), np.uint8)+90, {"figure": large, **marks}, {})
                labels = self.root/"2-layers/_work/00-dressed/labels/000"
                item_profile.settle_marks(labels, layers)
                cape = self.shrunk(item_profile.mask_at(labels/"cape.png"))
                self.assertFalse((cape & inner).any())
                self.assertGreater(cape.sum(), .9*(large & ~marks["robe"] & ~inner).sum())
                if kind == "cuffs":      # no layer itself: the smallest layer that holds it keeps it
                    np.testing.assert_array_equal(self.shrunk(item_profile.mask_at(labels/"robe.png")), middle)

    def test_the_same_thing_marked_twice_stays_as_it_is(self):
        self.stage(np.zeros((*SHAPE, 3), np.uint8)+90, {"cape": box(10, 10, 110, 70), "robe": box(12, 10, 108, 70)}, {})
        labels = self.root/"2-layers/_work/00-dressed/labels/000"
        self.assertEqual(item_profile.settle_marks(labels, {k: {"id": k} for k in ("cape", "robe")}), [])

    def test_changed_link_restores_the_original_host_mark(self):
        host, pouch = box(10, 10, 110, 70), box(45, 25, 71, 53)
        labels = self.root/"2-layers/_work/00-dressed/labels/000"
        rows = {"cape": {"id": "cape"}, "robe": {"id": "robe"}}
        self.stage(np.full((*SHAPE, 3), 90, np.uint8), {"cape": host, "robe": pouch}, {})
        item_profile.settle_marks(labels, rows)
        self.assertFalse((self.shrunk(item_profile.mask_at(labels/"cape.png")) & pouch).any())
        rows["robe"]["with"] = "cape"
        item_profile.settle_marks(labels, rows)
        np.testing.assert_array_equal(self.shrunk(item_profile.mask_at(labels/"cape.png")), host)

    def test_a_loose_piece_is_not_delivered_twice(self):
        picture = np.zeros((*SHAPE, 3), np.uint8)+128
        cape, cuff, robe = box(10, 10, 50, 30), box(70, 50, 84, 64), box(84, 40, 110, 70)
        picture[cape], picture[cuff | robe] = NAVY, PALE
        self.stage(picture, {"figure": cape | cuff | robe, "cape": cape | cuff, "robe": cuff | robe},
                   {"cape": cape | cuff, "robe": cuff | robe})
        found = self.count()
        self.assertEqual(found["removed_doubles"], {"cape": int(cuff.sum())})
        drawn = self.small(self.root/"out/cape/object_000.png")[..., 3] > 0
        np.testing.assert_array_equal(drawn, cape)

    def test_a_small_piece_that_nobody_else_names_stays(self):
        main, crumb, line = box(10, 10, 80, 60), box(95, 20, 98, 23), box(20, 66, 70, 67)
        picture = np.zeros((*SHAPE, 3), np.uint8)+90
        own = main | crumb | line
        self.stage(picture, {"figure": own, "robe": own}, {})
        folder = self.root/"2-layers"
        marks = folder/"_work/00-dressed/labels/000"
        row = dict(id="robe", _layers=["robe"], kind="hard")
        seen = self.shrunk(item_isolate.state_evidence(folder, row, "000", marks, self.large(picture[..., ::-1]).copy())["visible"])
        self.assertFalse(((main | crumb) & ~seen).any())
        # Off the figure it is a stray of the finder and goes, as before.
        Image.fromarray(self.large(main).astype("uint8")*255).save(marks/"figure.png")
        seen = self.shrunk(item_isolate.state_evidence(folder, row, "000", marks, self.large(picture[..., ::-1]).copy())["visible"])
        self.assertFalse((seen & line).any())


    def test_a_thin_seam_goes_to_the_mark_that_names_it(self):
        paints = ((130, 120, 80), (140, 110, 110), (190, 114, 95), (60, 58, 66), (52, 50, 60), (195, 120, 181))
        for high in (120, 240, 960):
            for open_ in (1, 2, 5):
                if open_ > max(2, high//100):
                    continue
                with self.subTest(high=high, open=open_):
                    picture, whole = np.zeros((high, 384, 3), np.uint8), np.zeros((high, 384), bool)
                    marks, cuts = {}, {}
                    for k, paint in enumerate(paints):
                        mark = np.zeros_like(whole)
                        mark[5:high-5, 64*k:64*k+64] = True
                        picture[mark] = paint
                        marks[str(k)], cuts[str(k)] = mark, mark.copy()
                        cuts[str(k)][:, 64*k+64-open_:64*k+64] = False
                        whole |= mark
                    owned, back, _, _ = item_owners.settle(picture, whole, marks, whole, cuts, np.zeros_like(whole))
                    self.assertFalse(back.any())
                    for name, mark in marks.items():
                        np.testing.assert_array_equal(owned[name], mark)

    def test_small_things_that_belong_stay_and_crumbs_go(self):
        for one in (1., 2., 4.):
            k = int(one)
            big = lambda *b: np.kron(box(*b), np.ones((k, k), bool))
            cloth, loop, button, crumb, hair = big(10, 10, 80, 60), big(90, 20, 101, 25), big(90, 40, 96, 46), big(95, 60, 97, 62), big(10, 66, 60, 67)
            image = np.zeros((*cloth.shape, 4), np.uint8)
            for part, paint in ((cloth, NAVY), (loop, NAVY), (button, PALE), (crumb, NAVY), (hair, NAVY)):
                image[part] = *paint, 255
            every = cloth | loop | button | crumb | hair
            with self.subTest(one=one):
                loose = item_owners.without_scraps(image.copy(), one, every)
                self.assertFalse((loose & (cloth | loop | button)).any())
                self.assertTrue(loose[crumb | hair].all())
                # What another mark names as well, or none, is no part of it.
                self.assertTrue(item_owners.without_scraps(image.copy(), one, cloth)[loop | button].all())

    def test_the_layers_and_the_rest_give_the_picture_back(self):
        for wide in (1, 3, 10):
            for name, paint in (("pale", PALE), ("navy", NAVY)):
                with self.subTest(wide=wide, name=name):
                    shape = 100, 120
                    away = np.arange(120)-60
                    alpha = np.broadcast_to(np.clip(1-(away+1)/(wide+1), 0, 1), shape)
                    back = np.zeros((*shape, 4), np.uint8)
                    back[10:90, 20:110] = 120, 170, 60, 255
                    front = np.dstack([np.full((*shape, 3), paint, np.uint8), (alpha*255).round().astype(np.uint8)])
                    front[:20] = front[80:] = 0
                    front[:, :25] = 0
                    figure = back[..., 3] > 0
                    hand = np.zeros(shape, bool)
                    hand[60:70, 40:50] = True
                    share = front[..., 3:]/255.
                    picture = np.where(figure[..., None], front[..., :3]*share+back[..., :3]*(1-share), 200).round().astype(np.uint8)
                    picture[hand] = 30, 90, 200
                    rest, body, check = item_owners.remainder(picture, [back, front], figure & ~hand, figure)
                    self.assertTrue(check["layers_alone"]["ok"], check)
                    self.assertFalse(rest.any())
                    np.testing.assert_array_equal(body, hand)
                    # Another colour and a see-through hole are both seen, and the rest mends both.
                    front[30:40, 30:35, :3] = 255-front[30:40, 30:35, :3]
                    back[50:55, 100:105, 3] = 100
                    rest, body, check = item_owners.remainder(picture, [back, front], figure & ~hand, figure)
                    self.assertEqual((check["layers_alone"]["ok"], check["with_rest"]["ok"]), (False, True))
                    self.assertEqual(int(rest.sum()), 75)

    def test_garments_are_handed_over_whole_and_give_the_view_back(self):
        """A shirt under a waistcoat, a trouser leg under a boot, a sash under a bag: hidden paint goes along."""
        for name, paint, over in (("shirt", PALE, (30, 60, 20, 60)), ("trousers", NAVY, (60, 95, 40, 90)), ("sash", (40, 40, 160), (15, 50, 50, 110))):
            with self.subTest(name=name):
                shape = 100, 120
                back, front = np.zeros((*shape, 4), np.uint8), np.zeros((*shape, 4), np.uint8)
                back[10:90, 20:110] = *paint, 255
                front[over[0]:over[1], over[2]:over[3]] = 90, 120, 60, 255
                lid, figure = front[..., 3] > 0, (back[..., 3] > 0) | (front[..., 3] > 0)
                figure[2:10, 55:65] = True
                picture = np.where(lid[..., None], front[..., :3], back[..., :3])
                picture[2:10, 55:65] = 30, 90, 200
                owned = {name: (back[..., 3] > 0) & ~lid, "cover": lid}
                made, told = item_owners.stack(picture, [(name, back), ("cover", front)], owned, figure,
                                               {name: {"covered": {"sure": .6}}})
                self.assertTrue(told["rest"]["ok"], told["rest"])
                self.assertFalse(told["unnamed"])
                self.assertEqual([la.name for la in made.ordered()][-3:], [name, "cover", "body"])
                got = made.get(name)
                np.testing.assert_array_equal(got.alpha > 0, back[..., 3] > 0)
                np.testing.assert_array_equal(np.asarray(got.made) > 0, lid & (back[..., 3] > 0))
                self.assertEqual(got.extra["carry"]["covered"], {"sure": .6})


class DoubleSize(Owners):
    """The same figure drawn twice as large gives the same answers."""
    size = 2


if __name__ == "__main__":
    unittest.main()
