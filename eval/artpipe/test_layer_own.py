"""One owner per pixel, order by place, rounds, new paint and what a thing throws. Small drawn pictures, no model."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_build  # noqa: E402
import layer_order  # noqa: E402
import layer_discover  # noqa: E402
import layer_own  # noqa: E402
import layer_shadow  # noqa: E402

H, W = 240, 320


def canvas():
    """Sky over ground: colours with a little grain, depth nearer to the foot of the picture."""
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[:120], rgb[120:] = (150, 190, 230), (110, 150, 80)
    depth = np.zeros((H, W), np.float32)
    depth[120:] = np.linspace(.1, .5, H - 120)[:, None]
    return rgb, depth


def finish(rgb):
    return np.clip(rgb + np.random.default_rng(0).normal(0, 1.5, rgb.shape), 0, 255).astype(np.uint8)


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def find(word, mask, score=.9, source="vocabulary", role=None):
    return {"word": word, "source": source, "score": score, "mask": mask.astype(np.float32), "role": role}


def surfaces():
    return [find("sky", box(0, 0, W, 120), role="scene"), find("ground", box(0, 120, W, H), role="scene")]


def paint(rgb, depth, mask, colour, near):
    rgb[mask], depth[mask] = colour, near


def grow(mask):
    return layer_own.grow(mask, 3)


class Cutout(unittest.TestCase):
    """A picture with an empty canvas: it stays empty, and a word for the backdrop is no thing."""

    def look(self, *finds):
        from PIL import Image

        body, wheel = box(100, 80, 220, 140), box(120, 140, 150, 170)
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[body], rgba[wheel] = (200, 60, 50, 255), (40, 40, 50, 255)
        rgba[80:140, 220] = (200, 60, 50, 90)           # its soft rim
        depth = np.where(body, .5, np.where(wheel, .6, 0)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(rgba, "RGBA").save(Path(tmp) / "cut.png")
            return rgba, *layer_discover.propose(Path(tmp) / "cut.png", finds=[find("car", grow(body)), find("wheel", grow(wheel)), *finds], depth=depth)

    def test_empty_canvas_has_no_owner_and_paint_has_one(self):
        rgba, rows, tree = self.look(find("water", box(0, 0, W, H), role="scene"), find("sky", box(0, 0, W, 90), role="scene"))
        self.assertEqual({r["name"] for r in rows}, {"car", "wheel"})
        self.assertTrue((np.sum([r["mask"] for r in rows], 0) == (rgba[..., 3] > 0)).all())
        self.assertEqual({d["word"] for d in tree["dropped"] if d["why"] == "empty canvas"}, {"water", "sky"})

    def test_what_the_caller_calls_a_thing_is_told_to_the_painter(self):
        import layer_paint

        _, rows, tree = self.look(dict(find("wall clock", box(130, 90, 170, 125)), source="caller", name="clock_left"))
        parts = {p["name"]: p for p in tree["parts"]}
        mine = [r["name"] for r in rows if r["word"] == "wall clock"]
        self.assertEqual([layer_paint.word_of(n, parts) for n in (*mine, "car")], ["wall clock", "car"])
        self.assertNotIn("word", parts["car"])            # a word of the finder's own list is only its name

    def test_the_stack_gives_the_cutout_back(self):
        rgba, rows, tree = self.look()
        import layer_cleanup
        layers, _ = layer_build.assemble(rgba, rows, tree=tree)
        self.assertTrue(layer_cleanup.rest_error(layers, rgba)["ok"])

    def test_an_unfound_cutout_is_one_unnamed_thing(self):
        import layer_own
        empty = ~box(100, 80, 220, 140)
        rgb = np.full((H, W, 3), 255, np.uint8)
        rgb[~empty] = 90
        rows, _, _ = layer_own.settle(rgb, [], np.zeros((H, W), np.float32), empty)
        self.assertEqual(len(rows), 1)
        self.assertTrue((rows[0]["mask"] == ~empty).all())

    def test_the_search_window_and_the_backdrop_fit_the_paint(self):
        from PIL import Image

        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[100:140, 200:260] = 255
        picture, empty, view = layer_discover._cutout(Image.fromarray(rgba, "RGBA"))
        self.assertEqual(view, (196, 96, 264, 144))
        self.assertLess(np.asarray(picture)[0, 0, 0], 10)       # white paint on white would vanish
        self.assertEqual(np.count_nonzero(~empty), 40*60)
        back = layer_discover._laid_back([{"mask": np.ones((48, 68), np.float32), "at": (0, 0, 10, 10)}], view, (H, W))[0]
        self.assertEqual((back["mask"].sum(), back["at"]), (48*68, (196, 96, 206, 106)))
        with self.assertRaisesRegex(ValueError, "empty"):
            layer_discover._cutout(Image.new("RGBA", (9, 9)))


class LargeFinds(unittest.TestCase):
    def test_a_find_of_nearly_all_is_the_ground_of_the_rest_and_not_lost(self):
        rgb, depth = canvas()
        post = box(140, 60, 160, 200)
        paint(rgb, depth, post, (90, 50, 30), .8)
        for source in ("prompt", "caller"):
            rows, _, told = layer_own.settle(finish(rgb), [find("post", post), find("hall", box(2, 2, W-2, H-2), source=source)], depth)
            held = {r["word"]: r for r in rows}
            self.assertEqual((held["hall"]["role"], held["post"]["area"]), ("scene", int(post.sum())))
            self.assertNotIn("hall", [t["word"] for t in told])


class Requests(unittest.TestCase):
    """Entries of the caller's with one word and different boxes, places or names stay as many things."""
    LEFT, RIGHT = box(40, 90, 80, 170), box(220, 90, 260, 170)

    def settled(self, entries, masks=None):
        rgb, depth = canvas()
        masks = masks or [self.LEFT, self.RIGHT]
        for m in masks:
            paint(rgb, depth, m, (200, 170, 60), .15)                     # no nearer than the wall that fills the way between them
        word = layer_discover.asked(entries, only=True)[0]
        wall = find("wall", ~np.any(masks, axis=0), role="scene")
        depth[wall["mask"] > .5] = .15
        rows, _, told = layer_own.settle(finish(rgb), [wall, *({**word, "mask": m.astype(np.float32), "score": .9} for m in masks)], depth)
        return {r["name"]: r["box"][0] for r in rows if r["word"] != "wall"}, told, rows

    def test_two_lamps_stay_two_and_each_name_goes_to_its_own(self):
        at = lambda m: layer_own.box(m)
        by_box = [{"say": "lamp", "name": "reading_lamp", "at": at(self.RIGHT)}, {"say": "lamp", "name": "hall_lamp", "at": at(self.LEFT)}]
        by_place = [{"say": "lamp", "name": "reading_lamp", "place": "right"}, {"say": "lamp", "name": "hall_lamp", "place": "left"}]
        for entries in (by_box, by_place):
            self.assertEqual(self.settled(entries)[0], {"hall_lamp": 40, "reading_lamp": 220})

    def test_a_name_for_one_place_goes_nowhere_else(self):
        for entry in ({"say": "lamp", "name": "hall_lamp", "place": "left"}, {"say": "lamp", "name": "hall_lamp", "at": layer_own.box(self.LEFT)}):
            self.assertEqual(self.settled([entry])[0], {"hall_lamp": 40, "lamp": 220})

    def test_with_only_a_word_asked_at_one_place_is_one_thing(self):
        spots = [self.LEFT, self.RIGHT, box(130, 20, 150, 50)]
        def kept(entries):
            word = layer_discover.asked(entries, only=True)[0]
            finds = [{**word, "mask": m.astype(np.float32), "score": s} for m, s in zip(spots, (.5, .9, .8))]
            return [k for k, f in enumerate(finds) if any(f is g for g in layer_own.placed_only(finds, (H, W)))]
        left, right = ({"say": "lamp", "at": layer_own.box(m)} for m in spots[:2])
        self.assertEqual([kept([left]), kept([left, right]), kept([{"say": "lamp", "place": "left"}])], [[0], [0, 1], [0]])
        self.assertEqual([kept(["lamp"]), kept([left, "lamp"])], [[0, 1, 2], [0, 1, 2]])     # asked for everywhere too
        self.assertEqual(kept([{"say": "lamp", "at": [200, 200, 210, 210]}]), [])

    def test_left_and_right_hold_where_both_stand_on_one_side(self):
        entries = [{"say": "lamp", "name": "a", "place": "left"}, {"say": "lamp", "name": "b", "place": "right"}]
        self.assertEqual(self.settled(entries, [box(20, 90, 50, 170), box(90, 90, 120, 170)])[0], {"a": 20, "b": 90})

    def test_a_place_with_nothing_there_is_said(self):
        named, told, _ = self.settled([{"say": "lamp", "name": "low_lamp", "at": [100, 200, 160, 230]}])
        self.assertEqual((named, [t["why"] for t in told if t["word"] == "lamp"]), ({"lamp_1": 40, "lamp_2": 220}, ["nothing found at that place"]))

    def test_two_names_without_a_place_name_one_each(self):
        self.assertEqual(set(self.settled([{"say": "lamp", "name": "a"}, {"say": "lamp", "name": "b"}])[0]), {"a", "b"})

    def test_one_word_is_searched_once_and_each_request_answered(self):
        entries = [{"say": "lamp", "name": "a", "place": "left"}, {"say": "Lamp", "name": "b", "at": [100, 200, 160, 230]}, "lamp"]
        self.assertEqual(len(layer_discover.asked(entries, only=True)), 1)
        _, told, rows = self.settled(entries)
        self.assertEqual([(w.get("name"), w["rows"], w.get("why")) for w in layer_discover._answers(entries, rows, told)],
                         [("a", ["a"], None), ("b", [], "nothing found at that place"), (None, ["lamp"], None)])

    def test_things_that_fit_a_phrase_equally_well_all_keep_it(self):
        spots = [box(20+70*k, 140, 60+70*k, 190).astype(np.float32) for k in range(3)]
        for scores, place, kept in (((.84, .83, .82), None, 3), ((.9, .6, .5), None, 1), ((.84, .83, .82), "left", 1)):
            finds = [dict(word="wooden basket", source="caller", score=s, mask=m, place=place) for s, m in zip(scores, spots)]
            finds += [dict(word="barrel", source="vocabulary", score=.8, mask=m) for m in spots]
            rows = layer_own.gather(finds, (H, W))[0]
            self.assertEqual(sum(r["word"] == "wooden basket" for r in rows), kept, (scores, place))


class FlatOrder(unittest.TestCase):
    """Drawn things on one plane: the map says nothing, or a little of the wrong."""

    def front(self, near, far, step):
        rgb, depth = np.full((H, W, 3), 230, np.uint8), np.full((H, W), .3, np.float32)
        far = far & ~near
        rgb[far], rgb[near] = (90, 140, 200), (210, 120, 60)
        depth[far] += step
        rows = [dict(name=n, mask=m, role=None, parent=None, depth=[.3, .3]) for n, m in (("near", near), ("far", far))]
        found = layer_order.resolve(rgb, rows, {"parts": []}, depth)[1]["orders"]
        self.assertEqual(len({o["front"] for o in found}), 1)
        return found[0]

    def test_the_outline_that_runs_on_is_in_front_without_any_depth(self):
        import cv2 as cv

        disk = cv.circle(np.zeros((H, W), np.uint8), (120, 110), 55, 1, -1) > 0
        for near, far in ((disk, box(130, 80, 280, 130)), (box(60, 90, 260, 120), box(130, 30, 180, 200)), (box(40, 60, 160, 180), disk)):
            self.assertEqual(self.front(near, far, 0)["front"], "near")

    def test_the_outline_outweighs_a_small_false_step(self):
        order = self.front(box(60, 90, 160, 200), box(120, 40, 260, 150), .06)
        self.assertEqual((order["front"], order["by"]), ("near", "outline against depth"))
        self.assertLess(order["sure"], .99)

    def test_a_large_step_outweighs_the_outline(self):
        self.assertEqual(self.front(box(60, 90, 160, 200), box(120, 40, 260, 150), .4)["front"], "far")


class Ownership(unittest.TestCase):
    def names(self, rows):
        return sorted(r["name"] for r in rows)

    def test_large_window_growth_matches_opencv_ellipse(self):
        import cv2 as cv

        mask = box(0, 3, 5, 15) | box(150, 70, 156, 127) | box(317, 230, 320, 240)
        for radius in (24, 39, 105):
            with self.subTest(radius=radius):
                size = 2 * radius + 1
                ellipse = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
                expected = cv.dilate(mask.astype(np.uint8), ellipse) > 0
                np.testing.assert_array_equal(layer_own.grow(mask, radius), expected)

    def test_rock_behind_blades_is_one_rock(self):
        rgb, depth = canvas()
        rock = box(60, 100, 260, 180)
        paint(rgb, depth, rock, (120, 115, 110), .5)
        blades = np.any([box(x, 90, x + 12, 200) for x in (90, 130, 170, 210)], axis=0)
        paint(rgb, depth, blades, (40, 120, 30), .8)
        seen = rock & ~blades
        pieces = [find("rock", p, .8) for p in layer_own.apart(seen)]
        self.assertEqual(len(pieces), 5)
        rows, _, _ = layer_own.settle(finish(rgb), surfaces() + pieces + [find("grass", blades)], depth)
        self.assertEqual([n for n in self.names(rows) if n.startswith("rock")], ["rock"])

    def test_two_trees_under_one_word_come_apart(self):
        rgb, depth = canvas()
        trees = box(30, 40, 80, 160) | box(220, 40, 280, 160)
        paint(rgb, depth, trees, (60, 100, 40), .6)
        rows, _, _ = layer_own.settle(finish(rgb), surfaces() + [find("tree", trees)], depth)
        self.assertEqual([n for n in self.names(rows) if "tree" in n], ["tree_1", "tree_2"])

    def test_gathering_word_goes_and_the_carrier_stays(self):
        rgb, depth = canvas()
        one, two = box(100, 90, 140, 130), box(140, 90, 180, 130)
        paint(rgb, depth, one, (170, 120, 70), .6), paint(rgb, depth, two, (90, 60, 40), .6)
        bowl, apple = box(200, 130, 280, 200), box(220, 140, 250, 170)
        paint(rgb, depth, bowl, (230, 230, 230), .6), paint(rgb, depth, apple, (200, 40, 40), .7)
        rows, _, told = layer_own.settle(finish(rgb), surfaces() + [find("crate", one), find("crate", two), find("cargo", one | two),
                                                                     find("bowl", bowl), find("apple", apple)], depth)
        self.assertEqual(self.names(rows), ["apple", "bowl", "crate_1", "crate_2", "ground", "sky"])
        self.assertEqual({r["name"]: r["parent"] for r in rows}["apple"], "bowl")
        self.assertIn("cargo", [t["word"] for t in told])

    def test_overlapping_inner_masks_do_not_fill_the_whole(self):
        coat = box(70, 40, 170, 140)
        first, second = box(75, 45, 145, 115), box(95, 65, 165, 135)
        rows, _ = layer_own.gather([find("coat", coat), find("front", first), find("lapel", second)], coat.shape)
        self.assertEqual({r["word"] for r in rows}, {"coat", "front", "lapel"})

    def test_without_a_find_or_calm_seed_every_pixel_still_has_an_owner(self):
        from PIL import Image
        import layer_tree

        for width, height in ((2, 1), (2, 2), (160, 100)):
            with self.subTest(size=(width, height)), tempfile.TemporaryDirectory() as tmp:
                rgb = np.full((height, width, 4), 200, np.uint8)
                rgb[:, ::2, 3] = 0
                # Irregular depths prevent a calm interior.
                depth = np.random.default_rng(1).random((height, width), dtype=np.float32)
                picture = Path(tmp) / "picture.png"
                Image.fromarray(rgb).save(picture)
                rows, tree = layer_discover.propose(picture, finds=[], depth=depth)
                np.testing.assert_array_equal(np.sum([r["mask"] for r in rows], axis=0), rgb[..., 3] > 0)
                self.assertEqual(layer_tree.problems(tree), [])

    def test_every_pixel_has_one_owner_and_unnamed_things_are_asked_about(self):
        rgb, depth = canvas()
        thing = box(120, 60, 200, 170)
        paint(rgb, depth, thing, (200, 60, 160), .8)
        rows, _, _ = layer_own.settle(finish(rgb), [find("sky", box(0, 0, W, 120) & ~thing, role="scene"), find("ground", box(0, 120, W, H) & ~thing, role="scene")], depth)
        self.assertTrue((np.sum([r["mask"] for r in rows], axis=0) == 1).all())
        found = next(r for r in rows if r["source"] == "unnamed")
        self.assertGreater((found["mask"] & thing).sum() / thing.sum(), .9)

    def test_gaps_of_a_lattice_show_what_is_behind_but_a_mark_on_it_stays(self):
        rgb, depth = canvas()
        sail, gaps = box(100, 20, 220, 100), np.any([box(x, 30, x + 14, 90) for x in (110, 140, 170)], axis=0)
        sky = rgb.copy()
        paint(rgb, depth, sail, (120, 80, 40), .7)
        rgb[gaps], depth[gaps] = sky[gaps], .05
        mark = box(195, 40, 209, 80)
        rgb[mark] = sky[mark]                               # sky blue paint: the depth map stays with the sail
        rows, _, _ = layer_own.settle(finish(rgb), surfaces() + [find("sail", sail)], depth)
        got = {r["name"]: r["mask"] for r in rows}
        self.assertGreater((got["sky"] & gaps).sum(), .9*gaps.sum())
        self.assertGreater((got["sail"] & mark).sum(), .9*mark.sum())

    def test_what_hangs_on_a_wall_is_not_joined_across_it(self):
        rgb, depth = canvas()
        depth[:] = .3
        frame, ledge = box(60, 60, 120, 110), box(60, 20, 260, 34)
        paint(rgb, depth, frame, (240, 240, 235), .315), paint(rgb, depth, ledge, (240, 240, 235), .315)
        rows, _, _ = layer_own.settle(finish(rgb), [find("wall", box(0, 0, W, 120), role="scene"), find("ground", box(0, 120, W, H), role="scene"),
                                                    find("frame", frame)], depth)
        got = {r["name"]: r["mask"] for r in rows}
        self.assertFalse((got["frame"] & ledge).any())

    def test_two_phrases_for_two_bags_name_one_each(self):
        rgb, depth = canvas()
        one, two = box(60, 130, 110, 190), box(200, 130, 250, 190)
        paint(rgb, depth, one, (120, 70, 30), .6), paint(rgb, depth, two, (130, 80, 40), .6)
        rows, _, _ = layer_own.settle(finish(rgb), surfaces() + [find("shoulder bag", one, .8, "caller"), find("shoulder bag", two, .6, "caller"),
                                                                 find("travel bag", one, .85, "caller"), find("travel bag", two, .95, "caller")], depth)
        got = {r["name"]: r["box"][0] for r in rows}
        self.assertEqual((got["shoulder_bag"], got["travel_bag"]), (60, 200))

    def test_drawing_on_a_thing_is_no_thing_unless_the_caller_says_so(self):
        rgb, depth = canvas()
        van, sign = box(80, 80, 240, 180), box(130, 100, 180, 140)
        paint(rgb, depth, van, (180, 40, 40), .7), paint(rgb, depth, sign, (250, 250, 250), .7)
        for source, there in (("vocabulary", False), ("caller", True)):
            rows, _, _ = layer_own.settle(finish(rgb), surfaces() + [find("van", van), find("sign", sign, source=source)], depth)
            self.assertEqual("sign" in self.names(rows), there)


class Halves(unittest.TestCase):
    def test_a_thing_is_cut_in_two_beside_one_that_starts_alike(self):
        """Rows hold arrays, so they are told apart by what they are and never compared."""
        rgb, depth = canvas()
        rows = [dict(word="unnamed", mask=m, name=n, depth=[.2, .3]) for n, m in (("one", box(0, 0, 40, 40)), ("two", box(100, 100, 200, 140)))]
        zones = [dict(at=(x, 100, x+20, 140), zone=np.ones((40, 20), bool), front="", behind="") for x in (100, 180)]
        with unittest.mock.patch.object(layer_order, "_meetings", return_value=[]):
            out, _ = layer_order._divide(finish(rgb), rows, [], depth, "two", zones[:1], zones[1:])
        self.assertEqual([r["name"] for r in out][0], "one")
        self.assertEqual(len(out), 3)


class OrderIndependence(unittest.TestCase):
    def test_disjoint_owners_and_no_unowned_pixels_need_no_colour_workspace(self):
        rgb, depth = canvas()
        first, second = box(0, 0, W//2, H), box(W//2, 0, W, H)
        rows, _ = layer_own.gather([find("first", first), find("second", second)], (H, W))
        with unittest.mock.patch("layer_own.to_lab", side_effect=AssertionError("unneeded Lab workspace")):
            owner = layer_own.partition(finish(rgb), rows, depth)
            out, settled = layer_own.unnamed(finish(rgb), rows, owner, depth)
        self.assertEqual(len(out), 2)
        np.testing.assert_array_equal(owner, settled)

    def test_equal_area_intersections_do_not_follow_find_order(self):
        rgb, depth = canvas()
        first = box(20, 20, 120, 120)
        second = box(25, 20, 125, 120)
        rows, _ = layer_own.gather([find("near_a", first, .9), find("near_b", second, .9)], (H, W))
        # Gather merges near-identical finds. Compare the candidates independently at partition.
        if len(rows) == 1:
            rows = [layer_own.gather([find(n, m, .9)], (H, W))[0][0]
                    for n, m in (("near_a", first), ("near_b", second))]
        forward = layer_own.partition(finish(rgb), rows, depth)
        backward = layer_own.partition(finish(rgb), rows[::-1], depth)
        np.testing.assert_array_equal(forward[first & second], 1-backward[first & second])
        self.assertTrue((forward[first | second] >= 0).all())

    def test_reveal_with_no_remaining_rows_accounts_for_every_pixel(self):
        rgb, depth = canvas()
        hole = box(30, 35, 260, 190)
        extending = box(5, 30, 60, 75)
        new = box(80, 80, 125, 130)
        rows = layer_build.owners(finish(rgb), finish(rgb), hole, [], depth=depth,
                                  finds=[find("object", extending), find("flower", new)])
        by_name = {r["word"]: r for r in rows}
        self.assertIn("flower", by_name)
        np.testing.assert_array_equal(by_name["flower"]["mask"], new)
        np.testing.assert_array_equal(sum(r["mask"].astype(int) for r in rows), 1)

    def test_flat_depth_order_uses_the_same_guess_when_finds_are_reversed(self):
        rgb, depth = canvas()
        rgb[...] = (60, 60, 60)
        depth[...] = .5
        first, second = box(20, 20, 100, 100), box(100, 20, 180, 100)
        rows = Order().rows(rgb, depth, left=first, right=second)
        direct = layer_order._meetings(finish(rgb), rows, depth)
        reverse = layer_order._meetings(finish(rgb), rows[::-1], depth)
        self.assertTrue(direct)
        for meeting in direct:
            x0, y0, x1, y1 = meeting["at"]
            self.assertEqual(meeting["zone"].shape, (y1-y0, x1-x0))
        self.assertEqual([(m["front"], m["sure"]) for m in direct], [(m["front"], m["sure"]) for m in reverse])

    def test_dividing_a_layer_preserves_preexisting_stratum_names(self):
        rgb, depth = canvas()
        strip = box(20, 20, 160, 50)
        front = box(90, 20, 160, 50)
        existing = box(20, 100, 160, 130)
        rows = Order().rows(rgb, depth, strip=strip, strip_front=existing)
        contact = {"at": [90, 20, 160, 50], "zone": np.ones((30, 70), bool)}
        with unittest.mock.patch.object(layer_order, "_side_of", return_value=front), \
             unittest.mock.patch.object(layer_order, "_meetings", return_value=[]):
            divided, _ = layer_order._divide(finish(rgb), rows, [], depth, "strip", [contact], [contact])
        self.assertEqual(len({r["name"] for r in divided}), len(divided))
        np.testing.assert_array_equal(sum(r["mask"].astype(int) for r in divided), strip | existing)

    def test_whole_outlines_cannot_be_each_others_carrier(self):
        outline = box(20, 20, 100, 100)
        left, right = box(20, 20, 60, 100), box(60, 20, 100, 100)
        rows = [{"name": name, "whole": outline, "mask": mask, "role": "object", "area": int(mask.sum())}
                for name, mask in (("left", left), ("right", right))]
        layer_own.carriers(rows)
        self.assertEqual([r["parent"] for r in rows], [None, None])


class Order(unittest.TestCase):
    def rows(self, rgb, depth, **masks):
        return [{"name": n, "mask": m, "role": "scene" if n in ("sky", "ground") else "object", "parent": None, "area": int(m.sum()),
                 "depth": [round(float(np.percentile(depth[m], q)), 3) for q in (10, 90)]} for n, m in masks.items()]

    def test_scene_border_contradicted_by_whole_depth_is_not_firm(self):
        front, sure, _ = layer_order._decide("wall", "post", {}, (.08, -.12), ["wall"], None)
        self.assertEqual(front, "post")
        self.assertNotEqual(sure, "sure")
        self.assertEqual(layer_order._decide("wall", "post", {}, (.08, .12), ["wall"], None)[1], "sure")

    def test_floor_is_never_divided_and_things_stand_on_it(self):
        rgb, depth = canvas()
        post = box(140, 60, 170, 200)
        paint(rgb, depth, post, (90, 60, 30), .45)
        rows, tree = layer_order.resolve(finish(rgb), self.rows(rgb, depth, sky=box(0, 0, W, 120) & ~post, ground=box(0, 120, W, H) & ~post, post=post), {}, depth)
        self.assertEqual([r["name"] for r in rows][-1], "post")
        self.assertEqual(len(rows), 3)
        self.assertEqual(layer_build.first(rows, tree), ["post"])

    def surface_of(self, things, depth, name):
        rows, left = [], np.ones((H, W), bool)
        for n, mask, role in reversed(things):
            rows.append({"name": n, "mask": mask & left, "role": role})
            left &= ~mask
        layer_own.surfaces(rows, depth)
        return {r["name"]: r["role"] for r in rows}[name]

    def test_ground_is_known_by_its_form_under_any_word(self):
        rgb, depth = canvas()
        crate, rug = box(200, 150, 250, 200), box(40, 170, 150, 230)
        depth[crate] = .7
        things = [("sky", box(0, 0, W, 120), "scene"), ("zorb", box(0, 120, W, H), None), ("crate", crate, "scene"), ("rug", rug, None)]
        self.assertEqual(self.surface_of(things, depth, "zorb"), "scene")
        self.assertIsNone(self.surface_of(things, depth, "rug"))        # as flat as its floor: only a word could tell

    def test_a_bent_thing_is_no_ground_though_its_word_says_so(self):
        rgb, depth = canvas()
        y, x = np.mgrid[:H, :W]
        ball = (x-160)**2+(y-150)**2 < 40**2
        depth[ball] = (.5+.4*np.sqrt(np.clip(1-((x-160)**2+(y-150)**2)/40**2, 0, 1)))[ball]
        things = [("sky", box(0, 0, W, 120), "scene"), ("ground", box(0, 120, W, H), "scene"), ("floor", ball, "scene")]
        self.assertEqual(self.surface_of(things, depth, "floor"), "object")

    def test_two_stones_in_one_plane_are_no_ground(self):
        rgb, depth = canvas()
        one, two = box(0, 150, 60, 180), box(180, 205, 260, H)
        depth[one], depth[two] = .3, .75
        things = [("sky", box(0, 0, W, 120), "scene"), ("ground", box(0, 120, W, H), "scene"), ("stones", one | two, None)]
        self.assertIsNone(self.surface_of(things, depth, "stones"))

    def test_open_places_follow_the_firm_ones_of_their_pair(self):
        def place(front, behind, sure, by, size):
            return {"front": front, "behind": behind, "sure": sure, "by": by, "size": size}

        clear = [place("tree", "tower", "sure", "depth", 90), place("tower", "tree", "likely", "marks", 20)]
        layer_order._agree(clear)
        self.assertEqual([m["front"] for m in clear], ["tree", "tree"])
        both = [place("scarf", "post", "sure", "depth", 50), place("post", "scarf", "sure", "depth", 50), place("post", "scarf", "likely", "marks", 20)]
        layer_order._agree(both)
        self.assertEqual([m["front"] for m in both], ["scarf", "post", "post"])

    def test_scarf_round_a_post_is_divided(self):
        rgb, depth = canvas()
        post = box(130, 20, 190, 220)
        front, back = box(100, 60, 220, 90), box(60, 140, 260, 170)
        link = box(60, 60, 100, 170)
        paint(rgb, depth, link | back, (200, 30, 30), .3), paint(rgb, depth, post, (90, 60, 30), .6), paint(rgb, depth, front, (200, 30, 30), .9)
        scarf = (front | link | back) & ~(post & ~front)
        post = post & ~front
        rest = ~(scarf | post)
        rows, tree = layer_order.resolve(finish(rgb), self.rows(rgb, depth, sky=box(0, 0, W, 120) & rest, ground=box(0, 120, W, H) & rest,
                                                                post=post, scarf=scarf), {}, depth)
        names = [r["name"] for r in rows]
        self.assertLess(names.index("scarf_back"), names.index("post"))
        self.assertLess(names.index("post"), names.index("scarf_front"))
        self.assertIn("scarf", [p["name"] for p in tree["parts"]])
        for o in tree["orders"]:
            self.assertTrue(o["at"][0] < o["at"][2] and o["at"][1] < o["at"][3])

    def test_a_given_stratum_decides_and_does_not_stop_a_division(self):
        rgb, depth = canvas()
        crate, box_ = box(100, 60, 170, 200), box(170, 60, 240, 200)
        paint(rgb, depth, crate, (90, 60, 30), .5), paint(rgb, depth, box_, (60, 90, 40), .8)
        def fronts(crate_says, box_says, source):
            rows = self.rows(rgb, depth, crate=crate, box=box_)
            for r, said in zip(rows, (crate_says, box_says)):
                r.update(source=source, **({"stratum": said} if said else {}))
            _, tree = layer_order.resolve(finish(rgb), rows, {}, depth)
            return {o["front"] for o in tree["orders"]}, len(tree["questions"])
        self.assertEqual(fronts(None, None, "caller"), ({"box"}, 0))
        self.assertEqual(fronts("front", "back", "caller"), ({"crate"}, 0))
        self.assertEqual(fronts("front", "back", "vision"), ({"box"}, 0))       # a model does not overrule what is measured
        self.assertEqual(fronts("front", "none", "caller"), ({"box"}, 0))
        depth[crate | box_] = .5
        self.assertEqual(fronts(None, None, "vision")[1], 0)  # a shared edge with no overlap needs no answer
        for name, said in (("crate", ("front", None)), ("box", ("back", "none")), ("box", (None, "front"))):
            self.assertEqual(fronts(*said, "vision"), ({name}, 0))

    def test_a_scarf_is_divided_whatever_stratum_it_was_given(self):
        for said in ("none", "front", "back"):
            rgb, depth = canvas()
            post, front, back, link = box(130, 20, 190, 220), box(100, 60, 220, 90), box(60, 140, 260, 170), box(60, 60, 100, 170)
            paint(rgb, depth, link | back, (200, 30, 30), .3), paint(rgb, depth, post, (90, 60, 30), .6), paint(rgb, depth, front, (200, 30, 30), .9)
            rows = self.rows(rgb, depth, post=post & ~front, scarf=(front | link | back) & ~(post & ~front))
            rows[1].update(stratum=said, source="caller")
            names = [r["name"] for r in layer_order.resolve(finish(rgb), rows, {}, depth)[0]]
            self.assertEqual(names, ["scarf_back", "post", "scarf_front"], said)

    def test_a_measured_stratum_is_not_taken_for_a_given_one_in_the_next_round(self):
        rgb, depth = canvas()
        crate, crumb = box(100, 60, 170, 200), box(170, 60, 240, 200)
        paint(rgb, depth, crate, (90, 60, 30), .5), paint(rgb, depth, crumb, (60, 90, 40), .8)
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "picture.png"
            Image.fromarray(finish(rgb)).save(source)
            for given in (None, "back"):
                finds = [*surfaces(), find("crate", crate, source="caller"), {**find("crumb", crumb, source="caller"), **({"stratum": given} if given else {})}]
                rows, tree = layer_discover.propose(source, words=["crate", "crumb"], finds=finds, depth=depth)
                dest = Path(tmp) / f"find_{given}"
                layer_discover.save_elements(rows, dest, size=(W, H))
                (dest / "tree.json").write_text(json.dumps(tree), encoding="utf-8")
                again = {r["name"]: r.get("stratum") for r in layer_discover.proposed(dest / "elements.json")[0]}
                self.assertEqual((next(r for r in rows if r["name"] == "crumb")["stratum"], again["crumb"], again["crate"]),
                                 (given or "front", given, None))

    def test_a_faint_word_does_not_say_what_a_thing_is(self):
        mill = box(60, 40, 160, 220).astype(np.float32)
        for score, role in ((.31, None), (.8, "character")):
            rows, _ = layer_own.gather([dict(word="windmill", source="caller", role=None, score=.96, mask=mill),
                                        dict(word="animal", source="vocabulary", role="character", score=score, mask=mill)], (H, W))
            self.assertEqual([r["role"] for r in rows], [role])

    def test_a_place_against_the_things_as_a_whole_is_a_guess(self):
        rgb, depth = canvas()
        tower, tree = box(60, 40, 160, 220), box(160, 40, 260, 220)
        paint(rgb, depth, tower, (90, 60, 30), .4), paint(rgb, depth, tree, (30, 120, 40), .7)
        depth[tree & box(150, 0, 200, H)] = .1              # leaves before the sky
        rows = self.rows(rgb, depth, tower=tower, tree=tree)
        found, = layer_order._meetings(finish(rgb), rows, depth)
        self.assertEqual((found["front"], found["sure"], found["by"]), ("tower", "guess", "depth against the whole"))
        depth[tree] = .1
        found, = layer_order._meetings(finish(rgb), rows, depth)
        self.assertEqual((found["front"], found["sure"]), ("tower", "sure"))

    def test_sky_lies_behind_far_mountains_though_the_map_is_flat(self):
        rgb, depth = canvas()
        rise = np.arange(H)[:, None] > 110 - 60*np.abs(np.sin(np.arange(W)/50))[None]
        hill = rise & box(0, 0, W, 120)
        rgb[hill], depth[:] = (90, 110, 140), 0
        rows = self.rows(rgb, depth, sky=box(0, 0, W, 120) & ~hill, mountain=hill)
        for r in rows:
            r["role"] = "scene"
        rows, tree = layer_order.resolve(finish(rgb), rows, {}, depth)
        self.assertEqual([r["name"] for r in rows], ["sky", "mountain"])

    def test_two_things_in_one_row_are_not_halves_of_one(self):
        rgb, depth = canvas()
        post, near, far = box(140, 40, 180, 220), box(110, 60, 210, 80), box(110, 170, 210, 190)
        paint(rgb, depth, far, (40, 90, 40), .2), paint(rgb, depth, post, (90, 60, 30), .5), paint(rgb, depth, near, (40, 90, 40), .8)
        bush = (far & ~post) | near
        rows, tree = layer_order.resolve(finish(rgb), self.rows(rgb, depth, ground=~(post | bush), post=post & ~near, bush=bush), {}, depth)
        self.assertEqual(sorted(r["name"] for r in rows), ["bush", "bush_2", "ground", "post"])
        self.assertFalse([r for r in rows if r.get("stratum")])
        self.assertEqual([q["about"] for q in tree["questions"] if q["why"] == "one or two"], [["bush", "bush_2"]])

    def test_cup_lies_on_its_table_though_the_map_is_flat(self):
        rgb, depth = canvas()
        table, cup = box(60, 60, 260, 180), box(140, 60, 170, 90)
        self.assertEqual(layer_order._held(table & ~cup, cup), 1)
        self.assertEqual(layer_order._held(cup, table & ~cup), 0)
        self.assertIsNone(layer_order._held(box(0, 0, 100, 100), box(100, 0, 200, 100)))

    def test_what_a_thing_carries_leaves_with_it(self):
        rows = [{"name": n, "role": r, "parent": p, "mask": box(0, 0, 2, 2)} for n, r, p in
                (("floor", "scene", None), ("table", "object", None), ("cup", "object", "table"), ("chair", "object", None))]
        tree = {"orders": [{"front": "table", "behind": "chair"}, {"front": "cup", "behind": "table"}, {"front": "chair", "behind": "floor"}]}
        self.assertEqual(layer_build.first(rows, tree), ["table", "cup"])
        self.assertEqual(layer_build.first(rows[:1], tree), ["floor"])


class NewPaint(unittest.TestCase):
    def test_hole_goes_to_what_runs_on_and_new_things_are_named(self):
        rgb, depth = canvas()
        hole = box(100, 60, 220, 200)
        dog = box(140, 130, 180, 180)
        paint(rgb, depth, dog, (90, 50, 20), .6)
        rows = [{"name": "sky", "role": "scene", "mask": box(0, 0, W, 120) & ~hole}, {"name": "ground", "role": "scene", "mask": box(0, 120, W, H) & ~hole}]
        out = {r["name"]: r for r in layer_build.owners(finish(rgb), finish(rgb), hole, rows, depth=depth, finds=[find("dog", dog)])}
        self.assertEqual(sorted(out), ["dog", "ground", "sky"])
        self.assertTrue((np.sum([r["mask"] for r in out.values()], axis=0) == 1).all())
        self.assertGreater((out["sky"]["mask"] & box(100, 60, 220, 118)).sum() / box(100, 60, 220, 118).sum(), .97)
        self.assertGreater(out["dog"]["made"].sum(), .9 * dog.sum())


class Thrown(unittest.TestCase):
    def pictures(self):
        rgb, _ = canvas()
        rgb[120:] += 12 * np.sin(np.arange(W) / 5)[None, :, None]
        after = rgb.copy()
        thing = box(130, 60, 180, 140)
        rgb[thing] = (200, 80, 40)
        rgb[box(140, 70, 165, 95)] = (240, 230, 90)
        return rgb, after, thing

    def test_shadow_keeps_its_strength_and_a_foreign_thing_does_not_count(self):
        rgb, after, thing = self.pictures()
        cast = box(180, 125, 260, 150)
        rgb[cast] *= .7
        rgb[box(100, 10, 120, 30)] = (255, 255, 255)
        shadow, reflection, rest = layer_shadow.by_difference(finish(rgb), finish(after), thing)
        self.assertGreater((shadow[cast] > .1).mean(), .85)
        self.assertEqual((reflection > 0).sum(), 0)
        self.assertGreater(rest[box(102, 12, 118, 28)].mean(), .9)

    def test_mirror_image_is_a_reflection(self):
        rgb, after, thing = self.pictures()
        rgb[140:220, 130:180] = .4 * rgb[140:220, 130:180] + .6 * rgb[60:140, 130:180][::-1]
        shadow, reflection, _ = layer_shadow.by_difference(finish(rgb), finish(after), thing)
        self.assertGreater((reflection[box(133, 145, 177, 215)] > .1).mean(), .8)


class Proposal(unittest.TestCase):
    def test_words_are_asked_once_and_the_callers_first(self):
        rows = layer_discover.asked(["Lamp", {"say": "tall oak", "name": "oak"}], ["lamp", "kite"], "a kite over a barn")
        words = [r["word"] for r in rows]
        self.assertEqual(words[:2], ["lamp", "tall oak"])
        self.assertEqual(len(words), len(set(words)))
        self.assertEqual({r["word"]: r["source"] for r in rows}["kite"], "prompt")

    def test_proposal_speaks_in_words_and_keeps_shadows_off_the_ground(self):
        from PIL import Image

        rgb, depth = canvas()
        post, cast = box(140, 60, 170, 200), box(170, 185, 260, 205)
        paint(rgb, depth, post, (90, 60, 30), .8)
        rgb[cast] *= .7
        finds = surfaces() + [{**find("green post", post, source="caller"), "name": "post"}, find("shadow on the ground", cast, role="shadow")]
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(finish(rgb)).save(Path(tmp) / "p.png")
            rows, tree = layer_discover.propose(Path(tmp) / "p.png", finds=finds, depth=depth)
        parts = {p["name"]: p for p in tree["parts"]}
        self.assertEqual(parts["shadow_of_green_post"]["of"], "post")
        self.assertTrue(next(r for r in rows if r["name"] == "ground")["mask"][cast].all())
        self.assertIn("nothing in front of it", parts["post"]["say"])
        self.assertEqual(tree["round"], ["post"])

    def test_the_depth_map_stays_beside_the_tree_and_is_used_again(self):
        from PIL import Image
        import layer_depth
        from capabilities.layerfind import run as layerfind

        rgb, depth = canvas()
        post = box(140, 60, 170, 200)
        paint(rgb, depth, post, (90, 60, 30), .8)
        row = dict(name="post", word="post", say="post", words={"post": 1}, source="caller", role="object", mask=post, whole=post,
                   soft=post.astype(np.float32), area=4200, box=[140, 60, 170, 200], depth=[.8, .8], parent=None)
        given = []
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for n in ("one", "two"):
                (tmp / n).mkdir()
            Image.fromarray(finish(rgb)).save(tmp / "p.png")
            told = lambda *a, **k: (given.append(k["depth"]), ([dict(row)], {"parts": [], "round": [], "questions": [], "words": []}))[1]
            with unittest.mock.patch.object(layer_discover, "propose", side_effect=told):
                with unittest.mock.patch.object(layer_depth, "estimate", return_value=[depth]):
                    first = layerfind._propose({}, tmp / "one", tmp / "p.png")
                with unittest.mock.patch.object(layer_depth, "estimate", side_effect=AssertionError("worked out twice")):
                    layerfind._propose({}, tmp / "two", tmp / "p.png", found=first)
            for n, seen in zip(("one", "two"), given):
                np.testing.assert_allclose(seen, depth, atol=1e-4)
                self.assertEqual(json.loads((tmp / n / "tree.json").read_text())["depth"], "depth.png")
                with Image.open(tmp / n / "depth.png") as im:
                    np.testing.assert_allclose(np.asarray(im)/65535, depth, atol=1e-4)

    def test_publishing_a_proposal_prepares_masks_one_at_a_time(self):
        from PIL import Image
        from capabilities.layerfind import run as layerfind

        rgb, depth = canvas()
        made = []
        soften = layerfind._soft
        save_elements = layer_discover.save_elements

        def soft(row):
            made.append(row["name"])
            return soften(row)

        def save(rows, *args, **kwargs):
            self.assertEqual(made, [])
            return save_elements(rows, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source = dest / "p.png"
            Image.fromarray(finish(rgb)).save(source)
            with (unittest.mock.patch.object(layer_discover, "depth_of", return_value=depth),
                  unittest.mock.patch.object(layer_discover, "look_for", return_value=surfaces()),
                  unittest.mock.patch.object(layerfind, "_soft", side_effect=soft),
                  unittest.mock.patch.object(layer_discover, "save_elements", side_effect=save)):
                result = layerfind._propose({"tiles": False}, dest, source)
            self.assertEqual(len(json.loads(result.read_text())["elements"]), len(made))
            self.assertGreater(len(made), 1)

    def test_role_source_and_note_in_published_proposal(self):
        from PIL import Image
        from capabilities.layerfind import run as layerfind

        rgb, depth = canvas()
        shape = box(140, 60, 170, 160)
        paint(rgb, depth, shape, (180, 40, 40), .8)
        words = [{"say": "painted post", "role": "effect"}]
        caller = {**layer_discover.asked(words)[0], "mask": shape.astype(np.float32), "score": .61}
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source = dest / "p.png"
            Image.fromarray(finish(rgb)).save(source)
            for role in ("character", "shadow"):  # duplicate within solids and across the cast/solid split
                with (unittest.mock.patch.object(layer_discover, "depth_of", return_value=depth),
                      unittest.mock.patch.object(layer_discover, "look_for",
                                                 return_value=[*surfaces(), find("person", shape, .99, role=role), caller])):
                    result = layerfind.run({"input": source, "elements": words}, dest, lambda p: p, None)
                rows, _ = layer_discover.proposed(result)
                self.assertEqual([(r["role"], r["role_source"]) for r in rows if r["name"] == "painted_post"], [("effect", "caller")])
                self.assertFalse(any(r["role"] == role for r in rows))
                report = json.loads((dest / "find.json").read_text())
                self.assertEqual(report["roles"]["painted_post"], {"role": "effect", "source": "caller"})
                note, = layerfind.warnings({}, dest)
                self.assertIn("sky (scene)", note)
                self.assertIn("elements[].role", note)
                self.assertNotIn("painted_post", note)

    def test_profile_duplicate_keeps_the_callers_role(self):
        mask = box(80, 60, 140, 180).astype(np.float32)
        keys = {"s.figure": ("scene", "figure", "figure"), "c.post": ("scene", "post", "effect")}
        doc = {"parts": [dict(name=k, found=True, confidence=s) for k, s in zip(keys, (.99, .61))]}
        rows = layer_discover.assemble(doc, dict.fromkeys(keys, mask), keys, size=(W, H), explicit_roles={"c.post"})
        self.assertEqual([(r["name"], r["role"], r["role_source"]) for r in rows], [("post", "effect", "caller")])

    def test_saved_proposal_keeps_aliases_and_the_callers_part(self):
        from PIL import Image
        from capabilities.layerfind import run as layerfind

        rgb, depth = canvas()
        van = box(80, 80, 240, 180)
        paint(rgb, depth, van, (180, 40, 40), .7)
        part = dict(find("van", van, source="caller"), part="carrier")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source = dest / "p.png"
            Image.fromarray(finish(rgb)).save(source)
            with (unittest.mock.patch.object(layer_discover, "depth_of", return_value=depth),
                  unittest.mock.patch.object(layer_discover, "look_for", return_value=surfaces() + [part, find("car", van, .7)])):
                saved = layerfind._propose({"tiles": False}, dest, source)
            rows, _ = layer_discover.proposed(saved)
            row = next(r for r in rows if r["name"] == "van")
            self.assertEqual(set(row["words"]), {"van", "car"})
            self.assertEqual(row["part"], "carrier")

    def test_apart_rejects_a_saved_proposal_from_a_different_picture(self):
        from PIL import Image
        from capabilities.layerfind import run as layerfind

        rgb, depth = canvas()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, next_dir = root / "first", root / "next"
            first.mkdir()
            next_dir.mkdir()
            original, other = root / "original.png", root / "other.png"
            Image.fromarray(finish(rgb)).save(original)
            Image.fromarray(finish(rgb)[:, ::-1]).save(other)
            with (unittest.mock.patch.object(layer_discover, "depth_of", return_value=depth),
                  unittest.mock.patch.object(layer_discover, "look_for", return_value=surfaces())):
                saved = layerfind._propose({"tiles": False}, first, original)
                with self.assertRaisesRegex(ValueError, "different picture"):
                    layerfind._propose({"apart": {"unknown": []}}, next_dir, other, found=saved)

    def test_within_takes_the_tree_that_lies_beside_the_elements(self):
        from capabilities.layerfind import run as layerfind

        with tempfile.TemporaryDirectory() as tmp:
            tree, elements = Path(tmp) / "tree.json", Path(tmp) / "elements.json"
            with unittest.mock.patch.object(layerfind, "_propose") as propose:
                def went():
                    layerfind.run({"input": "p.png", "within": str(tree), "apart": {"vase": ["net"]}}, tmp, Path, None)
                    return propose.call_args.args[3]
                self.assertEqual(went(), tree)
                elements.write_text("{}")
                self.assertEqual(went(), elements)

    def test_a_cutouts_depth_is_measured_on_its_paint_alone(self):
        from PIL import Image
        import layer_depth

        rgba = np.zeros((100, 200, 4), np.uint8)
        rgba[40:60, 90:130] = (200, 40, 40, 255)
        sizes = []

        def estimate(paths, **_):
            with Image.open(paths[0]) as im:
                sizes.append(im.size)
                return [np.ones(im.size[::-1], np.float32)]

        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(layer_depth, "estimate", side_effect=estimate):
            Image.fromarray(rgba, "RGBA").save(Path(tmp) / "p.png")
            depth = layer_discover.depth_of(Path(tmp) / "p.png")
        self.assertLess(sizes[0][0], 60)
        np.testing.assert_array_equal(depth, rgba[..., 3] > 0)

    def test_a_lump_nobody_named_has_no_parts(self):
        lump, bit = box(20, 20, 120, 120), box(40, 40, 80, 80)
        told = dict(word="knob", why=layer_own.PART, box=[40, 40, 80, 80], score=.9, source="vocabulary", soft=bit.astype(np.float32))
        row = dict(name="thing", role="object", whole=lump, area=10000)
        for source, parts in (("unnamed", {}), ("vocabulary", {"thing"})):
            kept, seen = layer_discover._handed_on([told], [dict(row, source=source)])
            self.assertEqual((set(seen), len(kept)), (set(parts), 1-len(parts)))

    def test_two_piles_get_the_callers_two_names_and_hold_their_books(self):
        from PIL import Image

        rgb, depth = canvas()
        finds, colours = surfaces(), iter(((160, 60, 40), (60, 60, 160), (160, 140, 40), (40, 140, 90)))
        for left, scores in ((30, (.92, .93)), (200, (.86, .91))):
            books = [box(left+1, 141, left+79, 165), box(left+1, 165, left+79, 189)]
            for m in books:
                paint(rgb, depth, m, next(colours), .6)
                finds.append(find("book", m, score=.8))
            for word, name, score in zip(("pile on the desk", "pile on the floor"), ("desk_pile", "floor_pile"), scores):
                finds.append(dict(find(word, box(left, 140, left+80, 190), source="caller", score=score), name=name))
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(finish(rgb)).save(Path(tmp) / "p.png")
            rows, tree = layer_discover.propose(Path(tmp) / "p.png", words=["pile on the desk", "pile on the floor"], finds=finds, depth=depth)
        up = {p["name"]: p.get("of") for p in tree["parts"]}
        self.assertEqual(sorted(up[r["name"]] for r in rows if r["word"] == "book"), ["desk_pile"]*2+["floor_pile"]*2)
        self.assertEqual([w["rows"] for w in tree["words"]], [["desk_pile"], ["floor_pile"]])
        self.assertFalse([r["name"] for r in rows if r["name"] in ("desk_pile", "floor_pile")])         # no rims beside the books

    def test_every_word_of_the_callers_is_answered(self):
        rows = [{"name": "cup", "word": "cup", "words": {"cup": .9, "mug": .8}}]
        lost = [{"word": "books", "why": "others hold all of it", "of": ["book_1", "book_2"]}, {"word": "pin", "why": "too small or unsure"}]
        self.assertEqual(layer_discover.heard(["cup", "mug", "books", "pin", "piano"], rows, lost), [
            {"word": "cup", "rows": ["cup"]}, {"word": "mug", "rows": ["cup"]},
            {"word": "books", "rows": ["book_1", "book_2"], "why": "others hold all of it"},
            {"word": "pin", "rows": [], "why": "too small or unsure"}, {"word": "piano", "rows": [], "why": "nothing found"}])

    def test_a_shadow_nobody_casts_is_said_on_its_ground(self):
        part = {"sky": {"name": "sky"}, "ground": {"name": "ground"}}
        rows = [{"name": "sky", "mask": box(0, 0, W, 120)}, {"name": "ground", "mask": box(0, 120, W, H)}]
        layer_discover._open_shadow(part, rows, [40, 150, 90, 170])
        self.assertEqual([(o["check"], o["at"]) for o in part["ground"]["open"]], [("shadow", [40, 150, 90, 170])])
        self.assertNotIn("open", part["sky"])

    def test_unicode_names_preserved_without_collision(self):
        import layer_tree
        import layerset
        import part_split

        for raw in ("風車", "水車", "дверь", "tür", "café_1", "नदी", "café_1"):
            n_own = layer_own.named(raw)
            n_disc = layer_discover._layer_name(raw, "element")
            n_slug = part_split._slug(raw)
            self.assertEqual(n_own, raw.casefold())
            self.assertEqual(n_disc, raw)
            self.assertEqual(n_slug, raw.casefold())
            self.assertTrue(layerset.valid_layer_name(n_own), n_own)
            self.assertTrue(layer_tree._valid_name(n_own), n_own)
        self.assertEqual(len({layer_own.named(w) for w in ("風車", "水車", "дверь")}), 3)
        for bad in ("_leading", "has space", "has,comma", "a/b", ""):
            self.assertFalse(layerset.valid_layer_name(bad), bad)
            self.assertFalse(layer_tree._valid_name(bad), bad)

    def test_gather_disambiguates_by_score_not_english_place_words(self):
        results = []
        for phrase in ("rock on the left", "Felsen links", "p01"):
            finds = [
                {"word": phrase, "source": "caller", "score": 0.7, "mask": box(10, 10, 50, 50).astype(np.float32)},
                {"word": phrase, "source": "caller", "score": 0.9, "mask": box(200, 10, 240, 50).astype(np.float32)},
                {"word": phrase, "source": "caller", "score": 0.6, "mask": box(100, 10, 140, 50).astype(np.float32)},
            ]
            kept, _ = layer_own.gather(finds, (H, W))
            results.append([c["box"] for c in kept])
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_gather_keeps_the_explicit_target_window(self):
        given = layer_discover.asked([{"say": "the tall rock", "at": [10, 10, 50, 50]}])[0]
        masks = [box(x, 10, x + 40, 50).astype(np.float32) for x in (10, 80, 150)]
        finds = [{**given, "mask": m, "score": score} for m, score in zip(masks, (.7, .8, .9))]
        finds += [{"word": "rock", "source": "vocabulary", "mask": m, "score": .6} for m in masks]
        rows, _ = layer_own.gather(finds, (H, W))
        self.assertEqual([r["box"][0] for r in rows if r["word"] == given["word"]], [10])

    def test_prompt_and_parse_nouns_preserve_non_ascii_letters(self):
        self.assertEqual(layer_discover.prompt_nouns("Windmühle, Holztür, 風車、дверь"),
                         ["windmühle", "holztür", "風車", "дверь"])
        self.assertEqual(layer_discover.parse_nouns("Windmühle, Holztür, 風車, дверь"),
                         ["windmühle", "holztür", "風車", "дверь"])

    def test_shared_grow_and_lab_helpers_are_consistent(self):
        import layer_fill_check
        import layer_leftover
        import part_own
        from checks.colour import srgb_to_lab

        m = np.zeros((16, 16), bool)
        m[7:9, 7:9] = True
        np.testing.assert_array_equal(layer_own.grow(m, 0), m)
        g = layer_own.grow(m, 2)
        self.assertTrue(g[7:9, 7:9].all() and g.sum() > m.sum())
        self.assertIs(part_own._grow, layer_own.grow)
        self.assertIs(layer_leftover._lab, layer_own.to_lab)
        self.assertIs(layer_fill_check._lab, layer_own.to_lab)
        rgb = np.array([[[200, 100, 50], [20, 180, 220]]], dtype=np.uint8)
        np.testing.assert_allclose(layer_own.to_lab(rgb), srgb_to_lab(rgb), atol=0.15)

    def test_fill_rest_uses_all_three_lab_channels_and_depth(self):
        # Two colours with identical quantized (L*2, a+128) but Δb* > 150 must not bleed across the boundary.
        h, w = 128, 128
        xs = np.broadcast_to(np.arange(w)[None, :], (h, w))
        rgb = np.where((xs < 85)[..., None], (190, 0, 0), (55, 55, 255)).astype(np.uint8)
        hole = np.zeros((h, w), bool)
        hole[30:100, 40:95] = True
        owner = np.where(xs < 85, 0, 1).astype(np.int32)
        owner[hole] = -1
        for depth in (np.zeros((h, w), np.float32), np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None].repeat(w, axis=1)):
            out = layer_own.fill_rest(rgb, owner, depth)
            self.assertEqual(int((out[hole & (xs < 84)] != 0).sum()), 0)
            self.assertEqual(int((out[hole & (xs >= 86)] != 1).sum()), 0)
        # Depth-only edge (identical RGB on both sides) still separates cleanly.
        flat_rgb = np.full((h, w, 3), 128, np.uint8)
        step_depth = np.where(xs < 85, 0.2, 0.8).astype(np.float32)
        out_d = layer_own.fill_rest(flat_rgb, owner, step_depth)
        self.assertEqual(int((out_d[hole & (xs < 84)] != 0).sum()), 0)
        self.assertEqual(int((out_d[hole & (xs >= 86)] != 1).sum()), 0)


class NothingVanishes(unittest.TestCase):
    """What the caller named stays, and whatever is dropped or handed on is told with its place and why."""

    def proposal(self, rgb, depth, finds, **more):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(finish(rgb)).save(Path(tmp) / "p.png")
            return layer_discover.propose(Path(tmp) / "p.png", finds=finds, depth=depth, **more)

    def test_a_border_between_blue_and_yellow_of_one_lightness_holds(self):
        for a, b in (((122, 160, 211), (178, 156, 95)), ((200, 120, 120), (110, 155, 110))):
            rgb = np.zeros((90, 200, 3), np.float32)
            rgb[:, :100], rgb[:, 100:] = a, b
            owner = np.full((90, 200), -1, np.int32)
            owner[:, :20], owner[:, 195:] = 0, 1
            got = layer_own.fill_rest(finish(rgb), owner, np.full((90, 200), .5, np.float32))
            self.assertLess(np.count_nonzero(got[:, :100] != 0) + np.count_nonzero(got[:, 100:] != 1), 150)

    def test_a_knob_on_a_flat_drawing_is_a_part_of_its_door(self):
        rgb, _ = canvas()
        depth = np.full((H, W), .5, np.float32)
        door, knob = box(100, 40, 200, 200), box(180, 110, 192, 122)
        rgb[door], rgb[knob] = (120, 70, 30), (230, 190, 60)
        rows, tree = self.proposal(rgb, depth, surfaces() + [find("door", door), find("knob", knob, source="vision")])
        part = {p["name"]: p for p in tree["parts"]}
        self.assertEqual(part["door_knob"]["of"], "door")
        self.assertGreater(np.count_nonzero(next(r for r in rows if r["name"] == "door_knob")["mask"] & knob), 120)

    def test_small_things_the_caller_named_stay(self):
        rgb, depth = canvas()
        key = box(150, 60, 156, 66)
        paint(rgb, depth, key, (40, 40, 40), .6)
        for source, there in (("caller", True), ("vocabulary", False)):
            rows, _, told = layer_own.settle(finish(rgb), surfaces() + [find("key", key, source=source)], depth)
            self.assertEqual("key" in {r["name"] for r in rows}, there)
            self.assertEqual([(d["why"], d["box"]) for d in told if d["word"] == "key"], [] if there else [("too small", [150, 60, 156, 66])])

    def test_a_find_of_an_enlarged_quarter_is_measured_by_the_quarter(self):
        tiny = dict(find("bird", box(40, 40, 46, 46)), shown=H*W*.3)
        self.assertEqual([r["word"] for r in layer_own.gather([tiny], (H, W))[0]], ["bird"])

    def test_a_rope_nobody_named_is_a_row_and_a_seam_is_none(self):
        rgb, depth = canvas()
        rope, tower = box(100, 10, 105, 110), box(200, 20, 260, 118)
        rgb[rope] = (30, 25, 20)
        paint(rgb, depth, tower, (170, 90, 60), .7)
        sky = box(0, 0, W, 120) & ~rope & ~layer_own.grow(tower, 2)
        rows, _, _ = layer_own.settle(finish(rgb), [find("sky", sky, role="scene"), surfaces()[1], find("tower", tower)], depth)
        unnamed = [r for r in rows if r["source"] == "unnamed"]
        self.assertEqual(len(unnamed), 1)
        self.assertGreater(np.count_nonzero(unnamed[0]["mask"] & rope), .9*rope.sum())

    def test_a_thin_shadow_is_a_shadow(self):
        rgb, depth = canvas()
        post, shade = box(100, 60, 110, 160), box(110, 152, 230, 160)
        paint(rgb, depth, post, (90, 60, 40), .7)
        rgb[shade] *= .55
        rows, _, told = layer_own.settle(finish(rgb), surfaces() + [find("post", post), find("shadow on the ground", shade, role="shadow")], depth)
        self.assertEqual([r["of"] for r in rows if r["role"] == "shadow"], ["post"], told)

    def test_names_keep_the_letters_of_every_language(self):
        from paths import valid_layer_name
        for word, name in (("Tür", "tür"), ("風車", "風車"), ("पानी की चक्की", "पानी_की_चक्की"), ("the red/door", "the_red_door"), ("--", "thing")):
            self.assertEqual(layer_own.named(word), name)
            self.assertTrue(valid_layer_name(name))
        for bad in ("a/b", "a b", "../x", "a\u202eb", "", "_a"):
            self.assertFalse(valid_layer_name(bad))
        self.assertEqual(layer_discover.parse_nouns("Windmühle, Tür, 風車, 扉, apple"), ["windmühle", "tür", "風車", "扉", "apple"])
        self.assertEqual(layer_discover.prompt_nouns("eine Windmühle, 風車、青い空"), ["eine windmühle", "風車", "青い空"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "the pages of Linux")
    def test_the_empty_part_of_many_masks_takes_no_memory(self):
        import subprocess
        code = """
import sys; sys.path.insert(0, sys.argv[1])
import numpy as np, layer_own
def held():
    return int(next(l for l in open('/proc/self/status') if l.startswith('RssAnon')).split()[1])/1024
layer_own.empty_pages()
piece = np.ones((8, 200), np.float32)
for _ in range(3):
    np.ones((1200, 2000, 3), np.float32)        # a freed larger array must not come back as full ones
start = held()
masks = [layer_own.place(piece, (1200, 2000), np.s_[k:k+8, 50:250]) for k in range(100)]
print(held()-start)
"""
        done = subprocess.run([sys.executable, "-c", code, str(Path(layer_own.__file__).parent)], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr[-400:])
        self.assertLess(float(done.stdout), 20)             # MB: 4 with it, about 50 without; 915 on paper

    def test_only_the_callers_words_and_one_row_for_the_rest(self):
        self.assertEqual([w["word"] for w in layer_discover.asked(["coat"], ["lamp"], "a kite", only=True)], ["coat"])
        rgb, depth = canvas()
        coat, lamp = box(60, 60, 120, 160), box(180, 40, 220, 200)
        paint(rgb, depth, coat, (90, 60, 40), .7), paint(rgb, depth, lamp, (200, 180, 40), .6)
        rows, tree = self.proposal(rgb, depth, [find("coat", coat, source="caller")], words=["coat"], only=True)
        self.assertEqual({r["name"]: int(r["mask"].sum()) for r in rows}, {"coat": int(coat.sum()), "rest": int((~coat).sum())})
        self.assertEqual(tree["questions"], [])

    def test_the_enlarged_pieces_are_left_out_on_request(self):
        from unittest.mock import patch
        import layer_again
        from PIL import Image
        rgb, depth = canvas()
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(finish(rgb)).save(Path(tmp) / "p.png")
            with patch.object(layer_discover, "look_for", return_value=surfaces()), patch.object(layer_again, "look", return_value=[]) as look:
                for tiles, times in ((False, 0), (True, 1)):
                    layer_discover.propose(Path(tmp) / "p.png", depth=depth, tiles=tiles)
                    self.assertEqual(look.call_count, times)

    def test_a_setting_that_would_do_nothing_is_refused_and_the_time_follows_the_work(self):
        from capabilities.layerfind import plan
        step = {"kind": "layerfind", "input": "a.png"}
        for bad, word in (({"instances": False}, "instances"), ({"shadows": False}, "shadows"), ({"fallback": "off"}, "fallback"), ({"only": True}, "elements"),
                          ({"only": True, "elements": ["coat"], "vision": True}, "vision"), ({"only": True, "elements": ["coat"], "profile": "rig"}, "profile")):
            with self.assertRaisesRegex(ValueError, word):
                plan.validate({**step, **bad})
        plan.validate({**step, "tiles": True, "instances": True})
        one = {**step, "elements": ["coat", "bag"], "only": True}
        plan.validate(one)
        self.assertEqual(plan.images({**one, "tiles": True}), (5, 5, 2))
        self.assertEqual(plan.images(one), (1, 1, 1))
        self.assertLessEqual(plan.images({**step, "elements": [f"thing {n}" for n in range(24)]})[1], 20)     # before a second look is asked for
        self.assertIn(f"sends {plan.images(step)[0]} pictures", plan.plan_notes(step)[0])
        times = [plan.seconds(s) for s in (one, step, {**step, "apart": {"door": []}}, {**step, "tiles": True})]
        self.assertEqual(times, sorted(times))
        later = {**step, "within": "elements.json"}
        plan.validate({**later, "take": ["S1"]})
        self.assertEqual((plan.needs({**later, "take": ["S1"]}), plan.images({**later, "take": ["S1"]})), ({}, (0, 0, 0)))
        for bad, word in (({**step, "take": ["S1"]}, "within"), ({**later, "apart": {"auto": []}}, "look_again"), (later, "take"),
                          ({**step, "elements": [{"say": "lamp", "place": "beside the bed"}]}, "place"),
                          ({**step, "elements": [{"say": "lamp", "at": [10, 20]}]}, "at must be"),
                          ({**step, "elements": [{"say": "lamp", "at": [100, 100, 50, 50]}]}, "x1 > x0"),
                          ({**step, "small_count": True}, "small_count"),
                          ({**later, "take": ["S1"], "small_count": 3}, "whole-picture")):
            with self.assertRaisesRegex(ValueError, word):
                plan.validate(bad)

    def test_role_and_place_come_from_the_callers_fields(self):
        word = layer_discover.asked([{"say": "Schatten", "role": "shadow"}, {"say": "Stein", "place": "left"}, {"say": "Flügel", "parent": "Mühle"}])
        self.assertEqual((word[0]["role"], word[1]["place"], word[2]["parent"]), ("shadow", "left", "Mühle"))
        self.assertGreater(layer_own.there("left", box_ := [10, 10, 40, 40], (H, W)), 0)
        self.assertIsNone(layer_own.there("right", box_, (H, W)))
        self.assertIsNone(layer_own.there("Stein links", box_, (H, W)))

    def test_words_outlast_a_saved_proposal(self):
        import json
        rgb, depth = canvas()
        van = box(80, 80, 240, 180)
        paint(rgb, depth, van, (180, 40, 40), .7)
        rows, tree = self.proposal(rgb, depth, surfaces() + [find("van", van), find("car", van, .7)])
        with tempfile.TemporaryDirectory() as tmp:
            layer_discover.save_elements([dict(r, mask=r["soft"]) for r in rows], tmp, size=(W, H))
            (Path(tmp) / "tree.json").write_text(json.dumps(tree))
            again, _ = layer_discover.proposed(Path(tmp) / "elements.json")
        self.assertEqual({r["name"]: set(r["words"]) for r in again}["van"], {"van", "car"})

    def test_duplicate_caller_word_keeps_each_request_role_isolated(self):
        asked = layer_discover.asked([
            {"say": "lamp", "name": "lamp_l", "role": "scene", "place": "left"},
            {"say": "lamp", "name": "lamp_r", "place": "right"},
        ], only=True)
        self.assertEqual(len(asked), 1)
        self.assertIsNone(asked[0]["role"])
        self.assertEqual(asked[0]["requests"][0].get("role"), "scene")
        self.assertNotIn("role", asked[0]["requests"][1])
        # Two lamps on the right half: the left one stays positive relative to their midpoint.
        self.assertGreater(layer_own.there("left", [180, 40, 210, 80], (H, W), middle=(0.72, 0.25)), 0)

    def test_cast_of_keeps_small_caller_shadow_and_reports_too_small_word(self):
        h = w = 1000
        rgb = np.full((h, w, 3), 200, np.uint8)
        depth = np.full((h, w), 0.5, np.float32)
        t = np.zeros((h, w), bool)
        t[400:500, 400:500] = True
        rgb[t] = (180, 40, 40)
        s = np.zeros((h, w), bool)
        s[500:510, 410:430] = True  # 200 px on 1000x1000 (< LEAST * 1e6, >= caller smallest)
        rgb[s] = 120
        rows = [
            dict(name="ground", word="ground", role="scene", parent=None, mask=~t, whole=~t,
                 soft=(~t).astype(np.float32), area=int((~t).sum()), box=layer_own.box(~t), depth=[0.5, 0.5], words={}, score=0.9),
            dict(name="box", word="box", role="object", parent=None, mask=t, whole=t,
                 soft=t.astype(np.float32), area=int(t.sum()), box=layer_own.box(t), depth=[0.5, 0.5], words={}, score=0.9),
        ]
        f_caller = dict(word="shadow", role="shadow", source="caller", score=0.8, mask=s.astype(np.float32))
        out_c, told_c = layer_own.cast_of(rgb, [f_caller], rows, depth)
        self.assertEqual([(r["called"], r["area"]) for r in out_c], [("shadow_of_box", 200)])
        self.assertEqual(told_c, [])
        # When clipped down to < smallest after removing the caster, it logs "too small" in told
        s_over = np.zeros((h, w), bool)
        s_over[490:500, 410:435] = True  # 250 px overlapping box
        s_over[500:514, 410:435] = True  # 350 px on ground (600 >= 500 initial, 350 < 500 after clipping)
        rgb[500:514, 410:435] = 120
        f_clip = dict(word="shadow", role="shadow", source="word", score=0.8, mask=s_over.astype(np.float32))
        out_t, told_t = layer_own.cast_of(rgb, [f_clip], rows, depth)
        self.assertEqual(out_t, [])
        self.assertEqual([item["why"] for item in told_t], ["too small"])

    def test_caller_named_thing_keeps_its_pixels_against_builtin_robbers_but_allows_parts(self):
        rgb, depth = canvas()
        thing = box(60, 60, 220, 180)
        part = box(90, 90, 140, 140)                  # wholly inside, smaller (< SAME), confident -> child part
        spill = box(180, 70, 260, 170)                # goes on outside on same depth surface -> must not steal
        rival = box(60, 70, 210, 180)                 # covers >= SAME of caller -> must not steal
        faint = box(150, 80, 210, 140)                # inside, but faint (< TELLS * caller) -> must not steal
        paint(rgb, depth, thing, (170, 110, 60), .7)
        paint(rgb, depth, part, (60, 90, 170), .78)
        paint(rgb, depth, spill, (70, 150, 70), .72)
        paint(rgb, depth, faint, (150, 70, 130), .74)
        rows = [
            dict(word="ground", source="vocabulary", role="scene", score=.9, mask=~thing, soft=(~thing).astype(np.float32),
                 area=int((~thing).sum()), box=layer_own.box(~thing)),
            dict(word="boat", source="caller", role="object", score=.92, mask=thing, soft=thing.astype(np.float32),
                 area=int(thing.sum()), box=layer_own.box(thing)),
            dict(word="box", source="vocabulary", role="object", score=.85, mask=rival, soft=rival.astype(np.float32),
                 area=int(rival.sum()), box=layer_own.box(rival)),
            dict(word="bush", source="vocabulary", role="object", score=.95, mask=spill, soft=spill.astype(np.float32),
                 area=int(spill.sum()), box=layer_own.box(spill)),
            dict(word="house", source="vocabulary", role="object", score=.2, mask=faint, soft=faint.astype(np.float32),
                 area=int(faint.sum()), box=layer_own.box(faint)),
            dict(word="door", source="vocabulary", role="object", score=.85, mask=part, soft=part.astype(np.float32),
                 area=int(part.sum()), box=layer_own.box(part)),
        ]
        owner = layer_own.partition(rgb, rows, depth)
        # Caller keeps everything outside its true inner child `door`.
        self.assertTrue(np.all(owner[thing & ~part] == 1))
        self.assertTrue(np.all(owner[part] == 5))
        # Built-in `bush` still owns its pixels outside the caller's outline.
        self.assertTrue(np.all(owner[spill & ~thing] == 3))

    def test_builtin_at_clear_depth_wins_overlap_over_caller_but_smooth_ramp_stays_caller(self):
        # 1. Built-in person sitting in front of a larger caller sofa with legs hanging over (clear depth step).
        rgb, depth = canvas()
        sofa = box(40, 80, 260, 180)
        person = box(110, 40, 180, 220)               # goes on outside sofa above and below (< INSIDE)
        paint(rgb, depth, sofa, (160, 110, 80), .50)
        paint(rgb, depth, person, (50, 90, 170), .85)
        rows = [
            dict(word="sofa", source="caller", role="object", score=.92, mask=sofa, soft=sofa.astype(np.float32),
                 area=int(sofa.sum()), box=layer_own.box(sofa)),
            dict(word="person", source="vocabulary", role="character", score=.94, mask=person, soft=person.astype(np.float32),
                 area=int(person.sum()), box=layer_own.box(person)),
        ]
        owner = layer_own.partition(rgb, rows, depth)
        self.assertTrue(np.all(owner[person] == 1))
        self.assertTrue(np.all(owner[sofa & ~person] == 0))

        # 2. Same when the foreground built-in is larger than the caller-named thing behind it.
        chair = box(120, 90, 220, 170)                # smaller than person, sticks out to the right (< INSIDE)
        paint(rgb, depth, chair, (160, 110, 80), .50)
        paint(rgb, depth, person, (50, 90, 170), .85)
        rows2 = [
            dict(word="person", source="vocabulary", role="character", score=.94, mask=person, soft=person.astype(np.float32),
                 area=int(person.sum()), box=layer_own.box(person)),
            dict(word="chair", source="caller", role="object", score=.92, mask=chair, soft=chair.astype(np.float32),
                 area=int(chair.sum()), box=layer_own.box(chair)),
        ]
        owner2 = layer_own.partition(rgb, rows2, depth)
        self.assertTrue(np.all(owner2[person] == 0))
        self.assertTrue(np.all(owner2[chair & ~person] == 1))

        # 3. Continuous depth ramp across one surface (hedge + bush): no depth break at border -> caller keeps it.
        rgb3, _ = canvas()
        hedge = box(40, 60, 240, 180)
        bush = box(180, 60, 280, 180)
        depth3 = np.broadcast_to(np.linspace(.40, .95, W, dtype=np.float32)[None, :], (H, W)).copy()
        rgb3[hedge | bush] = (60, 130, 60)
        rows3 = [
            dict(word="hedge", source="caller", role="object", score=.9, mask=hedge, soft=hedge.astype(np.float32),
                 area=int(hedge.sum()), box=layer_own.box(hedge)),
            dict(word="bush", source="vocabulary", role="object", score=.95, mask=bush, soft=bush.astype(np.float32),
                 area=int(bush.sum()), box=layer_own.box(bush)),
        ]
        owner3 = layer_own.partition(rgb3, rows3, depth3)
        self.assertTrue(np.all(owner3[hedge] == 0))
        self.assertTrue(np.all(owner3[bush & ~hedge] == 1))

    def test_caller_scene_surface_still_yields_to_foreground_objects(self):
        rgb, depth = canvas()
        wall = box(0, 0, W, 140)
        obj = box(100, 90, 200, 200)                  # crosses wall/floor horizon (< INSIDE wall)
        paint(rgb, depth, wall, (210, 210, 205), .2)
        paint(rgb, depth, obj, (60, 140, 180), .8)
        rows = [
            dict(word="wall", source="caller", role="scene", score=.95, mask=wall, soft=wall.astype(np.float32),
                 area=int(wall.sum()), box=layer_own.box(wall)),
            dict(word="machine", source="vocabulary", role="object", score=.9, mask=obj, soft=obj.astype(np.float32),
                 area=int(obj.sum()), box=layer_own.box(obj)),
        ]
        owner = layer_own.partition(rgb, rows, depth)
        self.assertTrue(np.all(owner[obj] == 1))

    def test_disjoint_reflection_proposal_does_not_chop_symmetric_caller_thing(self):
        # Striped vertical cylinder whose lower half mirrors its upper half, with an unrelated reflection mask beside it.
        h, w = 160, 180
        rgb = np.full((h, w, 3), (220, 215, 205), np.uint8)
        rgb[95:, :] = (170, 130, 85)
        depth = np.full((h, w), .3, np.float32)
        can = np.zeros((h, w), bool)
        can[40:140, 30:80] = True
        for y in range(40, 140):
            rgb[y, 30:80] = (235, 225, 200) if ((y - 40) // 10) % 2 == 0 else (180, 145, 90)
        depth[can] = .7
        far_ref = np.zeros((h, w), bool)
        far_ref[60:100, 82:130] = True                # near the cylinder, zero overlap with its mirror support
        rows = [
            dict(name="wall", word="wall", role="scene", source="vocabulary", parent=None, mask=~can, whole=~can,
                 soft=(~can).astype(np.float32), area=int((~can).sum()), box=layer_own.box(~can), depth=[.3, .3], words={}, score=.9),
            dict(name="canister", word="canister", role="object", source="caller", parent=None, mask=can.copy(), whole=can.copy(),
                 soft=can.astype(np.float32), area=int(can.sum()), box=layer_own.box(can), depth=[.7, .7], words={}, score=.95),
        ]
        out, _ = layer_own.cast_of(rgb, [dict(word="reflection in water", role="reflection", source="vocabulary",
                                              score=.2, mask=far_ref.astype(np.float32))], rows, depth)
        self.assertEqual(out, [])
        self.assertEqual(rows[1]["area"], int(can.sum()))

    def test_long_say_adds_note_and_warning_without_refusing_or_rewriting(self):
        long_text = "woven wicker basket with red and white checked cloth in the foreground"
        short_text = "wicker basket"
        asked = layer_discover.asked([{"say": long_text, "name": "basket"}, short_text], only=True)
        # Search runs as asked (no rewriting of caller words).
        self.assertEqual([w["word"] for w in asked], [long_text, short_text])
        rgb, depth = canvas()
        m1, m2 = box(30, 80, 110, 160), box(170, 80, 250, 160)
        paint(rgb, depth, m1, (170, 90, 40), .7)
        paint(rgb, depth, m2, (160, 110, 60), .7)
        finds = [
            {**asked[0], "score": .9, "mask": m1.astype(np.float32)},
            {**asked[1], "score": .9, "mask": m2.astype(np.float32)},
        ]
        rows, tree = self.proposal(rgb, depth, finds, words=[{"say": long_text, "name": "basket"}, short_text], only=True)
        by_word = {w["word"]: w for w in tree["words"]}
        self.assertEqual(by_word[long_text].get("note"), layer_discover.LONG_SAY_NOTE)
        self.assertEqual(by_word[long_text].get("name"), "basket")
        self.assertNotIn("note", by_word[short_text])
        rep = layer_discover.role_report(rows, tree["words"])
        self.assertTrue(any("basket" in w and layer_discover.LONG_SAY_NOTE in w for w in rep.get("warnings", ())))


if __name__ == "__main__":
    unittest.main()
