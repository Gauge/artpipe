"""The second look: quarters of a picture, what of them is new, halves joined over a border, shadows on what they lie on. No model."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_again  # noqa: E402
import layer_own  # noqa: E402
import layer_parts  # noqa: E402

H, W = 200, 300
EVERYWHERE = np.ones((H, W), bool)


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def find(word, mask, canvas, at, score=.9, thing=EVERYWHERE):
    seen = np.zeros((H, W), np.float32)
    seen[at[1]:at[3], at[0]:at[2]] = mask[at[1]:at[3], at[0]:at[2]]
    return dict(word=word, source="vocabulary", role="object", score=score, canvas=canvas, mask=seen, at=at,
                cut=layer_parts._cut(seen > .5, thing, at))


def row(name, mask, role="object", source="vocabulary"):
    return dict(name=name, word=name, mask=mask, role=role, source=source, area=int(mask.sum()), box=layer_own.box(mask), depth=[.5, .5], score=.9)


class Quarters(unittest.TestCase):
    def test_quarters_cover_the_picture_and_share_a_strip(self):
        boxes = list(layer_again.quarters(W, H).values())
        held = np.zeros((H, W), int)
        for x0, y0, x1, y1 in boxes:
            held[y0:y1, x0:x1] += 1
        self.assertEqual(held.min(), 1)
        self.assertEqual(held[H//2, W//2], 4)

    def test_only_whole_sure_and_new_finds_enter(self):
        at = layer_again.quarters(W, H)["quarter0"]
        rows = [row("wall", ~box(20, 20, 60, 60), "scene"), row("clock", box(20, 20, 60, 60))]
        finds = [find("nail", box(80, 20, 100, 40), "quarter0", at), find("hand", box(30, 30, 50, 50), "quarter0", at),
                 find("shelf", box(100, 70, 220, 90), "quarter0", at), find("spot", box(80, 60, 100, 80), "quarter0", at, score=.3)]
        self.assertEqual([f["word"] for f in layer_again.fresh(finds, rows)], ["nail"])

    def test_zero_score_does_not_borrow_the_parent_score(self):
        from PIL import Image

        def segment(batch, **kwargs):
            for step in batch:
                out = Path(step["out"])
                out.mkdir(parents=True)
                Image.fromarray(np.pad(np.full((30, 30), 255, np.uint8), 10)).save(out / "test.png")
                yield {"parts": [{"name": "w000", "found": True, "confidence": .9,
                                  "instances": [{"mask": "test.png", "score": 0.0}]}]}

        image = Image.new("RGB", (W, H))
        with tempfile.TemporaryDirectory() as tmp:
            found = layer_again.look(image, [{"word": "dial", "source": "caller", "role": "object"}], tmp, segment=segment)
        self.assertEqual([f["score"] for f in found], [0.] * 4)

    def test_halves_a_border_cut_are_one_find_where_they_agree(self):
        at = layer_again.quarters(W, H)
        shelf = box(100, 30, 220, 50)
        left, right = (find("shelf", shelf, q, at[q]) for q in ("quarter0", "quarter1"))
        self.assertTrue(left["cut"] and right["cut"])
        whole = [f for f in layer_parts.stitched([left, right], EVERYWHERE) if not f["cut"]]
        self.assertEqual(len(whole), 1)
        self.assertTrue(np.array_equal(whole[0]["mask"] > .5, shelf))
        other = find("shelf", box(100, 80, 220, 100), "quarter1", at["quarter1"])
        self.assertEqual(len(layer_parts.stitched([left, other], EVERYWHERE)), 2, "two things that do not meet stay two")

    def test_a_find_that_ends_a_hair_before_the_border_is_cut_too(self):
        at = (0, 0, 165, 110)
        self.assertTrue(layer_parts._cut(box(100, 30, 164, 50), EVERYWHERE, at))
        self.assertFalse(layer_parts._cut(box(100, 30, 150, 50), EVERYWHERE, at))


class Offers(unittest.TestCase):
    """What the second look makes likely is only offered; the caller takes it by its id."""

    def proposal(self, tmp, **more):
        from PIL import Image
        import json
        import layer_discover
        left, right = box(20, 20, 50, 60), box(50, 20, 80, 60)
        knob = box(60, 30, 68, 38)
        rgb = np.full((H, W, 3), 200, np.uint8)
        rgb[left], rgb[right], rgb[knob] = (40, 60, 160), (160, 40, 40), (240, 240, 60)
        depth = np.where(left | right, .6, .2).astype(np.float32)
        depth[knob] = .8
        at = layer_again.quarters(W, H)["quarter0"]
        finds = [dict(row("wall", ~(left | right), "scene"), mask=(~(left | right)).astype(np.float32)), dict(row("panel", left | right), mask=(left | right).astype(np.float32)),
                 dict(row("knob", knob), mask=knob.astype(np.float32))]
        Image.fromarray(rgb).save(Path(tmp)/"p.png")
        rows, tree = layer_discover.propose(Path(tmp)/"p.png", finds=finds, closer=[find("panel", m, "quarter0", at) for m in (left, right)], depth=depth)
        layer_discover.save_elements([dict(r, mask=r["mask"].astype(np.float32)) for r in rows], tmp, size=(W, H))
        for o in tree["offers"]:
            if "label" in o:
                Image.fromarray(o["label"]).save(Path(tmp)/f"{o['id']}.png")
                o["label"] = f"{o['id']}.png"
        (Path(tmp)/"tree.json").write_text(json.dumps(tree))
        return rows, tree, lambda take: layer_discover.propose(Path(tmp)/"p.png", depth=depth, found=Path(tmp)/"elements.json", take=take)

    def test_a_split_is_offered_and_made_only_when_taken(self):
        import layer_tree
        with tempfile.TemporaryDirectory() as tmp:
            rows, tree, again = self.proposal(tmp)
            self.assertEqual(sorted(r["name"] for r in rows), ["knob", "panel", "wall"])
            self.assertEqual([(o["id"], o["about"], len(o["pieces"])) for o in tree["offers"]], [("S1", ["panel"], 2)])
            self.assertEqual(tree["look_again"][0], {"name": "panel", "why": ["perhaps two things in one outline"]})
            self.assertEqual([o["id"] for o in again([])[1]["offers"]], ["S1"])
            split, after = again(["S1"])
            with self.assertRaisesRegex(ValueError, "there are: S1"):
                again(["J4"])
        self.assertEqual({r["name"]: r["parent"] for r in split}, {"knob": "panel_2", "panel_1": None, "panel_2": None, "wall": None})
        np.testing.assert_array_equal(np.sum([r["mask"] for r in split], axis=0), 1)
        self.assertEqual((after["offers"], layer_tree.problems(after), [p["name"] for p in after["parts"] if p["name"] == "panel"]), ([], [], []))

    def test_a_join_puts_two_rows_and_what_lies_on_them_into_one(self):
        a, b = box(20, 20, 50, 60), box(70, 20, 110, 60)
        rows = [dict(row(n, m), soft=m.astype(np.float32), words={n: .9}, whole=m, parent=None) for n, m in (("rail", a), ("bar", b))]
        rows.append(dict(row("bolt", box(30, 30, 34, 34)), soft=np.zeros((H, W), np.float32), words={}, parent="rail"))
        tree = {"parts": [{"name": r["name"], "parent": r["parent"]} for r in rows], "offers": layer_again.offers(rows, [{"about": ["rail", "bar"]}])}
        layer_again.taken(rows, tree, np.zeros((H, W), np.float32), ["J1"])
        self.assertEqual([(r["name"], r["parent"], r["area"]) for r in rows], [("bar", None, int((a | b).sum())), ("bolt", "bar", 16)])
        self.assertEqual((tree["offers"], [p["name"] for p in tree["parts"]], tree["parts"][-1]["parent"]), ([], ["bar", "bolt"], "bar"))

    def test_pebbles_stay_with_the_ground_and_come_as_one_layer_when_taken(self):
        import layer_discover
        spots = [box(20+20*k, 150, 26+20*k, 156) for k in range(7)]
        bench, every = box(180, 60, 240, 160), np.any(spots, axis=0)
        rgb = np.full((H, W, 3), 150, np.uint8)
        rgb[every], rgb[bench] = (90, 80, 70), (160, 40, 40)
        depth = np.where(bench, .8, .3).astype(np.float32)
        depth[every] = .31
        from PIL import Image
        def made(source="vocabulary", **more):
            finds = [dict(row("ground", ~(bench | every), "scene"), mask=(~(bench | every)).astype(np.float32)), dict(row("bench", bench), mask=bench.astype(np.float32)),
                     *(dict(row("pebble", m), mask=m.astype(np.float32), source=source) for m in spots)]
            with tempfile.TemporaryDirectory() as tmp:
                Image.fromarray(rgb).save(Path(tmp)/"p.png")
                return layer_discover.propose(Path(tmp)/"p.png", finds=finds, depth=depth, **more)
        count = lambda rows: sum(r["word"] == "pebble" for r in rows)
        rows, tree = made()
        offer, = tree["offers"]
        self.assertEqual((count(rows), offer["id"], offer["word"], offer["count"], offer["about"]), (0, "G1", "pebble", 7, ["ground"]))
        self.assertTrue(next(r for r in rows if r["name"] == "ground")["mask"][every].all())
        self.assertEqual([count(made(**more)[0]) for more in ({"source": "caller"}, {"small_count": 8}, {"small_count": 0}, {"small_size": .01})], [7]*4)
        depth[every] = .4
        self.assertEqual(count(made()[0]), 7, "they stand before it, they do not lie on it")
        layer_again.taken(rows, tree, depth, ["G1"])
        self.assertEqual({r["name"]: r["area"] for r in rows}["pebble_group"], int(every.sum()))
        np.testing.assert_array_equal(np.sum([r["mask"] for r in rows], axis=0), 1)

    def test_a_second_look_is_proposed_with_its_reason(self):
        rows = [row("wall", ~box(0, 0, 100, 100), "scene"), row("cart", box(0, 40, 90, 100)), row("cup", box(150, 40, 160, 50)), row("sofa", box(150, 60, 250, 120))]
        self.assertEqual(layer_again.worth_a_look(rows, []), [{"name": "cart", "why": ["cut by the edge"]}, {"name": "cup", "why": ["small"]}])


class Witnesses(unittest.TestCase):
    def test_where_colour_says_nothing_the_canvases_vote(self):
        lab = np.full((H, W, 3), 50, np.float32)
        body, arm = box(40, 40, 120, 120), box(120, 70, 150, 80)
        def seen(mask, score, canvas):
            return dict(word="sail", score=score, canvas=canvas, cut=False, hard=mask, mask=mask.astype(np.float32), box=layer_own.box(mask), area=int(mask.sum()))
        short, one, two = seen(body, .4, "alone"), seen(body | arm, .8, "tile0"), seen(body | arm, .7, "tile1")
        self.assertTrue(layer_parts.agreed(lab, short, [short, one, two])["hard"][75, 135])
        self.assertFalse(layer_parts.agreed(lab, short, [short, seen(body, .9, "tile2"), dict(one, score=.5)])["hard"][75, 135])

    def test_a_part_left_with_a_scrap_becomes_a_container(self):
        rgb = np.full((H, W, 3), 60, np.uint8)
        face, hair = box(100, 60, 160, 120), box(100, 30, 160, 60)
        rgb[face], rgb[hair] = (200, 160, 140), (90, 60, 30)
        man = box(60, 20, 200, 190)
        rows = [dict(row("wall", ~man, "scene"), soft=(~man).astype(np.float32)), dict(row("man", man), soft=man.astype(np.float32))]
        finds = [dict(find(w, m, "alone", (0, 0, W, H), thing=man), cut=False) for w, m in (("face", face), ("hair", hair), ("head", box(99, 29, 161, 121)))]
        out, told = layer_parts.take_apart(rgb, rows, "man", (), np.full((H, W), .5, np.float32), finds)
        self.assertNotIn("man_head", [r["name"] for r in out])
        self.assertTrue(any(t["word"] == "head" and t.get("mask") is not None for t in told))


class Shadows(unittest.TestCase):
    def cast(self, inside, outside):
        rgb = np.full((H, W, 3), 230, np.uint8)
        lawn, crate, shade = box(0, 100, W, H), box(120, 60, 180, 140), box(180, 120, 240, 140)
        rgb[lawn], rgb[shade], rgb[crate] = outside, inside, (120, 80, 40)
        rows = [row("sky", ~lawn & ~crate, "scene"), row("lawn", lawn & ~crate), row("crate", crate)]
        rows = [dict(r, whole=r["mask"], parent=None) for r in rows]
        finds = [dict(word="shadow on the ground", role="shadow", source="vocabulary", score=.5, mask=shade.astype(np.float32))]
        return layer_own.cast_of(rgb, finds, rows, np.full((H, W), .5, np.float32))

    def test_a_shadow_on_a_thing_is_judged_on_that_thing(self):
        out, _ = self.cast((60, 90, 40), (110, 160, 70))
        self.assertEqual([r["called"] for r in out], ["shadow_of_crate"])

    def test_no_darker_patch_is_no_shadow(self):
        out, told = self.cast((140, 200, 90), (110, 160, 70))
        self.assertEqual((out, told[0]["why"]), ([], "not darker than its ground"))

    def test_group_offer_guards_empty_loose_or_empty_remainder(self):
        ground = box(0, 0, W, H)
        depth = np.full((H, W), .5, np.float32)
        rows = [dict(row("ground", ground, "scene"), soft=ground.astype(np.float32))]
        tree = {"parts": [{"name": "ground", "parent": None, "role": "scene"}],
                "offers": [{"id": "G1", "kind": "group", "about": ["ground"], "word": "pebble", "label": np.zeros((H, W), np.uint8)}]}
        with self.assertRaisesRegex(ValueError, "no pixels"):
            layer_again.taken(rows, tree, depth, ["G1"])
        # When loose covers the entire ground mask, only the non-empty group row is emitted.
        rows2 = [dict(row("ground", ground, "scene"), soft=ground.astype(np.float32))]
        tree2 = {"parts": [{"name": "ground", "parent": None, "role": "scene"}],
                 "offers": [{"id": "G1", "kind": "group", "about": ["ground"], "word": "pebble", "label": np.ones((H, W), np.uint8)}]}
        layer_again.taken(rows2, tree2, depth, ["G1"])
        self.assertEqual([r["name"] for r in rows2], ["pebble_group"])

    def test_join_offers_drop_side_by_side_bars_and_cap_to_most_likely_six(self):
        # Two upright books on opposite sides of a figure have long axes across the gap (runs is False): no join offer.
        rgb = np.full((H, W, 3), 180, np.uint8)
        depth = np.full((H, W), .2, np.float32)
        left_book, right_book = box(40, 30, 60, 150), box(120, 30, 140, 150)
        cover = box(60, 20, 120, 170)
        rgb[left_book], rgb[right_book], rgb[cover] = (140, 60, 60), (165, 65, 65), (30, 30, 30)
        depth[left_book | right_book], depth[cover] = .4, .8
        owner = np.full((H, W), 0, np.int32)
        owner[left_book], owner[right_book], owner[cover] = 1, 2, 3
        rows = [
            dict(row("wall", owner == 0, "scene"), soft=(owner == 0).astype(np.float32), words={"wall": .9}),
            dict(row("book_1", left_book), word="book", soft=left_book.astype(np.float32), words={"book": .9}),
            dict(row("book_2", right_book), word="book", soft=right_book.astype(np.float32), words={"book": .9}),
            dict(row("person", cover), soft=cover.astype(np.float32), words={"person": .9}),
        ]
        _, _, doubts_books = layer_own.pieces(rgb, rows, owner.copy(), depth)
        self.assertEqual(doubts_books, [], "side-by-side upright books across a figure should not be offered as a join")

        # Two halves of one horizontal rail cut by a post run into each other (runs is True): join offer kept.
        rgb2 = np.full((H, W, 3), 180, np.uint8)
        depth2 = np.full((H, W), .2, np.float32)
        left_rail, right_rail = box(20, 90, 110, 110), box(150, 90, 240, 110)
        post = box(110, 40, 150, 160)
        rgb2[left_rail], rgb2[right_rail], rgb2[post] = (140, 60, 60), (165, 65, 65), (30, 30, 30)
        depth2[left_rail | right_rail], depth2[post] = .4, .8
        owner2 = np.full((H, W), 0, np.int32)
        owner2[left_rail], owner2[right_rail], owner2[post] = 1, 2, 3
        rows2 = [
            dict(row("wall", owner2 == 0, "scene"), soft=(owner2 == 0).astype(np.float32), words={"wall": .9}),
            dict(row("rail_1", left_rail), word="rail", soft=left_rail.astype(np.float32), words={"rail": .9}),
            dict(row("rail_2", right_rail), word="rail", soft=right_rail.astype(np.float32), words={"rail": .9}),
            dict(row("post", post), soft=post.astype(np.float32), words={"post": .9}),
        ]
        _, _, doubts_rail = layer_own.pieces(rgb2, rows2, owner2.copy(), depth2)
        self.assertEqual([d["about"] for d in doubts_rail], [[1, 2]])

        # Offers cap join proposals to JOIN_MOST (6), keeping lowest colour distance first.
        many_rows = [row(f"r{k}", box(10 + 12 * k, 10, 20 + 12 * k, 30)) for k in range(10)]
        many_doubts = [{"about": [f"r{k}", f"r{k+1}"], "value": [20.0 - k, 0.01, 0.95]} for k in range(9)]
        got = layer_again.offers(many_rows, many_doubts)
        joins = [o for o in got if o["kind"] == "join"]
        self.assertEqual(len(joins), layer_again.JOIN_MOST)
        self.assertEqual(joins[0]["about"], ["r8", "r9"], "lowest colour distance join should rank first")

    def test_preview_sheet_marks_both_ends_without_crossing_lines_and_adds_legend(self):
        from PIL import Image
        from capabilities.layerfind import run as lf_run

        rgb = np.full((H, W, 3), 120, np.uint8)
        left, mid, right = box(20, 60, 70, 140), box(110, 30, 190, 170), box(230, 60, 280, 140)
        bg = ~(left | mid | right)
        rows = [
            dict(row("bg", bg, "scene"), id="L1"),
            dict(row("shelf_1", left), id="L2"),
            dict(row("figure", mid), id="L3"),
            dict(row("shelf_2", right), id="L4"),
        ]
        offers = [{"id": "J1", "kind": "join", "about": ["shelf_1", "shelf_2"]}]
        with tempfile.TemporaryDirectory() as tmp:
            plain_p, offered_p = Path(tmp) / "plain.png", Path(tmp) / "offered.png"
            lf_run._sheet(rgb, rows, plain_p, offers=())
            lf_run._sheet(rgb, rows, offered_p, offers=offers, more_joins=3)
            plain = np.asarray(Image.open(plain_p))
            offered = np.asarray(Image.open(offered_p))
        self.assertEqual(plain.shape[0], H)
        self.assertGreater(offered.shape[0], H, "legend strip should be placed below the three panels")
        # Middle figure on panel 3 (between left and right shelf) must have zero line drawn across it.
        p3_x = 2 * W + 16
        mid_plain = plain[40:160, p3_x + 125:p3_x + 175]
        mid_offered = offered[40:160, p3_x + 125:p3_x + 175]
        np.testing.assert_array_equal(mid_plain, mid_offered, "no join line may cross the figure between ends")
        # Both ends of the join offer must carry white (OFFERED[0]) outline pixels on panel 3.
        left_patch = offered[55:145, p3_x + 15:p3_x + 75]
        right_patch = offered[55:145, p3_x + 225:p3_x + 285]
        self.assertGreater(int((left_patch == 255).all(axis=-1).sum()), 100)
        self.assertGreater(int((right_patch == 255).all(axis=-1).sum()), 100)


if __name__ == "__main__":
    unittest.main()
