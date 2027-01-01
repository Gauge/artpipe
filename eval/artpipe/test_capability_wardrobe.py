"""wardrobe: an answer of the vision model becomes layers that greybody and undress can read, a bad one is asked again."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.greybody import plan as greybody  # noqa: E402
from capabilities.undress import plan as undress  # noqa: E402
from capabilities.wardrobe import behave, cover, look, plan, run as wardrobe, vote  # noqa: E402


def thing(id, type, covers, **more):
    return {"id": id, "type": type, "name": f"brown {id}", "find": id, "colour": "#604020", "looks": f"A plain {id}.", "looks_180": f"The back of the {id}.", "covers": covers, **more}


GUIDE = [thing("boots", "boots", ["legs", "feet"]), thing("coat", "garment", ["shoulders", "chest", "back", "belly", "arms", "hips"]),
         thing("pouch", "pouch", ["hips"], hangs_on="belt"), thing("belt", "belt", ["belly"]), thing("medal", "ornament", ["chest"]),
         thing("gloves", "gloves", ["hands"]), thing("beard", "beard", []), thing("trousers", "legwear", ["belly", "hips", "legs"]), thing("hair", "hair", [])]
PERSON = {"id": "guide 1", "words": "A grown man, a guide.", "style": "painted picture", "age": 40, "trunk": "own", "seed": 7}


class Rules(unittest.TestCase):
    def setUp(self):
        self.rows = plan.layers(GUIDE)
        self.of = {r["id"]: r for r in self.rows}

    def test_what_lies_on_top_comes_first_and_hair_and_beard_last(self):
        names = [r["id"] for r in self.rows]
        self.assertEqual(names[-2:], ["hair", "beard"])
        for small in ("belt", "medal"):
            self.assertLess(names.index(small), names.index("coat"))
        self.assertLess(names.index("boots"), names.index("trousers"))

    def test_a_pouch_comes_off_with_its_belt(self):
        self.assertEqual(self.of["pouch"]["with"], "belt")
        self.assertEqual(set(self.of["belt"]["take_off"]["parts"]), {"belt", "pouch"})
        self.assertNotIn("flat", self.of["belt"]["take_off"])
        self.assertTrue(self.of["medal"]["take_off"]["flat"])

    def test_trousers_go_on_under_the_coat_and_in_the_boots(self):
        coat, boots, trousers = (self.of[n]["take_off"] for n in ("coat", "boots", "trousers"))
        self.assertEqual((coat["rises"], boots["falls"]), ("trousers", "trousers"))
        self.assertIn("chest, back and arms are plain grey dummy", coat["under"])
        self.assertEqual(trousers["beside"], "")
        self.assertTrue(trousers["bare"])

    def test_hands_come_out_of_gloves_and_hair_leaves_skin(self):
        self.assertEqual(self.of["gloves"]["take_off"]["shows"], ["hand"])
        self.assertNotIn("bare", self.of["gloves"]["take_off"])
        self.assertIn("bald", self.of["hair"]["take_off"]["under"])

    def test_sleeves_and_trousers_reach_where_the_answer_forgot_it(self):
        rows = plan.layers([thing("cross", "strap", ["chest", "back"]), thing("plates", "armour", ["shoulders"]),
                            thing("coat", "garment", ["chest", "back", "belly", "arms", "hips"]), thing("trousers", "legwear", ["legs"])])
        of = {r["id"]: r["take_off"] for r in rows}
        self.assertEqual(rows[0]["id"], "cross")
        self.assertNotIn("bare", of["plates"])
        self.assertEqual(of["coat"]["rises"], "trousers")
        self.assertNotIn("hips", of["coat"]["under"])

    def test_the_order_does_not_hang_on_the_answer(self):
        coat, legs = thing("coat", "garment", ["chest", "arms"]), thing("trousers", "legwear", ["legs"])
        rows = [coat, thing("gloves", "gloves", ["hands"]), thing("cuffs", "cuffs", ["arms"]), legs, thing("boots", "boots", ["feet"])]
        names = lambda rows: [x["id"] for x in plan.ordered(rows)]
        self.assertEqual(names(rows), ["cuffs", "gloves", "coat", "boots", "trousers"])
        self.assertEqual(names([rows[2], rows[1], coat, rows[4], legs]), ["cuffs", "gloves", "coat", "boots", "trousers"])
        self.assertEqual(names([rows[4] | {"tall": False}, legs]), ["trousers", "boots"])
        self.assertEqual(names([thing("shoes", "shoes", ["feet"]), legs]), ["trousers", "shoes"])
        self.assertEqual(names([legs, thing("shoes", "shoes", ["feet"], tall=True)]), ["shoes", "trousers"])

    def test_cloth_that_is_seen_is_not_described_anew(self):
        coat = {**next(x for x in GUIDE if x["id"] == "coat"), "shown": ["180", "090"], "material": "dark quilted cloth"}
        off = plan.layers([thing("cape", "garment", ["shoulders", "back"]), coat, *[x for x in GUIDE if x["type"] == "legwear"]])[0]["take_off"]
        for key in ("under_180", "under_090"):
            self.assertEqual(off[key], "The cloth coat under it is seen whole, with long sleeves, the same surface as where it is seen now.")      # sleeves nobody names are drawn as bare arms
            self.assertNotRegex(off[key], "brown coat|quilted|The back of the coat")
        self.assertIn("A plain coat", off["under"])                  # hidden in front: there the description helps
        self.assertNotIn("under_270", off)
        self.assertEqual([plan.stuff({"name": "red plates with rivets", "type": "armour", "material": m}) for m in ("painted metal, half shine", "leather and brass", "")], ["metal", "leather", "plates"])

    def test_a_cape_that_reaches_over_the_chest_names_the_sleeves_too(self):
        cape = thing("cape", "garment", ["shoulders", "chest", "back"], name="a dark blue cape", material="cloth", shown=["000", "180"])
        robe = thing("dress", "garment", ["shoulders", "chest", "back", "belly", "arms", "hips", "legs"], name="a light grey dress", material="cloth", shown=["000", "180"])
        self.assertIn("The cloth dress under it is seen whole, with long sleeves", plan.layers([cape, robe])[0]["take_off"]["under_180"])
        self.assertNotIn("sleeves", plan.layers([cape, {**robe, "covers": ["shoulders", "chest", "back", "belly"]}])[0]["take_off"]["under_180"])

    def test_what_comes_off_is_named_by_its_noun_and_the_garment_under_it_keeps_its_sleeves(self):
        jacket = thing("jacket", "garment", ["chest", "back", "arms", "belly", "hips"], name="an olive green waxed jacket with brown corduroy collar and brown corduroy cuffs", more=["collar", "cuffs", "waxed coat"])
        inner = thing("knit", "garment", ["chest", "back", "arms", "belly"], name="a red knitted cardigan", material="knit", shown=["000"])
        legs = thing("trousers", "legwear", ["hips", "legs"], name="a pair of brown trousers", material="wool", shown=["000", "180"])
        of = {r["id"]: r["take_off"] for r in plan.layers([jacket, inner, legs])}
        self.assertEqual([of[k]["short"] for k in ("jacket", "knit", "trousers")], ["the jacket, its collar and its cuffs", "the cardigan", "the trousers"])
        self.assertEqual(of["jacket"]["under"], "The knit cardigan under it is seen whole, with long sleeves, the same surface as where it is seen now.")
        # nothing of it is seen from behind: one garment is named with its colour, and the finished front goes along
        self.assertEqual(of["jacket"]["under_180"], "The red knitted cardigan under it is seen whole from behind, with long sleeves.")
        self.assertEqual(of["jacket"]["from_front"], ["090", "180", "270"])
        shirt = thing("shirt", "garment", ["neck", "chest", "back", "arms", "belly"], name="a light blue shirt", material="cotton", shown=["000", "180"])
        both = plan.layers([{**jacket, "covers": [*jacket["covers"], "neck"]}, inner, shirt, legs])[0]["take_off"]
        self.assertNotIn("shirt", " ".join(v for k, v in both.items() if k.startswith("under")))
        self.assertNotIn("from_front", of["knit"])

    def test_a_strip_beside_a_sleeve_is_not_shown(self):
        area = lambda n: np.arange(40000) < n
        self.assertEqual(wardrobe.shown({"000": area(17388), "090": area(364), "180": area(0), "270": area(4000)}), ["000", "270"])
        self.assertEqual(wardrobe.shown({"000": area(300), "090": area(200)}), ["000"])

    def test_two_belts_keep_their_full_names_until_one_is_left(self):
        of = {r["id"]: r["take_off"] for r in plan.layers([thing("one", "belt", ["belly"], name="wide red belt"), thing("two", "belt", ["belly"], name="thin cord belt"), *[x for x in GUIDE if x["type"] in ("garment", "hair")]])}
        self.assertNotIn("short", of["one"])
        self.assertEqual(of["two"]["short"], "the belt")
        self.assertTrue(all("short" not in t for i, t in of.items() if i == "hair"))

    def test_left_and_right_of_one_colour_are_one_pair(self):
        knee = lambda side, colour, find: thing(f"knee_{side}", "armour", ["legs"], name=f"red {side} knee cap", colour=colour, find=find)
        bag = thing("bag", "pouch", ["legs"], hangs_on="knee_right")
        one = plan.paired([knee("left", "#902020", "red knee cap"), thing("belt", "belt", ["belly"]), knee("right", "#e0e0e0", "red knee cap"), bag])
        self.assertEqual([(x["id"], x["name"], x["hangs_on"] if "hangs_on" in x else None) for x in one], [("knee", "red knee cap", None), ("belt", "brown belt", None), ("bag", "brown bag", "knee")])
        two = [knee("left", "#902020", "red knee cap"), knee("right", "#e0e0e0", "white knee cap")]
        self.assertEqual([x["id"] for x in plan.paired(two)], ["knee_left", "knee_right"])
        taken = [knee("left", "#902020", "red knee cap"), knee("right", "#902020", "red knee cap"), thing("knee", "garment", ["legs"])]
        self.assertEqual(plan.paired(taken), taken)

    def test_beside_a_second_belt_the_coat_is_named_as_well(self):
        rows = plan.layers([thing("belt", "belt", ["belly"]), thing("cord", "belt", ["belly"]), *[x for x in GUIDE if x["type"] in ("garment", "legwear")]])
        self.assertIn("A plain cord", rows[0]["take_off"]["under"])
        self.assertIn("A plain coat", rows[0]["take_off"]["under"])

    def test_the_next_steps_can_read_it(self):
        character = {**PERSON, "layers": self.rows}
        told = undress.figure(character, Path("s"), Path("b"), Path("w"))
        self.assertEqual([x["id"] for x in told["layers"]], [r["id"] for r in self.rows if "with" not in r])
        said = greybody.figure(character, Path("s"), Path("w"))
        self.assertEqual((set(said["loose"]), said["tight"]), ({"brown belt", "brown pouch", "brown medal"}, ["brown gloves"]))

    def test_what_is_wrong_is_named(self):
        self.assertEqual(plan.faults(GUIDE), [])
        for bad, why in ((GUIDE[1:2], "legs"), (GUIDE + GUIDE[:1], "twice"), ([*GUIDE, thing("x", "tail", ["back"])], "unknown type"),
                         ([*GUIDE, thing("bag", "pouch", ["hips"], hangs_on="sash")], "not in the list"), ("no", "no list"), ([*GUIDE, {"id": "y"}], "lacks")):
            self.assertIn(why, " ".join(plan.faults(bad)))


def box(*spans):
    out = np.zeros((60, 40), "uint8")
    for top, low, left, right in spans:
        out[top:low, left:right] = 255
    return out


class Seen(unittest.TestCase):
    """What belongs to whom: {words: where they hit} on a figure of 60 rows; the head is in rows 0 to 5."""
    def go(self, rows, hits, picture=None):
        import peel
        with tempfile.TemporaryDirectory() as d, mock.patch.object(wardrobe, "LEAST", 5):
            views = {a: Path(d) / f"{a}.png" for a in ("000", "180")}
            for p in views.values():
                (picture or Image.new("RGB", (40, 60))).save(p)
            hits = {"person": box((0, 60, 5, 35)), "hair": box((0, 5, 10, 30)), **hits}
            found = lambda f, name, images, what: {v: {n: hits.get(w, hits.get((w, v[1:]), box())) for n, w in what.items()} for v in images}
            with mock.patch.object(peel, "label", found):
                out, notes, self.lost, self.places, self.marks = wardrobe.seen(rows, views, Path(d) / "w")
        self.size = lambda n, a="000": int(self.marks[n][0][a].sum()) if a in self.marks[n][0] else 0
        return {x["id"]: x for x in out}, notes

    def test_a_white_pendant_is_not_the_white_hair(self):
        medal = thing("medal", "ornament", ["chest"], find="silver wolf")
        out, _ = self.go([medal], {("silver wolf", "180"): box((0, 5, 10, 30)), ("pendant", "000"): box((14, 17, 18, 22))})
        self.assertEqual(out["medal"]["find"], "pendant")

    def test_every_pixel_has_one_owner_and_the_smaller_thing_wins(self):
        rows = [thing("cross", "strap", ["chest"]), thing("coat", "garment", ["chest", "belly", "hips"])]
        coat, cross = box((8, 40, 5, 35)), box((10, 24, 8, 12))
        self.go(rows, {"coat": coat, "brown coat": coat, "cross": cross, "brown cross": cross})
        self.assertAlmostEqual(self.size("cross"), 14 * 4, delta=6)   # its corners are evened
        self.assertGreater(self.marks["coat"][0]["000"][25:40, 5:35].mean(), .95)
        self.assertFalse((self.marks["cross"][0]["000"] & self.marks["coat"][0]["000"]).any())

    def test_a_wording_that_swallows_another_thing_does_not_count(self):
        rows = [thing("thigh", "armour", ["legs"], find="leg plates"), thing("knee", "armour", ["legs"], find="knee caps")]
        both, thigh, knee = box((30, 48, 5, 35)), box((30, 42, 5, 35)), box((42, 48, 5, 35))
        out, _ = self.go(rows, {"leg plates": both, "brown thigh": thigh, "thigh": thigh, "knee caps": knee, "brown knee": knee, "leg armor": both})
        self.assertEqual([self.marks[n][0]["000"][rows_, 5:35].mean() for n, rows_ in (("thigh", slice(30, 41)), ("knee", slice(43, 48)))], [1, 1])
        self.assertEqual((out["knee"]["find"], out["thigh"]["shown"]), ("knee caps", ["000", "180"]))

    def test_words_far_from_where_a_thing_is_worn_are_no_vote(self):
        arm, knee = box((20, 28, 5, 10)), box((40, 46, 5, 35))
        out, _ = self.go([thing("knee", "armour", ["legs"], find="metal cups")], {"metal cups": arm, "brown knee": knee})
        self.assertEqual(out["knee"]["find"], "brown knee")
        self.assertFalse(self.marks["knee"][0]["000"][:36].any())    # what is far from every thing stays open
        self.assertEqual(self.places[0][0], "000")

    def test_colour_decides_where_the_words_do_not(self):
        rows = [thing("coat", "garment", ["chest", "belly", "hips"]), thing("trousers", "legwear", ["hips", "legs"])]
        picture = Image.new("RGB", (40, 60), (190, 30, 30))
        picture.paste((60, 60, 160), (0, 34, 40, 60))
        self.go(rows, {"coat": box((8, 40, 5, 35)), "trousers": box((26, 58, 5, 35))}, picture)      # both claim rows 26 to 39
        self.assertGreater(self.marks["coat"][0]["000"][8:33, 5:35].mean(), .97)
        self.assertGreater(self.marks["trousers"][0]["000"][36:58, 5:35].mean(), .97)

    def test_what_no_word_explains_is_a_place_and_still_gets_an_owner(self):
        rows = [thing("belt", "belt", ["belly"]), thing("coat", "garment", ["chest"])]
        hits = {"belt": box((24, 28, 5, 35)), "coat": box((6, 24, 5, 35)), "face": box((0, 6, 5, 35))}
        self.go(rows, hits)
        self.assertEqual({(a, *(int(v) for v in np.argwhere(m).mean(0))) for a, m in self.places}, {("000", 43, 19), ("180", 43, 19)})
        self.assertGreater(self.size("belt") + self.size("coat"), 22 * 30)      # beside a thing it goes to that thing
        self.go(rows, hits | {"coat": box((6, 60, 5, 35))})
        self.assertEqual(self.places, [])

    def test_the_hands_are_what_is_worn_on_them(self):
        rows = [thing("cuffs", "cuffs", ["arms"]), thing("gloves", "gloves", ["hands"])]
        long, hand = box((20, 36, 5, 10)), box((30, 36, 5, 10))
        out, _ = self.go(rows, {"hand": hand, "gloves": long, "cuffs": box((20, 30, 5, 10)), "brown cuffs": box((20, 30, 5, 10))})
        self.assertGreater(self.marks["cuffs"][0]["000"][21:29, 5:10].mean(), .9)
        self.assertGreater(self.marks["gloves"][0]["000"][31:35, 5:10].mean(), .9)

    def test_beside_a_forearm_piece_gloves_end_with_the_hand(self):
        rows = [thing("cuffs", "cuffs", ["arms"]), thing("gauntlets", "armour", ["hands"])]
        self.assertEqual([x["type"] for x in plan.fitted(rows)], ["cuffs", "gloves"])
        hand, long, rim = box((30, 36, 5, 10)), box((22, 36, 5, 10)), box((20, 23, 5, 10))
        words = {"hand": hand, "gauntlets": long, "brown gauntlets": long, "cuffs": rim, "brown cuffs": box((20, 30, 5, 10))}
        self.go(plan.fitted(rows), words)
        self.assertGreater(self.marks["cuffs"][0]["000"][23:29, 5:10].mean(), .9)
        self.assertEqual(self.marks["gauntlets"][0]["000"][20:28].sum(), 0)
        self.go(plan.fitted(rows[1:]), words)                        # without one the shaft is the glove's own
        self.assertGreater(self.marks["gauntlets"][0]["000"][23:29, 5:10].mean(), .9)

    def test_a_chest_plate_ends_at_the_belt(self):
        rows = [thing("belt", "belt", ["belly"]), thing("plate", "armour", ["chest", "back"]), thing("skirt", "armour", ["hips"])]
        whole = box((10, 45, 8, 32))
        self.go(rows, {"belt": box((26, 28, 8, 32)), "brown belt": box((26, 28, 8, 32)), "plate": whole, "brown plate": whole, "skirt": box((32, 45, 8, 32)), "brown skirt": box((36, 45, 8, 32))})
        self.assertGreater(self.marks["plate"][0]["000"][12:25, 9:31].mean(), .9)
        self.assertEqual(self.marks["plate"][0]["000"][30:].sum(), 0)
        self.assertGreater(self.marks["skirt"][0]["000"][29:44, 9:31].mean(), .9)

    def test_a_helmet_need_not_cover_the_body(self):
        self.assertEqual(plan.faults([*GUIDE, thing("helmet", "hat", [])]), [])

    def test_a_pair_of_two_colours_is_two_things(self):
        both = box((40, 60, 5, 15), (40, 60, 25, 35))
        boots = thing("boots", "boots", ["legs", "feet"])
        red_and_grey = Image.new("RGB", (40, 60), (200, 30, 30))
        red_and_grey.paste((190, 190, 190), (20, 0, 40, 60))
        out, notes = self.go([boots], {"person": both, "boots": both}, red_and_grey)
        self.assertEqual({n: (x["half"], x["colour"]) for n, x in out.items()}, {"boots_left": ("left", "#bebebe"), "boots_right": ("right", "#c81e1e")})
        self.assertIn("two things", notes[0])
        rows = plan.layers(list(out.values()))
        self.assertEqual([(r["take_off"]["half"], "pair" in r) for r in rows], [("left", False), ("right", False)])
        self.assertEqual(list(self.go([boots], {"person": both, "boots": both})[0]), ["boots"])      # one colour stays a pair

    def test_a_covered_thing_is_named_with_what_covers_it(self):
        rows = [thing("skirt", "armour", ["hips"], find="hip plates"), thing("tunic", "garment", ["hips", "chest"], find="long shirt")]
        skirt, tunic = box((24, 40, 5, 35)), box((26, 38, 5, 35))
        with mock.patch.object(wardrobe.cover, "LAST", 0.), mock.patch.object(wardrobe.cover, "solve", return_value=({"skirt": {"000": skirt > 0}}, {("000", "skirt"): {0: 1.}, ("180", "skirt"): {0: 1.}})):
            _, notes = self.go(rows, {"hip plates": skirt, "long shirt": tunic})
        self.assertIn("the mark of skirt covers it", " ".join(notes))
        self.assertEqual(self.lost, ["tunic"])

    def test_the_side_of_a_place_decides_between_left_and_right(self):
        left, right = ({**thing(f"band_{h}", "armour", ["arms"]), "half": h} for h in ("left", "right"))
        m = np.zeros((60, 40), bool)
        m[20:25, 2:8] = True                                         # seen from behind this is the figure's left
        self.assertIs(wardrobe.sided(right, [left, right], "180", m), left)
        self.assertIs(wardrobe.sided(left, [left, right], "180", m), left)
        self.assertIs(wardrobe.sided(left, [left, right], "000", m), right)

    def test_boots_are_measured(self):
        legs = thing("trousers", "legwear", ["hips", "legs"])
        for kind, top, tall in (("boots", 40, True), ("shoes", 56, False)):
            shoe = box((top, 60, 5, 35))
            out, _ = self.go([thing(kind, kind, ["legs", "feet"]), legs], {kind: shoe, "trousers": box((26, top, 5, 35))})
            self.assertEqual(out[kind]["tall"], tall)

    def test_two_belts_are_told_apart_by_height_or_come_off_together(self):
        two = box((24, 27, 5, 35), (30, 33, 5, 35))
        coat = {"coat": box((6, 60, 5, 35)), "brown coat": box((6, 60, 5, 35))}
        rows = [thing("lower", "belt", ["hips"]), thing("upper", "belt", ["belly"]), thing("coat", "garment", ["chest", "belly", "hips"])]
        out, notes = self.go(rows, {"upper": two, "lower": two, "belt": two, **coat})
        self.assertEqual([(int(np.flatnonzero(self.marks[n][0]["000"].any(1))[0]), self.size(n)) for n in ("upper", "lower")], [(24, 90), (30, 90)])
        same = [thing("sash", "belt", ["belly"]), thing("cord", "belt", ["belly"]), rows[2]]
        out, notes = self.go(same, {"sash": two, "cord": two, "belt": two, **coat})      # neither name nor place says which is which
        self.assertEqual(out["cord"]["hangs_on"], "sash")
        self.assertIn("together", notes[0])

    def test_what_is_tied_into_the_hair_is_found_on_the_hair(self):
        rows = [thing("ribbon", "hairpiece", []), thing("hair", "hair", [])]
        out, _ = self.go(rows, {"ribbon": box((1, 4, 15, 25)), "hair": box((0, 5, 10, 30))})
        self.assertGreater(self.size("ribbon"), 5)
        self.assertEqual([r["id"] for r in plan.layers([rows[1], rows[0], *GUIDE[:2]])][-2:], ["ribbon", "hair"])


WORN = {"person": box((0, 8, 10, 30), (8, 60, 5, 35), (28, 36, 2, 5), (28, 36, 35, 38)), "face": box((3, 8, 10, 30)), "boots": box((50, 60, 5, 35)), "trousers": box((38, 50, 5, 35)), "leg cloth": box((38, 50, 5, 35)), "coat": box((8, 38, 5, 35)), "green cloth": box((8, 38, 5, 35)),
        "belt": box((24, 27, 5, 35)), "pouch": box((27, 33, 26, 34)), "medal": box((13, 17, 17, 23)), "glove": box((28, 36, 2, 5), (28, 36, 35, 38)), "beard": box((5, 8, 15, 25)), "hair": box((0, 5, 10, 30))}


def seen_box(*spans):
    return box(*spans) > 0


class Colour(unittest.TestCase):
    def test_a_plate_no_word_finds_in_front_is_told_by_its_colour(self):
        def at(top, low, left, right):
            m = np.zeros((200, 140), bool)
            m[top:low, left:right] = True
            return m
        suit, plate, sleeve = at(20, 180, 40, 100), at(90, 120, 40, 60), at(90, 120, 104, 116)
        front = np.full((200, 140, 3), 205.)
        front[suit], front[plate], front[sleeve] = (62, 62, 64), (120, 30, 35), (120, 30, 35)
        side = np.full((200, 140, 3), 205.)
        side[suit], side[plate] = (62, 62, 64), (80, 20, 26)         # the side lies in the shade
        marks = {"suit": {"000": suit, "270": suit & ~plate}, "plate": {"270": plate}, "sleeve": {"000": sleeve}}
        got, said = cover.by_colour(marks, {"000": front, "270": side})
        self.assertEqual(said, [("plate", "000")])
        self.assertGreater((got["plate"]["000"] & plate).sum() / (got["plate"]["000"] | plate).sum(), .8)
        self.assertFalse((got["suit"]["000"] & got["plate"]["000"]).any())
        self.assertTrue((got["sleeve"]["000"] == sleeve).all())      # the same red, but it is the colour of its owner too
        self.assertEqual(cover.by_colour(marks, {"000": front, "270": side}, ["plate"])[1], [])
        shaded = front.copy()
        shaded[90:120, 40:50] = 80, 45, 48                           # half of it in the shade, a dull red between both tones
        cuff = marks["suit"]["000"] | at(90, 96, 101, 107)           # a scrap of the sleeve's edge that was given to the suit
        got = cover.by_colour({**marks, "suit": {**marks["suit"], "000": cuff}, "sleeve": {}}, {"000": shaded, "270": side})[0]["plate"]["000"]
        self.assertGreater((got & plate).sum() / (got | plate).sum(), .85)
        self.assertFalse(got[:, 101:].any())
        flooded = front.copy()
        flooded[88:122, 40:90] = 190, 85, 85                        # a lighter red runs on far beyond the plate
        flooded[plate] = 120, 30, 35
        wide = {"suit": {"000": suit, "270": suit & ~plate}, "plate": {"270": plate}}
        got, said = cover.by_colour(wide, {"000": flooded, "270": side})
        self.assertEqual(said, [("plate", "000")])
        self.assertGreater((got["plate"]["000"] & plate).sum() / (got["plate"]["000"] | plate).sum(), .7)      # the core and not nothing
        behind = {"suit": {"000": suit, "180": suit & ~plate}, "plate": {"180": plate}}      # it lies on the back, in front is a print in its colour
        self.assertEqual(cover.by_colour(behind, {"000": front, "180": side})[1], [])
        sides = {"suit": {"090": suit, "270": suit & ~plate}, "plate": {"270": plate}}
        self.assertEqual([cover.by_colour(sides, {"090": front, "270": side}, (), one)[1] for one in ([], ["plate"])], [[("plate", "090")], []])


class Order(unittest.TestCase):
    def test_answers_that_run_in_a_circle_do_not_turn_the_order(self):
        rows = [thing("belt", "belt", ["belly"], lies_over=[]), thing("jacket", "garment", ["chest", "arms"], lies_over=["belt", "cardigan"]),
                thing("cardigan", "garment", ["chest"], lies_over=["belt", "shirt"]), thing("shirt", "garment", ["chest", "arms"], lies_over=["jacket"]),
                thing("trousers", "legwear", ["hips", "legs"], lies_over=["belt", "shoes"]), thing("shoes", "shoes", ["feet"])]
        at = [x["id"] for x in plan.ordered(rows)].index
        self.assertLess(at("jacket"), at("cardigan"))
        self.assertLess(at("cardigan"), at("shirt"))
        self.assertLess(at("cardigan"), at("belt"))
        self.assertLess(at("belt"), at("trousers"))
        self.assertLess(at("trousers"), at("shoes"))                 # the hem hangs over them

    def test_only_what_lies_on_a_thing_goes_before_it(self):
        """the knee plates touch the cape and go first; the breastplate under the cape does not"""
        rows = [thing("cape", "garment", ["back"], lies_over=[]), thing("plate", "armour", ["chest"], lies_over=[]), thing("knees", "armour", ["legs"], lies_over=["cape"])]
        self.assertEqual([x["id"] for x in plan.ordered(rows)], ["knees", "cape", "plate"])

    def test_stockings_go_inside_the_shoe_also_when_the_answer_forgets_the_feet(self):
        """the name says it; trousers with the same answer keep what was said of the pair"""
        rows = lambda n: [thing(n, "legwear", ["legs"], lies_over=["shoes"]), thing("shoes", "shoes", ["feet"], lies_over=[])]
        order = lambda n: [x["id"] for x in plan.layers(rows(n))]
        self.assertEqual(order("dark_stockings"), ["shoes", "dark_stockings"])
        self.assertEqual(order("trousers"), ["trousers", "shoes"])

    def test_shoes_come_off_before_what_covers_the_feet_in_them(self):
        for lower in (thing("stockings", "legwear", ["legs", "feet"], lies_over=["shoes"]), thing("suit", "garment", ["chest", "arms", "legs", "feet"]), thing("suit", "garment", ["chest", "arms", "legs"])):
            got = [x["id"] for x in plan.ordered([lower, thing("shoes", "shoes", ["feet"])])]
            self.assertEqual(got, ["shoes", lower["id"]])
            self.assertEqual([x["id"] for x in plan.layers([lower, thing("shoes", "shoes", ["feet"])])], got)


    def test_a_gown_or_wide_trousers_over_the_shoes_come_off_first(self):
        for x in (thing("gown", "garment", ["chest", "arms", "hips", "legs", "feet"], lies_over=["shoes"]), thing("trousers", "legwear", ["hips", "legs", "feet"], lies_over=["shoes"])):
            rows = plan.layers([thing("shoes", "shoes", ["feet"]), x])
            self.assertEqual([r["id"] for r in rows], [x["id"], "shoes"])
            self.assertNotIn("two closed feet", json.dumps(rows))


class Under(unittest.TestCase):
    def test_under_boots_there_are_feet_even_when_cloth_covers_them(self):
        """the cloth goes on as around it: around a boot is only the boot"""
        suit = thing("suit", "garment", ["chest", "belly", "arms", "hips", "legs", "feet"], shown=["000", "090", "180", "270"], material="cloth")
        off = {r["id"]: r["take_off"] for r in plan.layers([thing("boots", "boots", ["legs", "feet"]), thing("plates", "armour", ["chest"]), suit])}
        self.assertIn("two closed feet of the same cloth", off["boots"]["under"])
        self.assertIn("two closed feet of the same cloth", off["boots"]["under_180"])
        self.assertNotIn("bare", off["boots"])
        self.assertNotIn("feet", off["plates"]["under"])

    def test_a_belt_under_a_cardigan_does_not_make_it_leather(self):
        seen = dict(shown=["000"])
        rows = [thing("cardigan", "garment", ["chest", "back", "belly", "arms", "shoulders"], lies_over=["belt", "shirt"]), thing("belt", "belt", ["belly"], material="leather", **seen),
                thing("shirt", "garment", ["chest", "back", "belly", "arms", "shoulders"], material="cotton", **seen)]
        under = next(r["take_off"] for r in plan.layers(rows) if r["id"] == "cardigan")["under"]
        self.assertNotIn("leather", under)
        self.assertIn("The belt under it stays", under)
        self.assertLess(under.index("shirt"), under.index("belt"))   # first what most of the place shows


class Vote(unittest.TestCase):
    """three passes over one figure, each with a mistake of its own"""
    def row(self, n, kind="garment", **more):
        return thing(n, kind, ["chest"]) | more

    def test_what_most_passes_say_counts_thing_by_thing_and_pixel_by_pixel(self):
        coat, belt = seen_box((8, 40, 5, 35)), seen_box((24, 27, 5, 35))
        first = ([self.row("coat"), self.row("belt", "belt"), self.row("ghost", "strap")], {"coat": {"000": coat}, "belt": {"000": belt}, "ghost": {"000": seen_box((10, 12, 6, 30))}})
        second = ([self.row("sash", "belt"), self.row("jacket")], {"jacket": {"000": coat & ~belt}, "sash": {"000": belt}})
        third = ([self.row("sash", "belt"), self.row("jacket"), self.row("boots", "boots")], {"jacket": {"000": seen_box((8, 34, 5, 35)) & ~belt}, "sash": {"000": belt}, "boots": {"000": seen_box((50, 60, 5, 35))}})
        rows, marks, notes, _ = vote.voted([first, second, third])
        self.assertEqual([x["id"] for x in rows], ["sash", "jacket", "boots"])      # the belt goes first by two to one, nobody else explains the boots, the ghost goes
        self.assertTrue((marks["sash"]["000"] == belt).all() and (marks["jacket"]["000"] == coat & ~belt).all())
        self.assertIn("ghost", " ".join(notes))
        self.assertIn("left out", " ".join(notes))

    def test_what_would_be_left_out_is_asked_about_once_more(self):
        coat, shirt, belt = seen_box((8, 40, 5, 35)), seen_box((8, 40, 15, 25)), seen_box((24, 27, 5, 35))
        first = ([self.row("coat"), self.row("shirt"), self.row("belt", "belt")], {"coat": {"000": coat & ~shirt}, "shirt": {"000": shirt & ~belt}, "belt": {"000": belt}})
        other = lambda: ([self.row("coat"), self.row("belt", "belt")], {"coat": {"000": coat & ~belt}, "belt": {"000": belt}})
        passes, seen = [first, other(), other()], []

        def says(word):
            return lambda few: seen.append(few) or dict.fromkeys(few, word)
        rows, marks, notes, _ = vote.voted(passes, says("own"))
        self.assertEqual({x["id"] for x in rows}, {"coat", "shirt", "belt"})
        self.assertGreater((marks["shirt"]["000"] & shirt).sum(), .8 * (shirt & ~belt).sum())      # its place is its own now
        self.assertIn("thing of its own", " ".join(notes))
        (x, got, on), = seen[0].values()
        self.assertEqual((x["id"], on["id"]), ("shirt", "coat"))
        rows, _, notes, _ = vote.voted(passes, says("part"))
        self.assertNotIn("shirt", {x["id"] for x in rows})
        self.assertIn("part of coat", " ".join(notes))
        self.assertIn("nobody knows", " ".join(vote.voted(passes, says(None))[2]))      # never lost without a word

    def test_a_thing_of_another_pass_brings_its_place_its_name_and_what_carries_it(self):
        belt, bag, coat = seen_box((24, 27, 5, 35)), seen_box((27, 33, 26, 34)), seen_box((8, 24, 5, 35))
        lead = ([self.row("bag", "garment"), self.row("belt", "belt")], {"bag": {"000": coat}, "belt": {"000": belt}})
        with_ = lambda: ([self.row("band", "belt"), self.row("bag", "pouch", hangs_on="band"), self.row("coat")], {"band": {"000": belt}, "bag": {"000": bag}, "coat": {"000": coat}})
        rows, marks, _, _ = vote.voted([lead, with_(), with_()])
        self.assertEqual({x["id"]: x.get("hangs_on") for x in rows}, {"band": None, "bag": "band", "coat": None})
        lead[0].append(self.row("boots", "boots"))
        lead[1]["boots"] = {"000": seen_box((50, 60, 5, 35))}
        rows, _, _, _ = vote.voted([lead, lead, with_()])
        self.assertEqual({x["id"]: x.get("hangs_on") for x in rows}, {"bag": None, "belt": None, "bag_2": "belt", "boots": None})

    def test_what_its_words_also_hit_keeps_the_names_of_the_joined_list(self):
        coat, legs = seen_box((8, 30, 5, 35)), seen_box((30, 55, 5, 35))
        one = lambda a, b, less: ([self.row(a, less=[b] if less else []), self.row(b, "legwear")], {a: {"000": coat}, b: {"000": legs}})
        lead, other = one("coat", "trousers", False), one("shirt", "hose", True)
        lead[1]["coat"] = {"000": seen_box((58, 60, 5, 9))}          # another place: the shirt comes from the other passes
        rows, _, _, _ = vote.voted([lead, other, other])
        self.assertEqual({x["id"]: x.get("less") for x in rows}["shirt"], [next(x["id"] for x in rows if x["type"] == "legwear")])

    def test_a_thing_one_pass_saw_gets_only_what_is_left_over(self):
        coat, scarf = seen_box((10, 40, 5, 35)), seen_box((4, 14, 10, 30))
        half = coat & ~seen_box((10, 14, 10, 30))
        one = lambda m: ([self.row("coat")], {"coat": {"000": m}})
        lead = ([self.row("coat"), self.row("scarf", "scarf")], {"coat": {"000": half}, "scarf": {"000": scarf}})
        _, marks, notes, _ = vote.voted([lead, one(coat), one(coat)])
        self.assertTrue((marks["coat"]["000"] == coat).all() and (marks["scarf"]["000"] == scarf & ~coat).all())
        self.assertIn("kept", " ".join(notes))

    def test_a_thing_one_pass_saw_does_not_block_the_order_of_the_others(self):
        at = {"a": seen_box((5, 15, 5, 35)), "g": seen_box((20, 30, 5, 35)), "b": seen_box((35, 45, 5, 35))}
        made = lambda names: ([self.row(n) for n in names], {n: {"000": at[n]} for n in names})
        rows = vote.voted([made("agb"), made("ba"), made("ba")])[0]
        self.assertEqual([x["id"] for x in rows], ["b", "a", "g"])

    def test_the_notes_of_a_pass_come_with_the_names_of_the_joined_list(self):
        coat, legs = seen_box((8, 30, 5, 35)), seen_box((30, 55, 5, 35))
        lead = ([self.row("coat"), self.row("hose", "legwear")], {"coat": {"000": coat}, "hose": {"000": legs}})
        other = ([self.row("jacket"), self.row("coat", "legwear")], {"jacket": {"000": coat}, "coat": {"000": legs}})
        names = vote.voted([lead, other, lead])[3]
        self.assertEqual(names[1], {"jacket": "coat", "coat": "hose"})
        self.assertEqual(vote.renamed("jacket: its mark also shows a jacket, look at it", names[1]), "coat: its mark also shows a jacket, look at it")
        self.assertEqual(vote.renamed("jacket (red jacket): its words only find other things, the mark of coat covers it, look at them", names[1]), "coat (red jacket): its words only find other things, the mark of hose covers it, look at them")
        self.assertEqual(vote.renamed("jacket and coat cannot be told apart in the pictures", names[1]), "coat and hose cannot be told apart in the pictures")

    def test_one_pass_is_taken_as_it_is(self):
        rows = [self.row("coat")]
        self.assertEqual(vote.voted([(rows, {"coat": {}})]), (rows, {"coat": {}}, [], [{"coat": "coat"}]))


class Buried(unittest.TestCase):
    def test_a_shirt_that_shows_only_its_collar_lies_on_nothing(self):
        figure, collar, vest = seen_box((0, 60, 5, 35)), seen_box((8, 11, 17, 23)), seen_box((11, 30, 16, 24))
        jacket = seen_box((9, 30, 5, 35)) & ~collar & ~vest
        rows = [thing("jacket", "garment", ["chest", "belly"], lies_over=["vest"]), thing("vest", "garment", ["chest", "belly"], lies_over=["shirt"]),
                thing("shirt", "garment", ["chest", "belly"], lies_over=["jacket", "vest", "belt"]), thing("belt", "belt", ["belly"])]
        marks = {"jacket": {"000": jacket}, "vest": {"000": vest}, "shirt": {"000": collar}}
        self.assertEqual(cover.buried(rows, marks, {"000": figure}), ([("shirt", "jacket"), ("shirt", "vest")], []))
        rows[0]["lies_over"] = ["vest"]
        rows += [thing("collar", "collar", ["neck"], lies_over=["jacket"])]
        rows[2]["lies_over"].append("collar")                        # and so it would still come off before the jacket
        for n, o in cover.buried(rows, marks, {"000": figure})[0]:
            rows = wardrobe.turned(rows, n, o)
        at = [x["id"] for x in plan.ordered(rows)].index
        self.assertLess(at("jacket"), at("shirt"))
        self.assertLess(at("vest"), at("shirt"))
        apron = thing("shirt", "garment", ["belly"], lies_over=["jacket"])                    # small, but all of it is seen where it is worn
        self.assertEqual(cover.buried([rows[0], apron], {"jacket": {"000": jacket}, "shirt": {"000": seen_box((20, 30, 8, 32))}}, {"000": figure}), ([], []))

    def test_a_shirt_in_the_opening_of_a_jacket_is_under_it_and_a_narrow_strip_on_top_is_left_as_said(self):
        figure = seen_box((0, 60, 5, 35))
        wedge = np.zeros((60, 40), bool)
        for y in range(8, 17):
            wedge[y, 20 - (17 - y) // 2:21 + (17 - y) // 2] = True
        jacket = seen_box((9, 30, 5, 35)) & ~wedge
        rows = [thing("shirt", "garment", ["chest", "belly"], lies_over=["jacket"]), thing("jacket", "garment", ["chest", "belly"])]
        self.assertEqual(cover.buried(rows, {"shirt": {"000": wedge}, "jacket": {"000": jacket}}, {"000": figure}), ([("shirt", "jacket")], []))
        for top in (8, 9, 14):                                       # over the shoulder up to the neck, level with the robe, or lower
            strips = (seen_box((top, 30, 14, 15)) | seen_box((top, 30, 24, 25))) & figure
            robe = seen_box((9, 60, 5, 35)) & ~strips
            for kind in ("garment", "armour"):
                rows = [thing("stole", kind, ["chest", "belly"], lies_over=["robe"]), thing("robe", "garment", ["chest", "belly", "legs"])]
                self.assertEqual(cover.buried(rows, {"stole": {"000": strips}, "robe": {"000": robe}}, {"000": figure}), ([], [("stole", "robe")]))


class Natural(unittest.TestCase):
    GROWN = [{"id": "horns", "name": "brown horns", "colour": "#8d7c6c", "parts": {"horns": "curled horns"}, "area": {"000": "h.png"}},
             {"id": "tail", "name": "grey tail", "colour": "#5c6873", "parts": {"tail": "long tail"}}, {"id": "mane", "name": "dark mane", "colour": "#202020", "parts": {"mane": "mane"}},
             {"id": "shell", "name": "large pink shell", "colour": "#957375", "parts": {"shell": "pink shell"}}]

    def test_what_a_human_dummy_lacks_comes_off_after_the_clothes_and_before_the_hair(self):
        off, stays = plan.natural(self.GROWN)
        rows = plan.before_hair(plan.layers([thing("shirt", "garment", ["chest", "back", "arms"]), thing("hair", "hair", [])]), off)
        self.assertEqual([x["id"] for x in rows], ["shirt", "shell", "tail", "horns", "hair"])
        self.assertEqual([x["id"] for x in stays], ["mane"])
        row = {x["id"]: x for x in rows}
        self.assertTrue(all(row[k]["natural"] and row[k]["role"] == "natural" for k in ("shell", "tail", "horns")) and "natural" not in row["shirt"])
        self.assertEqual((row["shell"]["form"], row["tail"]["form"]), ("object", "limb"))
        self.assertTrue(row["shell"]["take_off"]["bare"] and "grey dummy" in row["shell"]["take_off"]["under"])      # never skin on the trunk
        self.assertNotIn("bare", row["horns"]["take_off"])
        self.assertEqual((row["horns"]["take_off"]["area"], row["horns"]["take_off"]["short"]), ({"000": "h.png"}, "the horns"))
        self.assertEqual([x["id"] for x in plan.before_hair(rows, off)], [x["id"] for x in rows])      # none of them twice
        self.assertEqual([x["id"] for x in plan.before_hair(plan.layers([thing("shirt", "garment", ["chest"])]), off)], ["shirt", "shell", "tail", "horns"])

    def test_a_part_over_a_piece_comes_off_before_it(self):
        size, box = (200, 200), lambda *boxes: np.any([np.pad(np.ones((y1 - y0, x1 - x0), bool), ((y0, 200 - y1), (x0, 200 - x1))) for y0, y1, x0, x1 in boxes], 0)
        rows = [thing("shirt", "garment", ["chest", "back", "shoulders", "arms"]), thing("gloves", "gloves", ["hands"]), thing("trousers", "legwear", ["hips", "legs"])]
        back = box((40, 110, 60, 140))
        marks = {"shell": {"000": box((40, 110, 55, 60), (40, 110, 140, 145)), "180": back}, "tail": {"180": box((130, 180, 95, 105))},
                 "shirt": {"000": box((40, 110, 60, 140)), "180": box((50, 80, 40, 60), (50, 80, 140, 160))},      # two sleeves
                 "gloves": {"180": box((90, 100, 20, 30), (90, 100, 170, 180))}, "trousers": {"180": box((110, 190, 60, 140)) & ~box((130, 180, 95, 105))}}
        grown = wardrobe.carries(self.GROWN, rows, marks)
        self.assertEqual({x["id"]: x["lies_over"] for x in grown if x.get("lies_over")}, {"shell": ["shirt"]})      # it stands between the hands as well, but touches none; the tail parts nothing
        off = plan.natural(grown, rows)[0]
        order = [x["id"] for x in plan.before_hair(plan.layers(rows), off)]
        self.assertLess(order.index("shell"), order.index("shirt"))
        self.assertLess(order.index("trousers"), order.index("tail"))
        shell = next(x for x in off if x["id"] == "shell")["take_off"]
        self.assertNotIn("bare", shell)                              # the shirt goes on under it, not the dummy
        self.assertNotIn("dummy", shell["under"] + shell["under_180"])


class OtherSide(unittest.TestCase):
    def test_what_sticks_out_on_one_side_sticks_out_on_the_other(self):
        box = lambda y0, y1, x0, x1: np.pad(np.ones((y1 - y0, x1 - x0), bool), ((y0, 400 - y1), (x0, 200 - x1)))
        trunk, face, loop = box(80, 380, 70, 130), box(20, 80, 80, 120), {"090": box(200, 240, 50, 70), "270": box(200, 240, 130, 150)}
        figures = {"000": trunk | face, **{a: trunk | face | m for a, m in loop.items()}}
        def sheet(folder, tone):
            for a, m in figures.items():
                p = np.full((400, 200, 3), 200, "uint8")
                p[trunk], p[face] = (40, 60, 90), (220, 170, 140)
                if a in loop:
                    p[loop[a]] = tone if a == "270" else (180, 160, 120)
                Image.fromarray(p).save(Path(folder) / f"{a}.png")
            return {a: Path(folder) / f"{a}.png" for a in figures}
        marks = {"coat": dict.fromkeys(figures, trunk), "rope": {"090": loop["090"]}}
        with tempfile.TemporaryDirectory() as d:
            got, told = look.other_side(marks, figures, sheet(d, (50, 35, 30)))
            self.assertEqual(told, [("rope", "270")])
            self.assertGreater((got["rope"]["270"] & loop["270"]).sum(), .7 * loop["270"].sum())
            self.assertFalse((got["rope"]["270"] & ~loop["270"]).any())
            self.assertNotIn("270", marks["rope"])
            self.assertEqual(look.other_side(marks, figures, sheet(d, (220, 170, 140)))[1], [])      # a hand in that place is no rope
            self.assertEqual(look.other_side({**marks, "bag": {"270": loop["270"]}}, {**figures}, sheet(d, (50, 35, 30)))[1], [])      # another thing explains it


class Rooted(unittest.TestCase):
    """what grows on the body leaves the list, what is fixed to a thing goes into it, a small jewel is only named"""
    NONE = {k: None for k in plan.KINDS}

    def ask(self, rows, marks, says, words=None, brief=""):
        whole = {a: np.any([m[a] for m in marks.values() if a in m] or [seen_box((0, 60, 5, 35))], 0) for a in plan.ANGLES}
        self.asked = []
        def answer(pictures, text, seed=0):
            self.asked.append(text)
            return says[seed % len(says)] if "Say in small" in text else {"over": []}
        def found(views, work, asked):
            return {a: {n: whole[a] if w == "person" else (words or {}).get(w, {}).get(a, whole[a] & False) for n, w in asked.items()} for a in views}
        with tempfile.TemporaryDirectory() as t:
            views = {a: Path(t) / f"view_{a}.png" for a in plan.ANGLES}
            for p in views.values():
                Image.new("RGB", (40, 60), (120, 90, 60)).save(p)
            with mock.patch.object(wardrobe, "more", answer), mock.patch.object(wardrobe, "search", found), mock.patch.object(wardrobe, "LEAST", 5):
                return wardrobe.rooted(rows, marks, views, Path(t) / "work", brief)

    def test_a_shell_and_a_tail_stay_on_and_horns_nobody_listed_get_their_mark(self):
        shell, horns, shirt, tail = seen_box((4, 30, 5, 35)), seen_box((0, 4, 10, 30)), seen_box((30, 40, 10, 30)), seen_box((40, 58, 18, 22))
        rows = [thing("belt", "belt", ["belly"], lies_over=["shell"]), thing("shell", "armour", ["back"]), thing("shirt", "garment", ["chest"], lies_over=["shell"]), thing("hair", "hair", [], name="grey tail")]
        marks = {"shell": {"180": shell | horns}, "shirt": {"180": shirt | seen_box((28, 30, 10, 14))}, "hair": {"180": tail}, "belt": {"000": seen_box((40, 42, 5, 35))}}
        grown = {**self.NONE, "horns": {"name": "brown horns", "find": "curled horns", "id": None}, "tail": {"name": "grey tail", "find": "tail", "id": "hair"}, "shell": {"name": "pink shell", "find": "shell", "id": "shell"},
                 "spikes": {"name": "white spikes", "find": "spikes", "id": None}}
        says = [{"things": [{"n": 1, "is": "grown"}, {"n": 2, "is": "grown"}], "grown": grown, "small": []}]
        got, marks, parts, notes = self.ask(rows, marks, says, {"curled horns": {"180": horns}, "brown horns": {"180": horns}, "horns": {"180": horns}, "shell": {"180": shell}, "pink shell": {"180": shell}, "brown shell": {"180": shell}}, "An old beast with a shell.")
        self.assertEqual([x["id"] for x in got], ["belt", "shirt"])
        self.assertEqual({p["id"] for p in parts}, {"horns", "shell", "tail"})
        self.assertEqual([x["lies_over"] for x in got], [[], []])
        self.assertTrue((marks["horns"]["180"] == horns).all())
        self.assertFalse((marks["shell"]["180"] & horns).any())
        self.assertFalse((marks["shirt"]["180"] & marks["shell"]["180"]).any())      # nothing worn keeps a pixel of it
        self.assertEqual(sum("grows on the body" in n for n in notes), 3)
        self.assertIn("An old beast with a shell.", self.asked[0])

    def test_a_shell_the_brief_calls_a_costume_is_a_garment(self):
        rows, marks = [thing("shell", "armour", ["back"])], {"shell": {"180": seen_box((4, 30, 5, 35))}}
        got, after, parts, _ = self.ask(rows, marks, [{"things": [{"n": 1, "is": "worn"}], "grown": self.NONE, "small": []}])
        self.assertEqual(([x["id"] for x in got], parts), (["shell"], []))
        self.assertEqual([x["id"] for x in self.ask(rows, marks, [None])[2]], ["shell"])                                                 # without an answer its name counts
        self.assertEqual(self.ask([thing("hat", "hat", [], name="horned helmet")], {"hat": {"000": seen_box((0, 9, 9, 30))}}, [None])[2], [])

    def test_a_collar_of_another_cloth_is_a_part_of_the_jacket_and_a_scarf_is_none(self):
        jacket, collar, scarf = seen_box((12, 30, 5, 35)), seen_box((9, 10, 14, 26)) | seen_box((10, 12, 10, 30)), seen_box((6, 9, 14, 26))
        rows = [thing("collar", "collar", ["neck"], lies_over=["jacket"]), thing("scarf", "collar", ["neck"], lies_over=["collar"]), thing("jacket", "garment", ["chest", "arms"], lies_over=["shirt"]), thing("shirt", "garment", ["chest"], lies_over=["collar"])]
        marks = {"collar": {"000": collar}, "scarf": {"000": scarf}, "jacket": {"000": jacket}}
        says = [{"things": [{"n": 1, "is": "fixed", "to": "jacket"}, {"n": 2, "is": "worn", "to": None}], "grown": self.NONE, "small": [{"name": "silver clasp", "on": "jacket"}]}] * 2 + [None]
        got, marks, parts, notes = self.ask(rows, marks, says)
        self.assertEqual([x["id"] for x in got], ["scarf", "jacket", "shirt"])
        self.assertTrue((marks["jacket"]["000"] == (jacket | collar)).all())
        of = {x["id"]: x for x in got}
        self.assertEqual((of["jacket"]["covers"], of["jacket"]["name"], of["scarf"]["lies_over"]), (["neck", "chest", "arms"], "brown jacket with brown collar", ["jacket"]))
        self.assertIn("silver clasp on the jacket: small jewellery, no layer of its own", notes)

    def test_the_bow_at_the_back_goes_with_the_apron(self):
        front, side, bow, dress = seen_box((12, 50, 10, 30)), seen_box((20, 50, 5, 15)), seen_box((24, 28, 8, 32)), seen_box((10, 55, 5, 35))
        rows = [thing("apron", "garment", ["chest", "hips"]), thing("dress", "garment", ["shoulders", "chest", "hips"], lies_over=[]), thing("sash", "belt", ["belly"], lies_over=["dress"]), thing("belt", "belt", ["belly"], lies_over=["dress"])]
        marks = {"apron": {"000": front, "090": side}, "sash": {"180": bow, "090": seen_box((24, 28, 15, 35))}, "dress": {"000": dress & ~front, "180": dress & ~bow},
                 "belt": {"000": seen_box((28, 30, 10, 30)), "180": seen_box((28, 30, 8, 32))}}
        got, marks, _, notes = self.ask(rows, marks, [{"things": [{"n": 1, "is": "worn"}], "grown": self.NONE, "small": []}])
        self.assertEqual([x["id"] for x in got], ["apron", "dress", "belt"])      # what goes round in front as well is a belt
        self.assertTrue((marks["apron"]["180"] == bow).all())
        self.assertIn("sash (brown sash): belongs to apron, it comes off with it", notes)

    def test_under_a_closed_helmet_stands_the_dummy_and_the_visor_is_no_face(self):
        shell, visor = seen_box((0, 12, 10, 30)) & ~seen_box((3, 9, 15, 25)), seen_box((3, 9, 15, 25))
        rows = [thing("helmet", "hat", []), thing("gloves", "gloves", ["hands"]), thing("suit", "garment", ["chest", "arms"])]
        marks = {"helmet": {"000": shell}, "gloves": {"000": seen_box((30, 34, 0, 5))}, "suit": {"000": seen_box((12, 50, 5, 35))}}
        for face, closed in (("closed", True), ("seen", False)):
            got, after, _, notes = self.ask([dict(x) for x in rows], marks, [{"grown": self.NONE, "small": [], "face": face}], {"face": {"000": visor}})
            self.assertEqual(bool((after["helmet"]["000"] & visor).any()), closed)
            of = {r["id"]: r["take_off"] for r in plan.layers(got)}
            self.assertEqual(wardrobe.hidden(got), {"keep": {}} if closed else {})
            self.assertEqual((of["helmet"].get("bare"), of["helmet"].get("beside")), (True, "") if closed else (None, None))
            self.assertEqual("shows" in of["gloves"], not closed)   # bare skin under the gloves only where skin is seen
            told = undress.figure({**PERSON, "layers": plan.layers(got), **wardrobe.hidden(got)}, self_ := Path("s"), self_, self_)
            self.assertEqual(told.get("keep", "as ever"), {} if closed else "as ever")
        self.assertIn("bald", of["helmet"]["under"])
        self.assertIn("grey hair goes on", plan.layers([rows[0], thing("hair", "hair", [], name="grey hair")])[0]["take_off"]["under"])
        self.assertNotIn("Say in face", plan.belongs(rows[1:], []))
        self.assertEqual(wardrobe.hidden([{**rows[0], "closed": True}]), {"keep": {"hand": "hand"}})

    def test_a_kerchief_falls_over_an_apron_and_goes_under_a_coat(self):
        for covers, first in ((["chest", "belly", "hips"], "scarf"), (["shoulders", "chest", "arms"], "top")):
            rows = [thing("top", "garment", covers, lies_over=["scarf"]), thing("scarf", "collar", ["neck"])]
            self.assertEqual(plan.ordered(rows)[0]["id"], first)

    def test_a_skirt_does_not_come_off_with_its_belt(self):
        rows = plan.layers([thing("belt", "belt", ["belly"]), thing("pouch", "pouch", ["hips"], hangs_on="belt"), thing("shirt", "garment", ["chest", "back", "shoulders", "arms"]),
                            thing("skirt", "legwear", ["hips", "legs"], hangs_on="belt")])
        row = {x["id"]: x for x in rows}
        self.assertEqual((row["pouch"].get("with"), row["skirt"].get("with")), ("belt", None))
        self.assertNotIn("bare", row["belt"]["take_off"])            # the skirt reaches up to the waist, no body comes out under the belt
        self.assertEqual(list(row["belt"]["take_off"]["parts"]), ["belt", "pouch"])
        self.assertIn("skirt", row["skirt"]["take_off"]["parts"])

    def test_a_waistcoat_hangs_on_the_shoulders_and_a_shirt_has_sleeves(self):
        covers = lambda name, zones, **more: plan.reach(thing("x", "garment", zones, name=name, **more))["covers"]
        self.assertEqual(covers("red waistcoat", ["chest", "back"]), ["shoulders", "chest", "back"])
        self.assertEqual(covers("blue shirt", ["chest", "back"]), ["shoulders", "chest", "back", "arms"])
        self.assertEqual(covers("red knitted cardigan", ["chest", "back"]), ["shoulders", "chest", "back", "arms"])
        for name in ("sleeveless jacket", "sweater vest", "knitted sweater vest", "vest worn over the shirt", "wool waistcoat"):
            self.assertNotIn("arms", covers(name, ["chest", "back"]), name)
        self.assertNotIn("arms", covers("blue shirt", ["chest", "back"], looks="A sleeveless shirt."))
        self.assertEqual(covers("black corset", ["chest", "back"]), ["chest", "back"])
        self.assertEqual(covers("white apron", ["chest", "belly"]), ["chest", "belly"])

    def test_a_cape_comes_off_before_what_closes_over_the_chest(self):
        rows = [thing("shoulders", "armour", ["shoulders"], lies_over=["cape", "plate"]), thing("plate", "armour", ["chest", "back"], lies_over=["tunic"]), thing("tunic", "garment", ["chest", "arms"], lies_over=["cape"]), thing("cape", "garment", ["back"])]
        self.assertEqual([x["id"] for x in plan.ordered(rows)], ["shoulders", "cape", "plate", "tunic"])

    def test_an_arm_plate_sits_on_the_sleeve_unless_somebody_says_otherwise(self):
        for says, first in (([], "plate"), (["plate"], "coat")):
            rows = [thing("coat", "garment", ["chest", "arms"], lies_over=says), thing("plate", "armour", ["arms"])]
            self.assertEqual(plan.ordered(rows)[0]["id"], first)

    def test_a_standing_collar_under_other_armour_is_no_trim(self):
        coat, wide = seen_box((14, 40, 5, 35)), seen_box((9, 11, 15, 25)) | seen_box((11, 14, 10, 30))
        turned = {"collar": {"000": wide}, "coat": {"000": coat}}
        x = thing("collar", "collar", ["neck"])
        self.assertTrue(wardrobe.trims(x, "coat", turned))
        plates = seen_box((14, 20, 5, 18)) | seen_box((14, 20, 22, 35))
        self.assertFalse(wardrobe.trims(x, "coat", {**turned, "coat": {"000": coat & ~plates}, "plates": {"000": plates}}))      # another layer covers its lower edge
        self.assertFalse(wardrobe.trims(x, "coat", {**turned, "collar": {"000": seen_box((9, 14, 15, 25))}}))                       # it stands up in one width
        cuffs = {"cuffs": {"000": seen_box((40, 44, 5, 35))}, "coat": {"000": coat}, "gloves": {"000": seen_box((44, 50, 5, 35))}}
        self.assertTrue(wardrobe.trims(thing("cuffs", "cuffs", ["arms"]), "coat", cuffs))
        says = [{"things": [{"n": 1, "is": "fixed", "to": "coat"}], "grown": self.NONE, "small": []}]
        rows = [x, thing("coat", "garment", ["chest"]), thing("plates", "armour", ["shoulders"])]
        got = self.ask(rows, {**turned, "coat": {"000": coat & ~plates}, "plates": {"000": plates}}, says)[0]
        self.assertIn("collar", [r["id"] for r in got])

    def test_the_wider_piece_at_the_wrist_lies_on_top_whatever_was_said(self):
        box = lambda y, y2, x, x2: np.pad(np.ones((y2 - y, x2 - x), bool), ((y, 1000 - y2), (x, 400 - x2)))
        wide, slim = box(300, 500, 100, 180), box(300, 500, 115, 165)
        hand_slim, hand_wide = box(500, 600, 115, 165), box(500, 600, 100, 180)
        for arm, hand, top in ((wide, hand_slim, "plate"), (slim, hand_wide, "gloves"), (wide, hand_wide, None)):
            for said in ("gloves", "plate"):
                row = lambda n, t, o: thing(n, t, ["arms"] if t == "armour" else ["hands"], **({"name": "forearm plate"} if t == "armour" else {}), lies_over=[o] if n == said else [])
                got = wardrobe.wrists([row("gloves", "gloves", "plate"), row("plate", "armour", "gloves")], {"plate": {"000": arm}, "gloves": {"000": hand}})
                self.assertEqual(plan.ordered(got)[0]["id"], top or said, (top, said))

    def test_what_lies_in_the_shadow_of_a_thing_is_under_it(self):
        y, x = np.mgrid[:1000, :600]
        shirt, belt = (abs(x - 300) < 100) & (y > 200) & (y < 500), (abs(x - 300) < 100) & (y >= 500) & (y < 540)
        legs = (abs(x - 300) < 100) & (y >= 540) & (y < 1000)
        plain = np.where(shirt, 150., np.where(belt, 110., np.where(legs, 90., 200.)))
        dark = np.where(shirt, 150 * (1 - .75 * np.exp(-(500 - y) / 5.)), plain)
        hatched = np.where(shirt & (y % 8 < 4), dark * .3, dark)
        rows = [thing("shirt", "garment", ["chest", "belly"], lies_over=["belt"]), thing("belt", "belt", ["belly"]), thing("legs", "legwear", ["hips", "legs"])]
        marks = {"shirt": {"000": shirt}, "belt": {"000": belt}, "legs": {"000": legs}}
        for picture, first in ((dark, "belt"), (plain, "shirt"), (hatched, "shirt")):
            with tempfile.TemporaryDirectory() as d:
                Image.fromarray(picture.clip(0, 255).astype("uint8")).save(Path(d) / "v.png")
                got, said = wardrobe.shaded(rows, marks, {"000": Path(d) / "v.png"})
            over = {r["id"]: r["lies_over"] for r in got if r.get("lies_over")}
            self.assertEqual(over, {"belt": ["shirt"]} if first == "belt" else {"shirt": ["belt"]})
            self.assertEqual(len(said), first == "belt")

    def test_a_loose_scrap_goes_to_its_neighbour_and_an_edge_beside_skin_to_nobody(self):
        figure = np.ones((100, 100), bool)
        box = lambda y, y2, x, x2: np.pad(np.ones((y2 - y, x2 - x), bool), ((y, 100 - y2), (x, 100 - x2)))
        shell, shirt = box(0, 40, 0, 60) & ~box(10, 13, 10, 13), box(40, 80, 0, 60) | box(10, 13, 10, 13) | box(90, 91, 80, 95) | box(50, 60, 70, 80)
        got = wardrobe.tidy({"shell": {"000": shell}, "shirt": {"000": shirt}, "ring": {"000": box(95, 97, 95, 97)}}, {"000": figure}, ["ring"])
        self.assertTrue((got["shell"]["000"] == box(0, 40, 0, 60)).all())
        self.assertTrue((got["shirt"]["000"] == (box(40, 80, 0, 60) | box(50, 60, 70, 80))).all())
        self.assertIn("ring", got)


class Hems(unittest.TestCase):
    """a short piece that hangs over a long one, both in one mark"""
    def split(self, says, words, **more):
        mark, up, low = seen_box((20, 50, 8, 32)), seen_box((20, 34, 8, 32)), seen_box((34, 50, 8, 32))
        where = {"short plates": up, "long skirt": low, "white shirt": seen_box((5, 20, 8, 32)), "tiny pocket": seen_box((25, 28, 18, 24))}
        piece = lambda w: {"name": w, "find": w, "looks": f"A {w}.", **more.get(w.split()[0], {})}
        answers = [{"things": [{"n": 1, "hems": n, **({"upper": piece(words[0]), "lower": piece(words[1])} if n == 2 else {})}]} if n else None for n in says]
        rows = [thing("belt", "belt", ["belly"], lies_over=["skirt"]), thing("skirt", "armour", ["hips", "legs"], lies_over=["shirt"], less=[], hangs_on="belt", colour="#ffffff"), thing("pouch", "pouch", ["hips"], hangs_on="skirt"), thing("shirt", "garment", ["chest"]), thing("knees", "armour", ["legs"])]
        with tempfile.TemporaryDirectory() as d:
            views = {a: Path(d) / f"view_{a}.png" for a in ("000", "090", "180", "270")}
            for p in views.values():
                Image.new("RGB", (40, 60), (120, 90, 70)).save(p)
            with mock.patch.object(wardrobe, "more", lambda pictures, text, seed=0: answers[seed]), mock.patch.object(wardrobe, "LEAST", 5), \
                    mock.patch.object(wardrobe, "search", lambda views, work, asked: {a: {n: where.get(w, mark & False) & (a == "000") for n, w in asked.items()} for a in views}):
                return wardrobe.parted(rows, {"skirt": {"000": mark, "090": mark}, "belt": {"000": seen_box((17, 20, 8, 32))}}, views, Path(d) / "work"), mark, up

    def test_two_of_three_answers_and_the_pictures_make_two_layers(self):
        (rows, marks, notes), mark, up = self.split([2, 1, 2], ("short plates", "long skirt"))
        self.assertEqual([x["id"] for x in rows], ["belt", "skirt_over", "skirt_under", "pouch", "shirt", "knees"])
        self.assertEqual({x["id"]: x.get("hangs_on") for x in rows}, {"belt": None, "skirt_over": "belt", "skirt_under": None, "pouch": "skirt_over", "shirt": None, "knees": None})
        self.assertEqual(rows[2]["colour"], "#785a46")
        self.assertEqual(plan.faults(rows), [])
        self.assertEqual(rows[0]["lies_over"], ["skirt_over", "skirt_under"])
        self.assertEqual(rows[1]["lies_over"], ["shirt", "skirt_under"])
        self.assertTrue((marks["skirt_over"]["000"] == up).all() and (marks["skirt_over"]["000"] ^ marks["skirt_under"]["000"] == mark).all())
        self.assertGreater((marks["skirt_over"]["090"] & up).sum() / (marks["skirt_over"]["090"] | up).sum(), .9)      # no word finds it from the side
        self.assertFalse((marks["skirt_over"]["090"] & marks["skirt_under"]["090"]).any())
        self.assertIn("view 090", notes[0])
        self.assertNotIn("skirt", marks)
        self.assertIn("two pieces, one over the other", notes[0])
        self.assertEqual([x["id"] for x in plan.layers(rows)][:4], ["belt", "pouch", "skirt_over", "skirt_under"])

    def test_a_word_that_finds_the_other_piece_counts_for_that_one(self):
        """asked for the plates, the search marks the skirt under them: the rest is the plates. Trousers end on two legs and are never split."""
        mark, low = seen_box((20, 50, 8, 32)), seen_box((34, 50, 8, 32))
        ups, lows = wardrobe.pieces([low, low, seen_box((25, 28, 18, 24)), seen_box((0, 60, 0, 40)), mark], mark)
        self.assertEqual((len(ups), len(lows)), (0, 2))
        self.assertTrue(wardrobe.legs_apart(mark & ~seen_box((30, 60, 15, 25))))
        self.assertFalse(wardrobe.legs_apart(mark))

    def test_each_piece_covers_only_what_it_reaches(self):
        """a coat over a skirt: the skirt is not on the chest, and under the coat the shirt comes out"""
        says = {"short": {"covers": ["hips", "belly"], "type": "armour", "material": "metal"}, "long": {"covers": ["hips", "legs", "chest"], "type": "legwear", "material": "wool"}}
        rows = self.split([2, 2, 2], ("short plates", "long skirt"), **says)[0][0]
        self.assertEqual([(x["type"], x["material"], x["covers"]) for x in rows[1:3]], [("armour", "metal", ["hips"]), ("legwear", "wool", ["hips", "legs"])])
        rows = self.split([2, 2, 2], ("short plates", "long skirt"))[0][0]      # no answer: by where the mark lies
        self.assertIn("legs", rows[2]["covers"])
        self.assertIn("hips", rows[1]["covers"])

    def test_it_stays_one_thing_without_a_majority_or_when_the_pictures_say_otherwise(self):
        for says, words, note in (([2, 1, None], ("short plates", "long skirt"), None), ([1, 1, 1], ("short plates", "long skirt"), None),
                                  ([2, 2, 2], ("white shirt", "long skirt"), "stays one thing"),       # the upper piece is another thing of the figure
                                  ([2, 2, 2], ("tiny pocket", "long skirt"), "stays one thing"), ([2, 2, 2], ("long skirt", "short plates"), "stays one thing")):
            (rows, marks, notes), mark, _ = self.split(says, words)
            self.assertEqual([x["id"] for x in rows], ["belt", "skirt", "pouch", "shirt", "knees"])
            self.assertTrue((marks["skirt"]["000"] == mark).all())
            self.assertEqual([note in n for n in notes], [True] if note else [])


class Built(unittest.TestCase):
    """a figure that is not built like a man"""
    def test_a_mark_most_words_agree_on_is_not_cut_to_where_a_man_wears_it(self):
        figure, low = seen_box((0, 60, 5, 35)), seen_box((27, 37, 5, 35))
        belt = thing("belt", "belt", ["belly"])
        got = cover.claims(belt, {0: low, 1: low, 2: low}, figure, figure & False, least=5)
        self.assertEqual(int(got[0][0].sum()), int(low.sum()))
        far = seen_box((29, 60, 5, 35))
        got = cover.claims(belt, {0: low, 1: far, 2: seen_box((20, 24, 5, 35))}, figure, figure & False, least=5)
        self.assertLess(int(got[0][0].sum()), int(low.sum()))
        self.assertNotIn(1, got)

    def test_the_outline_of_the_sheet_counts_and_not_the_search_for_a_person(self):
        with tempfile.TemporaryDirectory() as d:
            view = Path(d) / "view_000.png"
            Image.new("RGB", (40, 60)).save(view)
            self.assertIsNone(look.outline(view))
            cut = np.zeros((60, 40, 4), "uint8")
            cut[10:50, 5:30, 3] = 255
            Image.fromarray(cut).save(Path(d) / "cut_000.png")
            self.assertEqual(int(look.outline(view).sum()), 1000)
            Image.fromarray(cut[:30]).save(Path(d) / "cut_000.png")
            self.assertIsNone(look.outline(view))                    # of another size: not this picture

    def test_bare_limbs_have_the_colour_of_the_face(self):
        with tempfile.TemporaryDirectory() as d:
            pic = np.full((60, 40, 3), 200, "uint8")
            face, leg, boot = seen_box((0, 10, 10, 30)), seen_box((40, 50, 5, 15)), seen_box((40, 50, 20, 35))
            for m, colour in ((face, (90, 110, 140)), (leg, (80, 100, 130)), (boot, (120, 60, 30))):
                pic[m] = colour
            Image.fromarray(pic).save(Path(d) / "v.png")
            got = look.bare({"000": Path(d) / "v.png"}, {"000": {"is.face": face, "is.bare.leg": leg | boot, "is.bare.arm": face & False}}, 5)["000"]
        self.assertTrue((got == leg).all())

    def test_white_armour_in_a_drawing_without_colour_is_no_bare_skin(self):
        face, left, right = seen_box((0, 10, 10, 30)), seen_box((40, 50, 5, 15)), seen_box((40, 50, 20, 30))
        with tempfile.TemporaryDirectory() as d:
            def got(colour):
                pic = np.full((60, 40, 3), 90, "uint8")
                pic[face | left | right] = colour
                Image.fromarray(pic).save(Path(d) / "v.png")
                return look.bare({"000": Path(d) / "v.png"}, {"000": {"is.face": face, "is.bare.leg": left | right, "shin.0": left, "coat.0": seen_box((5, 60, 0, 40))}}, 5, ["shin.0", "coat.0"])["000"]
            self.assertTrue((got((230, 230, 230)) == right).all())
            self.assertTrue((got((230, 190, 170)) == left | right).all())      # with colour the face still tells

    def test_a_place_the_model_calls_the_figure_belongs_to_nothing_worn(self):
        found = [("000", 1), ("090", 2), ("180", 3)]
        said = {"places": [{"n": "A", "is": "figure"}, {"n": "B", "is": "figure"}, {"n": "B", "is": "coat"}, {"n": "C", "is": "held"}, {"n": "Z", "is": "figure"}, 7]}
        self.assertEqual(look.body(said, found), [("000", 1)])
        self.assertEqual(look.body(None, found), [])


class Heights(unittest.TestCase):
    """places on the body are counted from the chin that was found, not from a tall man's"""
    def test_a_belt_under_a_large_head_is_found(self):
        figure, face = seen_box((0, 60, 5, 35)), seen_box((2, 24, 10, 30))
        chin = cover.chin({"000": {"is.face": face, "is.figure": figure}}, 5)
        self.assertAlmostEqual(chin, .39, 2)
        for kind, covers, place in (("belt", ["belly"], (36, 39)), ("collar", ["neck"], (24, 27)), ("ornament", ["chest"], (28, 32))):
            x, m = thing(kind, kind, covers), seen_box((*place, 8, 32))
            self.assertIn(0, cover.claims(x, {0: m}, figure, figure & False, least=5, chin=chin))
        self.assertNotIn(0, cover.claims(thing("belt", "belt", ["belly"]), {0: seen_box((54, 58, 8, 32))}, figure, figure & False, least=5, chin=chin))
        self.assertTrue((cover.heights(figure, None) == cover.heights(figure, .1)).all())      # a tall figure stays as it was


class Lies(unittest.TestCase):
    """who lies over whom is seen in the picture"""
    def test_only_things_that_meet_are_asked_about(self):
        marks = {"coat": {"000": seen_box((8, 30, 5, 35))}, "trousers": {"000": seen_box((30, 50, 5, 35))}, "boots": {"000": seen_box((50, 60, 5, 35))}}
        pairs = look.meeting(marks)
        self.assertEqual({frozenset(p) for p in pairs}, {frozenset(("coat", "trousers")), frozenset(("trousers", "boots"))})
        rows = [thing(n, "garment", ["chest"]) for n in marks]
        self.assertIn('"over"', plan.seeing(rows, 3, pairs))
        self.assertNotIn('"over"', plan.seeing(rows, 3))
        said = {"over": [{"pair": 1, "top": pairs[0][0]}, {"pair": 2, "top": "hat"}, {"pair": 9, "top": "coat"}, {"pair": True, "top": "coat"}]}
        self.assertEqual(look.lying(said, pairs), {pairs[0]})

    def test_the_picture_is_stronger_than_the_rule(self):
        coat = thing("coat", "garment", ["chest", "belly", "hips", "legs"])
        rows = [thing("belt", "belt", ["belly"]), thing("boots", "boots", ["legs", "feet"]), coat, thing("trousers", "legwear", ["hips", "legs"])]
        self.assertEqual([x["id"] for x in plan.ordered(rows)], ["belt", "boots", "coat", "trousers"])
        rows[2] = coat | {"lies_over": ["belt"]}
        rows[3] = rows[3] | {"lies_over": ["boots"]}
        got = [x["id"] for x in plan.ordered(rows)]
        self.assertLess(got.index("coat"), got.index("belt"))
        self.assertLess(got.index("trousers"), got.index("boots"))
        rows[0] = rows[0] | {"lies_over": ["coat"]}                  # an answer that goes in a circle ends too
        self.assertEqual(len(plan.ordered(rows)), 4)


class Behave(unittest.TestCase):
    """rows with invented ids: no word of a name decides anything"""
    ROWS = [{"id": "aa", "name": "x"}, {"id": "bb", "name": "y"}, {"id": "cc", "name": "z", "half": "left"}]

    def told(self, votes, meets=None, bands=()):
        return behave.told(self.ROWS, votes, bands, meets or {})

    def test_the_words_come_from_four_small_questions(self):
        say = lambda *arms: [{"things": [{"n": 1, "upper": "neck", "lower": "hem", "arms": a, "opens": []}, {"n": 3, "upper": "none", "lower": "wrist", "arms": "long", "opens": []}]} for a in arms]
        got = behave.openings(say("long", "long", "short"), self.ROWS)
        self.assertEqual(got, {"aa": ["neck", "arm_left", "arm_right", "hem", "wrist"], "cc": ["arm_left", "wrist"]})      # one of an unlike pair has one arm
        self.assertNotIn("aa", behave.openings(say("long", "none", "short"), self.ROWS))

    def test_what_nobody_agrees_on_is_named_and_not_guessed(self):
        rows, said = self.told({"binding": [{"things": [{"n": 1, "binding": b, "lies": "on"}]} for b in ("soft", "stiff")], "lies": [{"things": [{"n": 1, "lies": "on"}]}]})
        self.assertNotIn("binding", rows[0])
        self.assertEqual(rows[0]["lies"], "on")
        self.assertTrue(any(t.startswith("aa: the answers do not agree on binding") for t in said))

    def test_under_a_thing_lies_what_its_edge_meets(self):
        z = lambda y0, y1, x0, x1: {"000": np.pad(np.ones((y1 - y0, x1 - x0), bool), ((y0, 400 - y1), (x0, 400 - x1)))}
        marks = {"top": z(0, 200, 100, 200), "low": z(200, 400, 100, 200), "far": z(0, 50, 300, 390)}
        meets = behave.beneath(marks, ["top", "low", "far"])
        self.assertEqual((meets["top"], meets["low"]), ({"low": 1.0}, {}))      # never both ways round
        self.assertEqual(behave.under({"top": [], "low": ["top"], "far": ["low"]}, meets), {"top": ["low"], "low": ["body"], "far": ["body"]})

    def figure(self):
        """a standing figure of 1000 rows, arms held off, legs apart; front and back alike"""
        y, x = np.mgrid[:1000, :600]
        f = (np.hypot(x - 300, y - 70) < 60) | (abs(x - 300) < 90) & (y > 130) & (y < 560) | (abs(abs(x - 300) - 60) < 35) & (y >= 560) | (abs(abs(x - 300) - 90 - (y - 160) * .35) < 25) & (y > 160) & (y < 560)
        return x, y, f

    def seen(self, order=("a", "b"), **marks):
        x, y, f = self.figure()
        marks = {n: {"000": front, "180": back} for n, (front, back) in marks.items()}
        return behave.Seen(marks, {a: f | np.any([m[a] for m in marks.values()], 0) for a in ("000", "180")}, list(order))

    def say(self, seen, covers, said, type="garment", **new):
        return behave.measured({"id": "a", "type": type, "covers": covers}, {"openings": said, **new}, seen)

    def test_the_lower_edge_is_read_from_the_mark(self):
        x, y, f = self.figure()
        gown = (abs(x - 300) < 95) & (y > 130) & (y < 540)
        self.assertEqual(self.say(self.seen(a=(gown, gown)), ["chest", "hips"], ["neck", "ankle"]), ["neck", "hem"])
        hose = (y > 500) & (y < 900) & (abs(x - 300) < 96) & f
        self.assertEqual(self.say(self.seen(a=(hose, hose)), ["hips", "legs"], ["waist", "hem"], "legwear"), ["waist", "ankle"])
        self.assertEqual(self.say(self.seen(a=(hose, hose), b=((y >= 850) & f, (y >= 850) & f), order=("b", "a")), ["hips", "legs"], ["waist", "ankle"], "legwear"), ["waist", "ankle"])      # hidden: as it was said

    def test_a_ring_round_the_waist_closes_on_itself(self):
        x, y, f = self.figure()
        ring, sash = (y > 420) & (y < 450) & (abs(x - 300) < 95), abs((x - 300) - (y - 320)) < 15
        self.assertEqual(self.say(self.seen(a=(ring, ring)), ["belly"], ["hem"], "belt"), ["waist"])
        votes = [[{"ends": [{"piece": "b", "held": "sewn"}, {"piece": "itself", "held": "tied"}]}]]
        self.assertEqual(behave.bound({"id": "a"}, {"lies": "round"}, self.seen(a=(ring, ring)), votes), [{"ends": [{"piece": "itself", "held": "tied"}] * 2}])
        self.assertEqual(self.say(self.seen(a=(sash & (y > 200) & (y < 410), f & False)), ["chest"], [], "strap"), [])

    def test_an_end_that_is_held_nowhere_hangs(self):
        x, y, f = self.figure()
        cord, coat = (abs(x - 330) < 8) & (y > 400) & (y < 500), (y > 130) & (y < 410) & (abs(x - 300) < 95)
        got = behave.bound({"id": "a"}, {"lies": "hangs", "over": ["b"]}, self.seen(order=("a", "b"), a=(cord, f & False), b=(coat & ~cord, coat)), [])
        self.assertEqual([e["piece"] for e in got[0]["ends"]], ["b", "free"])

    def test_what_leaves_the_back_free_is_open_there(self):
        x, y, f = self.figure()
        front, ties = (abs(x - 300) < 80) & (y > 180) & (y < 700), (abs(x - 300) < 95) & (y > 420) & (y < 440)
        self.assertEqual(self.say(self.seen(a=(front, ties)), ["chest", "hips"], ["neck", "hem"]), ["neck", "hem", "back"])

        scarf = (abs(x - 300) < 70) & (y > 130) & (y < 330)               # half of the back is hidden, what is seen of it is bare
        self.assertIn("back", self.say(self.seen(order=("b", "a"), a=(front, ties), b=(f & False, scarf)), ["chest", "hips"], ["neck", "hem"]))

    def test_a_helmet_holds_no_strap(self):
        x, y, f = self.figure()
        helmet, plate = (np.hypot(x - 300, y - 80) < 75), (abs(x - 300) < 90) & (y > 150) & (y < 420)
        strap = (abs(x - 300 - (y - 150) * .3) < 14) & (y > 120) & (y < 400) & ~helmet
        seen = self.seen(order=("hat", "a", "b"), hat=(helmet, helmet), a=(strap, f & False), b=(plate & ~strap, plate))
        self.assertTrue(seen.on_head("hat", "hat") and seen.on_head("hat") and not seen.on_head("b"))
        held = lambda *aside: [e["piece"] for e in behave.bound({"id": "a"}, {"lies": "on", "over": ["b"]}, seen, [], *aside)[0]["ends"]]
        self.assertEqual((held(), held({"hat"})), (["hat", "b"], ["b", "b"]))

    def test_a_speck_of_a_mark_is_no_edge(self):
        m = np.zeros((100, 100), bool)
        m[10:50, 10:50] = m[90:94, 20:30] = True
        self.assertEqual(np.nonzero(behave.without_specks(m))[0].max(), 49)

    def test_a_hand_before_the_hip_lies_on_no_skirt(self):
        for one, other, apart in ((["hands"], ["hips", "legs"], True), (["hips"], ["arms"], True), (["arms"], ["chest", "arms"], False), (["feet"], ["legs", "hips"], False), (["legs"], ["back"], True), ([], ["hips"], False)):
            self.assertEqual(behave.beside(one, other), apart, (one, other))

    def test_the_courses_of_a_band(self):
        end = lambda p, h: {"piece": p, "held": h}
        cross = {"things": [{"n": 1, "courses": [{"ends": [end(2, "sewn"), end("cc", "tied")]}, {"ends": [end("aa", "buckled"), end("itself", "buckled")]}]}]}
        rows, _ = self.told({"courses": [cross, cross]}, bands=[self.ROWS[0]])
        self.assertEqual(sorted(e["piece"] for c in rows[0]["courses"] for e in c["ends"]), ["bb", "cc", "itself", "itself"])
        self.assertEqual(behave.wrong({"id": "aa", **{k: rows[0][k] for k in ("courses", "over")}}, ["aa", "bb", "cc"]), [])
        self.assertEqual(len(behave.wrong({"id": "aa", "openings": ["slot"], "lies": "flat", "over": ["dd"], "courses": [{"ends": []}]}, ["aa"])), 4)

    def test_rows_made_anew_keep_their_words(self):
        self.assertEqual(behave.carried([{"id": "aa", "k": 2}, {"id": "dd"}], [{"id": "aa", "k": 1, "lies": "on"}]), [{"id": "aa", "k": 2, "lies": "on"}, {"id": "dd"}])


class ByItself(unittest.TestCase):
    def test_what_hardly_meets_its_carrier_comes_off_alone_and_first(self):
        z = lambda y0, y1, x0, x1: {"000": np.pad(np.ones((y1 - y0, x1 - x0), bool), ((y0, 400 - y1), (x0, 400 - x1)))}
        marks = {"cord": z(200, 300, 150, 170), "bag": z(140, 180, 90, 130), "band": z(120, 140, 80, 220), "coat": z(140, 260, 130, 220) | {}, "hose": z(260, 390, 100, 220)}
        marks["coat"]["000"] &= ~marks["cord"]["000"]
        rows = [thing("cord", "strap", ["hips"], hangs_on="band"), thing("bag", "pouch", ["hips"], hangs_on="band"), thing("band", "belt", ["belly"]), thing("coat", "garment", ["chest", "arms", "hips"]) | {"lies_over": ["band"]}, thing("hose", "legwear", ["hips", "legs"])]
        got, said = wardrobe.by_itself(rows, marks)
        self.assertEqual([x.get("hangs_on") for x in got[:2]], [None, "band"])
        self.assertEqual(plan.layers(got)[0]["id"], "cord")
        self.assertEqual(len(said), 1)


class Whole(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.root)
        for d in ("sheet", "out"):
            (self.root / d).mkdir()
        for a in plan.ANGLES:
            Image.new("RGB", (40, 60)).save(self.root / f"sheet/view_{a}.png")
        self.answers, self.asked, self.lost = [{"layers": GUIDE}], [], set()
        self.sees, self.looked, self.passes, self.step = [], [], 1, {"again": True}

    def go(self, **more):
        import peel
        import vlm_client
        (self.root / "character.json").write_text(json.dumps({**PERSON, **more}))

        def answer(prompt, pictures, **_):
            if Path(pictures[-1]).name == "behave.png":              # what the things are like is asked last, it has a test of its own
                return None
            if "numbered fields" in prompt:                          # the question about the marks stands beside the others
                self.looked.append(Path(pictures[-1]).name)
                return self.sees.pop(0) if self.sees else None
            if "Say in small" in prompt:                             # so does the one about what grows on the body
                return None
            self.asked.append(prompt)
            self.shown = pictures
            self.every = {*getattr(self, "every", ()), *(Path(p).name for p in pictures)}
            return self.answers.pop(0) if self.answers else None
        found = lambda f, name, images, what: {k: {n: box() if w in self.lost else next((m for t, m in WORN.items() if t in w), box()) for n, w in what.items()} for k in images}
        with mock.patch.object(vlm_client, "ask_json", answer), mock.patch.object(vlm_client, "use_role", mock.MagicMock()), mock.patch.object(vlm_client, "configured", return_value=True), mock.patch.object(wardrobe, "code_root", self.root), mock.patch.object(wardrobe, "LEAST", 5), mock.patch.object(peel, "label", found):
            wardrobe.run({"character": "character.json", "sheet": "sheet", "work": "output/w", "passes": self.passes, **self.step}, self.root / "out", lambda p: self.root / p, None)
        said = json.loads((self.root / "out/wardrobe.json").read_text())
        self.unchecked = [t for t in said["open"] if "gave no answer about the marks" in t]
        return json.loads((self.root / "out/character.json").read_text()), said | {"open": [t for t in said["open"] if t not in self.unchecked and "said nothing about how the things behave" not in t]}

    def test_a_refused_answer_is_asked_again_with_the_reason(self):
        self.answers.insert(0, {"layers": GUIDE[:1]})
        character, said = self.go()
        self.assertIn("nothing covers the chest", self.asked[1])
        self.assertEqual(len(character["layers"]), len(GUIDE))
        self.assertIn("refused", said["open"][0])

    def test_a_list_once_made_is_used_again(self):
        first, self.asked, self.step = self.go(), [], {}
        self.assertEqual((self.go(), self.asked), (first, []))       # a restart asks nothing and gives the same list
        less = {"layers": [thing("coat", "garment", ["chest", "belly", "hips"])], "bare": ["legs"]}
        for change in ({"again": True}, "words", "sheet"):
            self.answers, self.asked = [less, less], []
            self.step = change if isinstance(change, dict) else {}
            if change == "sheet":
                Image.new("RGB", (40, 60), "red").save(self.root / "sheet/view_270.png")
            self.go(**({"age": PERSON["age"] + 1} if change == "words" else {}))
            self.assertTrue(self.asked, change)

    def test_written_layers_are_kept(self):
        row = {"id": "coat", "name": "green coat", "kind": "cloth", "material": "cloth", "colour": "#00ff00", "take_off": {"say": "the coat", "parts": {"coat": "coat"}, "under": "A dummy."}}
        character, said = self.go(layers=[row])
        self.assertEqual((character["layers"], self.asked), ([row], []))
        self.assertEqual(said["open"], ["coat has no role, later steps go by its name", "coat does not say openings, binding, lies, over: write them into its row, PEEL.md names the words"])
        self.assertEqual(self.go(layers=[row | {"role": "tunic", "openings": ["neck", "hem"], "binding": "soft", "lies": "on", "over": ["body"]}])[1]["open"], [])
        with self.assertRaisesRegex(ValueError, "coat: binding must be one of soft, stiff"):
            self.go(layers=[row | {"binding": "floppy"}])

    def test_how_the_things_behave_is_asked_once_and_stands_in_the_rows(self):
        def say(prompt, pictures, **_):
            if "say four things" in prompt:
                return {"things": [{"n": 1, "upper": "neck", "lower": "hem", "arms": "long", "opens": ["front"]}]}
            return {"things": [{"n": 1, "binding": "soft", "lies": "on"}]} if "say two things" in prompt else None
        with mock.patch.object(wardrobe, "more", lambda pictures, words, seed=0: say(words, pictures)):
            character, said = self.go()
        first = character["layers"][0]
        self.assertEqual((first["binding"], first["lies"]), ("soft", "on"))
        self.assertIn("front", first["openings"])                    # said, and nothing in the picture speaks against it
        self.assertNotIn("arm_left", first["openings"])              # the first thing is a pair of boots
        self.assertTrue(first["over"])
        self.assertTrue(any("do not agree on binding" in t for t in said["open"]))      # of the others nobody said anything
        self.assertNotIn("binding", said["answer"][0])               # an undressing that is there already knows its list again
        book = self.root / "output/w/list.json"
        kept = json.loads(book.read_text())
        self.step = {}
        with mock.patch.object(wardrobe, "more", side_effect=AssertionError):
            self.assertEqual(self.go()[0], character)
        # Simulate a checkpoint from a run before behavior questions. An
        # unrecorded outside edit must instead stop the next writer.
        from owned_paths import managed_work
        with managed_work(self.root, "output/w", "wardrobe"):
            book.write_text(json.dumps({k: v for k, v in kept.items() if k not in ("like", "unsaid")}))
        with mock.patch.object(wardrobe, "more", lambda pictures, words, seed=0: say(words, pictures)):
            self.assertEqual(self.go()[0], character)
        book.write_text("unrelated")
        with self.assertRaisesRegex(ValueError, "edited files"):
            self.go()
        self.assertEqual(book.read_text(), "unrelated")

    def test_what_a_written_list_lacks_is_said_before_any_work(self):
        with self.assertRaisesRegex(ValueError, "coat lacks name, .*take_off say.*PEEL.md"):
            self.go(layers=[{"id": "coat"}])
        rows = plan.layers([{**thing("coat", "garment", ["chest"]), "material": ""}])
        self.assertEqual(plan.written(rows), [])                     # what the model did not know may stay empty, the key says so

    def test_without_a_model_it_is_said_what_to_write(self):
        import vlm_client
        with mock.patch.object(vlm_client, "configured", return_value=False), self.assertRaisesRegex(RuntimeError, "id, name, kind .*take_off with say, parts and under.*PEEL.md"):
            wardrobe.ask([], 3)

    def test_the_age_is_refused_here_and_not_after_the_long_part(self):
        for age in (17, 38.5, True, "40"):
            with self.assertRaisesRegex(ValueError, "whole number"):
                self.go(age=age)

    def test_bare_legs_need_no_garment(self):
        cloth = [thing("coat", "garment", ["chest", "belly", "hips"]), thing("belt", "belt", ["belly"])]
        self.answers = [{"layers": cloth, "bare": ["legs"]}]
        character, said = self.go()
        self.assertEqual((sum("hat it lies" in p or "undressed thing by thing" in p and "nearly done" not in p for p in self.asked), [t for t in said["open"] if "legs" in t]), (1, []))
        self.assertEqual({r["id"] for r in character["layers"]}, {"coat", "belt"})
        self.answers, self.asked = [{"layers": cloth}, {"layers": cloth}], []      # said twice without the word: then it is so as well
        character, said = self.go()
        self.assertIn("invent nothing", self.asked[1])
        self.assertIn("saw it twice", said["open"][0])
        self.assertEqual({r["id"] for r in character["layers"]}, {"coat", "belt"})

    def test_a_mark_nobody_answered_about_is_named(self):
        self.go()                                                    # the model says nothing about the marks
        self.assertIn("coat", self.unchecked[0])
        self.sees = [{"marks": [{"n": n, "shows": ["coat"]} for n in range(1, 20)]}] * 3
        self.answers = [{"layers": GUIDE}]
        self.go()
        self.assertEqual(self.unchecked, [])

    def test_an_answer_of_an_earlier_try_is_kept_when_the_model_goes_away(self):
        import vlm_client
        answers = iter([{"layers": [thing("coat", "garment", ["chest", "hips"]), thing("trousers", "legwear", ["hips", "legs"]) | {"looks": ""}]}])

        def ask(*_, **__):
            if (got := next(answers, None)) is None:
                raise ConnectionError("away")
            return got
        with mock.patch.object(vlm_client, "ask_json", ask), mock.patch.object(vlm_client, "use_role", mock.MagicMock()), mock.patch.object(vlm_client, "configured", return_value=True):
            rows, _, notes = wardrobe.ask([], 3)
        self.assertEqual([x["id"] for x in rows], ["coat", "trousers"])
        self.assertIn("did not answer again", " ".join(notes))

    def test_three_passes_make_one_list(self):
        self.passes, self.answers = 3, [{"layers": GUIDE}] * 3
        character, said = self.go()
        self.assertEqual((len(character["layers"]), said["passes"]), (len(GUIDE), 3))

    def test_a_small_thing_in_no_picture_is_left_out_and_the_long_name_helps(self):
        self.lost = {"medal", "brown medal", "pendant", "brooch", "necklace", "coat"}
        self.answers.append({"words": {"medal": []}})
        character, said = self.go()
        self.assertNotIn("medal", [r["id"] for r in character["layers"]])
        self.assertEqual(next(r for r in character["layers"] if r["id"] == "coat")["take_off"]["parts"], {"coat": "brown coat"})
        self.assertIn("medal", said["open"][0])

    def test_other_words_are_asked_for_when_a_mark_fails(self):
        self.lost = {"trousers", "brown trousers"}
        self.answers.append({"words": {"trousers": ["dark leg cloth"], "coat": [3]}})
        character, said = self.go()
        self.assertIn("trousers: brown trousers", self.asked[1])
        self.assertEqual(next(r for r in character["layers"] if r["id"] == "trousers")["take_off"]["parts"], {"trousers": "dark leg cloth"})
        self.assertEqual((len(self.asked), said["open"]), (2, []))

    def test_after_two_more_questions_the_run_goes_on_with_named_faults(self):
        self.lost = {"trousers", "brown trousers", "a", "b"}
        self.answers += [{"words": {"trousers": ["a"]}}, {"words": {"trousers": ["b"]}}, "never"]
        character, said = self.go()
        self.assertEqual((len(self.asked), self.answers), (3, ["never"]))
        self.assertIn("trousers", [r["id"] for r in character["layers"]])
        self.assertIn("trousers (brown trousers) was not found", " ".join(said["open"]))

    def test_a_place_is_shown_and_becomes_a_thing(self):
        knees, m = thing("knees", "armour", ["legs"], over="trousers"), np.zeros((60, 40), bool)
        m[40:46, 8:20] = True
        seen = wardrobe.seen
        for answer, there in (({"places": [{"n": "A", "is": "new"}], "layers": [knees]}, True), ({"places": [{"n": "A", "is": "figure"}]}, False), (None, False), ({"places": [{"n": "Z", "is": "new"}, 4], "layers": [{"id": "knees"}]}, False)):
            self.answers, self.asked = [{"layers": GUIDE}, answer], []
            with mock.patch.object(wardrobe, "seen", lambda rows, *a: (*(got := seen(rows, *a))[:3], [] if any(x["id"] == "knees" for x in rows) else [("000", m)], got[4])):
                character, said = self.go()
            self.assertIn("1 places", self.asked[1])
            self.assertIn("places-1.png", self.every)
            names = [r["id"] for r in character["layers"]]
            self.assertEqual("knees" in names, there)
            if there:
                self.assertLess(names.index("knees"), names.index("trousers"))
            self.assertEqual(any("no thing of the list explains" in n for n in said["open"]), not there and (answer or {}).get("places", [{}])[0].get("is") != "figure")

    def test_every_mark_is_looked_at_and_a_wrong_one_gets_other_words(self):
        first = {}

        def second(rows, *a):
            got = first["seen"](rows, *a)
            if not self.looked:                                      # the answer names the numbers of this very question
                self.sees = [{"marks": [{"n": i, "shows": ["coat", "belt"] if n == "coat" else ["belt", "pouch"] if n == "belt" else [n]} for i, n in enumerate(got[4], 1)] + [{"n": 99, "shows": []}, 5],
                                   "words": {"coat": ["long green cloth"], "belt": ["never"]}}]
            else:
                self.assertEqual({r["id"] for r in rows if "right" not in r}, {"coat"})      # the right ones are not asked for again
            return got
        first["seen"] = wardrobe.seen
        with mock.patch.object(wardrobe, "seen", second):
            character, said = self.go()
        self.assertEqual((len(self.asked), self.looked), (1, ["marks-1.png", "marks-2.png", "hems.png"]))
        words = {x["id"]: x.get("also") for x in said["answer"]}
        self.assertEqual((words["coat"], words["belt"]), (["long green cloth"], None))
        self.assertIn("coat: its mark also shows belt", said["open"][0])

    def test_a_place_marks_its_thing_when_no_word_finds_it(self):
        m = np.zeros((60, 40), bool)
        m[40:46, 8:20] = True
        self.lost = {"plates", "brown plates", "armored skirt", "a"}
        self.answers = [{"layers": [*GUIDE, thing("plates", "armour", ["hips"])]}, {"places": [{"n": "A", "is": "plates", "find": "a"}, {"n": "B", "is": "coat"}, {"n": "B", "is": "belt"}]}]
        seen = wardrobe.seen
        with mock.patch.object(wardrobe, "seen", lambda rows, *a: (*(got := seen(rows, *a))[:3], [] if len(self.asked) > 1 else [("000", m), ("180", m)], got[4])):
            character, said = self.go()
        rows = {r["id"]: r.get("take_off") for r in character["layers"]}
        self.assertEqual((list(rows["plates"]["area"]), rows["plates"]["only_area"], said["open"]), (["000"], True, []))
        import peel
        with mock.patch.object(peel, "ROOT", self.root), mock.patch.object(peel, "scratch", lambda f: self.root / "s"):
            (self.root / "s/found/n").mkdir(parents=True)
            peel._text(self.root / "s/found/n/done", "")
            f = {"layers": [{"id": "plates", **rows["plates"]}]}
            got = peel.label(f, "n", {"000": self.root / "sheet/view_000.png", "090": self.root / "sheet/view_090.png"}, rows["plates"]["parts"])
            gone = peel.label(f, "n", {"000": self.root / "sheet/view_000.png"}, rows["plates"]["parts"], "plates")
        self.assertFalse(gone["000"]["plates"].any())                 # after it came off the place no longer counts
        self.assertEqual([int((got[v]["plates"] > 127).sum()) for v in ("000", "090")], [68, 0])      # its corners are evened

    def test_the_hands_are_asked_for_by_name(self):
        self.answers = [{"hands": "gauntlets", "layers": [x for x in GUIDE if x["type"] != "gloves"]}, {"layers": [thing("gauntlets", "gloves", ["hands"], over="coat")]}]
        character, said = self.go()
        self.assertIn("the hands wear gauntlets", self.asked[1])
        self.assertEqual((said["hands"], "gauntlets" in [r["id"] for r in character["layers"]]), ("gauntlets", True))

    def test_hands_unlike_the_face_are_not_bare(self):
        bare = {"hands": "bare", "layers": [x for x in GUIDE if x["type"] != "gloves"]}
        with mock.patch.dict(WORN, {"hand": box((28, 36, 2, 5), (28, 36, 35, 38))}):
            for tone, asked in (((215, 165, 140), False), ((60, 60, 60), True)):
                self.answers, self.asked = [bare, {"hands": "bare"}, {"hands": "bare"}], []
                for a in plan.ANGLES:
                    im = Image.new("RGB", (40, 60), (225, 175, 150))
                    im.paste(tone, (0, 28, 5, 36))
                    im.paste(tone, (35, 28, 40, 36))
                    im.save(self.root / f"sheet/view_{a}.png")
                _, said = self.go()
                self.assertEqual("quite another colour" in " ".join(self.asked), asked)
                self.assertEqual("quite another colour" in " ".join(said["open"]), asked)

    def test_without_a_model_the_list_is_asked_for(self):
        import vlm_client
        with mock.patch.object(vlm_client, "configured", return_value=False), self.assertRaisesRegex(RuntimeError, "Write layers into character.json by hand"):
            wardrobe.ask([], 3)

    def test_words_are_looked_for_once_and_in_short_jobs(self):
        import peel
        jobs = []

        def found(f, name, images, what):
            jobs.append(len(what))
            return {k: {n: np.full((2, 2), 255 * (w == "word 3"), "uint8") for n, w in what.items()} for k in images}
        views, asked = {"000": self.root / "sheet/view_000.png"}, {f"x.{i}": f"word {i}" for i in range(50)}
        with mock.patch.object(peel, "label", found):
            one = wardrobe.search(views, self.root / "w", asked)
            self.assertEqual(jobs, [25, 25])
            jobs.clear()
            two = wardrobe.search(views, self.root / "w", {"y": "word 3", "z": "fresh word"})
        self.assertEqual(jobs, [1, 1])                              # the second one is read from the disk
        self.assertTrue(one["000"]["x.3"].all() and two["000"]["y"].all() and not two["000"]["z"].any())

    def test_the_colour_is_measured_in_the_picture(self):
        for a in plan.ANGLES:
            Image.new("RGB", (40, 60), "#345678").save(self.root / f"sheet/view_{a}.png")
        self.assertEqual({r["colour"] for r in self.go()[0]["layers"]}, {"#345678"})

    def test_a_failed_search_is_an_ordinary_error(self):
        import peel
        with mock.patch.object(peel, "label", side_effect=SystemExit("no card")), self.assertRaisesRegex(RuntimeError, "no card"):
            wardrobe.seen(GUIDE, {}, self.root)

    def test_no_minors(self):
        with self.assertRaisesRegex(ValueError, "18"):
            self.go(age=17)

    def test_a_list_that_stays_faulty_is_mended_and_named(self):
        odd = [thing("Coat!", "garment", ["chest"]), thing("coat", "cloak", ["chest"], hangs_on="sash"), {"id": "x"}]
        self.answers = [{"layers": odd}] * 3 + [None]
        character, said = self.go()
        self.assertEqual([r["id"] for r in character["layers"]], ["coat", "coat_b"])
        for why in ("unknown type cloak", "hangs on sash", "was dropped", "nothing covers the legs"):
            self.assertIn(why, " ".join(said["open"]))

    def test_gives_up_with_a_reason(self):
        self.answers = [{"layers": []}] * 3
        with self.assertRaisesRegex(RuntimeError, "by hand"):
            self.go()


if __name__ == "__main__":
    unittest.main()
