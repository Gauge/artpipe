"""peel: a layer is taken off a drawn figure without touching anything else, and a bad drawing is refused."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layer_matte  # noqa: E402
import item_tone  # noqa: E402
import peel  # noqa: E402
import peel_body  # noqa: E402
from owned_paths import report_folder  # noqa: E402


def figure(coat=True, bare=False, lift=0, seed=0):
    """a small drawn figure: head, hands, trunk, legs; with a wide coat or without"""
    h, w = 480, 320
    a = np.full((h, w, 3), 190.0)
    lb = {n: np.zeros((h, w), bool) for n in ("figure", "face", "hand", "coat", "trousers")}

    def box(name, y0, y1, x0, x1, c):
        a[y0:y1, x0:x1] = c
        for m in lb.values():
            m[y0:y1, x0:x1] = False
        if name:
            lb[name][y0:y1, x0:x1] = True
        lb["figure"][y0:y1, x0:x1] = True
    under = (150, 150, 152) if bare else (225, 225, 230)
    box("trousers", 250, 450, 125, 195, (70, 80, 40))
    box(None, 110, 250, 120, 200, under)
    box(None, 120, 145, 60, 120, under)
    box(None, 120, 145, 200, 260, under)
    if coat:
        box("coat", 100, 330, 105, 150, (190, 160, 110))
        box("coat", 100, 330, 170, 215, (190, 160, 110))
        box("coat", 115, 150, 62, 105, (190, 160, 110))
        box("coat", 115, 150, 215, 258, (190, 160, 110))
    box("hand", 120 - lift, 145 - lift, 40, 62, (200, 140, 110))
    box("hand", 120 - lift, 145 - lift, 258, 280, (200, 140, 110))
    box("face", 40, 100, 135, 185, (210, 150, 120))
    a[60:66, 145:152] = a[60:66, 168:175] = 20
    a += np.random.default_rng(1).normal(0, 1.5, a.shape)              # the same grain in all drawings
    return a.clip(0, 255).round(), {n: (m * 255).astype("uint8") for n, m in lb.items()}


LAYER = {"id": "coat", "say": "the coat", "parts": {"coat": "long coat"}, "under": "a white shirt"}


class Settle(unittest.TestCase):
    def go(self, new, x=LAYER):
        cur, old = figure()
        pic, lab = new
        return cur, old, peel.settle(cur, old, pic, lab, x, ["face", "hand"])

    def test_a_few_pixels_at_the_rim_of_a_hand_are_put_back(self):
        cur, hand = np.full((100, 100, 3), 90.), np.zeros((100, 100), bool)
        hand[20:90, 20:80] = True                                    # 4200 pixels
        for n, left in ((6, 0), (30, 30)):
            new = cur.copy()
            new[20, 20:20 + n] = new[5, :50] = 200
            got = peel.put_back(new, cur, hand)
            self.assertEqual((int((got != cur).any(-1)[hand].sum()), int((got[5, :50] == 200).all())), (left, 1))

    def test_words_that_also_hit_another_thing_leave_it_there(self):
        with tempfile.TemporaryDirectory() as d:
            f = {"work": d, "layers": [{"id": "cross", "parts": {"cross": "straps"}, "less": ["belt"]}, {"id": "belt", "parts": {"belt": "belt"}}]}
            Image.new("RGB", (20, 20)).save(Path(d) / "a.png")
            at = peel.scratch(f) / "found/t"
            finish = report_folder(at / "000", "peel-masks")
            for n, rows in (("cross", (*range(12), 14)), ("belt", range(10, 14))):      # row 14 is a seam below the belt
                m = np.zeros((20, 20), "uint8")
                m[list(rows)] = 255
                Image.fromarray(m).save(at / f"000/{n}.png")
            finish()
            peel._text(at / "done", "")
            got = peel.label(f, "t", {"000": Path(d) / "a.png"}, {"cross": "straps", "belt": "belt"})["000"]
            finish = report_folder(at / "000", "peel-masks")
            f["layers"][1:] = [{"id": "belt", "parts": {"belt": "tunic"}}]
            m = np.zeros((20, 20), "uint8")
            m[2:] = 255                                                 # a tunic the straps lie on takes nothing from them
            Image.fromarray(m).save(at / "000/belt.png")
            Image.fromarray(np.where(np.arange(20) < 6, np.array(Image.open(at / "000/cross.png")), 0).astype("uint8")).save(at / "000/cross.png")
            finish()
            worn = peel.label(f, "t", {"000": Path(d) / "a.png"}, {"cross": "straps", "belt": "tunic"})["000"]
        self.assertEqual([int((got[n] > 0).any(1).sum()) for n in ("cross", "belt")], [10, 4])
        self.assertEqual(int((worn["cross"] > 0).any(1).sum()), 13)

    def test_a_place_marked_on_the_sheet_does_not_hold_where_something_new_was_drawn(self):
        """the shirt showed as a collar only. The coat is off: its front and its back are drawn now, and the words find them"""
        with tempfile.TemporaryDirectory() as d:
            d, coat, collar, shirt = Path(d), slice(20, 80), slice(10, 20), slice(10, 80)
            sheet, now, mark, hit = np.full((100, 60, 3), 90, "uint8"), np.full((100, 60, 3), 90, "uint8"), np.zeros((100, 60), "uint8"), np.zeros((100, 60), "uint8")
            sheet[collar, 10:50] = now[shirt, 10:50] = 230
            mark[collar, 10:50] = hit[shirt, 10:50] = 255
            hit[85:95, 10:50] = 255                                  # the words also hit the boots, which nobody drew anew
            f = {"work": str(d), "views": {}, "layers": [{"id": "shirt", "parts": {"shirt": "shirt"}, "only_area": True, "area": {"000": str(d / "mark.png")}}]}
            Image.fromarray(mark).save(d / "mark.png")
            for a in ("000", "180"):
                f["views"][a] = str(d / f"v{a}.png")
                Image.fromarray(sheet).save(d / f"v{a}.png")
                Image.fromarray(now).save(d / f"n{a}.png")
                at = peel.scratch(f) / f"found/t/s{a}"
                finish = report_folder(at, "peel-masks")
                Image.fromarray(hit).save(at / "shirt.png")
                finish()
            peel._text(at.parent / "done", "")
            got = peel.label(f, "t", {f"s{a}": d / f"n{a}.png" for a in ("000", "180")}, {"shirt": "shirt"})
            for a in ("000", "180") if (got["s000"]["shirt"] > 0).any() else ("000",):
                m = got[f"s{a}"]["shirt"] > 127
                self.assertGreater(m[coat, 10:50].mean(), .95)
                self.assertFalse(m[85:95].any())
            self.assertGreater((got["s000"]["shirt"] > 127)[collar, 12:48].mean(), .95)
            same = peel.label(f, "t", {"s000": f["views"]["000"]}, {"shirt": "shirt"})["s000"]["shirt"] > 127
            self.assertEqual(int(same.sum()), 400)                   # on the sheet itself the mark counts alone

    def test_words_that_count_again_leave_other_things_alone(self):
        """the coat is off, shirt and trousers are drawn anew, and the words of the shirt hit both"""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sheet, now = np.full((100, 60, 3), 90, "uint8"), np.full((100, 60, 3), 90, "uint8")
            hit, mark, legs = (np.zeros((100, 60), "uint8") for _ in range(3))
            now[20:90, 10:50] = 230
            hit[20:90, 10:50] = legs[50:90, 10:50] = legs[10:20, 10:50] = 255
            sheet[10:20, 10:50] = now[10:20, 10:50] = 30
            mark[10:20, 10:50] = 255
            for n, m in (("sheet", sheet), ("now", now), ("mark", mark)):
                Image.fromarray(m).save(d / f"{n}.png")
            f = {"work": str(d), "views": {"000": str(d / "sheet.png")},
                 "layers": [{"id": "shirt", "parts": {"shirt": "shirt"}, "only_area": True, "less": ["trousers"], "area": {"000": str(d / "mark.png")}}]}
            at = peel.scratch(f) / "found/t/s000"
            finish = report_folder(at, "peel-masks")
            for n, m in (("shirt", hit), ("trousers", legs)):
                Image.fromarray(m).save(at / f"{n}.png")
            finish()
            peel._text(at.parent / "done", "")
            got = peel.label(f, "t", {"s000": d / "now.png"}, {"shirt": "shirt", "trousers": "trousers"})["s000"]["shirt"] > 127
            self.assertEqual((got[22:48, 12:48].mean(), got[52:88].any()), (1, False))
            self.assertTrue(got[12:18, 12:48].all())                 # nothing is cut out of the marked place

    def test_the_dummy_is_drawn_in_the_grey_that_was_chosen(self):
        with tempfile.TemporaryDirectory() as d:
            body = np.zeros((80, 60, 4), "uint8")
            body[10:70, 10:50] = 165, 165, 165, 255
            Image.fromarray(body).save(Path(d) / "b.png")
            for shade in (138, 78):
                pic, m = peel.plain_dummy(Path(d) / "b.png", shade)
                self.assertAlmostEqual(float(pic[30:50, 20:40].mean()), shade + 4 / 3, delta=1)
        f = {"figure": "x", "who": "a guide", "views": {}, "body": {}, "keep": {}, "over": [], "layers": [{"id": "coat", "say": "the coat", "parts": {"coat": "coat"}, "under": "It is bare.", "bare": True}]}
        self.assertIn("plain pale grey plastic", peel.prompt(f, 0, "000"))
        self.assertIn("plain dark grey plastic", peel.prompt({**f, "dummy": 78}, 0, "000"))

    def test_a_job_on_another_card_is_not_held_by_the_run_around_it(self):
        with mock.patch.dict(peel.os.environ, {"ARTPIPE_CARD_UUID": "GPU-a", "CUDA_VISIBLE_DEVICES": "GPU-a", "PEEL_CARDS": "cuda:1"}):
            env = peel.cards()
            self.assertEqual((env.get("CUDA_VISIBLE_DEVICES"), env["ARTPIPE_GPU_DEVICE"]), (None, "cuda:1"))
            peel.os.environ["PEEL_CARDS"] = ""
            self.assertEqual(peel.cards()["CUDA_VISIBLE_DEVICES"], "GPU-a")

    def test_only_the_layer_goes(self):
        cur, old, (res, labels, off, allowed, facts, _) = self.go(figure(coat=False))
        self.assertEqual(peel.faults(facts, LAYER, "000"), [])
        self.assertEqual(facts["outside_changed"], 0)
        self.assertTrue((res[old["face"] > 0] == cur.round()[old["face"] > 0]).all() or
                        np.abs(res - cur)[old["face"] > 0].max() == 0)
        self.assertGreater(res[200, 130].min(), 200)                    # shirt where the coat was
        self.assertLess(abs(res[200, 110] - 190).max(), 12)             # empty ground where it stood out
        self.assertNotIn("coat", labels)
        self.assertFalse(labels["figure"][200, 110])
        self.assertTrue(labels["trousers"][300, 130])                   # trousers known where the coat hung over them

    def test_what_another_layer_claims_stays_if_it_was_left_alone(self):
        cur, old = figure()
        cur[380:392, 125:195] = (120, 70, 40)                           # a band that also answers to "long coat"
        band = np.zeros(cur.shape[:2], "uint8")
        band[380:392, 125:195] = 255
        old["coat"] |= band
        old["band"] = band
        pic, lab = figure(coat=False)
        pic[380:392, 125:195] = (120, 70, 40)
        lab["band"] = band
        res, labels, off, _, facts, _ = peel.settle(cur, old, pic, lab, LAYER, ["face", "hand"])
        self.assertEqual(peel.faults(facts, LAYER, "000"), [])
        self.assertFalse(off[386, 160])
        self.assertTrue(off[200, 130])
        self.assertTrue(labels["band"][386, 160] and labels["figure"][386, 160])

    def test_an_arm_without_its_hand_is_no_result(self):
        cur, old = figure()
        hand = old["hand"] > 0
        ground = cur[5, 5]
        cur[hand] = (90, 55, 30)                                        # a brown glove on the hand
        old["glove"] = old["hand"].copy()
        x = {"id": "gloves", "say": "leather gloves", "parts": {"glove": "gloves"}, "shows": ["hand"], "under": "bare hands"}
        with_, lab = figure()
        none, bare = with_.copy(), {n: np.where(hand, 0, m).astype("uint8") for n, m in lab.items()}
        none[hand] = ground
        facts = peel.settle(cur, old, with_, lab, x, ["face", "hand"])[4]
        self.assertGreater(facts["shown"], .8)
        self.assertFalse([b for b in peel.faults(facts, x, "000") if b.startswith("missing")])
        facts = peel.settle(cur, old, none, bare, x, ["face", "hand"])[4]
        said = peel.grave(peel.faults(facts, x, "000"), x)
        self.assertTrue([b for b in said if b.startswith("missing") and "hand" in b])

    def test_the_grey_hand_under_a_glove_is_counted_too(self):
        """a covered figure: the hand of the dummy comes out, and neither the empty ground nor the leg behind it is that hand"""
        cur, old = figure()
        hand, ground = old["hand"] > 0, cur[5, 5].copy()
        cur[hand] = (90, 55, 30)
        old["glove"], old["hand"] = old["hand"].copy(), np.zeros_like(old["hand"])
        x = {"id": "gloves", "say": "leather gloves", "parts": {"glove": "gloves"}, "bare": True, "glove": True, "under": "grey hands"}
        grey = np.full(cur.shape, 138.)
        whole = (grey, old["figure"] > 0)
        for colour, there, right in (((138, 138, 138), True, True), (ground, False, False), ((90, 55, 30), True, False)):
            new, lab = figure()
            new[hand] = colour
            lab["hand"] = np.zeros_like(lab["hand"])
            lab["figure"] = np.where(hand & (not there), 0, lab["figure"]).astype("uint8")
            facts = peel.settle(cur, old, new, lab, x, ["face"], dummy=(grey, np.zeros_like(hand) if not right else whole[1]))[4]
            self.assertEqual(facts["shown"] >= peel.SHOWN, right, (colour, facts["shown"]))
            self.assertEqual(bool([b for b in peel.faults(facts, x, "000") if b.startswith("missing")]), not right)

    def test_the_ends_of_the_figure_are_looked_for_after_every_layer(self):
        pic, dressed = figure()
        hand, fig = dressed["hand"] > 0, dressed["figure"] > 0
        ground = np.broadcast_to(pic[5, 5], pic.shape).astype("float32")
        dressed["glove"] = dressed["hand"].copy()
        it = peel.Peel.__new__(peel.Peel)
        it.f = {"layers": [{"id": "gloves", "parts": {"glove": ""}, "shows": ["hand"]}, {"id": "coat", "parts": {"coat": ""}}]}
        it.labels = lambda n, a: dressed
        now = {"figure": fig, "hand": hand}
        self.assertGreater(it.ends(1, "000", now, pic, ground)["hand"], .9)
        ghost = pic.copy()
        ghost[hand] = ground[hand] + 3                                   # a pale ghost of the hand, and the label still names it
        self.assertLess(it.ends(1, "000", now, ghost, ground)["hand"], .05)
        cloth = pic.copy()
        cloth[hand] = (30, 30, 34)                                       # trousers where the hand should be
        facts = {"ends": it.ends(1, "000", {"figure": fig, "hand": hand & False}, cloth, ground)}
        self.assertLess(facts["ends"]["hand"], .05)
        it.f["layers"][0] = {"id": "gloves", "parts": {"glove": ""}, "bare": True, "glove": True}
        self.assertGreater(it.ends(1, "000", {"figure": fig, "hand": hand & False}, pic, ground)["hand"], .9)      # the hand of the dummy bears no name
        self.assertLess(it.ends(1, "000", {"figure": fig, "hand": hand & False}, ghost, ground)["hand"], .05)

    def test_a_glove_label_that_runs_on_under_a_cuff_is_no_place_of_a_hand(self):
        pic, dressed = figure()
        hand, fig = dressed["hand"] > 0, dressed["figure"] > 0
        ground = np.broadcast_to(pic[5, 5], pic.shape).astype("float32")
        sleeve = (dressed["coat"] > 0) & ~hand
        dressed["glove"] = np.where(hand | sleeve, 255, 0).astype("uint8")
        dressed["cuff"] = np.where(sleeve, 255, 0).astype("uint8")
        it = peel.Peel.__new__(peel.Peel)
        it.f = {"layers": [{"id": "cuffs", "parts": {"cuff": ""}}, {"id": "gloves", "parts": {"glove": ""}, "shows": ["hand"]}]}
        it.labels = lambda n, a: dressed
        self.assertGreater(it.ends(1, "000", {"figure": fig, "hand": hand}, pic, ground)["hand"], .9)
        self.assertLess(it.ends(1, "000", {"figure": fig, "hand": hand & False}, pic, ground)["hand"], .05)

    def test_the_hand_of_the_dummy_needs_no_name(self):
        pic, dressed = figure()
        hand, fig = dressed["hand"] > 0, dressed["figure"] > 0
        ground = np.broadcast_to(pic[5, 5], pic.shape).astype("float32")
        dressed["glove"] = dressed.pop("hand")
        it = peel.Peel.__new__(peel.Peel)
        it.f = {"layers": [{"id": "gloves", "parts": {"glove": ""}, "glove": True}]}
        it.labels = lambda n, a: dressed
        self.assertGreater(it.ends(0, "000", {"figure": fig, "hand": hand & False}, pic, ground)["hand"], .9)
        gone = np.where(hand[..., None], ground, pic)
        self.assertLess(it.ends(0, "000", {"figure": fig & ~hand, "hand": hand & False}, gone, ground)["hand"], .05)

    def test_a_scrap_beside_the_collar_becomes_ground(self):
        pic, ground = np.full((400, 300, 3), 180.), np.full((400, 300, 3), 180.)
        fig, collar, scrap = (np.zeros((400, 300), bool) for _ in range(3))
        fig[60:380, 100:200], collar[60:80, 110:190], scrap[60:70, 215:225] = True, True, True
        pic[fig], pic[collar], pic[scrap] = 120, 40, 30
        out, lbl, rest = peel.loose_ends(pic, {"figure": fig | scrap, "collar": collar}, ground, np.ones_like(fig), ["collar"])
        self.assertLess(np.abs(out[scrap] - 180).max(), 2)
        self.assertFalse((lbl["figure"] & scrap).any())
        self.assertTrue((out[fig] == pic[fig]).all())
        named = peel.loose_ends(pic, {"figure": fig | scrap, "collar": collar | scrap}, ground, np.ones_like(fig), ["collar"])
        self.assertTrue((named[0] == pic).all())                         # a buckle that has a name stays

    def test_dark_cloth_with_the_mark_of_white_hair_belongs_to_the_coat(self):
        pic, off, hair, bit = np.full((400, 300, 3), 180.), *(np.zeros((400, 300), bool) for _ in range(3))
        off[120:300, 80:220], hair[40:120, 100:200], bit[113:120, 135:157] = True, True, True
        pic[off], pic[hair] = 35, 230
        pic[bit] = 35
        pic, off, hair, bit = (np.repeat(np.repeat(v, 3, 0), 3, 1) for v in (pic, off, hair, bit))
        old = {n: m.astype("uint8") * 255 for n, m in {"coat": off, "hair": hair, "figure": off | hair}.items()}
        got = peel.astray(pic, old, {"parts": {"coat": ""}}, ["hair"])
        self.assertGreater((got & bit).sum() / bit.sum(), .5)
        self.assertLess((got & ~peel.near(bit, 6)).sum(), 20)

    def test_trousers_run_on_over_an_old_hem_without_a_line(self):
        pic, cloth, fill = np.full((400, 200, 3), 200.), np.zeros((400, 200), bool), np.zeros((400, 200), bool)
        cloth[200:380, 50:150], fill[100:200, 50:150] = True, True
        pic[cloth], pic[fill] = 70, 30
        pic[200:205, 50:150], pic[205:210, 50:150] = 245, 5              # a light and a dark line are left of the hem
        out, seam = peel.join_on(pic, cloth, fill, cloth | fill, 1)
        self.assertTrue(seam[200:212, 60:140].all() and not seam[230:].any())
        self.assertLess(np.abs(out[195:220, 60:140] - 70).max(), 6)
        self.assertLess(np.abs(np.diff(out[110:300, 100, 0])).max(), 4)
        self.assertTrue((out[240:] == pic[240:]).all())

    def test_a_piece_the_words_missed_goes_too(self):
        cur, old = figure()
        old["coat"][:, 215:] = 0                                        # one sleeve was not found
        res, _, off, _, facts, _ = peel.settle(cur, old, *figure(coat=False), LAYER, ["face", "hand"])
        self.assertEqual(peel.faults(facts, LAYER, "000"), [])
        self.assertTrue(off[132, 240])
        self.assertGreater(res[132, 240].min(), 200)

    def test_a_missed_piece_is_found_for_the_next_round(self):
        cur, old = figure()
        whole = old["coat"].copy()
        old["coat"] = whole.copy()
        old["coat"][:, 215:] = 0
        pic, lab = figure(coat=False)
        pic[115:150, 215:258] = cur[115:150, 215:258]                   # the drawing left the sleeve on
        lab["coat"][115:150, 215:258] = 255
        x = dict(LAYER)
        *_, facts, still = peel.settle(cur, old, pic, lab, x, ["face", "hand"])
        self.assertTrue(any(b.startswith("still") for b in peel.faults(facts, x, "000")))
        zone = peel.place(old, x, ["face", "hand"], still)
        self.assertTrue(zone[132, 240] and not zone[70, 160] and not zone[132, 50])

    def test_a_piece_that_is_still_there_is_a_failed_drawing_in_every_view(self):
        *_, facts, _ = self.go(figure())[2]
        for a in ("000", "090", "180", "270"):
            self.assertTrue(peel.grave(peel.faults(facts, LAYER, a), LAYER))
        self.assertEqual(peel.grave(["leftover 0.2 (at most 0.04)"]), [])

    def test_only_the_place_of_the_piece_is_drawn_anew(self):
        cur, old = figure()
        pic, lab = figure(coat=False)
        pic[330:400, 125:195] = (30, 160, 60)                           # the drawing changed the legs below the coat as well
        res, _, off, *_ = peel.settle(cur, old, pic, lab, LAYER, ["face", "hand"])
        far = ~peel.near(off, 20)
        self.assertEqual(np.abs(res - cur.round())[far].max(), 0)

    def test_a_place_that_looks_like_nothing_beside_it_fails(self):
        cur, old = figure()
        x = {"id": "belt", "say": "the belt", "parts": {"belt": "belt"}, "under": "cloth", "flat": True}
        coat = cur.copy()
        band = (old["coat"] > 0) & (np.arange(cur.shape[0])[:, None] > 200) & (np.arange(cur.shape[0])[:, None] < 226)
        cur[band] = (150, 90, 40)
        old["belt"] = (band * 255).astype("uint8")
        fresh = {k: v for k, v in old.items() if k != "belt"}
        *_, facts, _ = peel.settle(cur, old, coat, fresh, x, ["face", "hand"])
        self.assertEqual(peel.grave(peel.faults(facts, x, "000"), x), [])
        bad = coat.copy()
        bad[band] = (60, 200, 220)
        *_, facts, _ = peel.settle(cur, old, bad, fresh, x, ["face", "hand"])
        self.assertTrue(any(b.startswith("strange") for b in peel.grave(peel.faults(facts, x, "000"), x)))
        res, labels, off = peel.run_on(cur, old, x, ["face", "hand"])
        band[:, 138:182] = False                                        # beside the shirt it may be either
        self.assertLess(np.abs(res - coat)[band].mean(), 4)             # without a model: the coat goes on
        self.assertEqual(np.abs(res - cur)[~peel.near(off, 20)].max(), 0)
        self.assertTrue(labels["coat"][band].mean() > .95 and "belt" not in labels)

    def test_a_strap_no_word_found_belongs_to_the_others_of_its_colour(self):
        cur, old = figure()
        x = {"id": "straps", "say": "straps", "parts": {"straps": "strap"}, "under": "cloth", "flat": True}
        rows, brown = np.arange(cur.shape[0])[:, None], (110, 40, 20)
        one, two, belt = ((old["coat"] > 0) & (rows > a) & (rows < b) for a, b in ((160, 185), (187, 206), (207, 226)))
        for m in (one, two, belt):
            cur[m] = brown
        old["straps"], old["belt"] = (one * 255).astype("uint8"), (belt * 255).astype("uint8")
        got = peel.more_of_it(cur, old, x, ["face", "hand"])
        self.assertGreater(got[two].mean(), .8)
        self.assertEqual((got & belt).sum(), 0)                          # it has a name of its own
        cur[one | two] = np.median(cur[(old["coat"] > 0) & ~one & ~two & ~belt], 0)
        self.assertFalse(peel.more_of_it(cur, old, x, ["face", "hand"]).any())      # the colour of the coat tells nothing

    def test_a_piece_takes_its_overhang_and_its_unnamed_place_with_it(self):
        cur, old = figure()
        fig = old["figure"] > 0
        cols, rows = np.arange(cur.shape[1])[None], np.arange(cur.shape[0])[:, None]
        band = fig & (rows > 160) & (rows < 200)
        slim = fig & ~(band & (cols < np.flatnonzero(band.any(0))[0] + 6))
        plain = np.full_like(cur, 77.)
        res, lbl, allowed = peel.trim(cur, {"figure": fig, "coat": fig & ~band}, band, fig & False, old, plain, {"figure": slim, "coat": slim}, 1)
        self.assertTrue((res[fig & ~slim] == 77).all() and allowed[fig & ~slim].all())
        self.assertFalse((lbl["figure"] & ~slim).any())
        self.assertTrue(lbl["coat"][band & slim].all())
        self.assertEqual(np.abs(res - cur)[~peel.near(band, 12)].max(), 0)

    def test_the_new_outline_has_no_bite_between_two_clothes(self):
        cur, old = figure()
        fig, rows = old["figure"] > 0, np.arange(cur.shape[0])[:, None]
        band = (old["coat"] > 0) & (rows > 175) & (rows < 187)
        old["guard"], old["coat"] = (band * 255).astype("uint8"), ((old["coat"] > 0) & ~band) * np.uint8(255)
        cur[band] = (110, 40, 20)
        x = {"id": "guard", "say": "guard", "parts": {"guard": "guard"}, "under": "cloth"}
        body = peel.nd.binary_erosion(fig, iterations=8)                # the bare body is much slimmer than the coat
        _, lbl, _ = peel.run_on(cur, old, x, ["face", "hand"], body)
        wide = lbl["figure"].sum(1)
        self.assertGreater(wide[181], .93 * min(wide[170], wide[192]))

    def test_a_belt_is_flat_only_where_the_outline_runs_on_under_it(self):
        fig, belt = np.zeros((900, 500), bool), np.zeros((900, 500), bool)
        fig[50:850, 150:350] = True
        x = {"id": "belt", "say": "the belt", "parts": {"belt": "belt"}, "under": "cloth", "flat": True}
        for by, out in ((0, False), (1, False), (30, True)):             # flat, the rim of thick cloth, a pouch seen from the side
            belt[400:450, 150 - by:350 + by] = True
            old = {"figure": (fig | belt) * np.uint8(255), "belt": belt * np.uint8(255)}
            self.assertEqual(peel.stands_out(old, x), out, by)
        it = peel.Peel.__new__(peel.Peel)
        with tempfile.TemporaryDirectory() as d:
            (pic := Path(d) / "a.png").write_text("")
            it.f, it.out, it.picture, it.before = {"layers": [x]}, {}, lambda n, a: pic, lambda n, a: old
            self.assertFalse(it.seen_from(0, "090")["flat"])
            self.assertTrue(x["flat"])
        body = fig.copy()
        _, lbl, _ = peel.run_on(np.full((900, 500, 3), 120.), old, x | {"flat": False}, [], body)
        self.assertLess((lbl["figure"] & ~fig).sum(), .15 * (belt & ~fig).sum())      # and what stood out does not stay as cloth

    def test_the_outline_of_the_plain_filling_is_not_laid_on_bare_ground(self):
        cur, old = figure()
        fig = old["figure"] > 0
        rows, cols = np.arange(cur.shape[0])[:, None], np.arange(cur.shape[1])[None]
        cape = near = (rows > 150) & (rows < 220) & (cols > 20) & (cols < 230)
        old["figure"], plain = ((fig | cape) * 255).astype("uint8"), np.full_like(cur, 77.)
        guess = fig | cape & (rows < 200)                               # the filling keeps more of it than the drawing, which shows the ground there
        res, _, _ = peel.trim(cur, {"figure": fig}, near, cape & False, old, plain, {"figure": guess}, 1)
        self.assertEqual((res != cur)[~peel.near(fig, 4)].sum(), 0)

    def test_the_shadow_under_a_piece_goes_with_it(self):
        cur, old = figure()
        rows = np.arange(cur.shape[0])[:, None]
        cur[old["coat"] > 0] = (170, 172, 176)
        coat = cur.copy()
        band, shade = ((old["coat"] > 0) & (rows > a) & (rows < b) for a, b in ((190, 214), (214, 222)))
        cur[band], cur[shade] = (150, 90, 40), cur[shade] * .3
        old["cape"] = (band * 255).astype("uint8")
        x = {"id": "cape", "say": "the cape", "parts": {"cape": "cape"}, "under": "cloth"}
        res, _, off, *_ = peel.settle(cur, old, coat, {k: v for k, v in old.items() if k != "cape"}, x, ["face", "hand"])
        self.assertGreater(off[shade].mean(), .8)
        self.assertLess(np.abs(res - coat)[shade].mean(), 6)

    def test_a_crease_of_both_pictures_brings_no_plain_filling(self):
        fig, off = np.zeros((400, 300), bool), np.zeros((400, 300), bool)
        fig[20:380, 40:260] = off[120:280, 60:240] = True
        was, new, plain = (np.full((400, 300, 3), v, "float32") for v in ((150, 40, 40), (200, 200, 205), (90, 200, 90)))
        was[~off] = new[~off] = (200, 200, 205)
        for y in range(150, 260, 12):
            was[y:y + 3, 70:230] -= 40
            new[y:y + 3, 70:230] -= 40
        beside = fig & ~peel.near(off, 9)
        self.assertTrue(peel.still_there(was, new, off, fig, beside).any())
        self.assertFalse(peel.still_there(was, new, off, fig, beside, False).any())
        got, share = peel.spotwise(was, off, fig, beside, [new], plain)
        self.assertEqual((np.abs(got - new).max(), share), (0, 0))

    def test_a_light_spot_is_no_hole_in_the_figure(self):
        pic, m = np.full((400, 300, 3), 200, "float32"), np.zeros((400, 300), bool)
        m[40:360, 60:240] = True
        pic[m] = (60, 80, 110)
        spot, gap = m & False, m & False
        spot[100:130, 100:140], gap[200:260, 100:120] = True, True
        pic[spot], pic[gap] = (235, 235, 240), (200, 200, 200)
        got = peel.solid((m & ~spot & ~gap) * np.uint8(255), pic) > 127
        self.assertTrue(got[spot].all())
        self.assertFalse(got[gap].any())

    def test_a_ring_round_a_sleeve_is_no_part_of_the_straps(self):
        shape = (200, 120)
        fig, strap, ring, arm = (np.zeros(shape, bool) for _ in range(4))
        fig[10:190, 10:110] = arm[40:150, 10:35] = strap[60:75, 45:100] = ring[62:72, 10:35] = True
        full = lambda m: (m * 255).astype("uint8")
        old = {"figure": full(fig), "straps": full(strap | ring), "coat": full(fig & ~strap & ~ring)}
        x = {"id": "straps", "parts": {"straps": "strap"}, "flat": True}
        got = peel.off_the_arms({"000": old, "090": old}, {"000": arm, "090": arm}, x, ["face"])
        for a in got:
            self.assertFalse(((got[a]["straps"] > 127) & ring).any())
            self.assertTrue((got[a]["straps"] > 127)[strap].all() and (got[a]["coat"] > 127)[ring].all())
        wide = ring.copy()                                               # its edge stands out past the arm's mask
        wide[62:72, 35:37] = True
        old_ = {"figure": full(fig), "straps": full(strap | wide), "coat": full(fig & ~strap & ~wide)}
        self.assertFalse(((peel.off_the_arms({"000": old_}, {"000": arm}, x, [])["000"]["straps"] > 127) & ring).any())
        sling = strap.copy()                                             # a sling that runs on over the arm keeps it
        sling[60:75, 10:100] = True
        self.assertTrue((peel.off_the_arms({"000": old | {"straps": full(sling)}}, {"000": arm}, x, [])["000"]["straps"] > 127)[62:70, 12:30].all())
        band = {"000": old | {"straps": full(ring)}}                     # a bracelet is worn there
        self.assertTrue((peel.off_the_arms(band, {"000": arm}, x, [])["000"]["straps"] > 127)[ring].all())

    def test_a_band_runs_on_across_a_gap(self):
        off, one, across = np.zeros((3, 120, 200), bool)
        off[50:62, 10:80] = one[51:61, 120:180] = across[90:100, 120:180] = True
        self.assertTrue(peel.goes_on(one, off, 1))
        self.assertFalse(peel.goes_on(across, off, 1))
        self.assertFalse(peel.goes_on(one, off, 1, reach=20))

    def test_a_drawing_is_judged_spot_by_spot(self):
        cloth, old = figure()
        rows, coat = np.arange(cloth.shape[0])[:, None], old["coat"] > 0
        off = coat & (rows > 160) & (rows < 200)
        cur, left, right, mid = cloth.copy(), off.copy(), off.copy(), np.arange(cloth.shape[1])[None] < 160
        cur[off] = (110, 40, 20)
        left, right = off & mid, off & ~mid
        one, two = cloth.copy(), cloth.copy()
        one[left], two[right] = (105, 40, 22), (105, 40, 22)            # each drawing left another half on
        fig = old["figure"] > 0
        beside = coat & ~peel.near(off, 4)
        plain = np.full_like(cloth, 200.)
        still = peel.still_there(cur, one, off, fig, beside)
        self.assertGreater(still[left].mean(), .9)
        self.assertLess(still[right].mean(), .1)
        self.assertFalse(peel.still_there(cur, cloth, off, fig, beside).any())
        res, share = peel.spotwise(cur, off, fig, beside, [one, two], plain)
        self.assertLess(share, .08)                                     # only the seam between the two
        self.assertLess(np.abs(res - cloth)[off].mean(), 6)
        res, share = peel.spotwise(cur, off, fig, beside, [one], plain)      # nobody solved it: what runs on without the model
        self.assertGreater(share, .4)
        self.assertLess(np.abs(res - plain)[left & peel.nd.binary_erosion(left, iterations=6)].mean(), 6)
        slim = fig & (np.arange(cloth.shape[1])[None] > 130)            # the piece stood out: nothing is filled beyond the drawing's outline
        res, _ = peel.spotwise(cur, off, fig, beside, [one], plain, inside=slim)
        self.assertEqual(np.abs(res - one.round())[~slim].max(), 0)

    def test_the_plain_filling_stays_in_the_old_outline_and_off_other_pieces(self):
        cloth, old = figure()
        rows, coat = np.arange(cloth.shape[0])[:, None], old["coat"] > 0
        off, fig = coat & (rows > 160) & (rows < 200), old["figure"] > 0
        cur, one, plain = cloth.copy(), cloth.copy(), np.full_like(cloth, 200.)
        cur[off] = (110, 40, 20)
        one[off] = (105, 40, 22)                                     # the drawing left the piece on, and nobody solved it
        plate = off & (np.arange(cloth.shape[1])[None] < 150)        # but here a plate came out, brown as the piece was
        res, _ = peel.spotwise(cur, off, fig, coat & ~peel.near(off, 4), [one], plain, others=plate)
        self.assertEqual(np.abs(res - one)[plate].max(), 0)
        self.assertEqual(np.abs(res - one)[~off].max(), 0)
        self.assertGreater(np.abs(res - one)[off & ~peel.near(plate, 6)].mean(), 50)

    def test_a_place_an_earlier_drawing_filled_is_drawn_again(self):
        with tempfile.TemporaryDirectory() as d:
            it = peel.Peel.__new__(peel.Peel)
            it.f = {"over": [], "layers": [{"id": "pin", "parts": {"pin": "pin"}}, {"id": "straps", "parts": {"straps": "strap"}}]}
            it.at, it.limbs = lambda n: Path(d) / it.f["layers"][n]["id"], lambda x, a: None
            fig, strap, pin, far = (np.zeros((200, 200), bool) for _ in range(4))
            fig[10:190, 20:180] = strap[80:120, 30:170] = pin[60:85, 90:120] = far[150:160, 90:120] = True
            old = {"figure": fig * np.uint8(255), "straps": strap * np.uint8(255)}
            peel.save((pin | far) * 255, it.at(0) / "changed_000.png")
            got = it.guessed(1, "000", old)
            self.assertTrue((got == pin & ~strap).all())                 # touches the straps; the other one does not
            it.f["layers"].insert(1, {"id": "belt", "parts": {"belt": "belt"}})
            peel.save(fig * 255, it.at(1) / "changed_000.png")           # drawn once more since
            self.assertFalse(it.guessed(2, "000", old).any())
            it.f["layers"].pop(1)
            peel.save(fig * 255, it.at(0) / "changed_000.png")           # a large one stays as it is
            self.assertFalse(it.guessed(1, "000", old).any())

    def test_a_pattern_only_one_drawing_has_is_told(self):
        fig = np.ones((300, 200), bool)
        calm_ = np.full((300, 200, 3), 90.)
        lines = calm_.copy()
        lines[100:200, ::6] = 40
        got = peel.extra_lines([calm_, calm_ + 5, lines], fig, fig)
        self.assertLess(max(got[:2]), .01)
        self.assertGreater(got[2], .25)

    def test_a_finished_drawing_is_searched_again(self):
        with tempfile.TemporaryDirectory() as d:
            it = peel.Peel.__new__(peel.Peel)
            it.f = {"work": d, "over": ["face"], "layers": [{"id": "straps", "parts": {"straps": "strap"}, "flat": True},
                                                            {"id": "plate", "parts": {"plate": "plate"}}, {"id": "coat", "parts": {"coat": "coat"}}]}
            fig, new, lost = (np.zeros((100, 100), bool) for _ in range(3))
            fig[10:90, 10:90] = new[30:60, 20:80] = lost[30:60, 20:30] = True
            lbl = {"figure": fig, "plate": fig & (np.arange(100)[:, None] < 60), "coat": fig & (np.arange(100)[:, None] >= 60)}
            found = {"plate": np.zeros((100, 100), "uint8"), "coat": ((fig & ~lost) * 255).astype("uint8")}
            with mock.patch.object(peel, "label", lambda f, name, pics, what: {k: found for k in pics}), \
                    mock.patch.object(peel, "words", lambda f, n: {"figure": "", "face": "", "plate": "plate", "coat": "coat"}):
                got = it.seek(0, "000", np.zeros((100, 100, 3)), lbl, new)
            self.assertFalse(got["plate"][new & ~lost].any())            # the new cloth is the coat's, whatever lay beside it
            self.assertTrue(got["coat"][new & ~lost].all() and got["plate"][15:29, 20:80].all() and got["plate"][lost].all())

    def test_an_ornament_nobody_showed_is_a_new_thing(self):
        with tempfile.TemporaryDirectory() as d:
            it = peel.Peel.__new__(peel.Peel)
            it.f = {"work": d, "over": [], "layers": [{"id": "straps", "parts": {"straps": "strap"}}]}
            fig, strap, badge, new = (np.zeros((200, 200), bool) for _ in range(4))
            fig[10:190, 20:180] = strap[80:120, 30:170] = badge[150:170, 40:60] = new[85:110, 90:120] = True
            pic = Path(d) / "a.png"
            peel.save(fig * 90, pic)
            it.before, it.picture = lambda n, a: {"figure": fig * np.uint8(255), "straps": strap * np.uint8(255)}, lambda n, a: pic
            found = lambda f, name, pics, what: {k: {"emblem": ((badge | new & (k[0] == "v")) * 255).astype("uint8")} for k in pics}
            with mock.patch.object(peel, "label", found):
                got = it.invented(0, {"000": [("v000s0", 7, pic, {})]})
            self.assertTrue((got["000", 7] == new).all())                # the badge beside the piece was there before

    def test_an_ornament_on_plain_cloth_becomes_the_cloth(self):
        cloth, old = figure()
        rows, coat, fig = np.arange(cloth.shape[0])[:, None], old["coat"] > 0, old["figure"] > 0
        off = coat & (rows > 150) & (rows < 230)
        spot = off & (rows > 175) & (rows < 205) & (np.abs(np.arange(cloth.shape[1])[None] - 160) < 14)
        one, cur = cloth.copy(), cloth.copy()
        cur[off], one[spot & (rows % 6 < 3)] = (110, 40, 20), (190, 170, 90)
        beside = coat & ~peel.near(off, 4)
        res, share = peel.spotwise(cur, off, fig, beside, [one], np.full_like(cloth, 200.), inside=fig, made=[spot], seen=(coat * 1))
        self.assertLess(np.abs(res - cloth)[spot].mean(), 8)

    def test_the_words_name_no_material_and_no_damage(self):
        said = peel.bare_words({"say": "brown leather straps"})
        self.assertTrue(said.startswith("Remove brown leather straps and every ornament here."))
        self.assertNotIn("leather", said.split(".", 1)[1])

    def test_what_leaves_with_a_piece_is_named_before_the_first_drawing(self):
        for piece, also in (("the coat", ["the strap"]), ("the scarf", []), ("the bag", ["its strap", "the hand on it"])):
            x = {"id": "x", "say": piece, "under": "Cloth.", "goes_too": also}
            for said in (peel.prompt({"layers": [x], "who": "one"}, 0, "000"), peel.bare_words(x)):
                self.assertTrue(all(word in said for word in also), said)
                self.assertNotIn("shadow", said)                     # told of a shadow the model draws one, 4 of 4 coats
            self.assertTrue(all(word in peel.goes_too(x) for word in (*also, "its shadow")))
        self.assertEqual(peel.goes_too({"bare": True}), "")            # the body's own steps keep their words

    def test_the_drawing_may_work_on_all_of_a_thing_that_hangs_beside_the_figure(self):
        for wide in (30, 60, 90):
            fig, bag = np.zeros((2, 300, 300), bool)
            fig[40:280, 60:130], bag[120:190, 125:130 + wide] = True, True
            old = {"figure": fig * np.uint8(255), "bag": bag * np.uint8(255)}
            self.assertTrue(peel.place(old, {"parts": {"bag": "bag"}}, [])[bag].all(), wide)

    def test_only_an_arm_before_a_piece_is_a_cover_and_not_one_beside_it(self):
        for long in (120, 180, 240):
            piece, across, beside = np.zeros((3, 300, 300), bool)
            piece[30:30 + long, 80:200], across[40:110, 130:160], beside[40:110, 215:240] = True, True, True
            piece &= ~across
            got = peel.cover_of(piece, across | beside, 1)
            self.assertTrue(got[across].all() and not got[beside].any(), long)

    def cut(self, pic, mark, **known):
        with tempfile.TemporaryDirectory() as folder:
            return layer_matte.cut_marked([{"picture": np.asarray(pic).astype("uint8"), "mask": mark, **known}], engine="outline_cpu", workdir=folder)[0]

    def test_fringe_trim_small_holes_and_outlines_stay_at_every_size(self):
        for k in (1, 2, 4):
            y, x = np.indices((290 * k, 100 * k)) // k
            ground, piece = np.full((290 * k, 100 * k, 3), 228, np.uint8), (y >= 60) & (y < 160) & (x >= 15) & (x < 80)
            fringe = (y >= 160) & (y < 170) & (x >= 18) & (x < 78) & (x % 8 < 2)
            hole, trim = (y - 100) ** 2 + (x - 50) ** 2 < 36, (y >= 85) & (y < 91) & (x >= 15) & (x < 21)
            piece = (piece | fringe) & ~hole
            pic = np.where(piece[..., None], (116, 42, 92), ground).astype("uint8")
            pic[trim] = (236, 233, 232)
            alpha = self.cut(pic, piece, behind=ground)[..., 3] > 127
            for part in (fringe, trim, piece):
                self.assertGreater(alpha[part].mean(), .97, k)
            self.assertFalse(alpha[hole].any() or alpha[~peel.near(piece, 1)].any(), k)

    def test_along_an_edge_that_nobody_sees_the_mark_decides(self):
        y, x = np.indices((300, 200))
        mark = (y >= 60) & (y < 240) & (x >= 50) & (x < 150)
        for ground, paint, unseen in ((228, (226, 222, 221), True), (212, (225, 226, 224), True), (60, (63, 58, 57), True), (228, (150, 60, 50), False), (228, (190, 200, 205), False)):
            faint = layer_matte.unseen_edge(np.where(mark[..., None], paint, ground).astype("uint8"), mark)
            rim = peel.near(mark, 1) & peel.near(~mark, 1)
            self.assertEqual(faint[rim].mean() > .9, unseen, paint)
            self.assertFalse(faint[150, 100] or faint[10, 10])

    def test_an_opening_is_what_the_wearer_filled_and_not_the_ground_or_a_curved_hem(self):
        y, x = np.indices((400, 300))
        body, arm = (y > 20) & (y < 390) & (abs(x - 150) < 45), (y > 60) & (y < 250) & (abs(x - 60) < 12)
        neck = (y - 60) ** 2 + (x - 150) ** 2 < 22 ** 2
        coat = (y >= 60) & (y < 300) & (abs(x - 150) < 60)
        hem = coat & (y > 294 + 5 * ((x - 150) / 60.) ** 2)
        for name, gone, inside in (("neck", neck, (70, 150)), ("open front", coat & (abs(x - 150) < 14), (200, 150)), ("deep neck", coat & (abs(x - 150) < 30 - (y - 60) / 4), (90, 150))):
            gap = peel.opening(coat & ~gone & ~hem, body | arm | coat, 1.)
            self.assertTrue(gap[inside], name)
            self.assertFalse(gap[:, :85].any() or gap[302:].any() or (gap & ~peel.near(gone, 2) & (y > 280)).any(), name)
        self.assertFalse(peel.opening(coat, body | arm | coat, 1.).any())
        legs = body & ((y < 200) | (abs(x - 150) > 6))               # between the legs is ground, the opening of the coat goes on
        self.assertTrue(peel.opening(coat & (abs(x - 150) >= 20), legs | coat & (abs(x - 150) >= 20), 1.)[205:290, 150].all())

    def test_a_scrap_of_a_seen_inside_gives_way_to_its_drawing_and_fringe_does_not(self):
        y, x = np.indices((400, 300))
        for half, hem in ((14, 300), (25, 280), (40, 300)):
            coat, gone = (y >= 60) & (y < hem) & (abs(x - 150) < 80), abs(x - 150) < half
            scrap = coat & (y > hem - 50) & (abs(x - 150) < half - 6)
            fringe = (y >= hem) & (y < hem + 24) & (abs(x - 150) < 80) & ~gone & (x % 8 < 4)
            line = coat & gone & (y > hem - 50) & (y < hem - 47)     # a thin line holds the scrap
            piece = coat & ~gone | scrap | fringe | line
            out = peel.in_opening(piece, coat & gone & ~piece, 1.)
            self.assertGreater(out[scrap].mean(), .97)
            self.assertFalse(out[fringe].any() or out[coat & ~peel.near(gone, 3)].any())

    def test_cloth_that_fades_into_a_ground_of_its_own_colour_has_no_gap(self):
        y, x = np.indices((300, 300))
        piece, hole = (y >= 40) & (y < 260) & (x >= 80) & (x < 200), (y >= 120) & (y < 150) & (x >= 130) & (x < 142)
        for ground, paint in ((205, (238, 236, 231)), (228, (190, 60, 50)), (120, (60, 90, 140))):
            for tone in (0, 7):                                      # the picture without the piece was made apart: its ground is another tone
                fade = np.clip((x - 80) / 40, 0, 1)[..., None]
                was = np.where(piece[..., None], ground * (1 - fade) + np.array(paint) * fade, ground)
                was[hole] = ground
                bare = np.full((300, 300, 3), ground - tone, np.uint8)
                gap = peel.gaps_in(was.round().astype("uint8"), bare, piece, ~peel.near(piece, 6), 1.)
                self.assertGreater(gap[peel.nd.binary_erosion(hole)].mean(), .95, (paint, tone))
                self.assertFalse(gap[piece & ~peel.near(hole, 1)].any(), (paint, tone))

    def test_between_the_strands_of_open_work_nothing_of_the_cloth_beneath_stays(self):
        y, x = np.indices((300, 300))
        body, fringe = (y >= 40) & (y < 200) & (x >= 80) & (x < 200), (y >= 200) & (y < 250) & (x >= 80) & (x < 200)
        for paint, under in (((170, 95, 55), (90, 90, 98)), ((60, 80, 150), (200, 190, 170)), ((225, 215, 195), (120, 40, 50))):
            strand = fringe & (x % 12 < 6)
            light = np.where(y < 215, .2, .8)[..., None]             # deep shade at their roots
            was = np.where((body | strand)[..., None], paint, np.where(fringe[..., None], under * light, under)).round().astype("uint8")
            shown = peel.beneath(was, np.full((300, 300, 3), under, np.uint8), fringe, body, 1.)
            self.assertGreater(shown[fringe & ~strand].mean(), .97, paint)
            self.assertFalse(shown[strand | body].any(), paint)

    def test_black_beside_a_piece_without_outlines_is_not_its_own(self):
        y, x = np.indices((300, 300))
        piece = (y >= 40) & (y < 260) & (x >= 80) & (x < 200)
        for paint in ((170, 95, 55), (90, 120, 170), (225, 220, 205)):
            pic = np.where(piece[..., None], paint, 200).astype("uint8")
            pic[piece & (x >= 196)] = 14                             # a broad shade that the mark took along
            got = self.cut(pic, piece)[..., 3] > 127
            self.assertFalse(got[60:240, 197:].any(), paint)
            self.assertGreater(got[piece & (x < 194)].mean(), .99, paint)
            pic[piece & ~nd.binary_erosion(piece, iterations=3)], pic[piece & (x >= 196)] = 14, 14
            self.assertGreater(self.cut(pic, piece)[..., 3][piece].mean(), 250, paint)

    def test_a_garment_of_one_cloth_is_not_led_to_a_small_shade_of_the_first_view(self):
        y, x = np.indices((200, 160))
        draw = lambda c, shade: np.dstack([np.where((y > 190)[..., None], shade, c), np.full(x.shape, 255)]).astype("uint8")
        for cloth, shade, drawn in (((236, 235, 231), (196, 186, 168), (222, 205, 185)), ((120, 150, 190), (90, 90, 100), (110, 115, 125)), ((150, 60, 60), (110, 70, 50), (130, 80, 60))):
            held = item_tone.hold(draw(drawn, drawn), draw(cloth, shade))
            lab = cv2.cvtColor(np.float32([[held[100, 80, :3], cloth]]) / 255, cv2.COLOR_RGB2LAB)[0]
            self.assertLess(np.abs(lab[0, 1:] - lab[1, 1:]).max(), 2.5, cloth)

    def test_an_arm_that_runs_on_over_the_hem_hides_the_piece(self):
        y, x = np.indices((400, 300))
        piece, arm = (y >= 40) & (y < 260) & (x >= 80) & (x < 200), (y >= 180) & (y < 330) & (x >= 120) & (x < 150)
        self.assertTrue(peel.cover_of(piece & ~arm, arm, 1.)[200, 130])
        self.assertFalse(peel.cover_of(piece, (y >= 256) & (y < 330) & (x >= 120) & (x < 150), 1.).any())       # a hand below the hem
        self.assertFalse(peel.cover_of(piece, (y >= 100) & (y < 330) & (x >= 203) & (x < 230), 1.).any())       # an arm beside it

    def test_the_inside_is_asked_for_in_the_words_of_the_caller_only(self):
        x = {"say": "the loose coat"}
        self.assertFalse(peel.inside_words(x, "000"))
        self.assertIn("dark lining.", peel.inside_words({**x, "inside": "dark lining."}, "180"))
        self.assertIn("a red band", peel.inside_words({**x, "inside": {"000": "a red band"}}, "000"))
        self.assertFalse(peel.inside_words({**x, "inside": {"000": "a red band"}}, "180"))

    def test_the_inside_is_a_layer_behind_the_piece_only_in_its_opening(self):
        for paint, lining in (((150, 40, 50), (70, 20, 25)), ((60, 90, 140), (30, 45, 70)), ((226, 220, 205), (150, 145, 135))):
            with tempfile.TemporaryDirectory() as folder:
                y, x = np.indices((400, 300))
                coat, hole = (y >= 60) & (y < 300) & (abs(x - 150) < 60), (y >= 60) & (y < 300) & (abs(x - 150) < 15)
                layer = {"id": "coat", "say": "the coat", "parts": {"coat": "coat"}, "inside": "dark lining"}
                run = peel.Peel({"figure": "t", "who": "a man", "views": {"000": "x"}, "body": {}, "over": [], "layers": [layer], "work": folder})
                piece = np.dstack([np.full((400, 300, 3), paint), (coat & ~hole) * 255]).astype("uint8")
                piece[piece[..., 3] == 0] = 0
                run.at(0).mkdir(parents=True, exist_ok=True)
                run.keep(-1, "000", np.full((400, 300, 3), 192.), {"figure": ((y > 20) & (y < 390) & (abs(x - 150) < 60)) * np.uint8(255)})
                for name, pic in (("whole", piece), ("opening", hole * 255), ("alone", np.where(piece[..., 3:] > 0, piece[..., :3], 192))):
                    peel.save(pic, run.at(0) / f"{name}_000.png")
                drawn = np.full((400, 300, 3), 192.)
                drawn[coat & ~hole], drawn[hole & (y < 280)] = paint, lining
                drawn[(y >= 285) & (y < 296) & hole] = 160           # a shadow on the ground that no word finds
                Image.fromarray(drawn.astype("uint8")).save(f"{folder}/drawn.png")
                mark = (coat & ~(hole & (y >= 280))) * np.uint8(255)
                with mock.patch.object(peel, "art", side_effect=lambda f, n, steps: {t["id"]: f"{folder}/drawn.png" for t in steps}), \
                     mock.patch.object(peel, "label", side_effect=lambda f, n, got, parts: {k: {"coat": mark} for k in got}):
                    said = run.inner_sides(0, ["000"])
                    self.assertEqual(run.inner_sides(0, ["090"]), [])
                inside = np.array(Image.open(said[0]["inside"]))
                on = inside[..., 3] > 0
                self.assertGreater(on[hole & (y < 278)].mean(), .98)
                self.assertFalse(on[~peel.near(hole, 3)].any(), paint)
                self.assertFalse(on[(y > 283) & hole].any(), paint)
                self.assertTrue((abs(np.median(inside[on & hole][:, :3], 0) - lining) < 3).all())
                np.testing.assert_array_equal(np.array(Image.open(run.at(0) / "whole_000.png")), piece)

    def test_a_drawn_view_takes_the_cloth_colours_of_the_first_and_keeps_its_own_light(self):
        y, x = np.indices((200, 160))
        for cloth, trim, off in (((130, 45, 60), (225, 215, 190), (-6, 10, -14)), ((70, 100, 150), (40, 45, 60), (10, 0, -12)), ((95, 125, 70), (180, 60, 45), (8, -6, 10))):
            light = (.7 + .3 * (x > 60))[..., None]
            draw = lambda c: np.dstack([np.where((y > 150)[..., None], trim, c) * light, np.full(x.shape, 255)]).round().clip(0, 255).astype("uint8")
            first, drawn = draw(np.array(cloth)), draw(np.array(cloth) + off)
            held = item_tone.hold(drawn, first)
            lab = lambda p: cv2.cvtColor(p[..., :3].astype("float32") / 255, cv2.COLOR_RGB2LAB)
            body = y < 145
            before, after = (np.abs(np.median((lab(p) - lab(first))[body], 0)[1:]).max() for p in (drawn, held))
            self.assertLess(after, max(1.5, .4 * before), cloth)
            self.assertLess(np.abs(lab(held)[..., 0] - lab(drawn)[..., 0]).max(), 3)
            self.assertLess(np.abs(lab(held) - lab(first))[y > 155].max(), 4)

    def test_a_piece_made_whole_keeps_every_seen_pixel_and_gets_only_what_the_cover_hid(self):
        for paint in ((160, 40, 50), (40, 60, 120), (225, 220, 200)):
            whole, arm = np.zeros((2, 300, 300), bool)
            whole[40:260, 80:200], arm[60:150, 130:160] = True, True
            seen = np.dstack([np.full((300, 300, 3), 128, np.uint8), ((whole & ~arm) * 255).astype("uint8")])
            seen[whole & ~arm, :3] = paint
            seen[60:62, 20:60, 3] = 255                              # a thin stroke that came along
            pic = np.full((300, 300, 3), 190, np.uint8)
            pic[whole] = np.uint8(np.float32(paint) * .8 + 20)       # the whole drawing is off in tone
            mark = (whole * 255).astype("uint8")
            seen = self.cut(seen[..., :3], seen[..., 3] > 127)
            res, share, _, at, there = peel.fitted(seen, pic, mark, arm, 1)
            got, made = peel.made_whole(seen, self.cut(at, there, cover=peel.near(arm, 3)), res, share)
            self.assertTrue((got[whole, 3] == 255).all() and not got[60:62, 20:60, 3].any())
            self.assertTrue((got[whole & ~peel.near(arm, 30), :3] == paint).all())
            self.assertLess(np.abs(got[arm, :3] - np.float32(paint)).mean(), 8, paint)
            self.assertTrue(made[arm].all() and not made[~whole].any())

    def test_a_piece_keeps_its_outline_in_full_and_no_sliver_of_the_cloth_beneath(self):
        for paint, under in (((160, 40, 50), (240, 240, 235)), ((40, 60, 120), (60, 80, 66)), ((225, 220, 200), (90, 60, 40))):
            pic, whole, other = np.full((300, 300, 3), 190.), *np.zeros((2, 300, 300), bool)
            whole[40:260, 80:200], other[262:290, 90:190] = True, True
            line = peel.near(whole, 3) & ~whole
            pic[whole], pic[other], pic[line] = paint, under, 15
            found = whole.copy()
            found[line & (np.indices(line.shape).sum(0) % 9 < 5)] = True             # the line came along in dashes
            found[262:268, 100:180] = True                           # and a sliver of the cloth beneath the hem
            out = self.cut(pic, found, others=other & ~line)
            got = out[..., 3] > 127
            self.assertGreater(got[line].mean(), .97, paint)
            self.assertTrue(got[whole].all())
            self.assertLess((got & ~whole & ~line).sum(), 30, paint)
            self.assertTrue((out[whole, 3] == 255).all())
            self.assertEqual(int(out[~got & ~peel.near(got, 1), 3].max()), 0)

    def test_whole_sheet_offers_the_join_and_the_fitted_draft_for_each_seed(self):
        size, view = 80, "090"
        cloth = np.zeros((size, size), bool)
        cloth[10:70, 15:65] = True
        cover = np.zeros_like(cloth)
        cover[20:60, 35:45] = True
        original = np.full((size, size, 3), 190, np.uint8)
        original[cloth] = (132, 55, 70)
        visible = np.dstack([original, (cloth & ~cover).astype(np.uint8) * 255])
        redrawn = original.copy()
        redrawn[cloth] = (93, 75, 103)
        draft = np.dstack([redrawn, cloth.astype(np.uint8) * 255])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            picture = folder / "draft.png"
            Image.fromarray(redrawn).save(picture)
            layer = {"id": "coat", "say": "coat", "parts": {"coat": "coat"}}
            f = {"figure": "test", "who": "adult", "views": {view: str(picture)}, "body": {},
                 "work": tmp, "layers": [layer], "over": []}
            run = peel.Peel(f)
            run.keep(-1, view, original, {"figure": cloth})
            run.keep(0, view, original, {"figure": cloth})
            Image.fromarray(visible).save(run.at(0) / f"seen_{view}.png")

            def label(_f, name, pictures, _words):
                return {key: ({"arm": cover.astype(np.uint8) * 255} if name == "arms"
                              else {"coat": cloth.astype(np.uint8) * 255}) for key in pictures}

            for choice, seed, mode in ((None, "32690", "join"), ("32691", "32691", "join"),
                                       ("32690-whole", "32690", "whole")):
                with self.subTest(choice=choice):
                    layer["take_whole"] = {view: choice}
                    with mock.patch.object(peel, "label", side_effect=label), \
                         mock.patch.object(peel, "art", side_effect=lambda _f, _n, steps: {s["id"]: picture for s in steps}), \
                         mock.patch.object(peel, "cover_of", return_value=cover), \
                         mock.patch.object(peel, "fitted", return_value=(redrawn, cover.astype(float), 2.5, redrawn, cloth)), \
                         mock.patch.object(layer_matte, "cut_marked", side_effect=[[visible], [draft, draft]]), \
                         mock.patch.object(peel, "offers", wraps=peel.offers) as sheet:
                        result = run.whole_piece(0, view, seeds=1)
                    self.assertEqual((result["seed"], result["take"]), (seed, mode))
                    self.assertIn("lines miss by 2.5 px at the join", result["notes"])
                    self.assertEqual([p[0] for p in sheet.call_args.args[1]], ["32690", "32690-whole", "32691", "32691-whole"])
                    self.assertTrue(Path(result["drafts"]).is_file())
                    with Image.open(result["whole"]) as output:
                        target = redrawn if mode == "whole" else original
                        np.testing.assert_array_equal(np.asarray(output)[30, 25, :3], target[30, 25])

    def test_the_ground_between_a_sleeve_and_the_body_is_no_cloth(self):
        for paint in ((160, 40, 50), (40, 60, 120), (150, 170, 150)):
            pic, piece = np.full((300, 300, 3), 190.), np.zeros((300, 300), bool)
            piece[40:260, 80:200] = True
            pic[piece] = paint
            gap, line = np.zeros((2, 300, 300), bool)
            gap[250:260, 130:140] = True
            line = peel.near(gap, 2) & ~gap & piece
            pic[gap], pic[line] = 192, 15
            bare = np.full_like(pic, 190.)
            now = pic.astype("uint8")
            got = self.cut(pic, piece, openings=layer_matte.see_through(now, bare.astype("uint8"), piece))[..., 3] < 128
            got &= piece
            self.assertTrue(got[gap].all(), paint)
            self.assertFalse((got & ~peel.near(gap, 2)).any(), paint)

    def test_a_black_line_that_stands_there_without_the_piece_is_not_its_own(self):
        y, x = np.indices((300, 300))
        for paint in ((190, 60, 40), (60, 90, 160), (200, 200, 120)):
            for inked in (True, False):
                piece = (y >= 60) & (y < 240) & (x >= 80) & (x < 200)
                line = peel.near(piece, 2) & ~piece & inked
                behind = np.full((300, 300, 3), 215, np.uint8)
                behind[((y + 20) % 40 < 6) & (x < 240)] = 8          # bars that run up to the piece from the left and the right
                behind[peel.near(piece, 2) & ~piece & (x >= 200)] = 8      # what is under it ends at the same line there
                pic = behind.copy()
                pic[line], pic[piece] = 8, paint
                got = self.cut(pic, piece, behind=behind)[..., 3] > 127
                self.assertGreater(got[piece].mean(), .98, (paint, inked))
                self.assertFalse(got[~peel.near(piece, 4 if inked else 1)].any(), (paint, inked))
                if inked:
                    self.assertGreater(got[line & (x < 200)].mean(), .9, paint)
                    self.assertGreater(got[line & (x >= 200)].mean(), .6, paint)

    def test_a_closed_hole_belongs_to_the_piece_where_the_picture_without_it_differs(self):
        y, x = np.indices((300, 300))
        for paint, knob in (((40, 60, 120), (200, 190, 150)), ((190, 170, 90), (70, 40, 20)), ((150, 150, 150), (240, 240, 240))):
            pull, gap = (y - 100) ** 2 + (x - 140) ** 2 < 49, (y - 180) ** 2 + (x - 140) ** 2 < 49
            piece = (y >= 60) & (y < 240) & (x >= 80) & (x < 200) & ~pull & ~gap
            behind = np.full((300, 300, 3), (120, 160, 110), np.uint8)
            pic = behind.copy()
            pic[piece], pic[pull] = paint, knob
            own = layer_matte.own_holes(piece, pic, behind)
            self.assertTrue(own[pull].all() and not own[~pull].any(), paint)
            alpha = self.cut(pic, piece, behind=behind)[..., 3]
            self.assertTrue((alpha[pull] == 255).all(), paint)
            self.assertLess((alpha[gap] > 127).mean(), .1, paint)

    def test_the_drawing_that_lies_on_the_seen_piece_comes_first(self):
        for by in (12, 30, 60):
            piece, cover = np.zeros((2, 300, 300), bool)
            piece[40:260, 80:200], cover[60:150, 130:160] = True, True
            piece &= ~cover
            right = piece | cover
            self.assertGreater(peel.fits_seen(piece, right, cover), .99)
            self.assertLess(peel.fits_seen(piece, np.roll(right, by, 1), cover), .95)

    def test_a_drawing_that_came_out_too_large_is_laid_on_the_seen_piece(self):
        for paint, wide, tall, dy in (((160, 40, 50), 1.12, 1.2, -20), ((40, 60, 120), .9, .85, 10), ((205, 200, 180), 1.2, 1.1, 0)):
            piece, cover, big = *np.zeros((2, 400, 300), bool), np.zeros((400, 300), bool)
            piece[90:310, 90:200], cover[120:220, 130:160] = True, True
            big[200 + dy - round(110 * tall):200 + dy + round(110 * tall), 145 - round(55 * wide):145 + round(55 * wide)] = True
            pic = np.full((400, 300, 3), 190, "float32")
            pic[big] = paint
            mark = (peel.near(big, 6) * 255).astype("uint8")         # the mark holds a rim of the ground
            got, laid = peel.laid_on(pic, mark, piece & ~cover, cover)
            self.assertGreater(peel.fits_seen(piece & ~cover, laid > 127, cover), .96, paint)
            self.assertLess(np.abs(got[130:210, 135:155] - np.float32(paint)).max(), 3)

    def test_ground_at_the_edge_of_a_drawn_piece_goes_and_a_pale_piece_stays(self):
        for paint in ((110, 40, 50), (40, 60, 120), (200, 198, 190)):
            rgba = np.full((300, 300, 4), 190, np.uint8)
            rgba[..., 3] = 0
            rgba[50:250, 80:200] = (*paint, 255)
            rgba[50:250, 200:206] = (195, 196, 200, 255)
            seen = (np.indices(rgba.shape[:2])[1] < 200) & (rgba[..., 3] > 127)
            pic, mark = peel.laid_on(rgba[..., :3].astype("float32"), rgba[..., 3], seen, seen & False)
            out = self.cut(pic, mark > 127)[..., 3] < 128
            self.assertTrue(out[50:250, 200:206].all(), paint)
            self.assertFalse(out[51:249, 81:199].any(), paint)         # its corners are rounded by a pixel

    def test_a_whole_piece_worn_again_leaves_the_arm_before_it(self):
        for paint in ((110, 40, 50), (40, 60, 120), (200, 198, 190)):
            bare, rgba = np.full((200, 200, 3), 128.), np.zeros((200, 200, 4), np.uint8)
            rgba[50:150, 50:150] = (*paint, 255)
            dressed, made = bare.copy(), np.zeros((200, 200), bool)
            dressed[50:150, 50:150], made[80:120, 80:120] = paint, True
            dressed[80:120, 90:110] = (240, 100, 20)                 # the arm
            self.assertTrue((peel.worn(rgba, None, bare, dressed, made) == dressed).all(), paint)

    def test_the_shadow_of_a_piece_leaves_with_it_and_the_rest_stays(self):
        for tone in ((60, 90, 40), (180, 170, 160), (40, 40, 90)):
            cur, old = figure()
            pic, lab = figure(coat=False)
            for a in (cur, pic):
                a[330:415, 125:195] = tone
            coat = old["coat"] > 0
            low = np.flatnonzero(coat[:, 130:190].any(1))[-1] + 1
            cur[low:low + 14, 130:190] *= .55
            res, _, off, *_ = peel.settle(cur, old, pic, lab, LAYER, ["face", "hand"])
            under = np.s_[low + 3:low + 10, 140:180]
            self.assertLess(np.abs(res[under] - np.float32(tone)).mean(), 8, tone)
            self.assertEqual(np.abs(res - cur.round())[low + 60:].max(), 0)

    def test_piece_and_shadow_over_the_picture_beneath_give_the_picture_back(self):
        for tone in ((60, 90, 40), (180, 170, 160), (40, 40, 90)):
            cur, old = figure()
            res, _ = figure(coat=False)
            coat = old["coat"] > 0
            low = np.flatnonzero(coat[:, 130:190].any(1))[-1] + 1
            for a in (cur, res):
                a[low:low + 80, 125:195] = tone
            cur[low:low + 14, 130:190] *= .55
            res[:low] = np.where(coat[:low, :, None], res[:low], cur[:low])
            piece, shade = peel.lifted(cur, res, coat, coat & False, 1)
            self.assertIsNotNone(shade)
            part = lambda v: v[..., 3:] / 255
            back = res * (1 - part(shade)) + res * shade[..., :3] / 255 * part(shade)
            back = back * (1 - part(piece)) + piece[..., :3].astype(float) * part(piece)
            zone = np.s_[low - 40:low + 60, 120:200]
            self.assertLess((np.abs(back - cur).max(-1)[zone] > 8).mean(), .01, tone)

    def test_a_piece_that_stood_off_leaves_no_cloth_where_the_body_ends(self):
        cur, old = figure()
        body = np.zeros(cur.shape[:2], bool)
        body[60:420, 132:188] = True
        with self.assertRaises(ValueError):                             # a coat over everything: nothing near it was seen
            peel.run_on(cur, {k: v for k, v in old.items() if k in ("figure", "coat", "face", "hand")}, LAYER, ["face", "hand"])
        res, labels, _ = peel.run_on(cur, old, LAYER, ["face", "hand"], body)
        self.assertLess(abs(res[200, 110] - 190).max(), 14)
        self.assertFalse(labels["figure"][200, 110])
        self.assertTrue(labels["figure"][200, 160])

    def test_a_neighbour_of_the_same_colour_is_no_rest_of_the_piece(self):
        cur, old = figure()
        pic, lab = figure(coat=False)
        tone = np.median(cur[old["coat"] > 0], 0)
        for row, named in ((370, True), (395, False)):                  # both were moved by the drawing, one has a name of its own
            cur, old = figure()
            pic, lab = figure(coat=False)
            for a in (cur, pic):
                a[340:415, 125:195] = (60, 90, 40)
            cur[row:row + 14, 126:194] = tone
            band = np.zeros(cur.shape[:2], "uint8")
            band[row:row + 14, 126:194] = 255
            if named:
                old["belt"], lab["belt"] = band, band * 0
            *_, facts, _ = peel.settle(cur, old, pic, lab, LAYER, ["face", "hand"])
            self.assertEqual(facts["leftover"] > 0, not named, facts)

    def test_same_picture_again_is_refused(self):
        *_, facts, _ = self.go(figure())[2]
        self.assertTrue(any(b.startswith("left") for b in peel.faults(facts, LAYER, "000")))

    def test_another_thing_in_the_place_of_a_flat_layer_is_refused(self):
        tones = np.zeros((120, 200, 3))
        tones[:60], tones[60:] = (30, 5, -25), (35, 0, 2)               # blue shirt over grey trousers
        place, ring = np.zeros((120, 200), bool), np.zeros((120, 200), bool)
        place[50:70, 40:160], ring[20:100, 10:190] = True, True
        ring &= ~peel.near(place, 4)
        self.assertEqual(peel.foreign(tones, place, ring), 0)
        tones[50:70, 60:140] = (60, 22, 18)                             # a piece of leather
        share = peel.foreign(tones, place, ring)
        self.assertAlmostEqual(share, .667, delta=.01)
        facts = {k: 0 for k in peel.LIMITS} | dict(likeness=1, still_px=0, removed_px=2400, lost=False, also_gone=[], outside_changed=0, kept_part_changed=0)
        bad = peel.faults(facts | {"foreign": share}, LAYER | {"flat": True}, "090")
        self.assertTrue(bad[0].startswith("foreign") and peel.grave(bad))

    def test_coloured_body_is_refused(self):
        x = LAYER | {"bare": True}
        pic, lab = figure(coat=False)
        skin = pic.copy()
        zone = (lab["figure"] > 0) & (lab["face"] == 0) & (lab["hand"] == 0) & (lab["trousers"] == 0)
        skin[zone] = (215, 160, 130)
        self.assertTrue(any(b.startswith("coloured") for b in peel.faults(self.go((skin, lab), x)[2][-2], x, "000")))
        self.assertEqual(peel.faults(self.go(figure(coat=False, bare=True), x)[2][-2], x, "000"), [])


class Words(unittest.TestCase):
    def file(self, **more):
        d = Path(tempfile.mkdtemp())
        p = d / "f.json"
        p.write_text(json.dumps({"figure": "t", "who": "a grown traveller", "views": {"000": "a.png", "180": "b.png"},
                                 "body": {"000": "c.png"}, "layers": [LAYER, {
                                     "id": "trousers", "say": "the trousers", "parts": {"trousers": "trousers"},
                                     "under": "legs", "bare": True}]} | more))
        return p

    def test_what_is_said(self):
        f = peel.load(self.file())
        self.assertEqual([x["id"] for x in peel.stages(f)], ["coat", "trousers"])
        text = peel.prompt(f, 1, "000")
        self.assertIn("no skin, no underwear", text)
        self.assertIn("matt grey shop dummy", text)
        self.assertNotIn("dummy", peel.prompt(f, 0, "000"))
        self.assertNotIn("the trousers", peel.prompt(f, 0, "180"))      # named alone it would be drawn anew
        self.assertIn("from the front after the change", peel.prompt(f, 0, "180"))
        self.assertEqual(set(peel.words(f, 1)), {"figure", "hair", "face", "hand", "trousers"})

    def test_bad_files_are_named(self):
        for more, said in (({"layers": [LAYER, LAYER]}, "twice"), ({"layers": [{"id": "x"}]}, "needs"),
                           ({"views": {"180": "b.png"}}, "front")):
            with self.assertRaises(SystemExit) as e:
                peel.load(self.file(**more))
            self.assertIn(said, str(e.exception))


class Outer(unittest.TestCase):
    def test_the_edge_of_a_sleeve_beside_that_of_the_cape_is_no_line_of_the_cape(self):
        yy, xx = np.mgrid[:600, :400]
        cape, sleeve = np.abs(xx - 200) < 120, np.abs(xx - 200) < 108
        old, new = np.full((600, 400, 3), 200.), np.full((600, 400, 3), 200.)
        old[cape], new[sleeve] = 60, 150
        for x in (93, 308):                                          # a fold of the cape runs where the sleeve ends
            old[:, x - 2:x] = 85
        self.assertGreater(peel.old_lines(old, new, cape), .003)
        self.assertLess(peel.old_lines(old, new, cape, figure=cape), .001)
        pocket = (np.abs(xx - 200) < 40) & (np.abs(yy - 300) < 40) & ~((np.abs(xx - 200) < 37) & (np.abs(yy - 300) < 37))
        old[pocket], new[pocket] = 20, 110                           # the outline of a pocket in the middle still counts
        self.assertGreater(peel.old_lines(old, new, cape, figure=cape), .003)

    def test_skin_that_comes_out_is_spared_unless_the_piece_has_its_colour(self):
        old, new = np.full((400, 300, 3), 200, np.uint8), np.full((400, 300, 3), 200, np.uint8)
        cape, face, neck = np.zeros((400, 300), bool), np.zeros((400, 300), bool), np.zeros((400, 300), bool)
        cape[100:300, 60:240], face[30:90, 120:180], neck[100:130, 130:170] = True, True, True
        old[cape], old[face] = (50, 60, 110), (130, 80, 55)
        new[cape], new[face | neck] = (160, 160, 170), (125, 77, 53)
        marks = {"figure": np.uint8(cape | face) * 255, "face": np.uint8(face) * 255}
        got = peel.skin_like(old, new, marks, cape, ["face"])
        self.assertTrue(got[neck].mean() > .9 and got[150:290, 70:230].sum() == 0)
        self.assertEqual(peel.skin_like(old, old, marks, cape, ["face"])[cape].sum(), 0)
        old[cape] = (135, 85, 60)                                    # a leather cape of the colour of the skin
        self.assertEqual(peel.skin_like(old, new, marks, cape, ["face"]).sum(), 0)

    def test_a_new_thing_on_a_figure_in_the_colour_of_its_skin_is_still_seen(self):
        rng = np.random.default_rng(2)
        fig, band, face = (np.zeros((600, 400), bool) for _ in range(3))
        fig[40:560, 100:300], band[250:350, 100:300], face[50:120, 160:240] = True, True, True
        old = np.where(fig[..., None], (150, 105, 80), (200, 200, 200)) + rng.normal(0, 1.5, (600, 400, 1))
        new = old.copy()
        old[band] = (40, 60, 130)
        new[270:320, 150:250] = (40, 130, 60)                        # a green patch where the blue band was
        old, new = np.uint8(old.clip(0, 255)), np.uint8(new.clip(0, 255))
        marks, beside = {"figure": np.uint8(fig) * 255, "face": np.uint8(face) * 255}, fig & ~peel.near(band, 9) & ~face
        self.assertLess((beside & ~peel.skin_like(old, old, marks, band, ["face"])).sum(), 200)
        cloth = peel.cloth_beside(old, marks, beside, band, ["face"])
        self.assertGreater(peel.surface.foreign(old, new, band, fig, cloth)[0].sum(), 3000)


class Grown(unittest.TestCase):
    def test_a_part_of_the_body_is_found_at_its_mark(self):
        with tempfile.TemporaryDirectory() as d:
            f = {"figure": "t", "views": {"000": "v.png"}, "work": "w", "layers": [{"id": "coat", "say": "x", "parts": {"coat": "coat"}, "under": "y"}], "grown": [{"id": "tail", "parts": {"tail": "tail"}, "area": {"000": "tail.png"}}]}
            (Path(d) / "f.json").write_text(json.dumps(f))
            got = peel.load(Path(d) / "f.json")
        self.assertTrue(got["grown"][0]["only_area"])
        self.assertEqual(set(got["keep"]), {"hair", "face", "hand", "tail"})


class Colour(unittest.TestCase):
    """newly drawn cloth takes the colour of the same cloth beside it; an old label over another colour moves nothing"""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.a = np.dstack([np.full((200, 200), v, "float32") for v in (35, -4, -12)]) + rng.normal(0, 1, (200, 200, 3)).astype("float32")
        self.area = np.zeros((200, 200), bool)
        self.area[20:90, 20:180] = True
        self.cloth = np.zeros((200, 200), bool)
        self.cloth[10:190, 10:190] = True

    def test_same_cloth(self):
        b = self.a.copy()
        b[self.area] += (6, 2, -9)
        out, told = peel.even(b, self.area, {"coat": self.area}, self.a, ~self.area, {"coat": self.cloth & ~self.area})
        inner = np.s_[35:75, 35:165]
        self.assertLess(np.abs(out[inner].mean((0, 1)) - self.a[inner].mean((0, 1))).max(), 1.5)
        self.assertTrue((out[~self.area] == b[~self.area]).all())
        self.assertIn("coat", told)

    def test_old_label(self):
        belt = np.zeros((200, 200), bool)
        belt[120:170, 20:180] = True
        a = self.a.copy()
        a[belt] = (35, 18, 25)
        out, told = peel.even(a, self.area, {"belt": self.area}, a, ~self.area, {"belt": belt})
        self.assertEqual(told, {})
        self.assertTrue((out == a).all())

    def test_cloth_without_a_name_follows_its_own_kind(self):
        """a grey plate that comes out under a strap stays grey beside the grey plate, a blue coat round it does not pull it dark; and no cloth is led further than ten steps"""
        rng = np.random.default_rng(2)
        grain = rng.normal(0, .6, (200, 200, 3)).astype("float32")
        fig, plate = np.ones((200, 200), bool), np.zeros((200, 200), bool)
        plate[:100] = True
        a = np.where(plate[..., None], np.float32((60, -3, -8)), np.float32((25, -4, -12))) + grain
        strap = np.zeros((200, 200), bool)
        strap[30:70, 60:140] = True
        on = {"figure": fig}
        out, told = peel.even(a.copy(), strap, {"figure": fig}, a, ~strap, on, rest=True)
        self.assertEqual(told, {})
        self.assertTrue((out == a).all())
        b = a.copy()
        strap = np.zeros((200, 200), bool)
        strap[130:180, 60:140] = True
        b[strap] += (22, 0, 0)
        out, told = peel.even(b, strap, {"figure": fig}, a, ~strap & ~plate, on, rest=True)
        moved = (out - b)[strap][:, 0]
        self.assertTrue(-10.8 < moved.mean() < -8, moved.mean())


class Found(unittest.TestCase):
    """a layer that no view showed is still on the figure and must not pass as done"""

    def test_nowhere(self):
        x = {"id": "cloak", "parts": {"cloak": "green cloak"}}
        gone, unseen = {"ok": True, "open": []}, {"ok": True, "not_seen_here": True}
        said = peel.never_found(x, {"000": unseen, "180": unseen})
        self.assertIn("cloak", said)
        self.assertIn("green cloak", said)
        self.assertIsNone(peel.never_found(x, {"000": gone, "180": unseen}))

    def test_it_is_reported(self):
        with tempfile.TemporaryDirectory() as t:
            f = peel.load(Words().file(work=t, body={}))
            run = peel.Peel(f)
            empty = np.zeros((60, 40), "uint8")
            for a in f["views"]:
                run.keep(-1, a, np.full((60, 40, 3), 180.0), {"figure": empty + 255, "face": empty, "coat": empty})
            run.stage(0, list(f["views"]), 1, 1)
            self.assertIn("not found in any view", run.log["layers"]["coat"]["open"])

    def looked(self, t, notes, beside=False, again=()):
        """one view of a coat with a draft for each list of notes: the run after the stage"""
        run = peel.Peel(peel.load(Words().file(work=t, body={})))
        coat = np.zeros((60, 40), "uint8")
        coat[20:40, 10:30] = 255
        for a in run.f["views"]:
            run.keep(-1, a, np.full((60, 40, 3), 180.0), {"figure": coat | 255, "coat": coat})
        self.asked, rounds = [], [notes, *again]
        def draw(n, views, rnd, seeds):
            self.asked.append(rnd)
            return {a: [(0, 10 * rnd + k, Path(t) / f"{rnd}{k}.png", said) for k, said in enumerate(rounds[min(rnd, len(rounds) - 1)])] for a in views}
        def settled(n, a, got):
            return [dict(seed=seed, res=np.full((60, 40, 3), 100.0 + seed), lbl={"figure": coat > 0}, off=coat > 0, allowed=coat > 0, still=coat > 256, pic=str(pic),
                         facts={"removed_px": 5}, notes=list(said), cost=len(said)) for _, seed, pic, said in got]
        with mock.patch.object(run, "draw", draw), mock.patch.object(run, "settled", settled), mock.patch.object(run, "invented", return_value={}), \
                mock.patch.object(run, "can_run_on", return_value=False), mock.patch.object(run, "go_on", return_value=beside), mock.patch.object(run, "mend"):
            run.stage(0, ["000"], 1, 2)
        return run

    def test_no_number_stops_a_picture_it_becomes_a_note(self):
        with tempfile.TemporaryDirectory() as t:
            run = self.looked(t, (["hole 0.9 (at most 0.004)", "beyond 3"], ["moved 1 (at most 0.1)", "shrunk 2", "likeness 0"]))
            v = run.log["layers"]["coat"]["views"]["000"]
            self.assertEqual((self.asked, v["ok"], v["look"], v["drafts"], v["open"][0][:4]), ([0], True, "not looked at", ["0", "1"], "hole"))
            self.assertEqual(peel.read(run.picture(0, "000"))[0, 0, 0], 100)
            self.assertTrue((run.at(0) / "drafts_000.png").is_file())

    def test_the_caller_takes_another_draft_without_a_card(self):
        with tempfile.TemporaryDirectory() as t:
            run = self.looked(t, ([], ["hole 0.9"]))
            run.keep(1, "000", np.full((60, 40, 3), 7.0), {"figure": np.zeros((60, 40), "uint8")})
            with mock.patch.object(run, "mend"), mock.patch.object(run, "draw", side_effect=AssertionError("no card")):
                run.take("coat", "000", "1")
            v = run.log["layers"]["coat"]["views"]["000"]
            self.assertEqual((v["look"], v["seed"], v["open"]), ("taken by the caller", "1", ["hole 0.9"]))
            self.assertEqual(peel.read(run.picture(0, "000"))[0, 0, 0], 101)
            self.assertFalse(run.picture(1, "000").is_file())            # it was drawn on the other one
            self.assertTrue((run.at(0) / "drafts_000.png").is_file())
            with self.assertRaises(SystemExit):
                run.take("coat", "000", "7")

    def test_words_ask_for_one_more_round(self):
        with tempfile.TemporaryDirectory() as t:
            run = self.looked(t, ([],))
            run.ask_again("coat", "000", "The coat still ends at the hip.")
            self.assertFalse(run.picture(0, "000").is_file())
            self.assertEqual(run.asked(0, "000"), {1: "The coat still ends at the hip."})

    def test_skin_where_a_garment_goes_on_is_never_offered(self):
        with tempfile.TemporaryDirectory() as t:
            skin = ["skin between two parts of one garment on 0.2 of the place"]
            run = self.looked(t, (skin, skin))
            self.assertEqual(self.asked, [0, 1, 2, 3])
            self.assertTrue((peel.read(run.picture(0, "000")) == 180).all())
            self.assertIn("still on the figure", run.log["layers"]["coat"]["views"]["000"]["open"][0])
        with tempfile.TemporaryDirectory() as t:
            run = self.looked(t, (skin, ["hole 1"]))
            self.assertEqual((self.asked, run.log["layers"]["coat"]["views"]["000"]["drafts"]), ([0], ["1"]))
        with tempfile.TemporaryDirectory() as t:                         # what runs on is not left dressed
            self.assertFalse(self.looked(t, (skin,), beside=True).log["layers"]["coat"].get("left_on"))
        bare = {"bare": True}
        self.assertTrue(peel.held(["coloured 0.5 (at most 0.06)"], bare) and peel.held(["missing: the hand"], bare))
        self.assertFalse(peel.held(["coloured 0.5", "missing: the hand", "hole 1", "a face"], {}))

    def test_halves_are_told_as_the_figure_has_them(self):
        both = np.zeros((20, 40), bool)
        both[5:10, 4:12] = both[5:10, 28:36] = True
        for view, half, col in (("000", "left", 32), ("000", "right", 8), ("180", "left", 8), ("180", "right", 32)):
            got = peel.halved(both, None, view, half)
            self.assertEqual((got[7, col], got.sum()), (True, 40))
        self.assertEqual([peel.halved(both, None, v, "left").any() for v in ("090", "270")], [True, False])
        joined = np.zeros((20, 40), bool)
        joined[5:10, 4:36] = True
        self.assertEqual(peel.halved(joined, None, "000", "left").sum(), 80)

    def test_a_second_pass_that_draws_the_layer_again_is_seen(self):
        before = np.full((200, 200, 3), (190.0, 190, 192))
        figure, coat, zone = np.zeros((3, 200, 200), bool)
        figure[20:180, 60:140] = coat[40:120, 60:140] = zone[100:130, 90:120] = True
        before[figure] = (70, 75, 50)
        before[coat] = (200, 170, 120)
        after = before.copy()
        after[coat] = (240, 240, 240)
        share = peel.own_colours(before, coat, after, zone, figure)
        self.assertEqual(share(after), 0)
        worse = after.copy()
        worse[zone] = (200, 170, 120)
        self.assertGreater(share(worse), .5)

    def test_a_hem_no_word_found_goes_with_the_trousers(self):
        cur, body, figure, cloth = np.full((200, 160, 3), 200.0), *np.zeros((3, 200, 160), bool)
        body[20:190, 60:100], figure[20:190, 50:110], cloth[60:140, 50:110] = True, True, True
        figure[146:190] &= body[146:190]
        cur[figure], cur[cloth] = 150, 60
        cur[141:146, 50:110] = 90                                    # the rim below the cloth
        old = {"figure": figure * 255, "trousers": cloth * 255}
        out = peel.undress(cur, old, {"parts": {"trousers": "trousers"}, "beside": ""}, [], cloth, (np.full(cur.shape, 150.0), body), True)
        self.assertLess(np.abs(out[142:145, 52:56] - 200).max(), 8)
        self.assertLess(np.abs(out[142:145, 70:90] - 150).max(), 8)

    def test_a_drawing_of_whole_shoes_brings_nothing_else(self):
        start, new = np.full((120, 100, 3), 200.0), np.full((120, 100, 3), 200.0)
        body, free, shoe, figure = np.zeros((4, 120, 100), bool)
        body[:110, 40:60], free[50:], shoe[85:115, 25:75] = True, True, True
        start[body] = 150
        new[:] = start
        new[48:85, 35:65], new[shoe] = 90, 20                        # a hem and a sock came along
        figure[48:115, 35:65] = figure[shoe] = True
        figure |= body
        now = {"figure": figure * 255, "shoes": shoe * 255, "trousers": figure * 0}
        pic, labels = peel.only_these(new, start, now, ["shoes"], free, body)
        self.assertTrue((pic[:80] == start[:80]).all())
        self.assertLess(pic[90:110, 30:70].max(), 30)
        self.assertFalse((labels["figure"][:80] > 127)[~body[:80]].any())

    def test_skin_between_a_grey_leg_and_the_shoe_goes_with_the_shoe(self):
        cur, body = np.full((400, 300, 3), 200.0), np.zeros((400, 300), bool)
        body[40:380, 130:170] = True
        shoe, ankle, face = np.zeros((3, 400, 300), bool)
        shoe[350:380, 120:180], ankle[330:350, 132:168], face[20:40, 130:170] = True, True, True
        cur[body], cur[shoe], cur[ankle | face] = 150, 20, (120, 70, 50)
        first = np.full(cur.shape, 90.0)                             # trousers were there, the leg is dummy by now
        old = {"figure": (body | shoe | face) * 255, "shoes": shoe * 255, "face": face * 255}
        x = {"parts": {"shoes": "shoes"}, "beside": "", "bare": True}
        out = peel.undress(cur, old, x, ["face"], shoe, (np.full(cur.shape, 150.0), body), True, first)
        self.assertLess(np.abs(out[335:345, 140:160] - 150).max(), 3)
        self.assertLess(np.abs(out[25:35, 140:160] - (120, 70, 50)).max(), 1)      # the face stays

    def test_the_shadow_of_the_figure_on_the_floor_is_no_scrap(self):
        cur, body, skirt = np.full((400, 300, 3), 200.0), *np.zeros((2, 400, 300), bool)
        body[40:380, 130:170], skirt[150:300, 100:200] = True, True
        y, x = np.mgrid[:400, :300]
        shade = 45 * np.exp(-((y - 330) / 40.0) ** 2 - ((x - 60) / 45.0) ** 2)
        cur -= shade[..., None]
        want = cur.copy()
        cur[body], cur[skirt] = 150, (60, 30, 90)
        out = peel.undress(cur, {"figure": (body | skirt) * 255, "skirt": skirt * 255}, {"parts": {"skirt": "skirt"}, "beside": ""}, [], skirt, (np.full(cur.shape, 150.0), body), True)
        self.assertLess(np.abs(out - want)[320:345, 20:100].max(), 6)

    def test_a_far_hand_the_dressed_figure_does_not_show_is_made_up(self):
        near_, tip = np.zeros((2, 200, 200), bool)
        near_[90:130, 90:120], tip[100:120, 150:156] = True, True
        self.assertEqual([peel.second_hand(m) for m in (near_ & False, near_, near_ | tip)], [None, False, True])
        self.assertTrue((peel.made_hand(near_ | tip, near_) == tip).all())
        self.assertFalse(peel.made_hand(near_ | tip, near_ | tip).any())

    def test_the_shadow_of_a_shoe_goes_with_it(self):
        cur, body, figure, shoe = np.full((400, 300, 3), 200.0), *np.zeros((3, 400, 300), bool)
        body[40:360, 130:170], shoe[340:370, 120:200] = True, True
        figure = body | shoe
        cur[340:372, 200:222] = 120                                  # its shadow, wider than the seam
        cur[body], cur[shoe] = 150, 20
        old = {"figure": figure * 255, "shoes": shoe * 255}
        out = peel.undress(cur, old, {"parts": {"shoes": "shoes"}, "beside": ""}, [], shoe, (np.full(cur.shape, 150.0), body), True)
        self.assertLess(np.abs(out[335:380, 175:240] - 200).max(), 12)

    def test_a_half_hidden_far_hand_is_drawn_alone_and_checked(self):
        for left in (True, False):
            pic, hand, off = np.full((300, 300, 3), 200.0), np.zeros((300, 300), bool), np.zeros((300, 300), bool)
            hand[120:180, 130:150], off[60:290, 150:220] = True, True
            pic[hand], pic[off] = (200, 130, 110), 60
            if not left:
                pic, hand, off = pic[:, ::-1], hand[:, ::-1], off[:, ::-1]
            alone, (x, y, size) = peel.half_hand(pic, hand, off)
            self.assertGreater(alone.min(), 90)                      # nothing of the dark layer beside it
            _, m, fit = peel.alone(alone, size, (x, y), hand)
            self.assertGreater(fit, .9)
            self.assertTrue(m[:4].any())                             # the wrist runs up behind the body
            self.assertGreater(m[120 - y:180 - y].sum(), 1.4 * hand.sum())
            self.assertEqual(peel.alone(np.full((768, 768, 3), 190.0), size, (x, y), hand)[2], 0)

    def test_a_hand_with_a_flat_half_or_a_line_is_worth_less(self):
        yy, xx = np.mgrid[:384, :384]
        hand = np.full((384, 384, 3), 190.0)
        m = ((xx - 192) / 60) ** 2 + ((yy - 230) / 90) ** 2 < 1
        shade = 150 + 14 * np.sin(xx / 5.0) + 14 * np.sin(yy / 5.0)
        hand[m] = np.dstack([shade + 30, shade - 20, shade - 40])[m]
        flat = hand.copy()
        flat[m & (xx < 192)] = (180, 120, 100)
        self.assertGreater(peel.seamless(hand), .6)
        self.assertLess(peel.seamless(flat), .3)
        self.assertAlmostEqual(peel.seamless(hand), peel.seamless(hand[:, ::-1]), delta=.05)      # the hand of the other side is its mirror picture

    def test_the_hidden_heel_of_a_shoe_is_filled_from_the_side(self):
        for right in (True, False):
            start, shoe, leg = np.full((160, 200, 3), 200.0), np.zeros((160, 200), bool), np.zeros((160, 200), bool)
            shoe[130:150, 40:160], shoe[90:130, 50:90], leg[:140, 100:140] = True, True, True      # sole and front, the back is missing
            start[leg], start[shoe] = 150, 25
            if not right:
                start, shoe, leg = start[:, ::-1], shoe[:, ::-1], leg[:, ::-1]
            out, filled = peel.heels(start, shoe, np.ones(shoe.shape, bool), leg, right)
            heel = np.s_[112:128, 145:155] if right else np.s_[112:128, 45:55]
            self.assertLess(out[heel].max(), 40)
            self.assertTrue((out[:85] == start[:85]).all() and (out[151:] == start[151:]).all())
            self.assertFalse((filled & shoe & peel.nd.binary_erosion(shoe, iterations=3)).any())
        self.assertFalse(peel.heels(start, shoe & False, shoe, leg, True)[1].any())

    def spotted(self, drawn):
        """a seam at row 40 is to go; drawn is what comes back for the place"""
        with tempfile.TemporaryDirectory() as t:
            f = peel.load(Words().file(work=t, body={}))
            run, last = peel.Peel(f), len(f["layers"]) - 1
            figure = np.zeros((120, 100), "uint8")
            figure[:, 5:95] = 255
            for n in range(last + 1):
                pic = np.full((120, 100, 3), 180.0)
                pic[39:42, 30:70] = 100
                pic[100:] = 180 - 20 * n                             # the later layer changed something elsewhere
                run.keep(n, "000", pic, {"figure": figure})
                run.log["layers"][f["layers"][n]["id"]] = {"views": {"000": {}}}
            peel.save(drawn, Path(t) / "new.png")
            with mock.patch.object(peel, "art", return_value={"mend": Path(t) / "new.png"}):
                done = run.spot(f["layers"][0]["id"], "000", [8, 10, 92, 75], "plain cloth")
            return done, [peel.read(run.picture(n, "000")) for n in range(last + 1)]

    def test_a_named_place_takes_the_light_round_it_and_reaches_the_later_layers(self):
        done, pics = self.spotted(np.full((120, 100, 3), 250.0))
        self.assertTrue(done)
        for n, pic in enumerate(pics):
            self.assertLess(np.abs(pic[30:50, 28:72] - 180).max(), 3)
            self.assertTrue((pic[:100, :8] == 180).all() and (pic[100:] == 180 - 20 * n).all())

    def test_a_named_place_stays_when_the_drawing_still_shows_what_was_to_go(self):
        same = np.full((120, 100, 3), 250.0)
        same[39:42, 30:70] = 200
        done, pics = self.spotted(same)
        self.assertFalse(done)
        self.assertTrue((pics[0][39:42, 30:70] == 100).all())


class Base(unittest.TestCase):
    """the finished base: one skin, a clean dummy, hands without cuffs"""

    def test_the_skin_is_led_to_the_middle_of_all_views_and_two_that_lie_far_apart_are_named(self):
        of = lambda x: (np.array([x, 10.]), np.array([1., 1.]), 60.)
        lead, apart = peel.middle_tone({"000": of(12), "090": of(8), "180": of(9), "270": of(9)})
        self.assertEqual((float(lead[0][0]), apart), (9., []))      # the front is one of four
        lead, apart = peel.middle_tone({"000": of(16), "090": of(8), "270": of(9)})
        self.assertEqual((float(lead[0][0]), apart[0]["views"], apart[0]["difference"]), (9., ["000", "090"], 8.))
        self.assertEqual(float(peel.middle_tone({"000": of(16), "090": of(8), "270": of(9)}, ["000"])[0][0][0]), 16.)      # the user's own picture stays
        self.assertEqual(peel.middle_tone({}), (None, []))

    def test_one_skin(self):
        pic = np.full((80, 160, 3), 180.0)
        pic[10:70, 10:70], pic[10:70, 90:150] = (232, 205, 195), (205, 150, 160)
        pic[30:36, 110:116] = (240, 200, 20)                         # an eye stays as it is
        one, two = np.zeros((2, 80, 160), bool)
        one[10:70, 10:70], two[10:70, 90:150] = True, True
        out = peel.one_skin(pic, two, peel.tone(pic, one))
        self.assertLess(np.abs(np.subtract(peel.tone(out, two)[0], peel.tone(pic, one)[0])).max(), 1.5)
        self.assertLess(np.abs(peel.lab(out)[50, 130, 0] - peel.lab(pic)[50, 130, 0]), 1)
        self.assertLess(np.abs(out[33, 113] - pic[33, 113]).max(), 2)
        self.assertTrue((out[:, :85] == pic[:, :85]).all())
        out = peel.one_skin(pic, two, peel.tone(pic, one), True)     # another view of the same head: as light as the front
        was, now = peel.lab(pic)[..., 0], peel.lab(out)[..., 0]
        self.assertLess(abs(now[50, 130] - was[50, 130] - 12), 1)     # 17 lighter would be right, 12 is the most
        self.assertGreater(now[33, 113] - was[33, 113], 5)           # evenly, without blotches
        self.assertTrue((out[:, :85] == pic[:, :85]).all())

    def test_dark_skin_leads_too(self):
        """limits follow the figure's own skin: a dark brown face leads its paler drawn hands, and they keep their fingers"""
        pic = np.full((120, 200, 3), 180.0)
        face, hand = np.zeros((2, 120, 200), bool)
        face[10:80, 10:80], hand[20:110, 110:180] = True, True
        pic[face], pic[hand] = (74, 46, 34), (96, 52, 58)
        pic[60:80, 10:80] = (40, 25, 19)                             # the shadow under the chin does not count
        lead = peel.tone(pic, face)
        self.assertIsNotNone(lead)
        self.assertLess(np.abs(lead[0] - peel.lab(np.full((1, 1, 3), (74.0, 46, 34)))[0, 0, 1:]).max(), .6)
        out = peel.one_skin(pic, hand, lead)
        self.assertLess(np.abs(peel.tone(out, hand)[0] - lead[0]).max(), 1.5)
        self.assertTrue(peel.only_hand(pic, hand)[24:106, 114:176].all())

    def test_cuff_and_rests(self):
        pic, skin = np.full((300, 200, 3), 180.0), (215, 170, 150)
        body, hand = np.zeros((2, 300, 200), bool)
        body[70:280, 60:140] = True
        pic[body] = (140, 141, 143)
        pic[20:90, 85:115] = skin
        pic[150:170, 60:75] = (30, 25, 25)                           # a dark rest on the dummy
        pic[150:210, 160:190] = skin
        pic[150:162, 160:190] = (30, 25, 20)                         # a cuff left on the hand
        hand[150:210, 160:190] = True
        figure = body | hand
        figure[20:90, 85:115] = True
        clean = peel.only_hand(pic, hand)
        self.assertFalse(clean[150:160].any())
        self.assertTrue(clean[170:205, 165:185].all())
        dummy = np.full((300, 200, 3), 0.0) + (140, 141, 143)
        out, shape, laid = peel.on_dummy(pic, figure, clean, hand, (dummy, body), 60)
        self.assertLess(np.abs(out[155:165, 63:72] - dummy[155:165, 63:72]).max(), 2)
        self.assertTrue((out[25:55, 90:110] == pic[25:55, 90:110]).all())
        self.assertFalse(shape[150:158, 162:188].any())
        self.assertTrue(laid[200, 100])

    def test_a_face_on_the_back_of_the_head_is_refused(self):
        yy, xx = np.mgrid[:240, :240].astype("float32")
        head = (xx - 120) ** 2 + (yy - 120) ** 2 < 80 ** 2
        pic = np.where(head[..., None], np.float32((205, 160, 130)) * (1 - ((xx - 120) ** 2 + (yy - 120) ** 2) / 40000)[..., None], 190)
        self.assertLess(peel.busy(pic, head), .05)
        for x, y in ((90, 105), (150, 105), (90, 90), (150, 90), (120, 150), (120, 125)):
            pic[y - 4:y + 4, x - 18:x + 18] = (45, 30, 25)
        self.assertGreater(peel.busy(pic, head), peel.BUSY)
        facts = {k: 0 for k in ("shift_px", "moved", "left", "leftover", "strayed", "hole", "grown", "beyond", "coloured", "still_px", "removed_px",
                                "outside_changed", "kept_part_changed")} | dict(lost=False, likeness=1, also_gone=[], busy=peel.busy(pic, head))
        self.assertTrue(peel.grave(peel.faults(facts, {}, "180")))
        self.assertFalse(peel.faults(facts, {}, "000"))

    def test_the_light_line_round_a_bald_head_goes(self):
        yy, xx = np.mgrid[:240, :240].astype("float32")
        far = np.hypot(xx - 120, yy - 120)
        for skin, goes in (((205, 150, 110), True), ((232, 222, 215), False)):       # on pale skin nothing is cut
            pic = np.where((far < 80)[..., None], np.float32(skin), np.float32((190, 190, 192)))
            pic[(far >= 78) & (far < 81)] = 250
            out, cut = peel.head_edge(pic, far < 81, far < 81, 4.7)
            self.assertEqual(bool(cut[(far > 78.5) & (far < 80.5)].mean() > .8), goes)
            self.assertTrue(out[far < 75].all())

class Body(unittest.TestCase):
    """the grey body leads what comes out: no step at a hem, no hand of its own on the hip"""

    def test_a_half_covered_far_hand_belongs_to_the_layer(self):
        old = {k: np.zeros((200, 200), "uint8") for k in ("hand", "apron")}
        old["hand"][80:140, 120:160] = 255
        old["hand"][90:110, 20:32] = 255
        old["apron"][60:180, 32:100] = 255
        got = peel.scraps(old, {"parts": ["apron"]}, ["hand"])
        self.assertFalse(got["hand"][:, :40].any())
        self.assertTrue(got["apron"][100, 25])
        self.assertTrue((got["hand"][:, 120:] == old["hand"][:, 120:]).all())

    def test_the_trunk_goes_on_in_the_same_light(self):
        m = np.zeros((300, 100), bool)
        m[10:290, 20:80] = True
        got = peel.lit_on(np.full((300, 100, 3), 120.), m, np.full((300, 100, 3), 150.), m, 100)
        self.assertLess(abs(got[101, 50, 0] - 150), 1)
        self.assertLess(abs(got[200, 50, 0] - 120), 1)
        self.assertLess(np.abs(np.diff(got[100:, 50, 0])).max(), 2)

    def test_a_bare_forearm_goes_with_the_sleeve(self):
        old = {k: np.zeros((500, 300), "uint8") for k in ("figure", "hand", "shirt", "trousers")}
        old["figure"][10:490, 100:200] = 255
        old["hand"][200:320, 40:70] = 255                            # hand and forearm in one
        old["shirt"][120:200, 40:180] = 255
        old["trousers"][200:400, 71:180] = 255
        got = peel.short_hands(old, {"parts": ["shirt"], "bare": True})
        rows = np.flatnonzero((got["hand"] > 127).any(1))
        self.assertAlmostEqual(np.ptp(rows), .125 * 480, delta=4)
        self.assertEqual(rows[-1], 319)
        self.assertTrue(got["shirt"][230, 50])
        self.assertIs(peel.short_hands(old, {"parts": ["trousers"], "bare": True}), old)      # lies along the arm
        self.assertFalse(peel.far_half(old, {"parts": ["shirt"], "bare": True}, ["hand"]).any())      # and is no half of a far hand

    def test_only_the_half_covered_hand_is_drawn_whole(self):
        old = {k: np.zeros((200, 200), "uint8") for k in ("figure", "hand", "apron")}
        old["figure"][10:190, 20:160] = 255
        old["hand"][80:140, 120:160] = 255
        old["hand"][90:110, 20:32] = 255
        old["apron"][60:180, 32:100] = 255
        got = peel.far_half(old, {"parts": ["apron"], "bare": True}, ["hand"])
        self.assertEqual((int(got[:, :40].sum()), int(got[:, 40:].sum())), (240, 0))

    def test_a_far_hand_gets_its_own_colour(self):
        was = np.full((100, 100, 3), 190.)
        was[30:70, 10:30] = (220, 150, 130)
        res = was.copy()
        now = np.zeros((100, 100), bool)
        now[30:70, 10:40] = True
        res[now] = (110, 70, 50)
        lent = np.zeros((100, 100), bool)
        lent[30:70, 10:30] = True
        out = peel.own_hand(res, now, lent, was)
        self.assertLess(np.abs(out[50, 35] - (220, 150, 130)).max(), 18)
        self.assertTrue((out[:, 60:] == res[:, 60:]).all())

    def test_the_ground_behind_a_figure_has_no_edge(self):
        yy, xx = np.mgrid[:300, :240].astype("float32")
        floor = np.repeat((150 + .15 * yy + .1 * xx)[..., None], 3, 2)
        figure = (np.abs(xx - 120) < 40) & (yy > 60)
        first = np.where(figure[..., None], 40., floor)
        got = peel.bare_ground(first, figure)
        self.assertLess(np.abs(got - floor).max(), 8)
        self.assertLess(max(np.abs(np.diff(got[..., 0], axis=k)).max() for k in (0, 1)), 1.5)

    def test_forearms_under_a_robe(self):
        """a robe hides arms and legs at once: the forearms stay on the armless picture, under trousers they do not"""
        m, stands = np.zeros((2, 300, 200), bool)
        stands[20:280, 80:120] = True
        m[20:280, 80:120] = True
        m[60:180, 40:56] = m[60:76, 40:80] = True                    # an arm held away from the body, its elbow at row 110
        grey, bare = np.full((300, 200, 3), 120.0), np.full((300, 200, 3), 90.0)
        robe, legs = np.zeros((2, 300, 200), bool)
        robe[50:260, 30:170] = legs[150:270, 75:125] = True
        pic, got = peel.sleeved(bare, stands, grey, m, robe, 110)
        self.assertGreater(got[116:176, 42:54].mean(), .99)
        self.assertEqual(float(pic[150, 48, 0]), 120)
        self.assertEqual(float(pic[150, 100, 0]), 90)                # the trunk keeps its own picture
        self.assertTrue((peel.sleeved(bare, stands, grey, m, legs, 110)[1] == stands).all())

    def test_an_elbow_runs_back_into_the_trunk(self):
        m, stands = np.zeros((300, 100), bool), np.zeros((300, 100), bool)
        stands[10:290, 30:70] = True
        m[10:101, 30:84] = True
        m[101:290, 30:70] = True
        grey = np.full((300, 100, 3), 150.)
        _, got = peel.elbows(grey, stands, grey, m, 100)
        edge = np.array([np.flatnonzero(got[y])[-1] for y in range(100, 200)])
        self.assertLessEqual(np.abs(np.diff(edge)).max(), 1)
        self.assertEqual((edge[0], edge[-1]), (83, 69))
        self.assertTrue((got[:, :60] == stands[:, :60]).all())

    def test_pictures_of_a_body(self):
        def box(x0, x1, y0, y1, z):
            p = np.array([[x, y, t] for x in (x0, x1) for y in (y0, y1) for t in (-z, z)], float)
            return p, np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        parts = [box(-.2, .2, 0, 1.8, .1), box(.25, .35, .8, 1.4, .3), box(-.35, -.25, .8, 1.4, .3)]
        points, faces = np.concatenate([p for p, _ in parts]), np.concatenate([f + 8 * i for i, (_, f) in enumerate(parts)])
        weights = np.zeros((24, 3))
        weights[:8, 0] = weights[8:16, 1] = weights[16:, 2] = 1
        view = {"tilt_down_degrees": 0, "focal_pixels": 1000, "axis_column": 150}
        cam = {"picture_size": [300, 500], "height_m": .9, "distance_m": 5, "views": {a: view for a in ("0", "90", "180", "270")}}
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "b.npz", points=points, faces=faces, weights=weights, joints=["pelvis", "upperarm_l", "upperarm_r"],
                     joint_places=[[0, .9, 0], [.15, 1.4, 0], [-.15, 1.4, 0]])
            (Path(d) / "c.json").write_text(json.dumps(cam))
            out = peel_body.write(Path(d) / "b.npz", Path(d) / "c.json", Path(d) / "o")
            seen = lambda n: np.asarray(peel.Image.open(out / f"{n}.png"))[..., 3] > 127
            self.assertEqual(sorted(q.name for q in out.iterdir()), sorted([f"{k}_{a}.png" for k in ("body", "trunk") for a in peel_body.VIEWS] + ["arm_090.png", "arm_270.png"]))
            self.assertGreater(np.ptp(np.flatnonzero(seen("body_000").any(0))), 1.5 * np.ptp(np.flatnonzero(seen("trunk_000").any(0))))
            self.assertGreater(np.ptp(np.flatnonzero(seen("body_090").any(0))), 2 * np.ptp(np.flatnonzero(seen("trunk_090").any(0))))
            self.assertTrue(seen("arm_090").any())
            cam["views"]["90"] = {"focal_pixels": 1000}
            (Path(d) / "c.json").write_text(json.dumps(cam))
            with self.assertRaises(SystemExit):
                peel_body.write(Path(d) / "b.npz", Path(d) / "c.json", Path(d) / "o")

    def test_what_grows_behind_is_seen_in_front_only_when_the_drawing_shows_it(self):
        def box(x0, x1, y0, y1, z0, z1):
            p = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
            return p, np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        parts = [box(-.2, .2, .7, 1.8, -.1, .1), box(-.2, -.08, 0, .8, -.1, .1), box(.08, .2, 0, .8, -.1, .1), box(-.02, .02, .3, 1, -.3, -.2), box(.1, .5, 1.2, 1.4, -.3, -.2)]
        points, faces = np.concatenate([p for p, _ in parts]), np.concatenate([f + 8 * i for i, (_, f) in enumerate(parts)])
        weights = np.repeat(np.eye(5), 8, 0)
        view = {"tilt_down_degrees": 0, "focal_pixels": 1000, "axis_column": 150}
        cam = {"picture_size": [300, 500], "height_m": .9, "distance_m": 5, "views": {a: view for a in ("0", "90", "180", "270")}}
        legs = lambda m: m[320:350, 146:155]                         # between them, where the tail hangs
        with tempfile.TemporaryDirectory() as d:
            def seen(drawn, name="body_000"):
                np.savez(Path(d) / "b.npz", points=points, faces=faces, weights=np.hstack([weights, np.zeros((40, 2))]), joint_places=np.zeros((7, 3)),
                         joints=["pelvis", "thigh_r", "thigh_l", "tail_01", "wing_l", "upperarm_l", "upperarm_r"])
                (Path(d) / "c.json").write_text(json.dumps(cam))
                peel_body.write(Path(d) / "b.npz", Path(d) / "c.json", Path(d) / "o", drawn)
                return np.asarray(peel.Image.open(Path(d) / "o" / f"{name}.png"))[..., 3] > 127
            body = seen(None)
            self.assertFalse(legs(body).any())
            self.assertFalse(body[:, 200:].any())
            self.assertTrue(legs(seen(None, "body_180")).any())      # from behind it stays
            skirt = body.copy()
            skirt[200:480, 100:200] = True                           # one cloth from side to side: nobody sees the tail
            self.assertFalse(legs(seen(skirt)).any())
            self.assertFalse(legs(seen(skirt, "trunk_000")).any())
            shown = body.copy()
            shown[250:440, 145:156] = shown[150:200, 188:250] = True      # a tail of its own between the trouser legs, and a wing at the side
            got = seen(shown)
            self.assertTrue(legs(got).any() and got[165:185, 210:240].any())


class Head(unittest.TestCase):
    """the base: kept and drawn skin run into each other, loose strands go, the neckline is calm"""

    def setUp(self):
        self.yy, self.xx = np.mgrid[:240, :240].astype("float32")
        self.head = np.hypot(self.xx - 120, self.yy - 120) < 90
        self.skin = np.where(self.head[..., None], np.float32((205, 160, 130)), 190.)

    def test_two_tones_of_skin_run_into_each_other(self):
        kept = self.head & (self.xx < 120)
        pic = self.skin.copy()
        pic[kept] += (18, 14, 12)
        pic[118:121, 60:100] = (90, 40, 40)                          # a scar near the edge stays
        out, faded = peel.one_edge(pic, self.skin, kept, self.head, 4)
        self.assertGreater(np.abs(np.diff(pic[80, 100:140, 0])).max(), 17)
        self.assertLess(np.abs(np.diff(out[80, 90:140, 0])).max(), 3)
        self.assertTrue((out[80, 40:98] == pic[80, 40:98]).all() and (out[80, 124:] == pic[80, 124:]).all())
        self.assertTrue((out[118:121, 62:98] == pic[118:121, 62:98]).all())
        self.assertTrue(((faded > 0) | (out == pic).all(-1)).all())

    def test_a_dark_strand_goes_and_a_scar_under_white_hair_stays(self):
        gone = self.head & (self.yy < 90)
        pic = self.skin.copy()
        pic[95:125, 100:102] = (60, 40, 30)
        for hair, goes in ((25., True), (85., False)):
            out, where = peel.strands(pic, self.skin, gone, np.full((400, 3), hair), self.head, gone & False, 4.7)
            self.assertEqual(bool(where.any()), goes)
            self.assertEqual(bool(np.abs(out[110, 100] - self.skin[110, 100]).max() < 12), goes)
            self.assertTrue((out[150:] == pic[150:]).all())

    def test_a_torn_neckline_is_calmed(self):
        m = np.zeros((240, 240), bool)
        m[60:, 70:170] = True
        cut = 130 + 6 * ((self.xx // 5) % 2)
        pic = np.where((m & (self.yy > cut))[..., None], 150., np.where(m[..., None], np.float32((205, 160, 130)), 190.))
        out = peel.neckline(pic, m, (np.full((240, 240, 3), 150.), m), 120, 200)
        edge = lambda q: np.array([np.argmax(q[60:, x, 0] < 178) for x in range(80, 160)])
        self.assertGreaterEqual(np.ptp(edge(pic)), 6)
        self.assertLessEqual(np.ptp(edge(out)), 2)
        self.assertTrue((out[:100] == pic[:100]).all())


class Lines(unittest.TestCase):
    def test_a_pocket_that_stays_behind_is_seen_and_costs(self):
        yy, xx = np.mgrid[:400, :300]
        off = (yy > 50) & (yy < 350) & (xx > 50) & (xx < 250)
        pocket = off & ((abs(xx - 100) < 2) & (yy > 100) & (yy < 180) | (abs(yy - 180) < 2) & (xx > 100) & (xx < 170))
        old = np.where(pocket[..., None], 40., np.full((400, 300, 3), 100.))
        rng = np.random.default_rng(0)
        cloth = np.full((400, 300, 3), 205.) + rng.normal(0, 1.5, (400, 300, 1))
        button = cloth - 60. * (((yy - 250) ** 2 + (xx - 200) ** 2) < 16)[..., None]
        self.assertEqual(peel.old_lines(old, button, off), 0)
        kept = peel.old_lines(old, np.where(pocket[..., None], cloth - 40, cloth), off)
        self.assertGreater(kept, .003)
        facts = {k: 0 for k in ("shift_px", "moved", "left", "leftover", "strayed", "hole", "grown", "beyond", "coloured", "still_px", "removed_px",
                                "outside_changed", "kept_part_changed")} | dict(lost=False, likeness=1, also_gone=[])
        self.assertGreater(peel.cost(facts | {"old_lines": kept}), peel.cost(facts) + 1)
        said = peel.faults(facts | {"old_lines": kept}, {}, "000")
        self.assertTrue(peel.grave(said) == said and said[0].startswith("its lines"))      # another drawing is tried; the last one stays with its fault named

    def test_light_cloth_is_not_taken_for_the_ground(self):
        yy, xx = np.mgrid[:400, :300]
        fig, area = (abs(xx - 150) < 90) & (yy > 40) & (yy < 380), (abs(xx - 150) < 90) & (yy > 150) & (yy < 300)
        old = np.where(fig[..., None], np.float32((80, 2, 8)), np.float32((78, 0, 0)))
        new = np.where(area[..., None], np.float32((82, 1, 5)), old)
        new[200:240, 120:180] = (79, 1, 3)                           # a place as light and as grey as the ground
        on = {"figure": fig, "shirt": fig & ~area, "apron": area}
        out, _ = peel.even(new.astype("float32"), area, {"shirt": fig & area, "figure": fig & area}, old.astype("float32"), fig & ~area, on)
        step = out - new
        self.assertLess(np.abs(step[185:255, 105:195] - step[170, 150]).max(), 4)
        self.assertGreater(np.abs(step[220, 150]).max(), .5)


class OwnSkin(unittest.TestCase):
    """a figure with hide of its own: grey as the dummy, a shell behind the body"""
    def setUp(self):
        self.cur, self.body = np.full((400, 300, 3), 200.0), np.zeros((400, 300), bool)
        self.shirt, self.arm, self.hand, self.shell = np.zeros((4, 400, 300), bool)
        self.shell[60:260, 60:240] = True
        self.body[40:380, 110:190] = self.arm[180:240, 190:270] = True
        self.body[140:240, 190:270] = True
        self.shirt[80:220, 105:195], self.hand[180:240, 250:270] = True, True
        self.cur[self.shell], self.cur[self.body], self.cur[self.arm], self.cur[self.shirt] = (170, 60, 60), 120, (110, 118, 135), (40, 60, 40)
        self.first = self.cur.copy()
        flag = lambda m: (m * 255).astype("uint8")
        self.old = {"figure": flag(self.shell | self.body | self.arm | self.shirt), "shirt": flag(self.shirt), "hand": flag(self.hand), "shell": flag(self.shell & ~self.body & ~self.shirt & ~self.arm)}
        self.x = {"id": "shirt", "parts": {"shirt": "shirt"}, "bare": True}

    def test_a_bare_forearm_stays_and_the_shell_goes_on(self):
        out = peel.undress(self.cur, self.old, self.x, ["hand", "shell"], self.shirt, (np.full(self.cur.shape, 120.0), self.body), True, self.first, ["shell"])
        self.assertLess(np.abs(out[200:230, 205:245] - self.cur[200:230, 205:245]).max(), 4)      # the hide of the arm
        self.assertLess(np.abs(out[100:200, 130:170] - 120).max(), 4)
        self.assertGreater(out[100:200, 106:108, 0].min() - out[100:200, 106:108, 1].max(), 40)   # beside the body the shell, no ground

    def test_the_ear_stays_on_the_head_when_the_shirt_goes(self):
        face, hair, shirt, ear = np.zeros((4, 400, 300), bool)
        face[40:120, 150:200], hair[30:100, 100:140], shirt[70:260, 100:200], ear[70:200, 140:150] = True, True, True, True
        shirt &= ~face & ~hair
        flag = lambda m: (m * 255).astype("uint8")
        old = {"figure": flag(face | hair | shirt), "face": flag(face), "hair": flag(hair), "shirt": flag(shirt)}
        got = peel.head_whole(old, self.x, ear)
        self.assertTrue((got["face"][70:100, 141:149] > 0).all() and not got["shirt"][70:100, 141:149].any())
        self.assertTrue((got["shirt"][110:200, 141:149] > 0).all())      # the neck goes with the shirt

    def test_the_forearm_is_no_sleeve(self):
        x = self.x | {"own_arms": True}
        self.assertIs(peel.short_hands(self.old, x), self.old)

    def test_a_natural_layer_says_so_to_all(self):
        with tempfile.TemporaryDirectory() as d:
            for natural in (True, False):
                f = {"figure": "t", "views": {"000": "v.png"}, "work": "w", "layers": [
                    {"id": "coat", "say": "x", "parts": {"coat": "coat"}, "under": "y"}, {"id": "shell", "say": "x", "parts": {"shell": "shell"}, "under": "y", "natural": natural}]}
                (Path(d) / "f.json").write_text(json.dumps(f))
                self.assertEqual(bool(peel.load(Path(d) / "f.json")["layers"][0].get("own_arms")), natural)


class Edge(unittest.TestCase):
    """the edge of a redrawn place, and skin where a sleeve goes on"""
    CLEAN = {"likeness": 1, "still_px": 0, "removed_px": 1000, "lost": False, "also_gone": [], "strange": 0, "outside_changed": 0, "kept_part_changed": 0}      # what is always measured

    def setUp(self):
        self.yy, self.xx = np.mgrid[:1200, :800]
        self.figure = (np.abs(self.xx - 400) < 150) & (self.yy > 50) & (self.yy < 1150)
        self.place = self.figure & (self.yy > 200) & (self.yy < 600)

    def robe(self, more):
        pic = np.full((1200, 800, 3), 205, "float32")
        pic[self.figure] = (150 + .05 * self.yy)[self.figure][:, None]
        return pic + more[..., None]

    def test_an_old_hem_right_across_is_seen_and_a_soft_change_is_not(self):
        cut, soft = self.place * 20., self.place * 20. * np.clip((600 - self.yy) / 80, 0, 1) * np.clip((self.yy - 200) / 80, 0, 1)
        fold = (np.abs(self.xx - 400) < 6) * self.figure * -30.
        self.assertGreater(peel.surface.edge_seen(self.robe(cut), [self.place], self.figure), peel.EDGE)
        self.assertLess(peel.surface.edge_seen(self.robe(soft), [self.place], self.figure), .5 * peel.EDGE)
        self.assertLess(peel.surface.edge_seen(self.robe(fold), [self.place], self.figure), .5 * peel.EDGE)

    def test_what_nobody_drew_over_keeps_its_owner(self):
        z = lambda y0, y1: ((self.yy >= y0) & (self.yy < y1) & (np.abs(self.xx - 400) < 60)).astype("uint8") * 255
        first, now = {"figure": z(100, 1000), "kilt": z(500, 700)}, {"figure": z(100, 1000), "kilt": z(500, 1000)}
        same = self.yy >= 600                                        # above it the shirt came off and the picture is new
        got = peel.as_before(now, first, same, ["kilt"])["kilt"] > 127
        self.assertTrue(got[550:700, 400].all())
        self.assertFalse(got[720:, 400].any())

    def test_a_scrap_of_the_piece_outside_the_figure_becomes_ground(self):
        x, y = self.xx, self.yy
        body = (np.abs(x - 400) < 60) & (y > 200) & (y < 1000)
        shell = (np.hypot(x - 400, y - 500) < 200) & ~body
        scrap = (np.abs(x - 620) < 14) & (np.abs(y - 500) < 25)
        cur = np.where(shell[..., None] | scrap[..., None], (190., 90, 90), 200.)
        cur[body] = 90, 110, 150
        old = {"figure": ((body | shell) * 255).astype("uint8"), "shell": (shell * 255).astype("uint8"), "hand": (body & (y > 900)) * np.uint8(255)}
        out = peel.undress(cur, old, {"id": "shell", "parts": {"shell": "shell"}, "beside": ""}, ["hand"], shell, (np.full(cur.shape, 128.), body), True)
        self.assertLess(np.abs(out[scrap] - 200).max(), 9)

    def test_the_dummy_has_no_horns_and_no_tail_of_its_own(self):
        m = np.hypot(self.xx - 400, (self.yy - 160) * .8) < 70
        m |= (np.abs(self.xx - 400) < 110) & (self.yy > 230) & (self.yy < 700) | (np.abs(np.abs(self.xx - 400) - 60) < 40) & (self.yy >= 700) & (self.yy < 1100)
        horn = (np.abs(self.xx - 500) < 16) & (np.abs(self.yy - 110) < 40) | (np.abs(self.yy - 140) < 14) & (self.xx > 440) & (self.xx < 516)
        tail = (np.abs(self.xx - 530) < 14) & (self.yy > 600) & (self.yy < 900) | (np.abs(self.yy - 610) < 12) & (self.xx > 500) & (self.xx < 540)
        drawn = np.roll(horn, 30, 1)                                 # the figure carries it a little beside
        pic, left = peel.bare_dummy(np.full((*m.shape, 3), 128.), m | horn | tail, [drawn, tail])
        self.assertFalse(left[110, 510] or left[800, 530])
        self.assertLess((left ^ m).sum(), .02 * m.sum())

    def test_a_sleeve_end_that_gets_narrow_is_a_fault(self):
        facts = self.CLEAN
        self.assertTrue(peel.grave(peel.faults(facts | {"shrunk": .0155}, {"parts": {}, "id": "cape"}, "180"), {}))
        self.assertEqual(peel.faults(facts | {"shrunk": .0046}, {"parts": {}, "id": "cape"}, "180"), [])

    def test_a_tint_of_the_piece_is_seen_and_a_shadow_is_not(self):
        pic, piece = self.robe(self.figure * 0.), self.place
        pic[self.figure & ~piece] = pic[self.figure & ~piece] + ((self.xx % 60 < 15) * -25.)[self.figure & ~piece][:, None]      # folds
        old = pic.copy()
        old[piece] = (60, 70, 110)
        tell = lambda v: peel.surface.tinted(peel.lab(v), peel.lab(old), piece, piece, [(self.figure, self.figure & ~piece)]).sum() / piece.sum()
        half, fold = pic.copy(), pic.copy()
        half[piece] = .5 * pic[piece] + .5 * np.array([60, 70, 110])
        fold[piece & (self.xx % 60 < 15)] -= 25
        self.assertGreater(tell(half), .5)
        self.assertEqual(tell(fold), 0)
        self.assertTrue(peel.grave(peel.faults(self.CLEAN | {"tint": .4}, {"parts": {}, "id": "cape"}, "180"), {}))

    def test_skin_between_shoulder_and_cuff(self):
        arm = (np.abs(self.yy - 500) < 40) & (self.xx > 100) & (self.xx < 700)
        cuff, hand, off = arm & (self.xx > 560) & (self.xx < 640), arm & (self.xx >= 640), arm & (self.xx <= 560)
        cur = np.full((1200, 800, 3), 205, "float32")
        for m, c in ((off, (60, 70, 110)), (cuff, (170, 172, 178)), (hand, (150, 95, 65))):
            cur[m] = c
        flag = lambda m: (m * 255).astype("uint8")
        old = {"figure": flag(arm), "hand": flag(hand), "cape": flag(off), "robe": flag(cuff)}
        x = {"parts": {"cape": "cape"}}
        for upto, much in ((560, False), (350, True)):
            pic, robe = cur.copy(), arm & (self.xx <= upto) | cuff
            pic[off], pic[robe] = (150, 95, 65), (170, 172, 178)
            self.assertEqual(bool(peel.skin_between(cur, pic, old, {"figure": arm, "robe": robe}, off, x, ["hand"]).any()), much)
        pic = cur.copy()
        pic[off] = (150, 95, 65)                                     # a cape over bare arms, the cuff is a bracer
        self.assertFalse(peel.skin_between(cur, pic, old, {"figure": arm, "robe": cuff}, off, x, ["hand"]).any())


class Agree(unittest.TestCase):
    """the views of one stage against each other, hands and bits of cloth beside the grey body"""

    def setUp(self):
        self.yy, self.xx = np.mgrid[:600, :400].astype("float32")
        x, y = np.abs(self.xx - 200), self.yy
        self.body = (x < 25) & (y >= 20) & (y < 80) | (x < 50) & (y >= 80) & (y < 300) | (x > 12) & (x < 48) & (y >= 300) & (y < 580)
        self.ground = np.full((600, 400, 3), 200.)
        self.pic = np.where(self.body[..., None], np.float32((138, 139, 141)), self.ground).astype("float32")

    def test_a_tail_that_only_one_view_shows(self):
        tail = (np.abs(self.xx - 200) < 13) & (self.yy > 300) & (self.yy < 420)
        whole = self.body | tail
        most = peel.peel_views.MOST["missing"]
        self.assertGreater(peel.peel_views.missing(whole, self.body, self.body, self.body)[0], 2 * most)
        self.assertEqual(peel.peel_views.missing(whole, self.body, whole[:, ::-1], self.body[:, ::-1])[0], 0)
        moved = np.roll(whole, (6, 25), (0, 1))                      # the figure may stand elsewhere in the other picture
        self.assertLess(peel.peel_views.missing(whole, self.body, moved, np.roll(self.body, (6, 25), (0, 1)))[0], most / 5)

    def test_the_skull_lies_below_the_hair_in_every_view(self):
        x, y = self.xx - 200, self.yy - 60
        head = (x / 30) ** 2 + (y / 42) ** 2 < 1                     # the drawing without hair kept the outline of the hair
        figure = head | self.body & (self.yy > 80) | (np.abs(x) < 12) & (self.yy > 60) & (self.yy < 90)
        hair = head & (y < -5)
        knot = hair | (x ** 2 + (self.yy - 14) ** 2 < 12 ** 2)       # it stands above the head in one view and hides how high the skull is
        found = peel.peel_views.skulls({"000": (figure, knot), "090": (figure, hair)})
        tops = []
        for a in ("000", "090"):
            now = peel.peel_views.lowered(figure * 255., found[a]) > 127
            tops.append(int(np.flatnonzero(now.any(1))[0]))
            self.assertTrue((now[110:] == figure[110:]).all())       # neck and body stay
            self.assertLessEqual(abs(int(now[62].sum()) - int(figure[62].sum())), 4)
        room = peel.peel_views.ROOM * peel.peel_views.tall(figure)[1]
        self.assertTrue(all(abs(t - 18 - room) <= 1.5 for t in tops), (tops, room))
        self.assertEqual(peel.peel_views.skulls({"090": (figure, near_hair := peel.near(hair, 6) & (y < -5))}), {}, near_hair.sum())      # thick hair: the skull is right

    def test_only_the_near_hand_of_a_side_view_stays_on_the_base(self):
        x, y = self.xx - 200, self.yy
        body = (np.abs(x) < 40) & (y > 80) & (y < 580)
        own = (np.abs(x - 5) < 14) & (y > 300) & (y < 360)
        far = (np.abs(x + 58) < 14) & (y > 290) & (y < 350)
        self.assertTrue((peel.far_hand(own | far, body) == far).all())
        for alone in (own, far, own | (np.abs(x - 24) < 3) & (y > 340) & (y < 366)):      # one hand is always the near one, a finger beside it belongs to it
            self.assertFalse(peel.far_hand(alone, body).any())

    def test_a_second_hand_that_the_sheet_does_not_have(self):
        near, far, sheet = (np.zeros((1216, 832), bool) for _ in range(3))
        sheet[612:712, 358:418] = near[608:716, 360:420] = True      # places and sizes of a real side view: one hand on the sheet, two on the base
        far[620:706, 311:343] = True
        most = peel.peel_views.MOST["second"]
        self.assertEqual(peel.peel_views.second(near, sheet), 0)
        self.assertGreater(peel.peel_views.second(near | far, sheet), most)
        edge = sheet.copy()
        edge[640:680, 311:320] = True                                # the sheet shows a strip of the far hand: it may be drawn whole
        self.assertEqual(peel.peel_views.second(near | far, edge), 0)
        self.assertEqual(peel.peel_views.second(near | far, sheet & False), 0)      # a cape hid both

    def test_a_hand_that_lay_under_a_coat_may_come_out(self):
        near, far, sheet, coat = (np.zeros((1216, 832), bool) for _ in range(4))
        sheet[612:712, 358:418] = near[608:716, 360:420] = far[620:706, 311:343] = coat[300:900, 305:350] = True
        most = peel.peel_views.MOST["second"]
        self.assertEqual(peel.peel_views.second(near | far, sheet, coat), 0)
        self.assertGreater(peel.peel_views.second(near | far, sheet, coat & False), most)      # nothing was there to hide it
        coat[650:] = False
        self.assertGreater(peel.peel_views.second(near | far, sheet, coat), most)      # half of it lay in the open, where the sheet has none
        coat[300:900, 305:350] = coat[300:900, 440:500] = True
        two = near | far
        two[620:706, 450:482] = True
        self.assertGreater(peel.peel_views.second(two, sheet, coat), most)      # only one hand is far

    def test_a_grey_hand_beside_the_drawn_one(self):
        hand = (np.abs(self.xx - 100) < 14) & (self.yy > 300) & (self.yy < 360)
        pic = self.pic.copy()
        pic[hand] = (205, 150, 125)
        self.assertEqual(peel.peel_views.stub(pic, hand, self.body, self.ground), 0)
        pic[(np.abs(self.xx - 124) < 7) & (self.yy > 315) & (self.yy < 350)] = (138, 139, 141)
        self.assertGreater(peel.peel_views.stub(pic, hand, self.body, self.ground), peel.peel_views.MOST["stub"])

    def test_bits_of_the_cloth_beside_the_body(self):
        coat = (np.abs(self.xx - 200) < 70) & (self.yy > 80) & (self.yy < 330)
        for colour, told in (((60, 90, 170), True), ((120, 121, 122), False)):
            before, after = self.pic.copy(), self.pic.copy()
            before[coat] = colour
            go = lambda: peel.peel_views.rests(before, after, coat, self.body, self.body, self.body & False, self.ground)
            self.assertEqual(go(), 0 if told else None)              # grey cloth cannot be told from the grey body
            after[(self.xx > 252) & (self.xx < 264) & (self.yy > 200) & (self.yy < 230)] = colour
            self.assertTrue(go() > peel.peel_views.MOST["rests"] if told else go() is None)

    def shirted(self, d):
        """trousers, belt and shirt come off; at 000 the shirt has a tail to the knees that 180 lacks"""
        d = Path(d)
        for a in ("000", "180"):
            peel.save(np.dstack([self.pic, self.body * 255.]), d / f"body_{a}.png")
        f = {"figure": "t", "who": "a figure", "views": {a: str(d / f"v{a}.png") for a in ("000", "180")}, "work": str(d / "w"),
             "layers": [{"id": n, "say": f"the {n}", "parts": {n: n}, "under": "dummy", "bare": n == "shirt"} for n in ("trousers", "belt", "shirt")],
             "body": {a: str(d / f"body_{a}.png") for a in ("000", "180")}}
        (d / "f.json").write_text(json.dumps(f))
        run = peel.Peel(peel.load(d / "f.json"))
        run.log["layers"] = {n: {"views": {}} for n in ("trousers", "belt", "shirt")}
        for n in range(-1, 3):
            for a in ("000", "180"):
                self.drawn(run, n, a, 120 if a == "000" and n in (0, 1) else 0)
        return run

    def drawn(self, run, n, a, tail):
        shirt = (np.abs(self.xx - 200) < 60) & (self.yy > 80) & (self.yy < 300)
        legs = (np.abs(self.xx - 200) < 60) & (self.yy > 290) & (self.yy < 560)
        hang = (np.abs(self.xx - 200) < 13) & (self.yy > 290) & (self.yy < 300 + tail)
        pic, whole, lb = self.pic.copy(), self.body.copy(), {}
        for name, m, colour in (("trousers", legs if n < 0 else None, (110, 80, 50)), ("shirt", shirt | hang if n < 2 else None, (150, 180, 220))):
            if m is not None:
                pic[m & (~self.body | (self.yy < 300) | (name == "trousers"))] = colour
                whole |= m
                lb[name] = m
        run.keep(n, a, pic, {k: (v * 255).astype("uint8") for k, v in {**lb, "figure": whole, "hand": whole & False}.items()})
        if n >= 0:
            run.log["layers"][run.f["layers"][n]["id"]]["views"][a] = {"ok": True, "seed": 1 + run.turn(n, a), "tail": tail}

    def refused(self, run):
        return {k: v.get("refused") for k, v in run.log["layers"].items()}

    def test_the_stage_is_refused_and_only_that_one(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            run.log["layers"]["belt"]["refused"] = ["from an earlier round"]
            self.assertEqual(list(run.agree()), [(0, "000")])
            self.assertEqual(self.refused(run), {"trousers": ["000: something hangs beside the body that 180 does not show"], "belt": None, "shirt": None})
            rows = json.loads((peel.scratch(run.f) / "layers.json").read_text())
            self.assertEqual([bool(r.get("refused")) for r in rows], [True, False, False])

    def test_a_robe_a_little_wider_from_behind_is_no_piece(self):
        """clothes that come out under a cape have not the same outline to the pixel in two drawings"""
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            self.drawn(run, 0, "000", 0)
            self.drawn(run, 1, "000", 0)
            for n in (0, 1):
                lbl = {k: v.copy() for k, v in run.labels(n, "180").items()}
                for k in ("figure", "shirt"):
                    lbl[k][(np.abs(self.xx - 200) < 66) & (self.yy > 80) & (self.yy < 300)] = 255
                run.keep(n, "180", peel.read(run.picture(n, "180")), lbl)
            self.assertEqual(run.agree(), {})

    def test_a_view_left_dressed_on_purpose_is_not_refused(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            run.log["layers"]["trousers"]["views"]["000"] |= {"ok": False, "stays": True}
            before = run.picture(0, "000").read_bytes()
            self.assertEqual(list(run.agree()), [])
            self.assertEqual(run.picture(0, "000").read_bytes(), before)
            self.assertIsNone(self.refused(run)["trousers"])

    def test_what_was_left_on_stays_on_when_the_stage_beneath_is_drawn_again(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            run.leave(1, "000", "the belt is still there")
            run.move_away(0, "000", Path(d) / "aside")
            self.assertFalse(run.picture(1, "000").is_file())
            self.drawn(run, 0, "000", 0)
            with mock.patch.object(run, "draw", side_effect=AssertionError("nothing is to be drawn")), mock.patch.object(run, "labels", side_effect=self.belted(run)):
                run.stage(1, ["000"], 4, 2)
            self.assertTrue(run.log["layers"]["belt"]["views"]["000"]["stays"])
            self.assertEqual(run.picture(1, "000").read_bytes(), run.picture(0, "000").read_bytes())

    def test_a_view_left_dressed_is_tried_again_with_other_words_or_when_it_was_deleted(self):
        for change in ("nothing", "words", "deleted"):
            with self.subTest(change), tempfile.TemporaryDirectory() as d:
                run = self.shirted(d)
                run.leave(1, "000", "the belt is still there")
                run.leave(2, "000", "the belt was in the way")
                if change == "words":
                    run.f["layers"][1]["under"] = "The waistband is seen whole."
                if change == "deleted":
                    __import__("shutil").rmtree(run.at(1))
                run.retry_left()
                self.assertEqual(run.picture(1, "000").is_file(), change == "nothing")
                self.assertEqual("000" in run.log["layers"]["belt"]["left_on"], change == "nothing")
                self.assertEqual("000" in run.log["layers"][peel.stages(run.f)[2]["id"]]["left_on"], change == "nothing")
                self.assertTrue(run.picture(0, "000").is_file())
                self.assertEqual(run.picture(2, "000").is_file(), change == "nothing")      # what was drawn on it goes with it

    def test_a_new_try_draws_with_other_seeds(self):
        """the store gives a finished drawing back when seed and words are the same, and for a piece seen beside the words may well be"""
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            before = run.turn(1, "000"), run.turn(1, "180")
            for k in (1, 2):
                run.leave(1, "000", "the belt is still there")
                __import__("shutil").rmtree(run.at(1))
                run.retry_left()
            self.assertEqual(run.turn(1, "180"), before[1])
            self.assertEqual(len({before[0], run.turn(1, "000"), 10000000}), 3)

    def test_the_body_is_not_laid_in_where_a_garment_lies_under_the_piece(self):
        """under the coat is a shirt of which only the collar was seen: laying the body in would lose it without a word"""
        for said, alone in ((None, False), ("The shirt is seen whole.", False), ("", True), ("Both hands are bare, in the figure's own skin colour, with the same fingers in the same places.", True)):
            with self.subTest(said), tempfile.TemporaryDirectory() as d:
                run = self.shirted(d)
                x = run.f["layers"][0]
                x["bare"] = True
                x.pop("beside", None)
                if said is not None:
                    x["beside"] = said
                run.log["layers"]["trousers"]["views"]["000"] = {"tries": []}
                run.picture(0, "000").unlink()
                self.assertEqual(run.go_on(0, "000", "a face 9"), alone)
                self.assertEqual(run.picture(0, "000").is_file(), alone)

    def test_cloth_that_changed_its_colour_is_refused(self):
        """the collar under the helmet, the cardigan under the coat: drawn anew in another colour than the sheet or the finished front has"""
        shirt = (np.abs(self.xx - 200) < 60) & (self.yy > 80) & (self.yy < 300)
        for strip, colour, told in ((False, (150, 180, 220), None), (False, (150, 60, 50), "180"), (True, (150, 60, 50), "180"), (True, (165, 190, 225), None)):
            with self.subTest(strip=strip, colour=colour), tempfile.TemporaryDirectory() as d:
                run = self.shirted(d)
                if strip:                                            # the sheet shows next to nothing of it from behind: the front tells
                    at = run.at(-1) / "labels/180/shirt.png"
                    peel.save(np.where(self.yy < 82, peel.read(at)[..., 0], 0), at)
                pic = peel.read(run.picture(0, "180"))
                pic[shirt] = colour
                peel.save(pic, run.picture(0, "180"))
                peel.save(shirt * 255, run.at(0) / "changed_180.png")
                bad = run.agree()
                why = [w for w in run.log["layers"]["trousers"].get("refused") or [] if "colour" in w]
                self.assertEqual(why, [f"{told}: shirt has another colour than where it was seen before"] if told else [])
                self.assertEqual((0, "180") in bad and bad[0, "180"] > 1, bool(told))

    def test_what_is_hidden_from_behind_has_its_colour_from_the_front_in_every_drawing(self):
        for told, led in ((None, [True, False]), (["180"], [True, True])):
            with self.subTest(told), tempfile.TemporaryDirectory() as d:
                run, sent = self.shirted(d), []
                if told:
                    run.f["layers"][0]["from_front"] = told

                def art(f, name, steps):
                    sent.extend(steps)
                    raise InterruptedError
                with mock.patch.object(peel, "art", art), mock.patch.object(run, "can_run_on", return_value=False), self.assertRaises(InterruptedError):
                    run.draw(0, ["180"], 0, 2)
                self.assertEqual([str(run.picture(0, "000")) in s.get("references", []) for s in sent], led)
                self.assertEqual(["The second picture shows the same figure from the front" in s["prompt"] for s in sent], led)

    def test_a_side_is_drawn_beside_the_front_alone(self):
        with tempfile.TemporaryDirectory() as d:
            run, sent = self.shirted(d), []
            run.f["views"]["090"] = run.f["views"]["180"]
            self.drawn(run, -1, "090", 0)

            def art(f, name, steps):
                sent.extend(steps)
                raise InterruptedError
            with mock.patch.object(peel, "art", art), mock.patch.object(run, "can_run_on", return_value=False), self.assertRaises(InterruptedError):
                run.draw(0, ["090"], 0, 2)
            self.assertEqual(sent[0]["references"], [str(run.picture(0, "000"))])
            self.assertNotIn("references", sent[1])

    def test_a_garment_that_was_put_on_costs_no_drawing(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            run.f["layers"][0]["without"] = {"000": str(run.picture(0, "000"))}
            marks = {k: v for k, v in run.labels(0, "000").items()}
            with mock.patch.object(peel, "art", side_effect=AssertionError("drawn")), mock.patch.object(peel, "label", lambda f, name, images, what, gone=None: {k: marks for k in images}):
                got = run.draw(0, ["000"], 0, 2)
            self.assertEqual([(k, seed) for k, seed, *_ in got["000"]], [("v000s0", peel.GIVEN)])

    def belted(self, run):
        real = run.labels
        return lambda n, a: real(n, a) | {"belt": (self.body & (self.yy > 280) & (self.yy < 300)).astype("uint8") * 255}

    def test_the_yes_of_the_model_marks_and_does_not_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            for n in range(3):
                peel.save(self.body * 255., run.at(n) / f"removed_{'000'}.png")
            asked = []
            with mock.patch.object(peel, "any_left", lambda b, a, off, say: asked.append(say) or {"the belt": "a dark strip at the waist", "the shirt": None}.get(say, "")):
                run.left_over(2)
                run.left_over(2)                                     # an answered picture is not asked again
            self.assertEqual(sorted(asked), ["the belt", "the shirt", "the shirt", "the trousers"])
            views = run.log["layers"]["belt"]["views"]["000"]
            self.assertEqual(views["open"], [peel.LOOK + "a dark strip at the waist"])
            self.assertNotIn("refused", run.log["layers"]["belt"])

    def test_a_model_without_a_free_place_is_asked_once_and_not_for_each_picture(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.shirted(d)
            for n in range(3):
                for a in ("000", "180"):
                    peel.save(self.body * 255., run.at(n) / f"removed_{a}.png")
            asked = mock.Mock(side_effect=ConnectionError("no place"))
            with mock.patch.object(peel, "any_left", asked):
                run.left_over(2)
            self.assertLessEqual(asked.call_count, 3)                # those that were asked at the same time
            self.assertFalse(any(v.get("asked") for x in run.log["layers"].values() for v in x["views"].values()))


class Bald(unittest.TestCase):
    """hair and beard come off the dummy: skin ends at one line of the grey body and nothing below it changes"""

    def setUp(self):
        self.yy, self.xx = np.mgrid[:480, :320].astype("float32")
        wide = np.interp(self.yy[:, 0], (40, 60, 90, 110, 130, 150, 170, 440), (30, 60, 56, 30, 30, 70, 150, 120))
        self.body = (np.abs(self.xx - 160) < wide[:, None] / 2) & (self.yy >= 40) & (self.yy < 440)
        self.dummy = np.full((480, 320, 3), 190.) * ~self.body[..., None] + np.float32((138, 139, 141)) * self.body[..., None]

    def test_the_collar_line_lies_where_the_neck_is_twice_as_wide(self):
        neck, line = peel.collar(self.body)
        self.assertTrue(105 <= neck <= 132)
        self.assertTrue(144 <= line <= 150, line)
        self.assertIsNone(peel.collar(self.yy > 40))                 # a block without a neck

    def test_the_dummy_has_no_chin_of_its_own_below_the_line(self):
        side = (self.xx > 130) & (self.xx < 190) & (self.yy > 40) | (self.xx > 100) & (self.xx < 190) & (np.abs(self.yy - 150) < 8) | (self.xx > 90) & (self.xx < 190) & (self.yy > 180)
        for m, left in ((side, True), (side[:, ::-1], False)):
            out = peel.throat(m, 148, left)
            out = out if left else out[:, ::-1]
            self.assertFalse(out[148:170, 100:130].any())
            self.assertTrue(out[150, 140] and out[185, 100] and out[146, 110])

    def test_the_grey_neck_becomes_skin_down_to_the_line_and_no_further(self):
        pic = self.dummy.copy()
        head = self.body & (self.yy < 100)
        pic[head] = (205, 150, 125)
        out, where = peel.neck_skin(pic, (self.dummy, self.body), (110, 147), np.float32((65, 18, 19)), head)
        self.assertTrue((out[147:] == pic[147:]).all())
        self.assertTrue(where[135, 160])
        self.assertGreater(out[135, 160, 0] - out[135, 160, 2], 40)
        self.assertGreater(out[146, 160, 0] - out[146, 160, 2], 25)

    def test_the_ground_before_a_drawn_face_never_becomes_neck(self):
        body = self.body | (np.abs(self.xx - 110) < 25) & (self.yy > 60) & (self.yy < 140)      # the body's own face reaches further forward
        pic = np.where(self.body[..., None], self.dummy, 190.)
        head = self.body & (self.yy < 100)
        pic[head] = (205, 150, 125)
        want = np.where(body[..., None], np.float32((138, 139, 141)), self.dummy)
        out, where = peel.neck_skin(pic, (want, body), (110, 147), np.float32((65, 18, 19)), head)
        self.assertTrue(where[135, 160])
        self.assertLess(np.abs(out[62:138, 88:112] - 190).max(), 3)

    def test_above_the_neck_only_the_columns_of_the_neck_stay(self):
        m = peel.only_neck(self.body, 118)
        x = np.flatnonzero(self.body[118])
        self.assertTrue((m[118:] == self.body[118:]).all())
        self.assertFalse(m[:118, :x[0]].any() or m[:118, x[-1] + 1:].any())
        self.assertTrue(m[70, 160])

    def test_a_neck_drawn_grey_again_becomes_skin_without_a_seam(self):
        with tempfile.TemporaryDirectory() as d:
            run, pic, hair = self.run_with(d)
            line = run.line("180")[1]
            wide = (np.abs(self.xx - 160) < 32) & (self.yy > 112) & (self.yy < line)
            drawn = pic.copy()
            drawn[hair & (self.yy < 112)] = (205, 150, 125)
            drawn[wide] = (150, 151, 153)                            # the drawing pulls the dummy up to the jaw, wider than the body
            whole = Path(d) / "whole.png"
            peel.save(drawn, whole)
            x0, y0, side = run.head("180")
            run.big[str(whole)] = str(Path(d) / "big.png")
            peel.save(drawn[y0:y0 + side, x0:x0 + side].repeat(2, 0).repeat(2, 1), Path(run.big[str(whole)]))
            out = peel.read(run.put_back(1, "180", str(whole), run.labels(0, "180"))[0])
            self.assertGreater(np.ptp(out[106:line - 3, 160], axis=-1).min(), 25)      # skin without a grey line from the jaw down
            self.assertLess(np.abs(out[122, 132:138] - 190).max(), 12)                 # beside the body the ground
            self.assertTrue((out[line + 1:, 60:180] == pic[line + 1:, 60:180]).all())

    def run_with(self, d, bearded=False):
        """a figure on its dummy whose hair hangs down on the shoulder; the drawing makes shoulders and hair bare skin"""
        d = Path(d)
        parts = {"hair": "hair"}
        for a in ("000", "180"):
            peel.save(np.dstack([self.dummy, self.body * 255.]), d / f"body_{a}.png")
        x = {"id": "hair", "say": "the hair", "parts": parts, "under": "bald", "kind": "hair"}
        f = {"figure": "t", "who": "a figure", "views": {a: str(d / f"v{a}.png") for a in ("000", "180")}, "work": str(d / "w"),
             "layers": [{"id": "suit", "say": "the suit", "parts": {"suit": "suit"}, "under": "dummy", "bare": True}, x],
             "body": {a: str(d / f"body_{a}.png") for a in ("000", "180")}}
        (d / "f.json").write_text(json.dumps(f))
        run = peel.Peel(peel.load(d / "f.json"))
        hair = (np.abs(self.xx - 160) < 32) & (self.yy > 36) & (self.yy < 80) | (self.xx > 185) & (self.xx < 200) & (self.yy > 60) & (self.yy < 230)
        face = self.body & (self.yy >= 80) & (self.yy < 112)
        pic = self.dummy.copy()
        pic[face], pic[hair] = (205, 150, 125), (60, 45, 35)
        lb = {"figure": self.body | hair, "hair": hair, "face": face, "hand": hair & False}
        for a in ("000", "180"):
            for n in (-1, 0):
                run.keep(n, a, pic, {k: (v * 255).astype("uint8") for k, v in lb.items()})
        return run, pic, hair

    def test_a_drawing_with_bare_shoulders_changes_nothing_below_the_line(self):
        with tempfile.TemporaryDirectory() as d:
            run, pic, hair = self.run_with(d)
            self.assertTrue(run.naked(1))
            self.assertFalse(run.bearded(hair, "180"))               # long hair is no beard
            self.assertTrue(run.bearded((self.yy > 98) & (self.yy < 150) & self.body, "180"))
            line = run.line("180")[1]
            zone = peel.scratch(run.f) / "tries/hair/180_place_0.png"
            step = run.close(1, "180", zone, 0, 1)[0]
            self.assertIn("grey shop dummy stays exactly as it is", step["prompt"])
            start = peel.read(zone.with_name("180_start_0.png"))
            self.assertLess(np.abs(start - self.dummy)[line + 2:, 60:260].max(), 90)      # no hair on the shoulder, only the dummy with its outline
            self.assertLess(np.ptp(start[200, 187:198], axis=-1).max(), 8)
            big = Path(d) / "job/pass.png"
            peel.save(np.full((1024, 1024, 3), (205., 150., 125.)), big)      # all bare skin
            whole = run.back_in(1, "180", str(big), 0)
            fresh = {k: np.full((480, 320), 255 * (k in ("figure", "face")), "uint8") for k in ("figure", "face", "hand", "hair")}
            out, labels = run.put_back(1, "180", whole, fresh)
            new = peel.read(out)
            free = ~peel.near(hair, 6) & (self.yy >= line)
            self.assertTrue((new[free] == pic[free]).all())
            chroma = np.ptp(new[line + 1:], axis=-1)
            self.assertLess(chroma.max(), 12)                        # no skin anywhere below the line
            self.assertFalse((labels["face"][line:] > 0).any())
            large = peel.read(run.big[str(out)])
            x0, y0, side = run.head("180")
            self.assertLess(np.ptp(large[int((line + 3 - y0) * 1024 / side):], axis=-1).max(), 12)

    def test_the_base_has_one_line_in_all_views(self):
        with tempfile.TemporaryDirectory() as d:
            run, pic, hair = self.run_with(d)
            bald = self.dummy.copy()
            bald[self.body & (self.yy < 112)] = (205, 150, 125)
            bald[self.body & (self.yy > 140) & (self.yy < 165) & (np.abs(self.xx - 160) < 12)] = (205, 150, 125)      # an open collar left skin on the chest
            none = self.body & False
            for a in ("000", "180"):
                run.keep(1, a, bald, {k: (v * 255).astype("uint8") for k, v in
                                      {"figure": self.body, "face": self.body & (self.yy >= 60) & (self.yy < 112), "hand": none, "hair": none}.items()})
                for name in ("removed", "changed"):
                    peel.save(hair * 255., run.at(1) / f"{name}_{a}.png")
                peel.save(none * 255., run.at(0) / f"removed_{a}.png")
                peel.save(none * 255., run.at(0) / f"changed_{a}.png")
            run.f["layers"][1]["kind"] = "cloth"                     # a figure whose hair came off before its last garment
            run.base()
            for a in ("000", "180"):
                out, line = peel.read(run.work / f"3-base/base_{a}.png"), run.line(a)[1]
                self.assertLess(np.ptp(out[line + 3:], axis=-1).max(), 14)
                self.assertGreater(np.ptp(out[line - 4, 160]), 25)
                self.assertGreater(np.ptp(out[line - 25:line - 4, 160], axis=-1).min(), 25)

    def test_a_shell_and_a_tail_stay_on_and_stand_in_the_base(self):
        with tempfile.TemporaryDirectory() as d:
            run, pic, hair = self.run_with(d)
            f = json.loads((Path(d) / "f.json").read_text())
            tail = (np.abs(self.xx - 160) < 8) & (self.yy > 250) & (self.yy < 400) | (self.xx > 280) & (self.xx < 292) & (self.yy > 200) & (self.yy < 300)      # one part before the body, one beside it
            f["grown"] = [{"id": "tail", "parts": {"tail": "grey tail"}}]
            (Path(d) / "g.json").write_text(json.dumps(f))
            run = peel.Peel(peel.load(Path(d) / "g.json"))
            self.assertIn("tail", run.f["over"])
            self.assertEqual(peel.words(run.f, 1)["tail"], "grey tail")
            self.assertEqual(peel.words(run.f, 1)["face"], "face")
            f["layers"].append({"id": "horns", "natural": True, "say": "the horns", "parts": {"horns": "horns"}, "under": "the head"})
            (Path(d) / "h.json").write_text(json.dumps(f))
            self.assertIn("horns", peel.load(Path(d) / "h.json")["over"])      # in front of all clothes until its own turn
            worn = {k: (v * 255).astype("uint8") for k, v in {"figure": self.body | tail, "suit": self.body & (self.yy > 120), "tail": tail, "face": tail & False}.items()}
            self.assertFalse((peel.place(worn, run.f["layers"][0], run.f["over"]) & tail).any())      # no drawing works on it
            pic[tail] = 40, 60, 160
            none = self.body & False
            for a in ("000", "180"):
                run.keep(1, a, pic, {k: (v * 255).astype("uint8") for k, v in {"figure": self.body | tail, "tail": tail, "face": self.body & (self.yy >= 60) & (self.yy < 112), "hand": none, "hair": none}.items()})
                for n in (0, 1):
                    for name in ("removed", "changed"):
                        peel.save(none * 255., run.at(n) / f"{name}_{a}.png")
            run.f["layers"][1]["kind"] = "cloth"
            run.base()
            for a in ("000", "180"):
                out, cut = peel.read(run.work / f"3-base/base_{a}.png"), np.asarray(Image.open(run.work / f"3-base/cut_{a}.png"))[..., 3]
                self.assertLess(np.abs(out - (40, 60, 160))[tail].max(), 6)
                self.assertGreater(cut[~peel.near(~tail, 2)].min(), 250)

    def test_under_a_closed_helmet_the_base_is_the_dummy(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_with(d)
            f = json.loads((Path(d) / "f.json").read_text()) | {"keep": {}}
            f["layers"][1] |= {"kind": "hard", "bare": True, "beside": ""}
            (Path(d) / "h.json").write_text(json.dumps(f))
            run = peel.Peel(peel.load(Path(d) / "h.json"))
            none, pic = self.body & False, self.dummy.copy()
            for a in ("000", "180"):
                for n in (-1, 0, 1):
                    run.keep(n, a, pic, {k: (v * 255).astype("uint8") for k, v in {"figure": self.body, "hair": none, "suit": none}.items() if n < 0 or k == "figure"})
                    for name in ("removed", "changed"):
                        n < 0 or peel.save(none * 255., run.at(n) / f"{name}_{a}.png")
            run.base()
            for a in ("000", "180"):
                out = peel.read(run.work / f"3-base/base_{a}.png")
                self.assertLess(np.ptp(out[self.body], axis=-1).max(), 14)      # no skin anywhere, the head neither
                self.assertTrue((run.work / f"3-base/head_{a}.png").is_file() and (run.work / f"3-base/cut_{a}.png").is_file())

    def test_what_is_held_stays_the_same_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            run, pic, hair = self.run_with(d)
            k = run.kept_below(1, "180")
            old = run.labels(0, "180")
            fresh = {p: (np.where(k["figure"], 255, 0) if p == "figure" else np.zeros((480, 320))).astype("uint8") for p in old}
            res, *_ = peel.settle(pic, old, k["want"] + 6, fresh, run.f["layers"][1], run.f["over"], hold=k["low"], neck=k["neck"])
            free = k["low"] & self.body & ~peel.near(hair, 7)
            self.assertTrue((res[free] == pic[free]).all())
            self.assertGreater(np.ptp(res[125, 160]), 25)            # the neck is skin now

    def test_grey_hair_does_not_take_the_grey_neck_along(self):
        with tempfile.TemporaryDirectory() as d:
            run, pic, hair = self.run_with(d)
            k = run.kept_below(1, "180")
            before = pic.copy()
            before[hair] = np.median(pic[k["neck"]], 0) - 6          # hair in the grey of the dummy
            old = run.labels(0, "180")
            fresh = {p: (np.where(k["figure"], 255, 0) if p == "figure" else np.zeros((480, 320))).astype("uint8") for p in old}
            new = k["want"].copy()
            new[hair & ~k["low"]] = (205, 150, 125)
            _, _, off, *_ = peel.settle(before, old, new, fresh, run.f["layers"][1], run.f["over"], hold=k["low"], neck=k["neck"])
            self.assertFalse((off & ~peel.near(hair, 6)).any())

    def test_shine_on_pale_cloth_is_no_hole(self):
        yy, xx = np.mgrid[:300, :300]
        light = lambda v: np.dstack([v, 0 * v, 0 * v])
        tone = np.array([80., 0, 0])
        cloth = 62 + 16 * np.exp(-((xx - 90) / 25.) ** 2)                 # shines softly, almost up to the light of the ground
        shine = nd.binary_opening(cloth > 73, iterations=4)
        self.assertFalse(peel.true_holes(shine, light(cloth), tone).any())
        for at in (220, 90):                                              # beside the shine, and in the middle of it
            gap = (np.abs(yy - 150) < 30) & (np.abs(xx - at) < 20)
            got = peel.true_holes(shine | gap, light(np.where(gap, 80, cloth)), tone)
            self.assertTrue(got[gap].all())
        self.assertFalse(peel.true_holes(shine | gap, light(cloth), tone).any())

    def test_ears_are_no_hair(self):
        pic, off = np.full((200, 200, 3), 190.), np.zeros((200, 200), bool)
        off[40:160, 50:150] = True
        pic[off] = (120, 122, 125)
        pic[90:120, 50:66] = (200, 130, 105)
        skin = peel.lab(np.full((1, 1, 3), (205., 150, 125)))[0, 0]
        got = peel.only_hair(pic, off, skin)
        self.assertFalse(got[92:118, 50:66].any())
        self.assertGreater(got[:, 70:].sum(), .98 * off[:, 70:].sum())
        off[160:180, 80:120], pic[160:180, 80:120] = True, (200, 130, 105)      # a neck with its dark outline, and a loose lock on the other side
        off[180:182, 80:120], pic[180:182, 80:120] = True, (90, 90, 92)
        off[20:40, 100:102], pic[20:40, 100:102] = True, (120, 122, 125)
        got = peel.only_hair(pic, off, skin)
        self.assertFalse(got[164:].any())
        self.assertTrue(got[22:40, 100:102].all())
        pic[off & (np.arange(200) >= 66)] = (150, 95, 70)            # brown hair has nearly the hue of the skin: nothing is guessed
        self.assertTrue((peel.only_hair(pic, off, skin) == off).all())


if __name__ == "__main__":
    unittest.main()
