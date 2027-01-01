"""Rounds and what a lifted thing leaves behind. Small drawn pictures; a stored drawing stands for the model."""
from __future__ import annotations

from pathlib import Path
import re
import sys
import hashlib
import json
import tempfile
import unittest
from functools import partial, reduce
import unittest.mock

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layerset  # noqa: E402
import layer_matte  # noqa: E402
import layer_paint  # noqa: E402
import layer_rounds  # noqa: E402
import layer_shadow  # noqa: E402
import seam_cut  # noqa: E402

H, W = 320, 448
HS, WS = 160, 224


def wall(style, h=H, w=W):
    """Three unlike grounds: bricks, waves of grass, flat paint with bold lines."""
    y, x = np.mgrid[:h, :w]
    noise = np.random.default_rng(3).normal(0, 1, (h, w))
    if style == "brick":
        line = (y % 24 < 3) | ((x + (y // 24 % 2) * 24) % 48 < 3)
        grey = np.where(line, 205, 140 + 14 * ((x // 48 * 7 + y // 24 * 5) % 5)) + 5 * noise
        rgb = np.dstack([grey, grey * .72, grey * .6])
    elif style == "grass":
        grey = 120 + 34 * np.sin(x / 2.6 + 5 * np.sin(y / 17)) + 9 * noise
        rgb = np.dstack([grey * .7, grey, grey * .45])
    else:
        rgb = np.dstack([np.full((h, w), v, float) for v in (236, 226, 200)])
        rgb[(x + y) % 60 < 5] = (40, 44, 60)
        rgb[(x - 2 * y) % 90 < 5] = (190, 60, 50)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def disc(cx, cy, r, h=H, w=W):
    y, x = np.mgrid[:h, :w]
    return (x - cx) ** 2 + (y - cy) ** 2 < r * r


def thing(rgb, mask, colour):
    h, w = rgb.shape[:2]
    y, x = np.mgrid[:h, :w]
    out = rgb.copy()
    out[mask] = np.clip(np.array(colour) + 26 * np.sin(x / 7 + y / 11)[..., None], 0, 255).astype(np.uint8)[mask]
    return out


def shrunk(mask):
    import cv2
    return cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def coloured(crops):
    """A cutout of `scene`: its things are blue or a strong red, its wall is neither."""
    return [((c[..., 2] > c[..., 0]) | (c[..., 0] > 1.6 * c[..., 1])).astype(np.float32) for c in crops]


class Model:
    """Hands out one drawing for each thing that is taken away, and notes what it was asked. A drawing is a picture, None for
    one that fails, or {step: picture}. The tight crop is cut from it as it was asked."""

    def __init__(self, folder, drawings):
        self.folder, self.drawings, self.asked, self.calls = Path(tempfile.mkdtemp(dir=folder)), list(drawings), [], 0

    def __call__(self, steps, seed):
        import layer_fill_shared

        reports, dirs = {}, {}
        given = self.drawings[min(self.calls, len(self.drawings) - 1)]
        self.calls += 1
        for s in steps:
            with Image.open(s["input"]) as im:
                self.asked.append({**s, "view": np.asarray(im.convert("RGB"))})
                size = im.size
            name = re.search(r"(whole|tight)_\d", s["id"]).group(0)
            drawn = given.get(name, given["else"]) if isinstance(given, dict) else given
            dirs[s["id"]] = self.folder / f"{len(self.asked)}"
            dirs[s["id"]].mkdir()
            if drawn is None:
                reports[s["id"]] = {"state": "error", "error": "no card"}
                continue
            if name.startswith("tight"):
                with Image.open(Path(s["input"]).parent / "thing_mask.png") as im:
                    (x0, y0, x1, y1), _ = layer_fill_shared.tight_crop_box(np.asarray(im) > 0, drawn.shape[:2])
                drawn = drawn[y0:y1, x0:x1]
            Image.fromarray(drawn).resize(size, Image.Resampling.LANCZOS).save(dirs[s["id"]] / "pass-01.png")
            reports[s["id"]] = {"state": "ok"}
        return reports, dirs


def scene(scale=1.0):
    """A ball before a box before a wall, its rows and tree, and the picture without the ball and without both."""
    h, w = round(H * scale), round(W * scale)
    ground = wall("brick", h, w)
    y, x = np.mgrid[:h, :w]                             # slanted, or its edges would run along the wall's own joints
    box = (np.abs(x + .3 * y - 330 * scale) < 66 * scale) & (np.abs(y - .3 * x - 140 * scale) < 60 * scale)
    ball = disc(180 * scale, 190 * scale, 52 * scale, h, w)
    second = thing(ground, box, (70, 110, 190))
    first = thing(second, ball, (200, 70, 60))
    rows = [{"name": "wall", "word": "wall", "role": "scene", "mask": ~box & ~ball},
            {"name": "box", "word": "box", "role": "object", "mask": box & ~ball},
            {"name": "ball", "word": "ball", "role": "object", "mask": ball}]
    for r in rows:
        r.update(parent=None, depth=[.1, .2], score=1.0)
    at = [round(v * scale) for v in (180, 150, 230, 240)]
    tree = {"schema": "artpipe.parttree/1", "width": w, "height": h, "questions": [],
            "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
            "orders": [{"front": a, "behind": b, "at": at, "by": "test", "sure": .9}
                       for a, b in (("ball", "box"), ("ball", "wall"), ("box", "wall"))]}
    return first, second, ground, rows, tree, ball, box


class HiddenTest(unittest.TestCase):
    """One thing leaves: every drawing is kept to choose from, and only the thing, its edge and its own shade change."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_draft_base_passes_through_ink_that_the_mark_stops_inside(self):
        mark = disc(110, 78, 46, HS, WS)
        outline = disc(110, 78, 49, HS, WS) & ~mark
        draft = np.full((HS, WS, 3), (237, 224, 206), np.uint8)
        draft[103:109, 150:] = (29, 21, 15)
        source = draft.copy()
        source[mark] = (189, 94, 71)
        source[outline] = (29, 21, 15)
        ink = outline & (np.indices(mark.shape)[0] < 54)
        blocked = np.zeros_like(mark)
        blocked[:, :100] = True
        raw = Path(self.tmp.name) / "raw.png"
        Image.fromarray(draft).save(raw)

        candidate = {"raw_path": raw}
        after, alpha, _ = layer_paint._group_draft(source, candidate, mark, mark, (), [], False, protected=blocked)
        owned = alpha > 0

        self.assertTrue((owned & ink & ~blocked).any())
        self.assertFalse((owned & ink & blocked).any())
        self.assertFalse(owned[105, 153])
        np.testing.assert_array_equal(after[owned & ink], draft[owned & ink])
        np.testing.assert_array_equal(after[~owned], source[~owned])

    def test_bright_rim_is_solved_against_the_draft(self):
        mark = disc(110, 78, 42, HS, WS)
        rim = disc(110, 78, 45, HS, WS) & ~mark
        draft = np.full((HS, WS, 3), (71, 75, 87), np.uint8)
        source = draft.copy()
        source[mark] = (244, 197, 53)
        source[rim] = (212, 164, 62)
        raw = Path(self.tmp.name) / "raw-bright.png"
        Image.fromarray(draft).save(raw)
        extra, backing, valid = layer_paint._draft_rim(source, {"raw_path": raw}, mark, None, None)
        self.assertGreater((extra & rim).sum(), .7 * rim.sum())
        after = np.where((extra | mark)[..., None], backing, source)
        rest = [{"name": "wall", "role": "scene", "mask": ~mark}]
        lifted = layer_rounds.lift(source, after, [{"name": "cover", "mask": mark}], rest,
                                  hole=mark | extra, accepted=mark | extra, witness=(backing, valid, extra))
        np.testing.assert_array_equal(lifted["after"][extra], backing[extra])
        self.assertTrue((lifted["lifted"][0]["rgba"][extra, 3] > 0).all())

    def test_proved_rim_does_not_turn_soft_shadow_under_sole_into_hard_scraps(self):
        import cv2

        h, w = 120, 140
        draft = np.full((h, w, 3), (244, 243, 240), np.uint8)
        source = draft.copy()
        sole = np.zeros((h, w), bool)
        sole[25:70, 40:100] = True
        shadow = np.zeros((h, w), bool)
        shadow[70:78, 38:102] = True
        source[shadow] = (99, 102, 106)   # dark neutral cast shadow under the sole
        source[sole] = (42, 46, 52)       # dark shoe sole
        source = cv2.GaussianBlur(source, (3, 3), 0.7)
        raw = Path(self.tmp.name) / "raw-sole.png"
        Image.fromarray(draft).save(raw)
        extra, backing, valid = layer_paint._draft_rim(source, {"raw_path": raw}, sole, None, None)
        self.assertTrue((extra & shadow).any())  # _draft_rim reaches into the dark shadow below the sole
        after = np.where((extra | sole)[..., None], backing, source)
        rest = [{"name": "floor", "role": "scene", "mask": ~sole}]
        # Cutout sees the sole cleanly (1.0) and only soft haze (0.15) in the shadow below
        cut_full = sole.astype(np.float32)
        cut_full[shadow] = 0.15
        seen = [(np.s_[:, :], cut_full)]
        lifted = layer_rounds.lift(source, after, [{"name": "shoe", "mask": sole}], rest,
                                   hole=sole | extra, accepted=sole | extra, covers=seen,
                                   witness=(backing, valid, extra))
        rgba = lifted["lifted"][0]["rgba"]
        # Shadow pixels >= 2 px below the sole must NOT become hard-edged opaque scraps
        below = np.zeros((h, w), bool)
        below[72:78, 40:100] = True
        self.assertEqual(int((rgba[below, 3] >= 128).sum()), 0,
                         "proved_rim must not turn cutout-rejected cast shadow into hard opaque scraps")
        # The shoe sole itself stays opaque
        self.assertGreater(rgba[30:66, 44:96, 3].min(), 240)

    def test_lift_keeps_unconfirmed_exterior_lobe_and_offers_numbered_place(self):
        import cv2

        h, w = 220, 220
        wall = np.full((h, w, 3), (235, 212, 200), np.uint8)
        pipe = np.zeros((h, w), bool)
        pipe[110:200, 70:115] = True
        patch = np.zeros((h, w), bool)
        patch[45:110, 45:88] = True
        source = wall.copy()
        soft_w = cv2.GaussianBlur(patch.astype(np.float32), (9, 9), 2.5)[..., None]
        source = np.clip(np.rint(source * (1 - soft_w) + np.array([180, 157, 117]) * soft_w), 0, 255).astype(np.uint8)
        source[pipe] = (120, 96, 70)
        mask = pipe | patch
        cov = pipe.astype(np.float32)
        cov[patch] = 0.22
        cov[patch & (np.indices((h, w))[1] < 55)] = 0.0
        rest = [{"name": "wall", "role": "scene", "mask": ~mask}]
        lifted = layer_rounds.lift(source, wall, [{"name": "riser", "mask": mask}], rest,
                                   hole=mask, accepted=mask, covers=[(np.s_[:, :], cov)])
        rgba = lifted["lifted"][0]["rgba"]
        # Piece stays intact on the lifted layer (not stripped without rear-plate match)
        self.assertGreater((rgba[patch, 3] >= 128).mean(), 0.85,
                           "unconfirmed exterior lobe must stay on the thing rather than being stripped")
        # Caller gets it as a numbered may_open place
        offers = [f for name, f in lifted["faults"] if name == "riser" and f.get("check") == "may_open"]
        self.assertTrue(offers, "unconfirmed exterior lobe must be offered to caller as may_open")
        self.assertTrue(any(p.get("id") == "P1" and p.get("pixels", 0) >= 100 for p in offers[0]["places"]))

    def test_cut_losses_uses_the_whole_source_cutout(self):
        import layer_leftovers

        draft = np.full((HS, WS, 3), 210, np.uint8)
        source = draft.copy()
        complete = disc(110, 78, 14, HS, WS)
        source[complete] = (42, 111, 150)
        y, x = np.indices(complete.shape)
        piece = complete & (x >= 105)
        valid = np.ones_like(complete)
        clear = np.zeros_like(complete)
        cut = lambda crops: [(crop[..., 0] == 42).astype(np.float32) for crop in crops]
        found = layer_leftovers.cut_losses(source, draft, [piece], valid, clear, cut)
        self.assertEqual(len(found), 1)
        np.testing.assert_array_equal(found[0], complete)
        self.assertFalse(layer_leftovers.cut_losses(source, draft, [piece], valid, complete & (y < 78), cut))

    def given(self, style="brick", h=HS, w=WS, **more):
        s = h / H
        ground, gone = wall(style, h, w), disc(220 * s, 160 * s, 62 * s, h, w)
        return ground, gone, thing(ground, gone, (200, 60, 160)), [
            {"id": "ball_1", "name": "ball", "mask": gone, "belongs": ["its cast shadow"], "behind": "the brick wall", **more}]

    def test_what_a_net_uncovered_of_the_jar_leaves_with_the_jar(self):
        ground = np.full((HS, WS, 3), (226, 218, 198), np.uint8)
        jar = disc(100, 75, 45, HS, WS)
        y, x = np.mgrid[:HS, :WS]
        net = (y > 55) & (y < 100) & (np.abs(x - 100) < 48) & ((x % 20 < 7) | (y % 22 < 7))
        second = thing(ground, jar, (30, 60, 150))
        first = thing(second, net, (240, 232, 214))
        things = [{"id": "net", "name": "rope net", "mask": net, "belongs": (), "behind": None, "take": None, "over": ["jar"]},
                  {"id": "jar", "name": "blue jar", "mask": jar & ~net, "belongs": (), "behind": None, "take": None}]
        out, _ = layer_paint.hidden(first, things, runner=Model(self.tmp.name, [second, ground]))
        self.assertLess(int((np.abs(out.astype(int) - ground).max(axis=2) > 24)[shrunk(jar)].sum()), 20)

    def test_the_callers_words_reach_every_thing_of_a_round(self):
        first, second, ground, rows, _, ball, box = scene()
        things = [{"id": k, "name": k, "mask": m, "belongs": (), "behind": None, "take": None} for k, m in (("ball", ball), ("box", box & ~ball))]
        model = Model(self.tmp.name, [second, ground])
        layer_paint.hidden(first, things, runner=model, again={k: {"say": f"bare bricks past the {k}", "seed": n} for k, n in (("ball", 501), ("box", 902))})
        for k, n in (("ball", 501), ("box", 902)):
            told = [s for s in model.asked if f"bare bricks past the {k}" in str(s.get("prompt"))]
            self.assertTrue(told, k)
            self.assertTrue(all(n <= s["seed"] < n + 100 for s in told), k)

    def test_the_callers_words_reach_a_model_that_is_driven_by_a_graph(self):
        import layer_fill_shared as shared
        folder = Path(self.tmp.name)
        Image.new("RGB", (64, 64)).save(folder / "in.png")
        step = shared._build_edit_step("whole_1", folder / "in.png", "Remove the ball.", 5, "flux3-klein", folder, width=64, height=64)
        text = lambda one: [n["inputs"]["text"] for n in json.loads(Path(one["graph"]).read_text()).values() if n["class_type"] == "CLIPTextEncode" and n["inputs"]["text"]]  # noqa: E731
        self.assertEqual(text(shared.resaid(step, "bare bricks go on")), ["bare bricks go on"])
        self.assertEqual(text(step), ["Remove the ball."])

    def test_painted_shadow_of_another_colour_goes_and_a_taken_thing_does_not(self):
        ground = np.full((H, W, 3), (181, 108, 69), np.uint8)
        ground[::24] = (150, 80, 50)
        gone, shadow, other = disc(220, 160, 40), disc(262, 196, 34), disc(120, 180, 36)
        shadow &= ~gone
        picture = ground.copy()
        picture[shadow] = picture[shadow] * (.66, .56, .84)            # purple on brown
        drawing = ground.astype(np.int16)
        drawing[7::24] -= 30                                          # its lines come anew elsewhere
        picture[other] = np.random.default_rng(1).integers(20, 90, (H, W, 3), np.uint8)[other]
        picture[gone] = (60, 90, 160)
        drawings = [drawing.clip(0, 255).astype(np.uint8), ground]
        lit = lambda ones: [layer_shadow.by_difference(picture, d, gone)[0] for d in ones]  # noqa: E731
        found, doubt = layer_paint.thrown(lit(drawings), gone, [other])
        self.assertGreater((found & shadow).sum() / shadow.sum(), .9)
        self.assertLess((found & ~layer_paint.grown(shadow | gone, 6 / W)).sum(), 20)
        self.assertFalse((found & other).any() or doubt.any())
        # What touches another thing too may be its shade: it stays, and is named.
        found, doubt = layer_paint.thrown(lit(drawings), gone, [other, disc(310, 196, 16)])
        self.assertFalse(found.any())
        self.assertGreater((doubt & shadow).sum() / shadow.sum(), .9)
        # What one of two drawings alone lit is no shade.
        self.assertFalse(np.any(layer_paint.thrown(lit([ground, picture]), gone, [other])))

    def test_only_the_thing_changes_on_unlike_grounds(self):
        for style in ("brick", "grass", "lines"):
            ground, gone, before, things = self.given(style)
            model = Model(self.tmp.name, [ground])
            out, rec = layer_paint.hidden(before, things, runner=model)
            with self.subTest(style):
                self.assertEqual(rec["edits"], 4)
                self.assertIn("the brick wall", model.asked[0]["prompt"])
                self.assertIn("the ball and its shadow", model.asked[0]["prompt"])
                np.testing.assert_array_equal(out[rec["made"] == 0], before[rec["made"] == 0])
                self.assertFalse((rec["made"] > 0)[~layer_paint.grown(gone, .03)].any())
                self.assertLess(np.abs(out[gone].astype(int) - ground[gone]).mean(), 10)

    def test_a_cover_leaves_before_the_larger_thing_it_hides(self):
        first, second, ground, _, _, ball, box = scene(0.5)
        things = [{"id": "box", "name": "box", "mask": box & ~ball, "belongs": ["its cast shadow"], "behind": "the wall"},
                  {"id": "ball", "name": "ball", "mask": ball, "belongs": ["its cast shadow"], "behind": "the box", "over": ["box"]}]
        model = Model(self.tmp.name, [second, ground])
        out, rec = layer_paint.hidden(first, things, runner=model)
        self.assertEqual([t["thing"] for t in rec["tries"]][:1], ["ball"])
        self.assertIn("ball", model.asked[0]["prompt"])
        np.testing.assert_array_less(np.abs(out[ball | box].astype(int) - ground[ball | box]).mean(), 10)
        turns = [{"id": n, "of": [k]} for k, n in enumerate("abc")]
        order = lambda over: "".join(t["id"] for t in layer_paint._front_first(turns, [{**t, "over": over.get(t["id"])} for t in turns]))  # noqa: E731
        self.assertEqual([order({}), order({"c": ["a"]}), order({"b": ["a"], "c": ["b"]}), order({"a": ["b"], "b": ["a"]})], ["abc", "bca", "cba", "cab"])

    def test_the_neighbours_with_their_shades_and_a_rope_stay_and_the_own_shade_goes(self):
        y, x = np.mgrid[:HS, :WS]
        card = lambda k: (np.abs(x - 45 - 65 * k) < 20) & (np.abs(y - 75) < 31)  # noqa: E731
        for style in ("brick", "grass", "lines"):
            ground, cards = wall(style, HS, WS), [card(k) for k in range(3)]
            shades = [np.roll(c, (8, 8), (0, 1)) & ~np.any(cards, axis=0) for c in cards]
            rope = (np.abs(y - 30 - .04 * x) < 2) & ~np.any(cards, axis=0)
            before = ground.copy()
            before[np.any(shades, axis=0)] = (ground[np.any(shades, axis=0)] * .55).astype(np.uint8)
            before[rope] = (60, 40, 30)
            for c, colour in zip(cards, ((200, 60, 60), (60, 90, 200), (70, 160, 80))):
                before = thing(before, c, colour)
            things = [{"id": "card", "name": "poster", "mask": cards[2], "belongs": [], "behind": "the wall"}]
            out, rec = layer_paint.hidden(before, things, cards[:2], runner=Model(self.tmp.name, [ground]))     # the model takes them all
            with self.subTest(style):
                far = ~layer_paint.grown(cards[2] | shades[2], .012)
                np.testing.assert_array_equal(out[far], before[far])
                for stays in (cards[0], cards[1], shades[0] & far, shades[1] & far, rope & far):
                    np.testing.assert_array_equal(out[stays], before[stays])
                core = shades[2] & ~layer_paint.grown(~shades[2], .008)
                self.assertGreater(rec["went"][core].mean(), .8)
                self.assertLess(np.abs(out[core].astype(int) - ground[core]).mean(), 14)
                self.assertFalse(rec["went"][shades[0] | shades[1]].any())

    def test_no_drawing_is_held_back_and_the_callers_choice_stands(self):
        ground, gone, before, things = self.given("grass")
        paler, mark, seen = np.clip(ground.astype(int) + 14, 0, 255).astype(np.uint8), disc(110, 80, 11, HS, WS), {}
        first = np.where(mark[..., None], paler, ground)
        drawings = {"whole_1": first, "whole_2": before, "tight_1": np.roll(ground, 5, 1), "else": ground}    # one leaves the thing, one is shifted
        run = lambda **choice: layer_paint.hidden(before, [{**things[0], **choice}], runner=Model(self.tmp.name, [drawings]),  # noqa: E731
                                                  kept=lambda *a: seen.update({a[:2]: a[2]}) or f"{a[1]}.png")
        out, rec = run()
        self.assertEqual(sorted(seen), [("ball_1", n) for n in ("tight_1", "tight_2", "whole_1", "whole_2")])
        self.assertEqual(rec["open"][0]["check"], "unseen")
        self.assertIn("tight_2.png", rec["open"][0]["say"])
        for take in ("tight_2", "whole_2", "tight_1", "whole_1"):
            out, rec = run(take=take)
            self.assertEqual(([t["drawing"] for t in rec["tries"] if t["taken"]], [o for o in rec["open"] if o["check"] == "unseen"]), ([take], []))
            np.testing.assert_array_equal(out, seen["ball_1", take])
        self.assertGreater(out[mark].mean() - ground[mark].mean(), 8)

    def test_a_choice_that_is_not_there_is_named(self):
        ground, gone, before, things = self.given(take="tight_2_own")
        _, rec = layer_paint.hidden(before, things, runner=Model(self.tmp.name, [ground]))
        self.assertEqual(len([t for t in rec["tries"] if t.get("taken")]), 1)
        self.assertIn("tight_2_own", str(rec["open"]))

    def test_picks_work_for_groups_of_small_things(self):
        import json
        from unittest import mock
        import layer_discover
        import layer_fill_model
        import layer_steps

        ground = wall("grass", HS, WS)
        cup, can = disc(60, 80, 9, HS, WS), disc(150, 60, 8, HS, WS)
        before = thing(thing(ground, cup, (200, 60, 60)), can, (60, 80, 200))
        paler = np.where((cup | can)[..., None], np.clip(ground.astype(int) + 28, 0, 255), ground).astype(np.uint8)
        drawings = {"whole_1": ground, "tight_1": paler, "else": ground}
        rows = [{"name": "wall", "word": "wall", "role": "scene", "mask": ~cup & ~can},
                {"name": "cup", "word": "cup", "role": "object", "mask": cup},
                {"name": "can", "word": "can", "role": "object", "mask": can}]
        for r in rows:
            r.update(parent=None, depth=[.1, .2], score=1.0)
        tree = {"schema": "artpipe.parttree/1", "width": WS, "height": HS, "questions": [], "orders": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows]}
        _, first_tree = layer_rounds.run(before, rows, tree, runner=Model(self.tmp.name, [drawings]))
        self.assertTrue(any("`picks` for small_things_1" in o["say"] for p in first_tree["parts"] for o in p.get("open", ())))
        layers, picked_tree = layer_rounds.run(before, rows, tree, runner=Model(self.tmp.name, [drawings]),
                                               picks={1: {"small_things_1": "tight_1"}})
        self.assertEqual([t["drawing"] for t in picked_tree["rounds"][0]["tries"] if t.get("taken")], ["tight_1"])
        self.assertEqual([o for p in picked_tree["parts"] for o in p.get("open", ()) if o["check"] == "unseen"], [])
        self.assertGreater(layers.get("wall").rgba[..., :3][cup].mean() - ground[cup].mean(), 12)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "found").mkdir()
            Image.fromarray(before).save(root / "in.png")
            layer_discover.save_elements([{**r, "kind": "scene", "role": "element", "mask": r["mask"].astype(np.float32)} for r in rows],
                                         root / "found", size=(WS, HS), source="in.png")
            (root / "found/tree.json").write_text(json.dumps(tree))
            step = {"id": "p", "kind": "layerise", "input": "in.png", "tree": "found/tree.json", "look": False,
                    "formats": ["png"], "picks": [{"round": 1, "thing": "small_things_1", "take": "tight_1"}]}
            with mock.patch.object(layer_fill_model, "render_runner", return_value=Model(self.tmp.name, [drawings])), \
                    mock.patch("layer_depth.estimate", side_effect=lambda files, **_: [np.zeros((HS, WS), np.float32) for _ in files]), \
                    mock.patch("layer_discover.look_for_all", side_effect=lambda asks: [[] for _ in asks]):
                layer_steps.run_layerise(step, root / "out", lambda p: root / p, render=object())
            rep = json.loads((root / "out/report.json").read_text())
            self.assertFalse(any("small_things_1" in w and "changed nothing" in w for w in rep["warnings"]), rep["warnings"])

    def test_small_things_leave_together_and_without_a_model_the_place_is_named(self):
        ground = wall("grass", HS, WS)
        one, two = disc(60, 80, 9, HS, WS), disc(150, 60, 8, HS, WS)
        before = thing(thing(ground, one, (200, 60, 60)), two, (60, 80, 200))
        things = [{"id": n, "name": n, "mask": m, "belongs": [], "behind": "the grass"} for n, m in (("cup", one), ("can", two))]
        model = Model(self.tmp.name, [ground])
        out, rec = layer_paint.hidden(before, things, runner=model)
        self.assertEqual((model.calls, rec["edits"]), (1, 2))
        self.assertRegex(model.asked[0]["prompt"], "cup and the can")
        self.assertLess(np.abs(out[one | two].astype(int) - ground[one | two]).mean(), 14)
        for runner in (None, Model(self.tmp.name, [None])):
            out, rec = layer_paint.hidden(before, things, runner=runner)
            self.assertEqual([o["check"] for o in rec["open"]], ["smear"])
            self.assertIn("not painted", rec["open"][0]["say"])
            np.testing.assert_array_equal(out[rec["made"] == 0], before[rec["made"] == 0])

    def test_what_a_person_wears_is_asked_for_apart_from_the_rooms_things(self):
        ground, spots = wall("grass", HS, WS), {"cap": disc(60, 80, 9, HS, WS), "lamp": disc(150, 30, 8, HS, WS), "cup": disc(165, 45, 8, HS, WS)}
        parts = [{"name": "man", "role": "character", "parent": None}, *({"name": n, "role": "item", "parent": "man" if n == "cap" else None} for n in spots)]
        things = layer_rounds._told(list(spots), list(spots.values()), [], {"parts": parts, "orders": []}, [0, 0, WS, HS])
        before = reduce(lambda p, m: thing(p, m, (200, 60, 60)), spots.values(), ground)
        model = Model(self.tmp.name, [ground])
        layer_paint.hidden(before, things, runner=model)
        asked = [q["prompt"] for q in model.asked]
        self.assertTrue(any("cap" in q for q in asked) and any("lamp" in q and "cup" in q for q in asked))
        self.assertFalse(any("cap" in q and "lamp" in q for q in asked))

    def test_a_small_thing_on_another_one_has_drawings_of_its_own(self):
        ground = wall("grass", HS, WS)
        one, two = disc(60, 80, 9, HS, WS), disc(150, 60, 8, HS, WS)
        before = thing(thing(ground, one, (200, 60, 60)), two, (60, 80, 200))
        things = [{"id": n, "name": n, "mask": m, "belongs": [], "behind": "the grass", "alone": n == "badge"} for n, m in (("badge", one), ("can", two))]
        model = Model(self.tmp.name, [ground])
        _, rec = layer_paint.hidden(before, things, runner=model)
        self.assertEqual(rec["edits"], 4 + 2)
        self.assertFalse([a for a in model.asked if "badge" in a["prompt"] and "can " in a["prompt"]])
        self.assertEqual({t.get("group") or t["thing"] for t in rec["tries"]}, {"badge", "can"})

    def test_many_small_things_leave_in_near_groups(self):
        things = [{"id": f"n{k}", "mask": disc(30 + 40 * (k % 10), 60 + 90 * (k // 10), 8)} for k in range(30)]
        got = layer_paint.grouped(things)
        self.assertEqual(([len(g) for g in got], sorted(t["id"] for g in got for t in g)), ([6] * 5, sorted(t["id"] for t in things)))
        for g in got:
            y, x = np.nonzero(np.any([t["mask"] for t in g], axis=0))
            self.assertLess(np.ptp(x) * np.ptp(y), .35 * H * W)
        self.assertEqual(len(layer_paint.grouped(things * 3)), layer_paint.GROUPS)
        self.assertEqual(layer_paint.grouped([]), [])

    def test_shade_on_a_found_thing_goes_and_a_neighbour_the_drawing_took_stays(self):
        ground, y = wall("lines"), np.mgrid[:H, :W][0]
        x = np.mgrid[:H, :W][1]
        lawn = y > 170
        ground[lawn] = (155, 180, 90)
        crate, other = (abs(x - 150) < 40) & (abs(y - 190) < 40), (abs(x - 260) < 30) & (abs(y - 200) < 30)
        shade = (x >= 190) & (x < 228) & (y > 205) & (y < 228)
        before = ground.copy()
        before[shade] = (74, 122, 44)                   # a drawn shadow has a colour of its own
        before = thing(thing(before, crate, (120, 80, 50)), other, (110, 70, 45))
        things = [{"id": "crate", "name": "crate", "mask": crate, "belongs": [], "behind": "the lawn"}]
        out, rec = layer_paint.hidden(before, things, [lawn & ~crate & ~other, other], runner=Model(self.tmp.name, [ground]))
        self.assertFalse(rec["went"][shade].any())        # between two things nobody can tell whose it is: it stays and is named
        x0, y0, x1, y1 = next(o for o in rec["open"] if o["check"] == "shade")["at"]
        self.assertGreater(shade[y0:y1, x0:x1].sum(), .9 * shade.sum())
        _, told = layer_paint.hidden(before, [{**things[0], "falls": shade}], [lawn & ~crate & ~other, other], runner=Model(self.tmp.name, [ground]))
        self.assertGreater(told["went"][shade].mean(), .9)
        self.assertNotIn("shade", [o["check"] for o in told["open"]])
        stays = lambda **more: layer_paint.hidden(before, things, [lawn & ~crate & ~other, other], runner=Model(self.tmp.name, [ground]), **more)[1]  # noqa: E731
        waits = stays(ask=True)["waiting"][0]["shade"]
        self.assertGreater(shade[waits[0]["at"][1]:waits[0]["at"][3], waits[0]["at"][0]:waits[0]["at"][2]].sum(), .9 * shade.sum())
        for at in (None, waits[0]["at"]):               # named with the drawing, for all of it or for a box
            for owner, goes in (("crate", True), ("other", False), ("lawn", False)):
                rec = stays(shades={"crate": [(at, owner)]})
                self.assertEqual(rec["went"][shade].mean() > .9, goes, owner)
                self.assertNotIn("shade", [o["check"] for o in rec["open"]], owner)
                self.assertEqual([n for n, m in rec["told_shade"] if (m & shade).sum() > .9 * shade.sum()], [owner])
        away = stays(shades={"crate": [([0, 0, 20, 20], "crate")]})                      # another place: the question stands
        self.assertIn("shade", [o["check"] for o in away["open"]])
        np.testing.assert_array_equal(out[other & ~layer_paint.grown(crate, .02)], before[other & ~layer_paint.grown(crate, .02)])

    def test_a_dark_pillar_the_drawing_took_is_no_shade(self):
        y, x = np.mgrid[:HS, :WS]
        ground = np.full((HS, WS, 3), (150, 190, 215), np.uint8)
        pillar, crate = (abs(x - 100) < 14) & (y < 125), (abs(x - 132) < 17) & (abs(y - 108) < 17)
        before = ground.copy()
        before[pillar] = (84, 104, 108)
        before[pillar & ((y % 25 < 3) | (abs(x - 100) > 11))] = (24, 26, 34)
        before = thing(before, crate, (130, 90, 50))
        things = [{"id": "crate", "name": "crate", "mask": crate, "belongs": [], "behind": "the sky"}]
        stays = pillar & ~crate & ~layer_paint.grown(crate, .012)
        for stay in ([pillar & ~crate], []):            # also where nobody knows of the pillar
            out, rec = layer_paint.hidden(before, things, runner=Model(self.tmp.name, [ground]), stay=stay)
            with self.subTest(known=bool(stay)):
                np.testing.assert_array_equal(out[stays], before[stays])

    def test_each_step_is_drawn_on_the_accepted_picture_and_the_ground_is_the_last_one(self):
        first, second, ground, rows, tree, ball, box = scene(0.5)
        model = Model(self.tmp.name, [second, ground])
        with unittest.mock.patch.object(layer_rounds, "lift", side_effect=layer_rounds.lift) as lift:
            layers, told = layer_rounds.run(first, rows, tree, runner=model)
        self.assertEqual([r["lifted"] for r in told["rounds"]], [["ball"], ["box"]])
        begun = [call.args[0] for call in lift.call_args_list]
        whole = [q for q in model.asked if "whole" in q["id"]]
        for q, now in ((whole[0], begun[0]), (whole[-1], begun[1])):
            seen = np.asarray(Image.fromarray(now).resize(Image.fromarray(q["view"]).size, Image.LANCZOS)).astype(int)
            self.assertLess(np.abs(seen - q["view"]).mean(), 2)
        self.assertGreater(np.abs(begun[1].astype(int) - first)[ball].mean(), 20)       # the ball is gone from it
        self.assertRegex(whole[-1]["prompt"], "The same place, empty: only the .*wall.*no box, no shadow")
        accepted = lift.call_args_list[-1].args[1]
        np.testing.assert_array_equal(layers.get("wall").rgba[..., :3], accepted)       # one picture, whole
        self.assertLess(np.abs(accepted.astype(int) - ground)[ball | box].mean(), 14)
        np.testing.assert_allclose(layers.composite()[..., :3], first, atol=1)

    def test_a_thing_that_stays_is_the_sources_to_the_pixel_where_it_touches_or_covers(self):
        ground, gone = wall("brick", HS, WS), disc(100, 80, 30, HS, WS)
        for name, stays in (("beside", disc(160, 80, 35, HS, WS) & ~gone), ("before it", disc(100, 80, 14, HS, WS))):
            leaves = gone & ~stays
            now = thing(thing(ground, leaves, (200, 60, 60)), stays, (40, 90, 200))
            drawn = thing(ground, stays, (70, 140, 90))   # it changed what stays, and moved its edge
            drawn[ndimage.binary_dilation(leaves, iterations=4) & stays] = (150, 140, 126)
            ask = [{"id": "ball", "name": "ball", "mask": leaves, "belongs": (), "behind": "the wall", "take": None}]
            for given in ({"hold": stays}, {"hold": stays, "stay": [stays]}):
                with self.subTest(name, stay="stay" in given):
                    out, rec = layer_paint.hidden(now, ask, runner=Model(self.tmp.name, [drawn]), **given)
                    np.testing.assert_array_equal(out[stays], now[stays])
                    self.assertFalse((rec["with_it"] & stays).any())
                    self.assertGreater(np.abs(out.astype(int) - now)[leaves].mean(), 20)

    def test_the_edge_and_contact_shade_of_a_thing_leave_the_table_it_stands_on(self):
        ground, gone, table = wall("brick", HS, WS), disc(100, 80, 30, HS, WS), np.zeros((HS, WS), bool)
        table[75:] = True                              # it stays, and is what the thing stands on
        near = ndimage.distance_transform_edt(~gone)
        now = thing(ground, gone, (200, 60, 60)).astype(np.float32)
        now[(near > 0) & (near <= 2)] *= .5
        now[(near > 0) & (near <= 2)] += np.array([100, 30, 30])
        now[(near > 2) & (near <= 4)] *= .6
        ask = [{"id": "ball", "name": "ball", "mask": gone, "belongs": (), "behind": "the wall", "take": None}]
        out, _ = layer_paint.hidden(now.astype(np.uint8), ask, runner=Model(self.tmp.name, [ground]), hold=table, stay=[table])
        ring = (near > 0) & (near <= 1.5) & table
        self.assertLess(np.abs(out.astype(int) - ground)[ring].mean(), 8)

    def test_a_wall_that_drifts_all_over_stays_the_sources_beside_a_thing(self):
        y, x = np.mgrid[:HS, :WS]
        ground, gone = np.dstack([150 + x // 10, 140 + y // 10, 126 + 0 * x]).astype(np.uint8), disc(100, 80, 30, HS, WS)
        now = thing(ground, gone, (200, 60, 160))
        cut = (np.abs(y - 80) < 3) & (x > 131) & (x < 165)     # a shadow line that runs into the thing and that nobody named
        now[cut] -= 40
        for drift in (0, 5, 12):
            with self.subTest(drift=drift):
                drawn = np.clip(ground.astype(int) + drift, 0, 255).astype(np.uint8)
                out, _ = layer_paint.hidden(now, [{"id": "ball", "name": "ball", "mask": gone, "belongs": (), "behind": "the wall", "take": None}],
                                            runner=Model(self.tmp.name, [drawn]), hold=np.zeros((HS, WS), bool))
                far = ~layer_paint.grown(gone | cut, .03)
                np.testing.assert_array_equal(out[far], now[far])
                self.assertLess(np.abs(np.diff(out[50, 50:140].astype(int), axis=0)).max(), 8)

    def test_after_a_failed_drawing_the_next_thing_starts_without_the_first(self):
        ground = wall("brick", HS, WS)
        first, second = disc(85, 80, 21, HS, WS), disc(128, 80, 20, HS, WS)
        now = thing(thing(ground, first, (210, 40, 40)), second, (40, 90, 200))
        ask = [{"id": n, "name": n, "mask": m, "belongs": (), "behind": "the wall", "take": None} for n, m in (("red", first), ("blue", second))]
        import layer_fill_shared
        real, asked = layer_fill_shared.fill_behind, []

        def fails_once(source, thing_mask, name, **kw):
            asked.append(np.asarray(source).copy())
            if len(asked) == 1:
                raise RuntimeError("no card")
            return real(source, thing_mask, name, **kw)
        with unittest.mock.patch.object(layer_fill_shared, "fill_behind", side_effect=fails_once):
            layer_paint.hidden(now, ask, runner=Model(self.tmp.name, [ground]), hold=np.zeros((HS, WS), bool))
        self.assertGreater(np.abs(asked[1].astype(int) - now)[first].mean(), 20)

    def test_what_leaves_in_one_step_is_drawn_on_the_picture_the_step_began_with(self):
        ground = wall("brick", HS, WS)
        for far, left in ((disc(200, 30, 20, HS, WS), True), (disc(128, 80, 20, HS, WS), False)):       # beside the first thing: drawn where that is gone
            first, second = disc(85, 80, 21, HS, WS), far
            now = thing(thing(ground, first, (210, 40, 40)), second, (40, 90, 200))
            model = Model(self.tmp.name, [thing(ground, second, (40, 90, 200)), ground])
            ask = [{"id": n, "name": n, "mask": m, "belongs": (), "behind": "the wall", "take": None} for n, m in (("red", first), ("blue", second))]
            out, _ = layer_paint.hidden(now, ask, runner=model)
            seen = [np.asarray(Image.fromarray(q["view"]).resize((WS, HS))).astype(int) for q in model.asked if "whole" in q["id"]][-1]
            self.assertEqual(np.abs(seen - now)[first].mean() < 6, left)
            self.assertLess(np.abs(out.astype(int) - ground)[first | second].mean(), 14)

    def test_with_what_stays_told_the_ground_meets_the_drawing_without_a_step_and_a_thing_that_stays_is_the_sources(self):
        ground, gone = np.full((HS, WS, 3), (150, 140, 126), np.uint8), disc(100, 80, 30, HS, WS)
        stays = disc(165, 80, 20, HS, WS)
        room = thing(ground, stays, (40, 90, 200))
        shade, apart = disc(75, 102, 18, HS, WS) & ~gone, disc(30, 130, 14, HS, WS)      # its shade, which the finder did not tell; another one that lies apart
        room[shade | apart] -= 30
        now = thing(room, gone, (200, 60, 160))
        drawn = np.clip(thing(ground, stays, (60, 110, 180)).astype(int) + (12, 10, 6), 0, 255).astype(np.uint8)       # another tone all over
        ask = [{"id": "ball", "name": "ball", "mask": gone, "belongs": (), "behind": "the wall", "take": None}]
        out, _ = layer_paint.hidden(now, ask, runner=Model(self.tmp.name, [drawn]), hold=stays)
        np.testing.assert_array_equal(out[stays], now[stays])
        np.testing.assert_array_equal(out[apart], now[apart])
        self.assertLess(np.abs(out.astype(int) - ground)[shade].max(axis=1).mean(), 4)
        alone, _ = layer_paint.hidden(now, ask, runner=Model(self.tmp.name, [drawn]))
        np.testing.assert_array_equal(alone[apart], now[apart])
        ring = layer_paint.grown(gone, .06) & ~layer_paint.grown(stays, .02)
        self.assertLess(np.abs(out.astype(int) - ground)[ring].max(axis=1).mean(), 4)
        self.assertLess(np.abs(np.diff(out[80, 50:140].astype(int), axis=0)).max(), 5)      # no outline of the ball is left

    def test_the_empty_place_is_told_from_far_to_near_with_what_is_measured(self):
        y, x = np.mgrid[:H, :W]
        hill = (x < W // 2) & (y > H // 4)
        sky, cliff, sand = y < H // 3, (y >= H // 3) & (y < H // 2), y >= H // 2
        parts = {n: {"name": n, "word": n, "role": "scene", "parent": None} for n in ("sky", "cliff", "sand")}
        rest = [{"name": n, "role": "scene", "mask": m & ~hill, "depth": [d, d]} for n, m, d in (("sand", sand, .5), ("sky", sky, 0), ("cliff", cliff, .2))]
        picture = np.where(cliff[..., None], 30, 180).astype(np.uint8) * np.ones(3, np.uint8)
        left = layer_rounds._stays(hill, rest, picture, parts, False)[0]
        self.assertEqual(left, ["the sky", "the dark cliff running across the whole width of the picture", "the sand running across the whole width of the picture"])
        wood = np.where(cliff[..., None], np.array([115, 55, 15]), 180).astype(np.uint8)     # brown in the shade: called dark, the model paints it black
        self.assertTrue(layer_rounds._stays(hill, rest, wood, parts, False)[0][1].startswith("the cliff "))
        rough = np.where(hill[..., None], np.random.default_rng(1).integers(0, 256, (H, W, 1)), np.full((H, W, 3), 120)).astype(np.uint8)
        self.assertEqual(layer_rounds._stays(hill, rest[1:2], rough, parts, True)[0], ["the sky out of focus"])
        rough[H - 60:, W - 60:] = rough[H - 60:, :60]                    # one sharp thing beside it: a plain sky is no blurred one
        self.assertEqual(layer_rounds._stays(hill, rest[1:2], rough, parts, True)[0], ["the sky"])
        said = layer_paint.emptied({"name": "hill", "left": lambda view: (left, False)})
        self.assertRegex(said, "only the sky, the dark cliff .* and the sand .* in front of it. .*no hill, no shadow")

    def test_every_thing_that_stays_is_told_with_its_place(self):
        """Told only that a crate of cabbages stays, the model painted a second one where the oranges had stood."""
        y, x = np.mgrid[:H, :W]
        crate = np.abs(x - W // 2) < W // 8
        parts = {"wall": {"name": "wall", "word": "wall", "role": "scene"}, "greens": {"name": "greens", "word": "crate of greens"}}
        rest = [{"name": "wall", "role": "scene", "mask": ~crate, "depth": [0, 0]}, {"name": "greens", "role": "object", "mask": x < W // 4, "depth": [.5, .5]}]
        told = partial(layer_rounds._stays, crate, rest, np.full((H, W, 3), 120, np.uint8), parts, False)
        self.assertIn("the crate of greens on the left", told(places=True)[0])
        self.assertTrue(any(w.startswith("the wall") and " on the " not in w for w in told(places=True)[0]))
        self.assertIn("the crate of greens", told()[0])                 # a round saved before that keeps its words, and so its drawings

    def test_who_leaves_later_in_the_round_is_told_while_he_stands_there(self):
        """A stick beside a man of the same round was drawn with "nobody stands in front", and the model took his sleeve away."""
        y, x = np.mgrid[:H, :W]
        stick, man = np.abs(x - W // 4) < 3, x > W // 2
        parts = {"wall": {"name": "wall", "word": "wall", "role": "scene"}, "man": {"name": "man", "word": "man", "role": "character"}}
        rest = [{"name": "wall", "role": "scene", "mask": ~stick & ~man, "depth": [0, 0]}]
        beside = [("stick", {"name": "stick", "role": "object", "mask": stick}), ("man", {"name": "man", "role": "character", "mask": man, "depth": [.5, .5]})]
        told = partial(layer_rounds._stays, stick, rest, np.full((H, W, 3), 120, np.uint8), parts, False, places=True, beside=beside)
        self.assertNotIn("Nobody", layer_paint.emptied({"name": "stick", "left": told}, None, {"man"}))
        self.assertIn("the man", layer_paint.emptied({"name": "stick", "left": told}, None, {"man"}))
        self.assertIn("Nobody", layer_paint.emptied({"name": "stick", "left": told}))       # he left before it

    def test_a_figure_that_stays_keeps_the_light_that_the_drawings_change_on_it(self):
        ground = wall("brick", HS, WS)
        y, x = np.mgrid[:HS, :WS]
        gone, man = disc(90, 75, 36, HS, WS), (x > 124) & (x < 160) & (y > 30)
        drawn = ground.copy()
        drawn[man] = (120, 110, 100)
        now = drawn.copy()
        now[man & (y > 60) & (y < 110)] = (72, 66, 60)      # the drawings light him anew here
        now[gone] = (200, 60, 160)
        ask = [{"id": "ball", "name": "ball", "mask": gone, "belongs": ["its cast shadow"], "behind": "the wall"}]
        changed = []
        for figures in ((), (man,)):
            with unittest.mock.patch("layer_fill_shared.measured_shade", return_value=(man & False, man & False)):       # which says nothing of it
                out, _ = layer_paint.hidden(now, ask, runner=Model(self.tmp.name, [drawn]), hold=man & ~gone, stay=[man & ~gone], figures=figures)
            changed.append(int((out != now).any(axis=2)[man & ~layer_paint.grown(gone, .02)].sum()))
            self.assertLess(np.abs(out[shrunk(gone)].astype(int) - drawn[shrunk(gone)]).mean(), 10)
        self.assertGreater(changed[0], 200)                 # on a table that carries it, this is its shade and leaves
        self.assertEqual(changed[1], 0)

    def test_a_tinted_patch_inside_a_shade_is_shade_and_a_lit_one_is_not(self):
        y, x = np.mgrid[:200, :400]
        shade = (x > 100) & (x < 300) & (y > 50) & (y < 150)
        inner, lit = (x > 120) & (x < 200) & (y > 70) & (y < 130), (x > 220) & (x < 280) & (y > 70) & (y < 130)
        ring = shade & ~inner & ~lit
        found = layer_paint._islands(ring, ring, inner)     # both are larger than the specks that are closed without asking
        self.assertTrue(found[inner].all())
        self.assertFalse(found[~inner].any())
        self.assertFalse(layer_paint._islands(ring, ring).any())

    def test_a_told_shade_that_the_drawing_keeps_for_another_thing_gets_no_specks(self):
        y, x = np.mgrid[:HS, :WS]
        ground, gone = np.full((HS, WS, 3), (200, 190, 170), np.uint8), disc(60, 80, 30, HS, WS)
        shade = (x > 95) & (x < 190) & (y > 50) & (y < 110)
        drawn = ground.copy()
        drawn[shade] = (120, 114, 102)
        now = drawn.copy()
        now[gone] = (200, 60, 160)
        grain = np.random.default_rng(4).integers(-3, 4, (HS, WS, 1))      # as dark as before, a little more here and less there
        drawn = np.where(shade[..., None], drawn + grain, drawn).astype(np.uint8)
        ask = [{"id": "ball", "name": "ball", "mask": gone, "belongs": ["its cast shadow"], "behind": "the wall", "falls": shade}]
        with unittest.mock.patch.object(layer_paint, "carry_on", side_effect=lambda picture, hole, *_: picture) as filled:
            layer_paint.hidden(now, ask, runner=Model(self.tmp.name, [drawn]), hold=gone & False)
        self.assertEqual(sum(int(call.args[1].sum()) for call in filled.call_args_list), 0)

    def test_a_thread_beside_a_thing_leads_no_shade_across_its_place(self):
        ground = np.full((HS, WS, 3), (200, 190, 170), np.uint8)
        y, x = np.mgrid[:HS, :WS]
        gone = (np.abs(x - 110) < 30) & (y > 20) & (y < 140)
        patch = (x >= 50) & (x <= 80) & (y > 60) & (y < 90)
        other = (x >= 141) & (x < 190) & (y > 85) & (y < 125)
        thread = other & (x < 147)                           # the edge of a neighbour's shade
        now = ground.copy()
        now[patch | other] = (120, 114, 102)
        now[gone] = (40, 60, 160)
        ask = [{"id": "ball", "name": "ball", "mask": gone, "belongs": ["its cast shadow"], "behind": "the wall"}]
        with unittest.mock.patch("layer_fill_shared.measured_shade", return_value=(patch | thread, patch | thread)):
            out, _ = layer_paint.hidden(now, ask, runner=Model(self.tmp.name, [ground]), hold=gone & False)
        self.assertEqual(int((out.mean(axis=2) < 160)[(np.abs(x - 115) < 20)].sum()), 0)
        self.assertLess(out[70:80, 62:70].mean(), 130)       # whose the wide one is nobody said, so it stays

    def test_a_cutout_that_ran_on_into_a_neighbour_takes_no_solid_piece_of_it(self):
        y, x = np.mgrid[:200, :1000]
        neighbour = (x < 100) & (y > 60)
        run_on = (x >= 70) & (x < 100) & (y > 80) & (y < 140)
        thread = (y >= 170) & (y < 173) & (x >= 60) & (x < 100)
        soft = (x >= 100) & (x < 104)
        left = layer_paint._hanging(run_on | thread | soft, [neighbour])
        self.assertFalse(left[run_on].any())
        self.assertTrue(left[thread].all() and left[soft].all())
        self.assertTrue(layer_paint._hanging(run_on, [])[run_on].all())  # what nobody named is still its own loose edge

    def test_people_who_stay_are_told_one_by_one_and_the_place_is_not_called_empty(self):
        y, x = np.mgrid[:H, :W]
        woman = np.abs(x - W // 2) < W // 8
        men = {"man_1": x < W // 3, "man_2": x > W - W // 3}
        parts = {"wall": {"name": "wall", "word": "wall", "role": "scene"}, **{n: {"name": n, "word": "man", "role": "character"} for n in men}}
        rest = [{"name": "wall", "role": "scene", "mask": ~woman & ~men["man_1"] & ~men["man_2"], "depth": [0, 0]},
                *({"name": n, "role": "character", "mask": m & ~woman & (y > H // 4), "depth": [.5, .5]} for n, m in men.items())]
        left = layer_rounds._stays(woman, rest, np.full((H, W, 3), 120, np.uint8), parts, False)[0]
        self.assertEqual({"the man on the left", "the man on the right"} & set(left), {"the man on the left", "the man on the right"})
        said = layer_paint.emptied({"name": "woman", "left": lambda view: (left, True)})
        self.assertNotRegex(said, "empty|[Nn]obody")
        self.assertRegex(said, "without the woman: .*what the woman covered of them is seen whole")
        seen = partial(layer_rounds._stays, woman, rest, np.full((H, W, 3), 20, np.uint8), parts, False)
        self.assertEqual(seen([W // 3 + 1, 0, W - W // 3, H]), (["the dark wall"], False))      # a cut is told of nothing beside it
        self.assertNotIn("dark man", " ".join(seen()[0]))
        row = [{"name": n, "role": "character", "mask": (x > a) & (x < b) & (y > H // 4), "depth": [.5, .5]} for n, a, b in (("man_1", 4, 30), ("man_2", 40, 66))]
        near = layer_rounds._stays(woman, row, np.full((H, W, 3), 120, np.uint8), parts, False)[0]
        self.assertEqual(sorted(near), ["the left man on the left", "the right man on the left"])      # both stand in the left third: still two men
        parts["wall"]["word"] = "clock"                  # one of its own kind stays: told by its place, or "no clock on the left" says nothing
        self.assertIn("the dark clock in the middle", seen(like="clock")[0])
        self.assertIn("the dark clock", seen()[0])

    def test_a_dark_line_in_a_flat_wall_stays_solid(self):
        y, x = np.mgrid[:HS, :WS]
        ground = np.full((HS, WS, 3), (168, 72, 59), np.uint8)
        ground[y > 120] = (245, 204, 154)
        ground[y < 20] = (250, 215, 190)
        crack = (np.abs(x - 75 - y / 6) < 4) & (y > 62) & (y <= 120)  # its colour is seen nowhere beside the thing
        ground[crack] = (130, 60, 52)
        hill = (y > 60) & (x < 165)
        first = np.where(hill[..., None], (225, 168, 95), ground).astype(np.uint8)
        drawn = np.clip(ground.astype(int) + (6, 2, -3), 0, 255).astype(np.uint8)
        out, _ = layer_paint.hidden(first, [{"id": "hill", "name": "hill", "mask": hill, "belongs": (), "behind": "the wall", "take": None}],
                                    runner=Model(self.tmp.name, [drawn]))
        inside = crack & hill & (np.abs(x - 75 - y / 6) < 2) & (y > 65) & (y < 115)
        self.assertLess(np.abs(out[inside].astype(int) - (130, 60, 52)).max(axis=1).mean(), 10)

    def test_a_shadow_the_caller_knows_of_leaves_without_a_model_too(self):
        ground, gone, _, things = self.given("lines")
        dark = disc(145, 100, 20, HS, WS) & ~gone
        lit = ground.copy()
        lit[dark] = lit[dark] // 2
        before = thing(lit, gone, (200, 60, 160))
        _, rec = layer_paint.hidden(before, [{**things[0], "falls": dark}])
        self.assertTrue(rec["went"][dark & ~layer_paint.grown(gone, .02)].all())

    def test_the_words_name_what_lies_behind_and_what_leaves_with_a_thing(self):
        first, second, ground, rows, tree, ball, box = scene()
        tree["parts"][2]["role"] = "character"
        said = layer_rounds._told(["ball"], [ball], rows[:2], tree, [0, 0, W, H])[0]
        self.assertEqual((said["name"], said["belongs"][0]), ("ball", "everything it wears and holds"))
        self.assertIn("the wall", said["behind"])
        self.assertIn("the box", said["behind"])
        tree["orders"] = [{"front": "box", "behind": "ball"}]       # what stands before it is not behind it
        self.assertNotIn("box", layer_rounds._told(["ball"], [ball], rows[:2], tree, [0, 0, W, H])[0]["behind"])

    def test_the_plan_counts_four_drawings_for_a_large_thing(self):
        _, _, _, rows, tree, *_ = scene()
        self.assertEqual(layer_rounds.plan(rows, tree)["edits"], 8)


class RoundsTest(unittest.TestCase):
    def test_a_divided_caster_needs_contact_and_can_stay_unassigned(self):
        y, x = np.mgrid[:H, :W]
        cast = (y >= 180) & (y < 202) & (x >= 100) & (x < 190)
        tracks = (y >= 164) & (y < 178) & (x >= 100) & (x < 190)
        cab = (y >= 162) & (y < 180) & (x >= 100) & (x < 102)
        parts = {"tracks": {"parent": "vehicle"}, "cab": {"parent": "vehicle"}}
        rows = [{"name": name, **parts[name], "mask": mask} for name, mask in (("tracks", tracks), ("cab", cab))]
        rows[0]["parent"] = "old_tracks"
        roots = {name: name for name in parts}
        shade = {"role": "shadow", "of": "vehicle", "mask": cast}
        self.assertEqual(layer_rounds._shade_caster(shade, rows, roots, parts), "tracks")
        rows[1]["mask"] = np.roll(tracks, 40, axis=0)
        self.assertIsNone(layer_rounds._shade_caster(shade, rows, roots, parts))

    def test_a_shadow_stops_the_rim_from_reaching_wall_lines(self):
        body = np.zeros((20, 30), bool)
        body[3:16, 4:9] = True
        proposed_rim = body.copy()
        proposed_rim[4:15, 9:22] = True
        cast = np.zeros_like(body)
        cast[4:15, 11:14] = True
        retained = layer_paint.edge_connected(body, proposed_rim, cast)
        self.assertTrue(retained[4:15, 9:11].all())
        self.assertFalse(retained[:, 11:].any())

    def test_ground_that_the_finder_took_along_at_a_rim_stays_ground(self):
        first, second, ground, rows, tree, ball, box = scene()
        y, x = np.mgrid[:H, :W]
        far, turn = np.hypot(y - 190, x - 180), np.degrees(np.arctan2(y - 190, 180 - x))
        corner = ~ball & (far < 58) & (np.abs(turn) < 35)                        # beside the ball, away from the box
        for r in rows:
            r["mask"] = r["mask"] | corner if r["name"] == "ball" else r["mask"] & ~corner

        def cut(crops):
            return [(np.abs(c.astype(int) - crop).max(axis=2) > 40).astype(np.float32) for crop in crops for c in [self.place(ground, first, crop)]]

        layers, _ = layer_rounds.run(first, rows, tree, runner=Model(self.tmp.name, [second, ground]), cut=cut)
        inner = corner & (far > 54)
        self.assertLess(layers.get("ball").alpha[inner].mean(), 12)
        self.assertGreater(layers.get("ball").alpha[ball & (far < 48)].min(), 250)

    @staticmethod
    def place(ground, first, crop):
        """What `ground` shows where `crop` was cut from `first`."""
        import cv2

        x, y = cv2.minMaxLoc(cv2.matchTemplate(first, crop, cv2.TM_SQDIFF))[2]
        return ground[y:y + crop.shape[0], x:x + crop.shape[1]]

    def test_casts_claimed_in_different_rounds_leave_the_overlap_for_review(self):
        first, _, _, rows, tree, ball, box = scene()
        y, x = np.mgrid[:H, :W]
        free = ~(ball | box)
        first_cast = free & (x >= 112) & (x < 195) & (y >= 231) & (y < 258)
        second_cast = free & (x >= 150) & (x < 226) & (y >= 231) & (y < 273)
        overlap = first_cast & second_cast
        first[first_cast | second_cast] //= 2
        for name, mask in (("ball", first_cast), ("box", second_cast)):
            part = dict(name=f"{name}_cast", role="shadow", of=name, parent=None, over=[])
            tree["parts"].append(part)
            rows.append({**part, "mask": mask})
        layers, finished = layer_rounds.run(first, rows, tree)
        self.assertTrue(finished["cast_questions"])
        self.assertFalse(any(la.alpha[overlap].any() for la in layers.layers if la.role == "shadow"))
        np.testing.assert_array_equal(layers.get("wall").rgba[overlap, :3], first[overlap])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def taken_apart(self):
        first, second, ground, rows, tree, ball, box = scene(0.5)
        model = Model(self.tmp.name, [second, ground])
        return (first, second, ground, ball, box, model, *layer_rounds.run(first, rows, tree, runner=model, cut=coloured))

    def test_what_the_drawing_changes_beside_a_thing_moves_with_no_thing(self):
        ground, ball = np.full((H, W, 3), (150, 140, 126), np.uint8), disc(200, 160, 60)
        smudge = disc(110, 215, 28) & ~layer_paint.grown(ball, .03)
        room = ground.copy()
        room[smudge] -= 30
        first = thing(room, ball, (200, 60, 160))
        rows = [{"name": n, "word": n, "role": role, "mask": m, "parent": None, "depth": [.1, .2], "score": 1.0}
                for n, role, m in (("wall", "scene", ~ball), ("ball", "object", ball))]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "orders": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows]}
        layers, _ = layer_rounds.run(first, rows, tree, runner=Model(self.tmp.name, [ground]), cut=coloured)
        np.testing.assert_array_equal(layers.get("wall").rgba[smudge][..., :3], first[smudge])      # it does not touch the thing, so it stays
        self.assertFalse(layers.get("ball").alpha[smudge].any())
        np.testing.assert_allclose(layers.composite()[..., :3], first, atol=1)

    def test_a_sheet_the_drawing_leaves_out_unasked_stays_and_is_an_open_point_with_its_place(self):
        first, second, ground, rows, tree, ball, box = scene(0.5)
        y, x = np.mgrid[:HS, :WS]
        sheet = (x > 20) & (x < 57) & (y > 85) & (y < 120) & ~ball
        first[sheet] = (245, 245, 240)
        layers, done = layer_rounds.run(first, rows, tree, runner=Model(self.tmp.name, [second, ground]), cut=coloured)
        wall = layers.get("wall").rgba[..., :3].astype(int)
        beside = sheet & ~layer_paint.grown(ball, .03)
        self.assertGreater((np.abs(wall - first)[beside].max(axis=1) <= 8).mean(), .95)
        lost = [o for p in done["parts"] for o in p.get("open", ()) if o["check"] == "also_gone"]
        self.assertTrue(lost)
        x0, y0, x1, y1 = lost[0]["at"]
        self.assertGreater(sheet[y0:y1, x0:x1].sum(), .6 * sheet.sum())
        self.assertTrue(any(f"without {name}" in lost[0]["say"] for name in ("ball", "box")))
        self.assertIn("stayed", lost[0]["say"])

    def test_a_twin_that_comes_into_view_gets_a_name_no_lifted_thing_has(self):
        # A box hides most of a new lamp (a piece shows beside it) while `lamp` is lifted elsewhere and `lamp_2` sits behind `screen` in `rest`:
        # because `"lamp"` is still a staying word and the revealed lamp is behind `box` (not at `lamp`'s lifted place),
        # it gets the next unused name `lamp_3`.
        ground = wall("grass", HS, WS)
        front_box, hidden_lamp = disc(100, 80, 32, HS, WS), disc(120, 80, 22, HS, WS)
        lamp1 = disc(40, 35, 12, HS, WS)
        lamp2 = disc(185, 40, 17, HS, WS)
        screen = disc(178, 40, 15, HS, WS)
        behind = thing(thing(ground, hidden_lamp, (40, 90, 200)), lamp2, (220, 180, 40))
        picture = thing(thing(thing(behind, front_box, (180, 60, 60)), lamp1, (220, 180, 40)), screen, (90, 180, 90))
        rows = [
            {"name": "wall", "word": "wall", "role": "scene", "mask": ~front_box & ~lamp1 & ~screen & ~lamp2},
            {"name": "box", "word": "box", "role": "object", "mask": front_box},
            {"name": "lamp", "word": "lamp", "role": "object", "mask": lamp1},
            {"name": "screen", "word": "screen", "role": "object", "mask": screen},
            {"name": "lamp_2", "word": "lamp", "role": "object", "mask": lamp2 & ~screen},
        ]
        for r in rows:
            r.update(parent=None, depth=[.1, .2], score=1.0)
        tree = {
            "schema": "artpipe.parttree/1", "width": WS, "height": HS, "questions": [],
            "orders": [{"front": "screen", "behind": "lamp_2", "at": [162, 22, 202, 58], "by": "test", "sure": .9}],
            "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
        }

        def search(after, words):
            if "lamp" not in words:
                return []
            shows = np.abs(after.astype(int) - (40, 90, 200)).max(axis=2) < 30
            return [{"word": "lamp", "source": "test", "role": "object", "score": .9, "mask": shows.astype(np.float32)}] if shows.sum() > 500 else []

        rounds = layer_rounds.plan(rows, tree)["rounds"]
        picks = {i: {r: "whole_1" for r in names} | {"small_things_1": "whole_1"}
                 for i, names in enumerate(rounds, 1)}
        layers, report = layer_rounds.run(picture, rows, tree, runner=Model(self.tmp.name, [behind, ground]),
                                         search=search, picks=picks)
        self.assertGreaterEqual(len(report["rounds"]), 2)
        names = [la.name for la in layers.ordered() if la.name.startswith("lamp")
                 and not la.name.endswith(("shadow", "reflection")) and not layers.rest_patch_carrier(la)]
        self.assertEqual(sorted(names), ["lamp", "lamp_2", "lamp_3"])
        self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - picture).max(), 1)

    def test_caller_front_orders_each_piece_of_a_split_proposal(self):
        _, _, _, rows, tree, ball, _ = scene()
        front = ball & (np.indices(ball.shape)[0] < 190)
        rows[-1:] = [dict(rows[-1], name="ball_front", mask=front), dict(rows[-1], name="ball_back", mask=ball & ~front)]
        for name in ("ball_front", "ball_back"):
            tree["parts"].append({"name": name, "role": "object", "stratum_of": "ball"})
            tree["orders"].append({"front": "box", "behind": name, "by": "depth"})
        tree["orders"].append({"front": "ball", "behind": "box", "by": "caller"})
        plan = layer_rounds.plan(rows, tree)
        self.assertEqual(set(plan["rounds"][0]), {"ball_front", "ball_back"})
        self.assertEqual(plan["rounds"][1], ["box"])

    def test_a_given_shadow_stays_a_shadow_where_no_model_draws(self):
        y, x = np.mgrid[:H, :W]
        ground = np.full((H, W, 3), (200, 210, 190), np.uint8)
        post, fell = (np.abs(x - 120) < 12) & (y > 60) & (y < 230), (y >= 212) & (y < 230) & (x >= 132) & (x < 260)
        first = ground.copy()
        first[fell], first[post] = (ground[fell] * .6).astype(np.uint8), (150, 60, 40)
        rows = [dict(name="post", role="object", mask=post), dict(name="post_shadow", role="shadow", of="post", mask=fell), dict(name="ground", role="scene", mask=~post)]
        for r in rows:
            r.update(parent=None, depth=[.1, .2], score=1.0, word=r["name"])
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "orders": [{"front": "post", "behind": "ground", "at": [100, 60, 140, 230], "by": "test", "sure": .9}],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows[::2]]}
        layers, _ = layer_rounds.run(first, rows, tree)
        self.assertIn("post_shadow", layers.names())
        self.assertGreater((layers.get("post_shadow").alpha[fell] > 60).mean(), .9)
        self.assertLess((layers.get("post").alpha[fell & ~layer_paint.grown(post, .012)] > 12).mean(), .02)
        self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - first).max(), 1)

    def test_one_round_keeps_deeper_objects_on_one_ground_layer(self):
        first, second, _, rows, tree, ball, box = scene(0.5)
        plan = layer_rounds.plan(rows, tree, 1)
        self.assertEqual(plan["rounds"], [["ball"]])
        layers, finished = layer_rounds.run(first, rows, tree, budget=1, runner=Model(self.tmp.name, [second]))
        self.assertEqual({la.name for la in layers.layers if not layers.rest_patch_carrier(la)}, {"background", "ball"})
        self.assertEqual([fact["lifted"] for fact in finished["rounds"]], [["ball"]])
        self.assertGreater(layers.get("background").rgba[box, 2].mean(), 120)
        self.assertLessEqual(np.max(np.abs(layers.composite()[..., :3].astype(int) - first)), 1)

    def test_named_shadow_of_second_caster_has_its_faint_rim_and_rest_flag(self):
        first, second, ground, rows, tree, ball, box = scene(0.5)
        core = disc(177, 97, 9, HS, WS) & ~box & ~ball
        rim = disc(177, 97, 12, HS, WS) & ~core & ~box & ~ball
        for image in (first, second):
            image[core] = (image[core] * .62).astype(np.uint8)
            image[rim] = (image[rim] * .94).astype(np.uint8)
        rows.append({"name": "cast", "role": "shadow", "of": "box", "mask": core})
        layers, finished = layer_rounds.run(first, rows, tree, runner=Model(self.tmp.name, [second, ground]))
        self.assertEqual([fact["lifted"] for fact in finished["rounds"]], [["ball"], ["box"]])
        shade = layers.get("box_shadow")
        self.assertTrue(layers.rest_shadow(shade))
        self.assertGreater((shade.alpha[core] > 0).mean(), .9)
        self.assertGreater((shade.alpha[rim] > 0).mean(), .6)
        self.assertLessEqual(np.max(np.abs(layers.composite()[..., :3].astype(int) - first)), 1)

    def test_rounds_do_not_turn_a_dry_ground_difference_into_a_reflection(self):
        from unittest.mock import patch
        import layer_discover

        first, second, _, rows, tree, ball, box = scene(0.5)
        patch_on_dry_ground = disc(90, 128, 15, HS, WS) & ~ball & ~box
        first[patch_on_dry_ground] = (210, 168, 130)
        pretend = patch_on_dry_ground.astype(np.float32)
        skip_shadow = (np.zeros_like(pretend), pretend, np.zeros_like(ball))
        with patch("layer_shadow.by_difference", return_value=skip_shadow):
            layers, _ = layer_rounds.run(first, rows, tree, runner=Model(self.tmp.name, [second]), budget=1)
        self.assertEqual({la.name for la in layers.layers if not layers.rest_patch_carrier(la)}, {"background", "ball"})
        found = {"role": "reflection", "word": "reflection in water", "source": "vocabulary", "mask": pretend}
        self.assertFalse(layer_discover.reflection_on_water(found, rows))
        self.assertTrue(layer_discover.reflection_on_water(found, [{**rows[0], "word": "water"}]))

    def test_caller_named_mirror_wet_street_and_polished_floor_keep_reflections(self):
        from unittest.mock import patch
        import layer_discover

        # Caller-named reflections get role='reflection' automatically in asked()
        for phrase in ("reflection in mirror", "reflection on wet street", "reflection on polished floor"):
            asked = layer_discover.asked([phrase], only=True)
            self.assertEqual(asked[0]["role"], "reflection", phrase)

        first, second, _, rows, tree, ball, box = scene(0.5)
        patch_on_surface = disc(90, 128, 15, HS, WS) & ~ball & ~box
        first[patch_on_surface] = (210, 168, 130)
        pretend = patch_on_surface.astype(np.float32)
        found = {"role": "reflection", "word": "reflection in water", "source": "vocabulary", "mask": pretend}
        for label, role in (("mirror", "object"), ("wet street", "scene"), ("polished floor", "scene")):
            surf = {**rows[0], "name": label.replace(" ", "_"), "word": label, "role": role, "source": "caller"}
            self.assertTrue(layer_discover.reflection_on_water(found, [surf]), label)
            # In rounds, a caller-named reflective surface enables reflection lifting over that surface
            r_rows = [surf, rows[1], rows[2]]
            r_tree = {
                **tree,
                "parts": [
                    {**tree["parts"][0], "name": surf["name"], "role": role},
                    tree["parts"][1],
                    tree["parts"][2],
                ],
                "orders": [
                    {**o, "behind": surf["name"] if o["behind"] == rows[0]["name"] else o["behind"]}
                    for o in tree["orders"]
                ],
            }
            skip_shadow = (np.zeros_like(pretend), pretend, np.zeros_like(ball))
            with patch("layer_shadow.by_difference", return_value=skip_shadow):
                layers, _ = layer_rounds.run(first, r_rows, r_tree, runner=Model(self.tmp.name, [second]), budget=1)
            self.assertIn("ball_reflection", layers.names(), label)

    def test_doctor_env_probe_timeout_is_warning_when_server_probe_is_busy(self):
        from unittest.mock import patch
        import comfy_env
        import main

        def fake_api(path, timeout=None):
            raise TimeoutError("busy")

        with patch.object(main, "holder", return_value=None), \
             patch.object(main, "api", side_effect=fake_api), \
             patch.object(comfy_env, "verify", side_effect=TimeoutError("env timeout")), \
             patch.object(main, "missing_packages", return_value=[]):
            res = main.doctor(False)
        self.assertEqual(res.get("server_probe"), "comfyui_busy")
        self.assertNotIn("ComfyUI environment check timed out; rerun ./art doctor when the host is less busy",
                         res.get("not_ok") or ())
        self.assertTrue(any("environment check did not complete" in w for w in res.get("warnings", ())))

    def test_a_cover_given_up_for_the_budget_is_named(self):
        rows, masks = [], []
        for i in range(4):
            m = np.zeros((H, W), bool)
            m[100:200, 40 + 14 * i:140 + 14 * i] = True
            rows.append(dict(name=f"card_{i}", word="card", role="object", parent=None, depth=[.9 - .1 * i] * 2, score=1.0, mask=m & ~np.any(masks or [m & False], axis=0)))
            masks.append(m)
        tree = {"width": W, "height": H, "questions": [], "parts": [{"name": r["name"], "word": "card", "role": "object", "parent": None, "over": [], "say": "card"} for r in rows],
                "orders": [{"front": f"card_{i}", "behind": f"card_{i + 1}", "at": [40, 100, 200, 200], "by": "test", "sure": .9} for i in range(3)]}
        self.assertEqual(layer_rounds.plan(rows, tree, 8)["short"], [])
        self.assertEqual([sorted(r) for r in layer_rounds.plan(rows, tree, 2)["rounds"]], [["card_0", "card_1"], ["card_2", "card_3"]])   # no cover after what it hides
        short = layer_rounds.plan(rows, tree, 2)["short"]
        self.assertTrue(short)
        first = np.full((H, W, 3), 220, np.uint8)
        for i in (3, 2, 1, 0):
            first[masks[i]] = (60 * i, 90, 200 - 40 * i)
        with unittest.mock.patch.object(layer_paint, "hidden", wraps=layer_paint.hidden) as asked:
            _, told = layer_rounds.run(first, rows, tree, budget=2)
        over = {(t["id"], b) for call in asked.call_args_list for t in call.args[1] for b in t.get("over", ())}
        rounds = layer_rounds.plan(rows, tree, 2)["rounds"]
        self.assertEqual(over, {(a, b) for a, b in short if any({a, b} <= set(names) for names in rounds)})
        self.assertTrue(over)
        for _, behind in short:
            self.assertIn("budget", [o["check"] for p in told["parts"] if p["name"] == behind for o in p.get("open", ())])

    def test_a_line_of_one_to_three_pixels_stays_solid(self):
        after = np.full((H, W, 3), 130, np.uint8)
        for wide in (1, 2, 3):
            rope = np.zeros((H, W), bool)
            rope[40:260, 150:150 + wide] = True
            picture = after.copy()
            picture[rope] = 95
            with self.subTest(wide=wide):
                self.assertGreater(float(np.median(layer_matte.against(picture, after, rope)[0][rope])), .95)

    def test_lift_keeps_draft_at_a_witnessed_rim_only_over_a_receiver(self):
        plate = np.full((56, 64, 3), 160, np.uint8)
        outline = np.zeros(plate.shape[:2], bool)
        outline[12:42, 19:45] = True
        fringe = np.zeros_like(outline)
        fringe[12:42, 45] = True
        receiver = np.ones_like(outline)
        receiver[29:42, 45] = False
        split = np.zeros_like(outline)
        split[22:26, 45] = True
        source = plate.copy()
        source[outline] = (50, 80, 99)
        source[fringe] = (157, 156, 155)
        out = layer_rounds.lift(
            source, plate, [{"name": "piece", "mask": outline}],
            [{"name": "receiver", "mask": receiver, "role": "scene"}],
            hole=outline, soft_mask=outline | fringe, cut_edge=split, pixel_art=False,
        )
        takes = fringe & receiver & ~split
        np.testing.assert_array_equal(out["after"][takes], plate[takes])
        np.testing.assert_array_equal(out["after"][fringe & ~takes], source[fringe & ~takes])
        self.assertTrue(np.all(out["hole"][takes]))
        item = out["lifted"][0]
        self.assertTrue(np.all(item["matte_rim"][takes]))
        layers = layerset.LayerSet(64, 56)
        layers.add("receiver", out["after"], role="background")
        layers.add("piece", item["rgba"])
        from layer_cleanup import settle_matte_rims
        from layer_move import Stack

        settle_matte_rims(layers, source, {"piece": item["matte_rim"]})
        np.testing.assert_array_equal(layers.composite()[takes, :3], source[takes])
        moved = Stack(layers).stack({}, (0, 0, 64, 56), {"piece": (-8, 0)})
        np.testing.assert_array_equal(np.rint(moved[takes, :3] * 255), plate[takes])

    def test_seen_and_made_join_has_no_coverage_holes(self):
        from layer_cleanup import paint_join_holes, underlap_paint
        from layer_move import Stack

        shape = (20, 24)
        back = np.full((*shape, 3), 28, np.uint8)
        rgba = np.zeros((*shape, 4), np.uint8)
        rgba[4:16, 2:9] = (85, 110, 135, 255)
        rgba[4:16, 9] = (85, 110, 135, 128)
        rgba[4:16, 11:16] = (175, 180, 185, 255)
        rgba[4:16, 20:23] = (175, 180, 185, 255)  # leave the open four-pixel slot
        made = np.zeros(shape, np.uint8)
        made[4:16, 11:16] = 1
        cover = np.zeros_like(rgba)
        cover[4:16, 9:11] = (205, 90, 66, 255)
        cover[5, 10, 3] = 128
        layers = layerset.LayerSet(shape[1], shape[0])
        layers.add("ground", back, role="background")
        layers.add("cloth", rgba, made=made, ways=[{"way": "fill_behind", "for": "cover"}])
        layers.add("cover", cover)
        source = layers.composite()
        cloth = layers.get("cloth")
        self.assertEqual(int(paint_join_holes(cloth.alpha, cloth.made > 0).sum()), 24)
        underlap_paint(layers, source)
        self.assertEqual(sum(int(paint_join_holes(la.alpha, la.made > 0).sum())
                             for la in layers.ordered() if la.made is not None), 0)
        np.testing.assert_array_equal(layers.composite(), source)
        np.testing.assert_array_equal(cloth.alpha[4:16, 16:20], 0)
        exposed = Stack(layers).stack({}, (0, 0, 24, 20), {"cover": (8, 0)})
        np.testing.assert_array_equal(np.rint(exposed[4:16, 10, :3] * 255),
                                      np.tile([175, 180, 185], (12, 1)))
        self.assertTrue(np.all(cloth.rgba[4:16, 9, :3] < cloth.rgba[4:16, 10, :3]))

    def test_lift_uses_soft_matte_on_the_rim_and_keeps_black_ink(self):
        after = np.full((40, 50, 3), 200, np.uint8)
        before = after.copy()
        body = np.zeros(after.shape[:2], bool)
        body[8:32, 10:40] = True
        before[body] = (60, 75, 90)
        before[12:28, 10] = (160, 165, 170)
        before[12:28, 39] = 0
        before[12:20, 11:13] = (252, 246, 230)
        before[8, 22:28] = 200
        before[8, 15:20] = 202
        before[31, 22:28] = (230, 252, 255)
        after[31, 22:28] = (215, 249, 254)
        coverage = body.astype(np.float32)
        coverage[12:28, 10] = 0.3
        coverage[8, 22:28] = 0.3
        coverage[8, 15:20] = 0
        coverage[31, 22:28] = 0.3
        rows = [dict(name="ink", mask=body)]
        seen = [(np.s_[:, :], coverage)]
        lifted = layer_rounds.lift(before, after, rows, [], hole=body, covers=seen, pixel_art=False)
        rgba = lifted["lifted"][0]["rgba"]
        np.testing.assert_allclose(rgba[12:28, 10, 3], 77, atol=1)
        np.testing.assert_array_equal(rgba[12:28, 39, 3], 255)
        np.testing.assert_array_equal(rgba[12:20, 11, :3], before[12:20, 11])
        np.testing.assert_array_equal(rgba[8, 22:28, 3], 0)
        self.assertEqual(int(rgba[31, 24, 3]), 76)
        layers = layerset.LayerSet(50, 40)
        layers.add("back", lifted["after"], role="background")
        layers.add("ink", rgba)
        from layer_cleanup import settle_matte_rims
        from layer_move import Stack

        facts = settle_matte_rims(layers, before, {"ink": lifted["lifted"][0]["matte_rim"]})
        self.assertGreater(facts["ink"]["ground"], 0)
        self.assertGreater(facts["ink"]["rest_only"], 0)
        np.testing.assert_array_equal(layers.composite()[..., :3], before)
        np.testing.assert_array_equal(layers.get("ink").rgba, rgba)
        stack = Stack(layers)
        self.assertFalse(stack._moved("ink_rim_rest", {}, {"ink": (6, 0)})[0].any())

    def test_a_divided_surface_uses_its_outline_at_the_cut(self):
        ground = np.full((36, 40, 3), 225, np.uint8)
        source, plate = ground.copy(), ground.copy()
        source[9:27, 8:33] = (32, 64, 86)
        plate[9:27, 22:33] = source[9:27, 22:33]
        part = np.zeros(ground.shape[:2], bool)
        part[9:27, 8:22] = True
        contact = np.zeros_like(part)
        contact[9:27, 20:24] = True
        coverage = part.astype(np.float32)
        coverage[contact] = 0
        result = layer_rounds.lift(source, plate, [dict(name="arm", mask=part)], [],
                                   hole=part, covers=[(np.s_[:, :], coverage)],
                                   pixel_art=False, cut_edge=contact)
        arm = result["lifted"][0]
        np.testing.assert_array_equal(arm["rgba"][contact, 3] != 0, part[contact])
        np.testing.assert_array_equal(arm["rgba"][contact & part, :3], source[contact & part])
        self.assertFalse((arm["matte_rim"] & contact).any())

    def test_matte_rest_stays_below_an_unchanged_soft_cover(self):
        from layer_cleanup import settle_matte_rims

        layers = layerset.LayerSet(6, 6)
        layers.add("ground", np.full((6, 6, 3), 200, np.uint8), role="background")
        ink = layers.add("ink", np.zeros((6, 6, 4), np.uint8))
        cover = layers.add("cover", np.full((6, 6, 4), (20, 20, 20, 128), np.uint8))
        source = layers.composite()
        source[2, 2, :3] = 90
        rim = np.zeros((6, 6), bool)
        rim[2, 2] = True
        facts = settle_matte_rims(layers, source, {"ink": rim})
        self.assertNotIn("overlapping_rest", facts["ink"])
        correction = layers.get("ink_rim_rest")
        self.assertLess(ink.z, correction.z)
        self.assertLess(correction.z, cover.z)
        np.testing.assert_array_equal(layers.composite(), source)

    def test_an_edge_beneath_a_shade_keeps_nothing_of_it_when_the_shade_leaves(self):
        # A bench leaves last; a man before it threw a shade over it and the wall. The bench's edge must give the wall in light once he is gone.
        rng = np.random.default_rng(5)
        wall = rng.integers(150, 230, (60, 80, 3)).astype(np.uint8)
        with_bench = wall.copy()
        with_bench[25:40, 20:50] = (120, 60, 50)
        rim = np.zeros((60, 80), bool)
        rim[20:45, 15:55] = True
        rim[25:40, 20:50] = False
        with_bench[rim] = np.clip(wall[rim].astype(np.int16) - 14, 0, 255)          # soft light round the bench, the edge has it
        thrown = np.zeros((60, 80), bool)
        thrown[10:55, 30:70] = True
        source = np.where(thrown[..., None], np.rint(with_bench * .6), with_bench).astype(np.uint8)
        man = np.zeros((60, 80), bool)
        man[5:12, 60:75] = True
        source[man] = (30, 40, 90)

        def cut(rgb, mask):
            return np.dstack([rgb, np.where(mask, 255, 0).astype(np.uint8)])

        bench = np.zeros((60, 80), bool)
        bench[25:40, 20:50] = True
        shade = layer_shadow.multiply_rgba(source, with_bench, thrown & ~man)
        stack = [dict(name="man", rgba=cut(source, man), row={}, made=None, blend="normal", of=None),
                 dict(name="man_shadow", rgba=shade, row={}, made=None, blend="multiply", of="man", rest_only=True),
                 dict(name="bench", rgba=cut(with_bench, bench), row={}, made=None, blend="normal", of=None, matte_rim=rim, began=cut(with_bench, rim)),
                 dict(name="background", rgba=np.dstack([wall, np.full((60, 80), 255, np.uint8)]), row={"role": "scene"}, made=None, blend="normal", of=None)]
        tree = {"parts": [dict(name="man", role="object", parent=None), dict(name="man_shadow", role="shadow", of="man", parent=None),
                          dict(name="bench", role="object", parent=None), dict(name="background", role="scene", parent=None)]}
        layers, _ = layer_rounds.finish_stack(source, stack, tree)
        self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - source).max(), 1)
        for la in layers.layers:                        # the man goes with all that is his
            if la.name in ("man", "man_shadow") or layers.rest_patch_carrier(la) == "man":
                la.visible = False
        self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - with_bench).max(), 1)

    def test_matte_rim_keeps_solid_multicolour_white_on_white_and_dark_on_dark(self):
        # 1. Multi-colour solid rim (gold trim on dark teal body) must keep its own RGB when solid or in-gamut.
        after = np.full((50, 60, 3), (210, 215, 220), np.uint8)
        before = after.copy()
        body = np.zeros((50, 60), bool)
        body[10:40, 12:48] = True
        before[body] = (25, 75, 70)
        trim = np.zeros((50, 60), bool)
        trim[10:13, 12:48] = True
        before[trim] = (235, 195, 75)
        cov = body.astype(np.float32)
        cov[10, 12:48] = 0.8
        before[10, 12:48] = np.rint(0.8 * np.array([235, 195, 75]) + 0.2 * np.array([210, 215, 220])).astype(np.uint8)
        lifted = layer_rounds.lift(before, after, [dict(name="shirt", mask=body)],
                                   [dict(name="bg", mask=~body, role="scene")],
                                   hole=body, covers=[(np.s_[:, :], cov)], pixel_art=False)
        rgba = lifted["lifted"][0]["rgba"]
        np.testing.assert_array_equal(rgba[11:13, 14:46, 3], 255)
        np.testing.assert_array_equal(rgba[11:13, 14:46, :3], before[11:13, 14:46])
        self.assertLessEqual(int(np.abs(rgba[10, 14:46, :3].astype(int) - np.array([235, 195, 75])).max()), 2)

        # 2. White clothes on white ground and dark hair on dark ground must not lose their solid rim.
        for level in (248, 18):
            bg = np.full((50, 60, 3), level, np.uint8)
            got = layer_rounds.lift(bg.copy(), bg.copy(), [dict(name="same", mask=body)],
                                    [dict(name="bg", mask=~body, role="scene")],
                                    hole=body, covers=[(np.s_[:, :], body.astype(np.float32))], pixel_art=False)
            np.testing.assert_array_equal(got["lifted"][0]["rgba"][body, 3], 255)

    def test_inferred_opening_does_not_erase_agreed_solid_rim(self):
        plate = np.full((62, 76, 3), (242, 239, 230), np.uint8)
        body = np.zeros(plate.shape[:2], bool)
        body[9:52, 10:65] = True
        same_tone = np.zeros_like(body)
        same_tone[9:21, 26:51] = True
        source = plate.copy()
        source[body & ~same_tone] = (35, 68, 81)
        inferred = layer_matte.see_through(source, plate, body)
        self.assertGreater(int((inferred & same_tone).sum()), 0)
        coverage = body.astype(np.float32)
        kwargs = dict(hole=body, covers=[(np.s_[:, :], coverage)], pixel_art=False)
        rows = [dict(name="cloth", mask=body)]
        lifted = layer_rounds.lift(source, plate, rows, [], **kwargs)["lifted"][0]["rgba"]
        np.testing.assert_array_equal(lifted[same_tone, 3], 255)
        np.testing.assert_array_equal(lifted[same_tone, :3], source[same_tone])

        # An explicit opening remains authoritative.
        opened = layer_rounds.lift(source, plate, rows, [], openings=same_tone, **kwargs)
        np.testing.assert_array_equal(opened["lifted"][0]["rgba"][same_tone, 3], 0)

    def test_lift_drops_detached_crumbs_outside_outline_and_keeps_named_sparks(self):
        from layer_cleanup import settle_matte_rims, rest_error
        from layer_move import Stack

        bg = np.full((80, 100, 3), (30, 35, 45), np.uint8)
        src = bg.copy()
        body = np.zeros((80, 100), bool)
        body[20:60, 20:55] = True
        spark = np.zeros((80, 100), bool)
        spark[10:12, 75:77] = True                       # tiny 4-px spark in the finder's outline
        body |= spark
        src[body] = (240, 200, 60)
        crumb = np.zeros((80, 100), bool)
        crumb[5:8, 5:8] = True                           # detached loose crumb completely outside outline
        src[crumb] = (180, 150, 120)
        cov = body.astype(np.float32)
        cov[crumb] = 0.7
        lifted = layer_rounds.lift(src, bg, [dict(name="magic", mask=body)],
                                   [dict(name="bg", mask=~body, role="scene")],
                                   hole=body | crumb, covers=[(np.s_[:, :], cov)], pixel_art=False)
        item = lifted["lifted"][0]
        np.testing.assert_array_equal(item["rgba"][spark, 3], 255)
        np.testing.assert_array_equal(item["rgba"][crumb, 3], 0)
        ls = layerset.LayerSet(100, 80)
        ls.add("bg", lifted["after"], role="background")
        ls.add("magic", item["rgba"], role="element")
        settle_matte_rims(ls, src, {"magic": item["matte_rim"]})
        self.assertLessEqual(rest_error(ls, src)["max"], 1)
        if "magic_rim_rest" in ls.names():
            self.assertFalse(Stack(ls)._moved("magic_rim_rest", {}, {"magic": (8, 0)})[0].any())

    def test_apply_lift_to_layerset_protects_matte_rim_from_restore_exact(self):
        import layer_steps
        from layer_cleanup import rest_error
        from layer_move import Stack

        bg = np.full((40, 50, 3), 200, np.uint8)
        src = bg.copy()
        body = np.zeros((40, 50), bool)
        body[8:32, 10:40] = True
        src[body] = (60, 75, 90)
        src[12:28, 10] = (160, 165, 170)
        cov = body.astype(np.float32)
        cov[12:28, 10] = 0.3

        bg_rgba = np.dstack([bg.copy(), np.where(body, 0, 255).astype(np.uint8)])
        fg_rgba = np.dstack([src.copy(), np.where(body, 255, 0).astype(np.uint8)])
        tree = {
            "schema": "artpipe.parttree/1", "width": 50, "height": 40,
            "parts": [
                {"name": "ground", "id": "L1", "role": "scene", "word": "ground", "parent": None},
                {"name": "ink", "id": "L2", "role": "object", "word": "ink", "parent": None},
            ],
        }
        ls = layerset.LayerSet(50, 40, tree=tree)
        ls.add("ground", bg_rgba, id="L1", role="background", z=0.0)
        ls.add("ink", fg_rgba, id="L2", role="element", z=1.0)
        layer_steps._apply_lift_to_layerset(
            ls, src, "ink", bg.copy(), candidate_id="whole_1", engine="klein-4b", seed=17,
            cut=lambda crops: [
                np.where((c == (160, 165, 170)).all(axis=2), 0.3, (c[..., 0] < 100).astype(np.float32)).astype(np.float32)
                for c in crops
            ],
            look=False,
        )
        np.testing.assert_allclose(ls.get("ink").rgba[12:28, 10, 3], 77, atol=1)
        self.assertLessEqual(rest_error(ls, src)["max"], 1)
        if "ink_rim_rest" in ls.names():
            self.assertFalse(Stack(ls)._moved("ink_rim_rest", {}, {"ink": (6, 0)})[0].any())

    def test_a_thing_that_is_gone_before_its_round_is_passed_over(self):
        first, second, ground, rows, tree, ball, box = scene(0.5)
        h, w = first.shape[:2]
        import layer_build
        with unittest.mock.patch.object(layer_build, "owners", side_effect=lambda now, after, hole, rest, **_: [
                {**r, "made": np.zeros((h, w), bool), "box": [0, 0, w, h]} for r in rest if r["name"] != "box"]):
            layers, told = layer_rounds.run(first, rows, tree, runner=Model(self.tmp.name, [ground]))
        self.assertEqual([f["lifted"] for f in told["rounds"]], [["ball"]])
        self.assertIn("ball", layers.names())

    def test_beyond_empty_masks_and_child_shadow_stay_clean(self):
        # Empty masks into layer_matte.beyond must not crash.
        blank = np.zeros((32, 32, 3), np.uint8)
        b, s = layer_matte.beyond(blank, blank, [], [], np.zeros((32, 32), bool))
        self.assertFalse(b.any() or s.any())
        # A shadow row naming a child part (coat, parent=man) leaves with man_shadow and must not emit a false fault.
        bg = np.full((120, 140, 3), (180, 180, 170), np.uint8)
        man_m = np.zeros((120, 140), bool); man_m[20:85, 45:85] = True
        coat_m = np.zeros((120, 140), bool); coat_m[35:75, 47:83] = True
        sh_m = np.zeros((120, 140), bool); sh_m[75:105, 55:105] = True
        pic = bg.copy()
        pic[sh_m] = (90, 90, 85)
        pic[man_m] = (200, 160, 130)
        pic[coat_m] = (50, 70, 160)
        rows = [
            {"name": "man", "word": "man", "role": "character", "mask": man_m & ~coat_m, "parent": None, "depth": [0.8, 0.9], "score": 1.0},
            {"name": "coat", "word": "coat", "role": "clothing", "mask": coat_m, "parent": "man", "depth": [0.85, 0.92], "score": 1.0},
            {"name": "coat_sh", "word": "shadow", "role": "shadow", "mask": sh_m, "parent": None, "of": "coat", "depth": [0.1, 0.2], "score": 1.0},
            {"name": "floor", "word": "floor", "role": "scene", "mask": ~(man_m | coat_m), "parent": None, "depth": [0.1, 0.2], "score": 1.0},
        ]
        tree = {"schema": "artpipe.parttree/1", "width": 140, "height": 120, "questions": [], "orders": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": r["parent"], "of": r.get("of"), "over": [], "say": r["word"]} for r in rows]}
        lay, out_t = layer_rounds.run(pic, rows, tree, runner=None)
        self.assertIn("man_shadow", lay.names())
        self.assertEqual([o for p in out_t["parts"] for o in p.get("open", []) if o.get("check") == "shade"], [])

    def test_the_same_picture_is_planned_the_same_way_each_time(self):
        import os
        import subprocess

        code = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); import layer_rounds as r\n"
                "m = [np.zeros((90, 300), bool) for _ in range(12)]\n"
                "for k in range(9): m[k][20:60, 5 + 30 * k:35 + 30 * k] = True\n"
                "for k in range(3): m[9 + k][30 * k:30 * k + 30] = ~np.any(m[:9], axis=0)[30 * k:30 * k + 30]\n"
                "rows = [dict(name=f'n{k}', role='object' if k < 9 else 'scene', mask=x, parent=None) for k, x in enumerate(m)]\n"
                "orders = [dict(front=f'n{k}', behind=f'n{k + 1}', at=[0, 0, 9, 9]) for k in range(8)]\n"
                "print(r.plan(rows, dict(orders=orders), budget=3))")
        told = {subprocess.run([sys.executable, "-c", code, str(ROOT / "tools/artpipe")], env={**os.environ, "PYTHONHASHSEED": str(k)},
                               capture_output=True, text=True, check=True).stdout for k in range(4)}
        self.assertEqual(len(told), 1, told)

    def test_two_rings_of_covers_are_cut_one_after_the_other(self):
        ring = {("a", "b"): 1, ("b", "a"): 9, ("a", "c"): 2, ("c", "a"): 8}
        levels = layer_rounds._levels(["a", "b", "c"], ring, {"b": 0, "c": 1, "a": 2})
        self.assertEqual(set(levels), {"a", "b", "c"})
        self.assertGreater(levels["a"], max(levels["b"], levels["c"]))

    def test_a_cover_that_is_not_lifted_yet_covers_nothing(self):
        self.assertEqual(layer_rounds._mask_of([], "hat", (4, 6)).shape, (4, 6))

    def test_the_budget_is_never_exceeded(self):
        rows = []
        for k in range(60):                             # side by side, nothing covers anything
            m = np.zeros((H, W), bool)
            m[10 + 50 * (k // 10):40 + 50 * (k // 10), 10 + 40 * (k % 10):40 + 40 * (k % 10)] = True
            rows.append({"name": f"chip_{k}", "role": "object", "mask": m, "parent": None})
        rows.append({"name": "table", "role": "scene", "mask": ~np.any([r["mask"] for r in rows], axis=0), "parent": None})
        for budget, rounds in ((20, 10), (8, 8), (3, 3), (1, 1)):
            told = layer_rounds.plan(rows, {"orders": []}, budget=budget)["rounds"]
            with self.subTest(budget=budget):
                self.assertEqual(len(told), rounds)
                self.assertEqual(sorted(n for r in told for n in r), sorted(r["name"] for r in rows[:60]))
        todo = {"rounds": [["a"], ["b"]]}
        self.assertFalse(layer_rounds._late(todo, "c", 2, 2))
        self.assertTrue(layer_rounds._late(todo, "c", 2, 3))
        self.assertEqual(todo["rounds"], [["a"], ["b"], ["c"]])

    def test_every_thing_is_whole_and_the_stack_gives_the_picture_back(self):
        first, second, ground, ball, box, model, layers, tree = self.taken_apart()
        self.assertEqual((model.calls, len(model.asked)), (2, 8))      # four drawings for each
        self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - first).max(), 1)
        self.assertEqual(layers.validate(), [])
        whole = layers.get("box").alpha > 127
        self.assertGreater((whole & box).sum() / (whole | box).sum(), .95)
        hidden = ball & box
        self.assertLess(np.abs(layers.get("box").rgba[..., :3].astype(int) - second)[hidden & whole].mean(), 14)       # its palette is the picture's
        self.assertLess(np.abs(layers.get("wall").rgba[..., :3].astype(int) - ground)[box].mean(), 11)
        # Ball and box have the same stripes, so the shared check may hint that the ball still stands. The pixels above say it does not.
        self.assertEqual({o["check"] for p in tree["parts"] for o in p.get("open", ())} - {"left", "outline"}, {"unseen"})

    def test_a_neighbour_the_model_took_too_is_no_shadow(self):
        first, second, ground, rows, tree, ball, box = scene(0.5)
        model = Model(self.tmp.name, [ground, ground])  # asked for the ball alone it takes the box as well
        layers, _ = layer_rounds.run(first, rows, tree, runner=model)
        seen = layer_paint.grown(box & ~ball) & box & ~layer_paint.grown(ball, .02)
        self.assertLess(np.abs(layers.get("box").rgba[..., :3].astype(int) - first)[seen].mean(), 6)
        self.assertGreater(layers.get("box").alpha[seen].mean(), 245)
        for name in layers.names():
            if name.endswith("_shadow"):
                self.assertLess((layers.get(name).alpha[seen] > 12).mean(), .05)

    def test_redo_touches_one_layer_only(self):
        first, second, ground, ball, box, model, layers, tree = self.taken_apart()
        again = thing(ground, box, (190, 160, 60))
        other = Model(tempfile.mkdtemp(dir=self.tmp.name), [again])
        new, told = layer_rounds.redo(layers, tree, [{"name": "box", "say": "one yellow box"}], runner=other)
        self.assertIn("one yellow box", other.asked[0]["prompt"])
        for la in layers.layers:
            same = np.array_equal(la.rgba, new.get(la.name).rgba)
            if layers.rest_patch_carrier(la) != "box":      # its corrections at rest may follow the new paint
                self.assertEqual(same, la.name != "box", la.name)
        np.testing.assert_array_equal(new.composite(), layers.composite())
        with self.assertRaisesRegex(ValueError, "no layer"):
            layer_rounds.redo(layers, tree, [{"name": "roof"}], runner=other)

    def test_a_second_redo_replaces_the_correction_of_the_first(self):
        first, second, ground, ball, box, model, layers, tree = self.taken_apart()
        carriers = []
        for n, colour in enumerate(((190, 160, 60), (60, 160, 190), (160, 60, 190))):
            layers, tree = layer_rounds.redo(layers, tree, [{"name": "box", "seed": 100 + n}], runner=Model(tempfile.mkdtemp(dir=self.tmp.name), [thing(ground, box, colour)]),
                                             changed=(changed := set()))
            self.assertLessEqual({la.name for la in layers.layers if la.extra.get("rest_delta")}, changed)
            on = [layers.rest_patch_carrier(la) for la in layers.layers if la.extra.get("rest_delta")]
            self.assertEqual(len(on), len(set(on)), on)
            carriers.append(len(layers.rest_patches()))
            np.testing.assert_allclose(layers.composite()[..., :3], first, atol=1)
        self.assertGreater(carriers[0], 0)
        self.assertLessEqual(max(carriers), carriers[0])

    @staticmethod
    def warm(picture):
        """A drawing that sees every colour a little warmer and sets everything three pixels to the right."""
        moved = np.pad(picture, ((0, 0), (3, 0), (0, 0)), mode="edge")[:, :-3]
        return np.clip(moved.astype(int) + (8, -9, -20), 0, 255).astype(np.uint8)

    def as_joined(self, layer, new, joined, raw):
        """New paint of `layer` is that of the joined picture, within one level, and not that of the raw drawing."""
        self.assertGreater(int(new.sum()), 200, layer.name)
        apart = lambda picture: np.abs(layer.rgba[new][:, :3].astype(int) - picture[new]).max(axis=1)  # noqa: E731
        self.assertLessEqual(int(np.min([apart(p) for p in joined], axis=0).max()), 1, layer.name)
        self.assertGreater(apart(raw).mean(), 3, layer.name)

    def test_the_rounds_and_redo_lay_the_joined_paint_of_a_warmer_and_shifted_drawing(self):
        first, second, ground, rows, tree, ball, box = scene(0.5)
        joined, hidden = [], layer_paint.hidden

        def noted(*args, **more):
            out = hidden(*args, **more)
            joined.append(out[0][..., :3].copy())
            return out

        with unittest.mock.patch.object(layer_paint, "hidden", noted), unittest.mock.patch.object(seam_cut, "find_seam", wraps=seam_cut.find_seam) as cuts:
            layers, done = layer_rounds.run(first, rows, tree, runner=Model(self.tmp.name, [self.warm(second), self.warm(ground)]), cut=coloured)
            for name, raw in (("box", second), ("wall", ground)):
                layer = layers.get(name)
                covered = (ball if name == "box" else ball | box) & (layer.alpha == 255) & (layer.made > 0)
                self.as_joined(layer, covered, joined, self.warm(raw))
            joined.clear()
            old = layers.get("box").rgba.copy()
            again = self.warm(thing(ground, box, (190, 160, 60)))
            new, _ = layer_rounds.redo(layers, done, [{"name": "box"}], runner=Model(self.tmp.name, [again]))
        layer = new.get("box")
        self.as_joined(layer, (layer.alpha == 255) & np.any(layer.rgba != old, axis=2), joined, again)
        self.assertTrue(cuts.call_args_list and all(c.kwargs["joined"] for c in cuts.call_args_list))      # never laid over or matched twice

    def test_redo_keeps_the_old_paint_when_nothing_is_drawn(self):
        _, _, ground, _, _, _, layers, tree = self.taken_apart()
        before = layers.get("box").rgba.copy()
        with self.assertRaisesRegex(RuntimeError, "not painted again"):
            layer_rounds.redo(layers, tree, [{"name": "box", "say": "violet slate"}],
                              runner=Model(self.tmp.name, [None]))
        np.testing.assert_array_equal(layers.get("box").rgba, before)

    def test_redo_clears_repainted_faults_includes_small_covers_keeps_choices_and_hands_recipe(self):
        from unittest import mock
        import layer_fill_model
        import layer_saves
        import layer_steps
        import layerset

        first, second, ground, ball, box, _, layers, tree = self.taken_apart()
        # 1. Circular ball cover over box: redo with explicit take clears old 'unseen' fault!
        box_part = next(p for p in tree["parts"] if p["name"] == "box")
        repaint_box = next(o["at"] for o in box_part["open"] if o["check"] == "unseen")
        box_part["open"].extend([
            {"check": "also_gone", "at": repaint_box, "say": "inside repaint"},
            {"check": "also_gone", "at": [0, 0, 4, 4], "say": "outside repaint"},
        ])
        box_open_before = [o["check"] for o in box_part["open"]]
        self.assertIn("unseen", box_open_before)
        alt_box = thing(ground, box, (40, 200, 80))
        with tempfile.TemporaryDirectory() as td:
            saves = layer_saves.Saves(Path(td) / "rounds")
            _, tree_r = layer_rounds.redo(layers, tree,
                                          [{"name": "box", "say": "green box", "take": "whole_1"},
                                           {"name": "wall", "say": "brick wall", "take": "whole_1"}],
                                          runner=Model(self.tmp.name, [alt_box, ground]), kept=saves.choice(1))
            box_open_after = next(p for p in tree_r["parts"] if p["name"] == "box")["open"]
            self.assertNotIn("unseen", [note["check"] for note in box_open_after])
            self.assertEqual([note["say"] for note in box_open_after if note["check"] == "also_gone"], ["outside repaint"])
            # Choice files of box and wall are kept apart (no overwrite on shared 'ball' cover).
            choices = sorted(p.name for p in (Path(td) / "rounds/choice").glob("*.png"))
            self.assertTrue(any(c.startswith("01_box_") for c in choices), choices)
            self.assertTrue(any(c.startswith("01_wall_") for c in choices), choices)

        # 2. Small covers (<5% of hole) are included AND 25 small covers (each 4%) do not fail.
        ls = layerset.LayerSet(WS, HS, profile="scene")
        mm = np.zeros((HS, WS), np.uint8)
        covers = []
        for i in range(25):
            m = np.zeros((HS, WS), bool)
            m[25:33, 5 + 8 * i:11 + 8 * i] = True
            mm[m] = 1
            covers.append((f"dot_{i}", m))
        ls.add("wall", np.dstack([ground, np.full((HS, WS), 255, np.uint8)]), z=0.0, role="background", made=mm, ways=[{"way": "redraw", "seed": 1}])
        for idx, (nm, m) in enumerate(covers, 1):
            ls.add(nm, np.dstack([np.full((HS, WS, 3), 80, np.uint8), np.where(m, 255, 0).astype(np.uint8)]), z=float(idx))
        t25 = {"parts": [{"name": "wall", "word": "wall", "role": "scene", "parent": None}] +
               [{"name": nm, "word": "dot", "role": "object", "parent": None} for nm, _ in covers], "orders": []}
        painted = np.full((HS, WS, 3), (40, 80, 220), np.uint8)
        ls_r, _ = layer_rounds.redo(ls, t25, [{"name": "wall", "say": "blue wall", "take": "whole_1"}],
                                    runner=Model(self.tmp.name, [painted]))
        self.assertGreater(np.any(ls_r.get("wall").rgba[mm > 0, :3] != ground[mm > 0], axis=-1).mean(), 0.9)

        # 3. run_rounds redo hands carried recipe on to layer_rounds.redo.
        fake_recipe = {"engine": "source", "family": "sdxl", "checkpoint": "demo.safetensors", "facts": {}}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            layers_copy = layers.copy()
            layers_copy.source["recipe"] = fake_recipe
            layers_copy.save(root / "in")
            seen_recipes = []
            real_redo = layer_rounds.redo

            def spy_redo(*args, **kw):
                seen_recipes.append(kw.get("recipe"))
                return real_redo(*args, **{**kw, "recipe": None})

            step = {"id": "r", "kind": "layerise", "layerset": "in/layerset.json", "redo": [{"name": "box", "take": "whole_1"}],
                    "look": False, "formats": ["png"]}
            with mock.patch.object(layer_fill_model, "render_runner", return_value=Model(self.tmp.name, [alt_box])), \
                    mock.patch("layer_fill_shared._is_own_diffusion_recipe", side_effect=lambda r: bool(r)), \
                    mock.patch.object(layer_rounds, "redo", side_effect=spy_redo):
                layer_steps.run_layerise(step, root / "out", lambda p: root / p, render=object())
            self.assertEqual(seen_recipes, [fake_recipe])

    def test_empty_proposal_preserves_source_and_uses_an_explicit_background(self):
        rgb = wall("grass")[:37, :61]
        a = np.full(rgb.shape[:2], 113, np.uint8)
        source = np.dstack((rgb, a))
        layers, tree = layer_rounds.run(source, [], {"parts": [], "orders": []})
        self.assertEqual(layers.names(), {"background"})
        self.assertEqual(tree["parts"][0]["name"], "background")
        np.testing.assert_array_equal(layers.composite(), source)

    def test_stacked_soft_layers_share_the_source_alpha_once(self):
        import layerset

        lay = layerset.LayerSet(41, 29, profile="scene")
        src_alpha = np.broadcast_to(np.arange(41, dtype=np.uint8) * 6, (29, 41))
        lay.add("mint ground", np.full((29, 41, 4), (20, 185, 83, 255), np.uint8))
        lay.add("teal glass", np.full((29, 41, 4), (20, 185, 83, 197), np.uint8))
        layer_rounds._source_opacity(lay, src_alpha)
        np.testing.assert_array_equal(lay.composite()[..., 3], src_alpha)

    def test_a_plate_keeps_its_own_opacity_under_a_thing(self):
        import layer_cleanup
        import layerset

        ground, vase, ghost, haze = wall("grass"), disc(120, 160, 45), disc(300, 110, 40), disc(330, 250, 30)
        before = thing(thing(thing(ground, vase, (200, 60, 60)), ghost, (90, 90, 220)), haze, (180, 170, 90))
        pane = np.linspace(60, 160, W)[None].repeat(H, 0)           # a pane that is more solid to the right
        alpha = pane.copy()
        alpha[vase] = 255                                           # a solid thing before it
        alpha[ghost] = 255 * (1 - (1 - .5) * (1 - pane[ghost] / 255))       # a half solid one
        alpha[haze] = pane[haze] * .5                               # and one that no ground of this opacity can have behind it
        src = np.dstack([before, np.rint(alpha)]).astype(np.uint8)
        lay = layerset.LayerSet(W, H, profile="scene")
        lay.add("pane", np.dstack([ground, np.full((H, W), 255, np.uint8)]))
        lay.add("things", np.dstack([before, np.where(vase | ghost | haze, 255, 0).astype(np.uint8)]))
        told = layer_rounds._source_opacity(lay, src[..., 3])
        self.assertEqual([n for n, _ in told], ["pane"])
        self.assertTrue(told[0][1][0] >= 298 and told[0][1][3] <= 282)
        layer_cleanup.restore_exact(lay, src, 1)
        self.assertTrue(layer_cleanup.rest_error(lay, src)["ok"])
        for name, place, limit in (("vase", vase, 6), ("ghost", ghost, 6)):
            with self.subTest(name=name):
                self.assertLess(np.abs(lay.get("pane").alpha[place] - pane[place]).max(), limit)
        self.assertLess(np.abs(lay.get("things").alpha[ghost] / 255 - .5).max(), .06)
        self.assertEqual(lay.get("pane").alpha[haze].max(), 0)
        self.assertTrue((lay.get("things").alpha[vase] == 255).all())

    def test_a_chain_of_covers_fits_the_budget_and_says_what_was_not_drawn(self):
        rows, orders, taken = [], [], np.zeros((H, W), bool)
        for k in range(8):                              # eight cards, each over the next
            m = np.zeros((H, W), bool)
            m[60:200, 20 + 45 * k:90 + 45 * k] = True
            rows.append({"name": f"card_{k}", "role": "object", "mask": m & ~taken, "parent": None})
            taken |= m
            if k:
                orders.append({"front": f"card_{k - 1}", "behind": f"card_{k}", "at": [0, 0, 9, 9]})
        rows.append({"name": "table", "role": "scene", "mask": ~taken, "parent": None})
        full = layer_rounds.plan(rows, {"orders": orders}, budget=20)
        self.assertEqual((len(full["rounds"]), full["slivers"]), (8, []))
        short = layer_rounds.plan(rows, {"orders": orders}, budget=3)
        self.assertLessEqual(len(short["rounds"]), 3)
        self.assertEqual(sorted(n for r in short["rounds"] for n in r), sorted(r["name"] for r in rows[:8]))
        self.assertTrue(short["slivers"])
        self.assertEqual(short["seconds"], short["edits"] * layer_rounds.SECONDS)

    def test_same_descriptions_told_apart_and_open_points_named_once(self):
        import layer_steps

        def rect(x, y, w, h):
            m = np.zeros((H, W), bool)
            m[y:y + h, x:x + w] = True
            return m

        # 1. Two crates in the same ninth of the frame: different sizes -> larger/smaller; same size -> left/right.
        m_big = rect(20, 20, 50, 50)
        m_small = rect(60, 20, 18, 18)
        tree2 = {"parts": [
            {"name": "crate_1", "word": "crate", "role": "object", "say": "wooden crate"},
            {"name": "crate_2", "word": "crate", "role": "object", "say": "wooden crate"},
            {"name": "wall", "word": "wall", "role": "scene", "say": "wall"},
        ]}
        told_sz = layer_rounds._told(["crate_1", "crate_2"], [m_big, m_small], [{"name": "wall", "role": "scene", "mask": ~(m_big | m_small)}], tree2, (0, 0, W, H))
        names_sz = [t["name"] for t in told_sz]
        self.assertEqual(len(set(names_sz)), 2)
        self.assertTrue(names_sz[0].startswith("larger ") and names_sz[1].startswith("smaller "), names_sz)

        # Three equal-sized signs in the same ninth -> leftmost / 2nd from left / rightmost.
        s1, s2, s3 = rect(10, 10, 20, 20), rect(45, 12, 20, 20), rect(80, 11, 20, 20)
        tree3 = {"parts": [
            {"name": "sign_1", "word": "sign", "role": "object", "say": "sign"},
            {"name": "sign_2", "word": "sign", "role": "object", "say": "sign"},
            {"name": "sign_3", "word": "sign", "role": "object", "say": "sign"},
            {"name": "wall", "word": "wall", "role": "scene", "say": "wall"},
        ]}
        told3 = layer_rounds._told(["sign_1", "sign_2", "sign_3"], [s1, s2, s3], [{"name": "wall", "role": "scene", "mask": ~(s1 | s2 | s3)}], tree3, (0, 0, W, H))
        names3 = [t["name"] for t in told3]
        self.assertEqual(len(set(names3)), 3)
        self.assertEqual([n.split(" sign")[0] for n in names3], ["leftmost", "2nd from left", "rightmost"])

        # One lifted rock vs one staying rock in the same ninth -> still told apart.
        r_top, r_bot = rect(20, 10, 22, 22), rect(20, 50, 22, 22)
        tree_rest = {"parts": [
            {"name": "rock_1", "word": "rock", "role": "object", "say": "rock"},
            {"name": "rock_2", "word": "rock", "role": "object", "say": "rock"},
            {"name": "wall", "word": "wall", "role": "scene", "say": "wall"},
        ]}
        told_r = layer_rounds._told(["rock_1"], [r_top],
                                    [{"name": "rock_2", "role": "object", "mask": r_bot}, {"name": "wall", "role": "scene", "mask": ~(r_top | r_bot)}],
                                    tree_rest, (0, 0, W, H))
        self.assertTrue(told_r[0]["name"].startswith("upper "), told_r[0]["name"])

        # 2. A wide small_things group spanning two sides must not blame an unrelated layer inside its bbox,
        #    while a shared open point across two genuinely touched layers is named once in open_faults().
        bg = wall("lines")
        left_obj = rect(20, 120, 24, 24)
        right_obj = rect(360, 120, 24, 24)
        mid_big = rect(140, 80, 140, 140)
        pic = thing(thing(thing(bg, left_obj, (210, 50, 40)), right_obj, (40, 210, 50)), mid_big, (50, 60, 210))
        wall_l = np.zeros((H, W), bool)
        wall_l[:, :220] = True
        wall_r = ~wall_l
        # Small left & right objects stay in small_things_1 (runner=None -> smear open fault at spanning bbox [12..392]);
        # mid_big is big (>= 2%) and gets its own CPU continue way. Both walls share the small_things_1 fault,
        # while mid_big's fault is only on walls touched by mid_big — and open_faults names each open point once!
        rows = [
            {"name": "left_dot", "word": "dot", "role": "object", "mask": left_obj, "parent": None, "depth": [.8, .9], "score": 1.0},
            {"name": "right_dot", "word": "dot", "role": "object", "mask": right_obj, "parent": None, "depth": [.8, .9], "score": 1.0},
            {"name": "mid_box", "word": "box", "role": "object", "mask": mid_big, "parent": None, "depth": [.8, .9], "score": 1.0},
            {"name": "wall_l", "word": "wall", "role": "scene", "mask": wall_l & ~(left_obj | right_obj | mid_big), "parent": None, "depth": [.1, .2], "score": 1.0},
            {"name": "wall_r", "word": "wall", "role": "scene", "mask": wall_r & ~(left_obj | right_obj | mid_big), "parent": None, "depth": [.1, .2], "score": 1.0},
        ]
        tree_o = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "orders": [],
                  "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows]}
        _, out_tree = layer_rounds.run(pic, rows, tree_o, runner=None)
        sentences = layer_steps.open_faults(out_tree)
        # Exactly 2 distinct open points (mid_box + small_things_1), NOT 4 repeated sentences across wall_l & wall_r.
        self.assertEqual(len(sentences), 2, sentences)
        self.assertTrue(all("wall_l, wall_r:" in s for s in sentences), sentences)
        # Check open_ways prevents a wide group from blaming a layer whose painted pixels belong only to another edit.
        mid_only_wall = np.zeros((H, W), bool)
        mid_only_wall[60:240, 120:300] = True
        outer_wall = ~mid_only_wall
        rows2 = [
            {"name": "left_dot", "word": "dot", "role": "object", "mask": left_obj, "parent": None, "depth": [.8, .9], "score": 1.0},
            {"name": "right_dot", "word": "dot", "role": "object", "mask": right_obj, "parent": None, "depth": [.8, .9], "score": 1.0},
            {"name": "mid_box", "word": "box", "role": "object", "mask": mid_big, "parent": None, "depth": [.8, .9], "score": 1.0},
            {"name": "center_wall", "word": "wall", "role": "scene", "mask": mid_only_wall & ~mid_big, "parent": None, "depth": [.1, .2], "score": 1.0},
            {"name": "outer_wall", "word": "wall", "role": "scene", "mask": outer_wall & ~(left_obj | right_obj | mid_big), "parent": None, "depth": [.1, .2], "score": 1.0},
        ]
        tree_o2 = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "orders": [],
                   "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows2]}
        _, out_tree2 = layer_rounds.run(pic, rows2, tree_o2, runner=None)
        by_part = {p["name"]: p.get("open", []) for p in out_tree2["parts"]}
        # center_wall sits strictly inside the spanning bbox of left_dot+right_dot, yet only mid_box painted center_wall!
        self.assertEqual(len(by_part["center_wall"]), 1, by_part["center_wall"])
        self.assertEqual(len(by_part["outer_wall"]), 1, by_part["outer_wall"])
        self.assertNotEqual(by_part["center_wall"][0]["at"], by_part["outer_wall"][0]["at"])


class SavesTest(unittest.TestCase):
    def test_advances_only_through_an_identical_completed_round(self):
        from layer_saves import Saves

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            saved = Saves(root / "old")
            saved.reuse_rounds = True
            saved.findings = "same model, settings, code and source"
            pick = {"round": 1, "thing": "box", "take": "whole_1"}
            settings = {"rounds": 3, "picks": [pick]}
            saved.save(0, {"left": np.ones((2, 2), np.uint8)}, settings)
            saved.save(1, {"left": np.zeros((2, 2), np.uint8)}, settings, complete=True)
            saved.save(2, {}, settings)  # an unanswered sheet is not a completed round
            for index, (findings, answer, advanced) in enumerate([
                (saved.findings, {"picks": [pick]}, [1]),
                (saved.findings, {"picks": [{**pick, "take": "tight_1"}]}, []),
                ("changed source or model", {"picks": [pick]}, []),
                (saved.findings, {"picks": [pick], "review_rounds": True}, []),
            ]):
                with self.subTest(index=index):
                    resumed = Saves(root / f"r{index}", saved.folder / "00.json")
                    resumed.reuse_rounds, resumed.findings = True, findings
                    resumed.state(keep=True)
                    self.assertEqual(resumed.advance(answer), advanced)
                    self.assertEqual(resumed.start["round"], int(bool(advanced)))
                    self.assertEqual(int(resumed.state()["left"].sum()), 0 if advanced else 4)
                    self.assertEqual((resumed.folder / "01.json").is_file(), bool(advanced))
                    self.assertFalse((resumed.folder / "02.json").is_file())

    """Finished rounds on disk: a split goes on from the last one and ends as if it had never stopped."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def model(self, drawings):
        folder = Path(tempfile.mkdtemp(dir=self.root))
        return Model(folder, drawings)

    def same(self, one, two):
        self.assertEqual(one.names(), two.names())
        for a in one.layers:
            b = two.get(a.name)
            np.testing.assert_array_equal(a.rgba, b.rgba)
            np.testing.assert_array_equal(np.zeros(1) if a.made is None else a.made, np.zeros(1) if b.made is None else b.made)
            self.assertEqual((a.ways, a.z, a.blend, a.role), (b.ways, b.z, b.blend, b.role))

    def test_reviewed_unowned_paint_can_be_placed_and_resumed(self):
        import layer_leftovers
        from layer_saves import Saves

        source, second, ground, rows, tree, ball, box = scene()
        yy, xx = np.indices(ball.shape)
        trace = (xx > 368) & (xx < 385) & (yy > 179) & (yy < 203) & ~ball & ~box
        source[trace] = second[trace] = (156, 38, 27)
        rows, added = layer_leftovers.scene_paint(rows, tree, trace)
        self.assertEqual(added, int(trace.sum()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cache = Saves(path / "first")
            observed = []

            def review(picture, remaining, doc, number):
                observed.append((number, layer_leftovers.ledger(picture, remaining, doc)[0]))

            _, preview = layer_rounds.run(source, rows, tree, runner=Model(path, [second]), saves=cache,
                                          review_rounds=True, review=review, picks={1: {"ball": "whole_1"}})
            self.assertEqual(preview["next_round"], 2)
            self.assertEqual(observed[0][0], 1)
            mark = observed[0][1][0]["piece"]
            _, finished = layer_rounds.run(
                source, [], {}, runner=Model(path, [ground]), saves=Saves(path / "second", path / "first/01.json"),
                give_to=[{"piece": mark, "to": "box"}],
            )
            self.assertEqual(finished["give_to"]["moved_px"], added)
            self.assertEqual([r["lifted"] for r in finished["rounds"]], [["ball"], ["box"]])

    def test_a_round_waits_for_the_choice_and_ends_as_if_it_had_been_given_at_once(self):
        from layer_saves import Saves

        source, second, ground, rows, tree, _, _ = scene()
        offers = []
        ask = dict(review_rounds=True, offer=lambda number, rec, picture, tree_: offers.append((number, picture.copy(), [t["id"] for t in rec["waiting"]], rec["last"])))
        first = self.model([second])
        saves = Saves(self.root / "a")
        layers, waits = layer_rounds.run(source, rows, tree, runner=saves.runner(first), saves=saves, **ask)
        self.assertEqual((waits["next_round"], waits["waiting"]["round"], waits.get("rounds")), (1, 1, []))
        np.testing.assert_array_equal(layers.composite()[..., :3], source)              # nothing was taken off
        none, next_ = self.model([None]), self.model([ground])
        saves = Saves(self.root / "b", self.root / "a/00.json")
        steps = lambda s, seed: (none if saves.cached(s[0], seed) else next_)(s, seed)  # noqa: E731
        _, waits = layer_rounds.run(source, [], {}, runner=saves.runner(steps), saves=saves, picks={1: {"ball": "tight_1"}}, **ask)
        self.assertEqual(none.asked, [])
        self.assertEqual((waits["next_round"], [r["lifted"] for r in waits["rounds"]]), (2, [["ball"]]))
        saves = Saves(self.root / "c", self.root / "b/01.json")
        looked, done = layer_rounds.run(source, [], {}, runner=saves.runner(none), saves=saves, picks={2: {"box": "whole_2"}}, **ask)
        self.assertEqual((none.asked, done.get("next_round"), [r["unseen"] for r in done["rounds"]]), ([], None, [[], []]))
        self.assertEqual([(n, ids, last) for n, _, ids, last in offers], [(1, ["ball"], 0), (2, ["box"], 1)])
        at_once, _ = layer_rounds.run(source, rows, tree, runner=self.model([second, ground]), picks={1: {"ball": "tight_1"}, 2: {"box": "whole_2"}})
        self.same(at_once, looked)

    def test_an_answer_takes_only_a_drawing_of_the_sheet_it_was_made_on(self):
        from layer_saves import Saves

        source, second, _, rows, tree, ball, _ = scene(.5)
        other, offers = second.copy(), []
        near = layer_paint.grown(ball, .01)
        other[near] = np.roll(second, 9, axis=0)[near]
        offer = lambda number, rec, picture, tree_: offers.append(rec["waiting"][0])  # noqa: E731

        def go(name, drawing, **more):
            """(what the round lifted, the sheet that waits)"""
            saves, had = Saves(self.root / name, self.root / "a/00.json") if name != "a" else Saves(self.root / "a"), len(offers)
            _, out = layer_rounds.run(source, rows if name == "a" else [], tree if name == "a" else {}, runner=saves.runner(self.model([drawing])),
                                      saves=saves, review_rounds=True, offer=offer, **more)
            return [r["lifted"] for r in out["rounds"]], offers[had] if len(offers) > had else None

        take, again = {1: {"ball": "whole_1"}}, {1: {"ball": {"round": 1, "thing": "ball", "seed": 92}}}
        _, first = go("a", second)
        self.assertEqual(go("b", None, picks=take, signs={1: {"ball": first["sheet"]}})[0], [["ball"]])
        self.assertEqual(go("c", None, picks=take)[0], [["ball"]])                       # the drawings of the first sheet, untouched
        lifted, fresh = go("d", other, picks=take, again=again)                          # the pick is older than the drawings
        self.assertEqual((lifted, fresh["stale"], fresh["sheet"] != first["sheet"]), ([], "whole_1", True))
        self.assertFalse(any(d.get("taken") for d in fresh["drawings"]))
        self.assertEqual(go("e", other, picks=take, again=again, signs={1: {"ball": first["sheet"]}})[0], [])
        self.assertEqual(go("f", other, picks=take, again=again, signs={1: {"ball": fresh["sheet"]}})[0], [["ball"]])
        lifted, same_pixels = go("g", second, seed=92, picks=take, signs={1: {"ball": first["sheet"]}})
        self.assertEqual((lifted, same_pixels["stale"]), ([], "whole_1"))

    def test_a_resumed_drawing_pick_needs_its_sheet_before_work(self):
        import layer_steps
        from capabilities.layerise.plan import validate

        first = {"kind": "layerise", "input": "picture.png",
                 "picks": [{"round": 1, "thing": "ball", "take": "whole_1"}]}
        validate(first)
        resumed = dict(first, resume="rounds/00.json")
        with self.assertRaisesRegex(ValueError, r'\{"round": 1, "thing": "ball", "take": "whole_1", "sheet": "1f3a90c2"\}'):
            validate(resumed)
        with self.assertRaisesRegex(ValueError, "resumed drawing pick needs the sign"):
            layer_steps.run_rounds(resumed, self.root / "must_not_run", lambda _: self.fail("resolved before validation"))
        self.assertFalse((self.root / "must_not_run").exists())
        self.assertNotIn("picks", layer_steps.inherit_round_settings({**resumed, "picks": []}, first))
        validate(dict(resumed, picks=[dict(first["picks"][0], sheet="1f3a90c2")]))

    def test_rejects_whose_inside_picks(self):
        from capabilities.layerise.plan import validate

        pick = {"round": 1, "thing": "pear", "take": "whole_2_draft_base", "sheet": "19971aff"}
        step = {"kind": "layerise", "input": "picture.png", "resume": "rounds/00.json", "picks": [pick]}
        owners = {"S1": "ground"}
        validate({**step, "whose": owners})
        with self.assertRaisesRegex(ValueError, "Put whose beside picks"):
            validate({**step, "picks": [{**pick, "whose": owners}]})

    def test_the_owner_of_a_shade_is_named_with_the_drawing(self):
        """A shade that is the cover's, the next thing's or the ground's: it goes with whom the caller names, and the drawings are the saved ones."""
        from layer_saves import Saves

        ground = wall("lines")
        y, x = np.mgrid[:H, :W]
        ground[lawn := y > 170] = (155, 180, 90)
        crate, other = (abs(x - 150) < 40) & (abs(y - 190) < 40), (abs(x - 260) < 30) & (abs(y - 200) < 30)
        shade = (x >= 190) & (x < 228) & (y > 205) & (y < 228)
        dark = ground.copy()
        dark[shade] = (74, 122, 44)
        second, bare = thing(ground, other, (110, 70, 45)), ground
        source = thing(thing(dark, crate, (120, 80, 50)), other, (110, 70, 45))
        rows = [dict(name=n, word=n, role=role, mask=m, parent=None, depth=[.1, .2], score=1.0) for n, role, m in
                (("table", "object", lawn & ~crate & ~other), ("wall", "scene", ~lawn & ~crate & ~other), ("other", "object", other), ("crate", "object", crate))]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
                "orders": [{"front": a, "behind": b, "at": [180, 200, 240, 230], "by": "test", "sure": .9} for a, b in (("crate", "other"), ("other", "table"), ("crate", "table"), ("table", "wall"))]}
        offers = []
        ask = dict(review_rounds=True, offer=lambda number, rec, picture, tree_: offers.append(rec["waiting"]))
        saves = Saves(self.root / "a")
        layer_rounds.run(source, rows, tree, runner=saves.runner(self.model([second])), saves=saves, **ask)
        self.assertTrue(offers[0][0]["shade"])
        for owner in ("crate", "other", "wall"):
            none, next_ = self.model([None]), self.model([bare])
            saves = Saves(self.root / owner, self.root / "a/00.json")
            steps = lambda s, seed: (none if saves.cached(s[0], seed) else next_)(s, seed)  # noqa: B023, E731
            said = dict(picks={1: {"crate": "whole_1", "other": "whole_1"}}, shades={1: {"crate": [(None, owner)]}})
            layers, done = layer_rounds.run(source, [], {}, runner=saves.runner(steps), saves=saves, **said, **ask)
            self.assertEqual(none.asked, [])
            of = {la.name: float((la.alpha[shade] > 20).mean()) for la in layers.layers if la.role == "shadow"}
            self.assertEqual({n for n, share in of.items() if share > .8}, set() if owner == "wall" else {f"{owner}_shadow"}, owner)
            self.assertFalse([o for p in done["parts"] for o in p.get("open") or () if o.get("check") == "shade"], owner)
            np.testing.assert_array_equal(layers.composite()[..., :3], source)
        with self.assertRaisesRegex(ValueError, "does not stand"):
            layer_rounds.run(source, rows, tree, runner=self.model([second]), picks={1: {"crate": "whole_1"}}, shades={1: {"crate": [(None, "nobody")]}})

    def test_a_round_whose_drawings_all_made_something_up_stops_unasked(self):
        from layer_saves import Saves

        source, second, ground, rows, tree, ball, _ = scene()
        clock = disc(170, 180, 20)
        wrong = thing(second, clock, (240, 230, 40))
        sees = lambda pictures, words, leave: [[{"word": "clock", "score": .9, "mask": m.astype(np.float32)}] if (m := (p[..., 0] > 200) & (p[..., 2] < 90) & clock).sum() > 300 else []  # noqa: E731
                                               for p in pictures]
        saves = Saves(self.root / "a")
        _, waits = layer_rounds.run(source, rows, tree, runner=self.model([wrong, ground]), saves=saves, things_in=sees)
        self.assertEqual((waits["next_round"], waits["waiting"]["things"][0]["all_made_up"]), (1, True))
        self.assertEqual({m["word"] for d in waits["waiting"]["things"][0]["drawings"] for m in d["marks"]}, {"clock"})
        _, waits = layer_rounds.run(source, rows, tree, runner=self.model([{"tight_2": None, "whole_2": None, "else": second}]), saves=Saves(self.root / "f"), review_rounds=True)
        self.assertEqual(sorted(d["drawing"] for d in waits["waiting"]["things"][0]["drawings"] if d["file"]), ["tight_1", "tight_1_draft_base", "whole_1", "whole_1_draft_base"])      # what failed is no choice
        # One clean drawing among them is taken, and the round goes on.
        layers, done = layer_rounds.run(source, rows, tree, runner=self.model([{"tight_2": second, "else": wrong}, ground]), things_in=sees)
        self.assertIsNone(done.get("next_round"))
        self.assertEqual([t["drawing"] for t in done["rounds"][0]["tries"] if t["taken"]], ["tight_2_draft_base"])
        # The caller's word stands above the measure; still no layer comes of what was made up.
        find = lambda after, words: [{"word": "box", "source": "test", "role": "object", "score": .9, "mask": f["mask"]} for f in sees([after], [], [])[0]]  # noqa: E731
        layers, done = layer_rounds.run(source, rows, tree, runner=self.model([wrong, ground]), things_in=sees, search=find, picks={1: {"ball": "whole_1"}})
        self.assertIsNone(done.get("next_round"))
        self.assertEqual({p["name"] for p in done["parts"] if p.get("role") == "object"} - {"ball", "box"}, set())

    def test_made_up_is_what_shows_nowhere_in_the_source(self):
        shown = ~disc(200, 160, 90)
        bench = np.zeros((H, W), bool)
        bench[170:200, 60:360] = True                     # it goes on behind the hole
        man, pocket, clock = disc(200, 160, 88) | disc(200, 270, 40), disc(200, 150, 16), disc(170, 110, 22)
        rows = [{"name": "man", "role": "character", "mask": man & shown}, {"name": "wall", "role": "scene", "mask": shown & ~man}]
        find = lambda word, mask, **more: {"word": word, "score": .8, "mask": mask.astype(np.float32), **more}  # noqa: E731
        finds = [find("bench", bench), find("man", man & ~clock), find("pocket", pocket), find("clock", clock), find("wall", ~shown, role="scene")]
        self.assertEqual([f["word"] for f in layer_rounds.made_up(finds, shown, rows)], ["clock"])
        self.assertEqual(layer_rounds.made_up(finds, shown, rows, own=disc(300, 200, 30)), [])      # another place is not this drawing's
        self.assertEqual(layer_rounds.made_up(finds, shown | clock, rows), [])

    def test_the_callers_words_and_a_changed_choice_are_kept_with_the_round(self):
        import layer_answers
        from layer_steps import inherit_round_settings as kept

        pick = lambda r, n, t: {"round": r, "thing": n, "take": t}  # noqa: E731
        say = {"round": 2, "thing": "man", "say": "the bare wall"}
        was = {"picks": [pick(1, "woman", "tight_1"), pick(2, "man", "whole_1"), pick(2, "cup", "whole_1"), pick(3, "bench", "whole_2")], "review_rounds": True}
        self.assertEqual(kept({}, was)["picks"], was["picks"])
        new = kept({"again": [say]}, was)
        self.assertEqual((new["again"], new["picks"]), ([say], [was["picks"][0], *was["picks"][2:]]))     # that one was made on other drawings
        new = kept({"picks": [pick(2, "man", "tight_2")]}, was)
        self.assertEqual(new["picks"], [was["picks"][0], pick(2, "man", "tight_2"), *was["picks"][2:]])     # the sign of its sheet says whether each still fits
        self.assertNotIn("again", layer_answers.spoken(kept({"again": [{"round": 2, "thing": "man"}]}, {"again": [say]})))

    def test_whose_the_paint_was_that_left_with_a_thing_is_asked_and_answered(self, split=False):
        import layer_leftovers
        from layer_saves import Saves

        source, second, ground, rows, tree, ball, box = scene()
        yy, xx = np.indices(ball.shape)
        trace = (xx > 335) & (xx < 362) & (yy > 175) & (yy < 203) & ~ball & ~box
        source[trace] = second[trace] = (156, 38, 27)
        if split:                                       # it lies in a rest of the wall that is known already, and does not begin it
            wall = next(r for r in rows if r["role"] == "scene")
            joined = (xx > 325) & (xx < 375) & (yy > 168) & (yy < 207) & wall["mask"]
            wall["mask"] = wall["mask"] & ~joined
            rows.append(layer_leftovers._updated(dict(wall, name=wall["name"] + "_rest", rest_of=wall["name"]), joined, None))
            tree["parts"].append({k: rows[-1].get(k) for k in ("name", "role", "rest_of", "area", "box", "depth", "parent")})
        asked, lift = [], layer_rounds.lift

        def taken_along(before, after, inside, *rest, accepted, **opts):
            if inside[0]["name"] == "box":              # the join took the drawing there, as it does where a can runs into its bench
                after, accepted = np.where(trace[..., None], ground, after), accepted | trace
            return lift(before, after, inside, *rest, accepted=accepted, **opts)

        def review(picture, remaining, doc, number, went=()):
            if went:
                asked.append((number, went, layer_leftovers.ledger(picture, remaining, doc)[0]))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with unittest.mock.patch.object(layer_rounds, "lift", taken_along):
                layers, done = layer_rounds.run(source, rows, tree, runner=Model(path, [second, ground]), saves=Saves(path / "first"), review=review)
            self.assertEqual([(n, went) for n, went, _ in asked], [(1, ["box"])])
            said = [o for p in done["parts"] for o in p.get("open", ()) if o["check"] == "whose"]
            self.assertEqual([o["piece"] for o in said], [p["piece"] for p in asked[0][2]][split:])
            self.assertGreater((layers.get("beside_box_1").rgba[..., 3][trace] == 255).mean(), .9)
            self.assertFalse(layers.get("box").rgba[..., 3][ndimage.binary_erosion(trace, iterations=3)].any())
            self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - source).max(), 1)
            _, finished = layer_rounds.run(source, [], {}, runner=Model(path, [ground]), saves=Saves(path / "second", path / "first/01.json"),
                                           give_to=[{"piece": said[0]["piece"], "to": "box"}])
            self.assertEqual(finished["give_to"]["moved_px"], int(trace.sum()))
            self.assertFalse([o for p in finished["parts"] for o in p.get("open", ()) if o["check"] == "whose"])
            wall = next(r["name"] for r in rows if r["role"] == "scene")
            with unittest.mock.patch.object(layer_rounds, "lift", taken_along):         # back to the ground, and the next removal leaves it there
                layers, back = layer_rounds.run(source, [], {}, runner=Model(path, [ground]), saves=Saves(path / "third", path / "first/01.json"),
                                                give_to=[{"piece": said[0]["piece"], "to": wall}])
            self.assertFalse([p["name"] for p in back["parts"] if p["name"].startswith("beside_")])
            np.testing.assert_array_equal(layers.get(wall).rgba[trace], np.dstack([source, np.full(trace.shape, 255, np.uint8)])[trace])

    def test_each_layer_of_unnamed_paint_has_its_number_and_keeps_the_name_it_is_given(self):
        import layerset
        from capabilities.layerise.plan import validate
        from layer_saves import Saves

        source, second, ground, rows, tree, ball, box = scene()
        yy, xx = np.indices(ball.shape)
        rods = [(xx > x) & (xx < x + 11) & (yy > 170) & (yy < 206) for x in (343, 364)]           # thin and close: on the sheet they were one
        for rod, colour in zip(rods, ((156, 38, 27), (42, 63, 155))):
            self.assertFalse((rod & (ball | box)).any())
            source[rod] = second[rod] = colour
        lift, both = layer_rounds.lift, rods[0] | rods[1]

        def taken_along(before, after, inside, *rest, accepted, **opts):
            if inside[0]["name"] == "box":
                after, accepted = np.where(both[..., None], ground, after), accepted | both
            return lift(before, after, inside, *rest, accepted=accepted, **opts)

        holds = lambda layers, rod: [u.name for u in layers.layers if u.name not in ("wall", "background") and (u.rgba[..., 3][rod] == 255).mean() > .9]  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(layer_rounds, "lift", taken_along):
            path = Path(tmp)
            _, done = layer_rounds.run(source, rows, tree, runner=Model(path, [second, ground]), saves=Saves(path / "first"))
            number = {p["name"]: [o["piece"] for o in p.get("open", ()) if o["check"] == "whose"] for p in done["parts"] if p["name"].startswith("beside_")}
            self.assertEqual(sorted(number.values()), [[1], [2]])
            answer = [{"piece": number["beside_box_1"][0], "name": "red_rod"}]
            validate({"kind": "layerise", "input": "a.png", "resume": "01.json", "give_to": answer})
            with self.assertRaises(ValueError):
                validate({"kind": "layerise", "input": "a.png", "resume": "01.json", "give_to": [{**answer[0], "to": "box"}]})
            for folder, older, more in (("second", "first", {"give_to": answer}), ("third", "second", {})):
                layers, said = layer_rounds.run(source, [], {}, runner=Model(path, [ground]), saves=Saves(path / folder, path / older / "01.json"), **more)
                layers = layerset.load(layers.save(path / "set"))
                named = next(rod for rod in rods if holds(layers, rod) == ["red_rod"])
                other = next(rod for rod in rods if rod is not named)
                self.assertEqual(len(holds(layers, other)), 1)          # the other keeps its layer and its number
                self.assertEqual([o["check"] for p in said["parts"] if p["name"] == holds(layers, other)[0] for o in p["open"] if "piece" in o], ["whose"])
                self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - source).max(), 1)

    def test_in_pixel_art_unnamed_paint_gets_whole_cells_with_one_owner_each(self):
        import layer_own
        import pixel_layers
        from layer_saves import Saves

        n, (h, w) = 8, (40, 56)
        y, x = np.mgrid[:h, :w]
        ground = np.array([(196, 206, 214), (188, 199, 208), (201, 210, 217)], np.uint8)[(x * 7 + y * 5 + x * y) % 3]
        ground[y >= 30] = np.array([(120, 96, 70), (112, 88, 64)], np.uint8)[((x + y) % 2)][y >= 30]
        crate, jar = (y >= 18) & (y < 32) & (x >= 20) & (x < 38), (y >= 9) & (y < 18) & (x >= 25) & (x < 32)
        small = ground.copy()
        small[crate], small[jar] = (150, 60, 40), (60, 120, 80)
        for thing in (crate, jar):
            small[thing & ~ndimage.binary_erosion(thing)] = 20
        large = lambda a: np.repeat(np.repeat(a, n, 0), n, 1)  # noqa: E731
        source, bare, jar, mask = large(small), large(ground), large(jar), np.roll(large(crate), 3, axis=1)        # the finder knows no cells
        rows = [dict(name=k, word=k, mask=m, role=r, source="caller", score=.9, soft=m.astype(np.float32), depth=(d, d), area=int(m.sum()),
                     box=list(layer_own.mask_box(m))) for k, m, r, d in (("wall", ~mask, "scene", .1), ("crate", mask, "object", .8))]
        tree = {"parts": [{"name": r["name"], "role": r["role"], "parent": None, "over": [], "say": r["name"]} for r in rows], "orders": [], "questions": []}
        lift = layer_rounds.lift

        def taken_along(before, after, inside, *rest, accepted, **opts):
            gone = (source != bare).any(axis=2)                                                         # the join took a jagged piece of it
            return lift(before, np.where(gone[..., None], bare, after), inside, *rest, accepted=accepted | gone, **opts)

        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(layer_rounds, "lift", taken_along):
            layers, _ = layer_rounds.run(source, rows, tree, runner=Model(Path(tmp), [bare]), saves=Saves(Path(tmp) / "saves"))
        style = pixel_layers.measured(source)
        self.assertEqual(style["grid_size"], n)
        things = {la.name: la.alpha.reshape(h, n, w, n).transpose(0, 2, 1, 3).reshape(h, w, -1) for la in layers.layers
                  if la.name in ("crate", "beside_crate_1")}
        self.assertEqual(len(things), 2)
        for name, cells in things.items():
            self.assertTrue((cells == cells[..., :1]).all(), name)
        self.assertLessEqual(np.sum([cells[..., 0] > 0 for cells in things.values()], axis=0).max(), 1)
        self.assertGreater((things["beside_crate_1"][..., 0] == 255)[jar[::n, ::n]].mean(), .9)
        self.assertLessEqual(np.abs(layers.composite()[..., :3].astype(int) - source).max(), 1)

    def test_it_is_asked_too_when_it_lay_in_a_rest_that_was_known(self):
        self.test_whose_the_paint_was_that_left_with_a_thing_is_asked_and_answered(split=True)

    def test_unattended_rounds_do_not_stop_on_unowned_paint(self):
        import layer_leftovers
        from layer_saves import Saves

        source, second, ground, rows, tree, ball, box = scene()
        yy, xx = np.indices(ball.shape)
        trace = (xx > 368) & (xx < 385) & (yy > 179) & (yy < 203) & ~ball & ~box
        source[trace] = second[trace] = (156, 38, 27)
        rows, _ = layer_leftovers.scene_paint(rows, tree, trace)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            observed = []
            _, finished = layer_rounds.run(
                source, rows, tree, runner=Model(path, [second, ground]),
                saves=Saves(path / "unattended"), review_rounds=False,
                review=lambda pic, rem, doc, num: observed.append(num),
            )
            self.assertIsNone(finished.get("next_round"))
            self.assertEqual([r["lifted"] for r in finished["rounds"]], [["ball"], ["box"]])

    def test_contact_strip_between_thing_and_own_shadow_takes_draft_not_source(self):
        import layer_own

        ground = wall("stone")
        ball = disc(160, 140, 40)
        contact = layer_own.grow(ball, 4) & ~ball
        cast = disc(210, 165, 36) & ~ball
        before = ground.copy()
        before[cast] = np.clip(np.rint(ground[cast] * np.array([0.74, 0.72, 0.70])), 0, 255).astype(np.uint8)
        # Warm tinted contact edge sitting directly between ball and its own cast shadow
        seam = contact & layer_own.grow(cast, 4)
        before[seam] = np.clip(np.rint(ground[seam] * np.array([0.62, 0.45, 0.28])), 0, 255).astype(np.uint8)
        before = thing(before, ball, (220, 180, 40))
        rows = [
            {"name": "wall", "word": "wall", "role": "scene", "mask": ~ball, "parent": None, "depth": [.1, .2], "score": 1.0},
            {"name": "ball", "word": "ball", "role": "object", "mask": ball, "parent": None, "depth": [.8, .9], "score": 1.0},
        ]
        tree = {
            "schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [],
            "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
            "orders": [{"front": "ball", "behind": "wall", "at": [120, 100, 200, 180], "by": "test", "sure": .9}],
        }
        step = layer_rounds.lift(before, ground, [rows[1]], [rows[0]], hole=ball | cast | seam, went=cast | seam, tree=tree)
        self.assertLess(np.abs(step["after"][seam].astype(int) - ground[seam].astype(int)).max(), 3)
        self.assertFalse(step["unowned"][seam].any())

    def test_scene_paint_groups_nearby_thin_strings_into_one_piece(self):
        import layer_leftovers

        rgb = np.full((120, 120, 3), 230, np.uint8)
        frame = np.zeros((120, 120), bool)
        frame[10:110, 10:25] = True
        strings = np.zeros((120, 120), bool)
        for sx in (32, 40, 48, 56):
            strings[20:95, sx:sx + 2] = True
        rgb[strings] = (180, 150, 90)
        rest_m = ~frame
        rows = [
            {"name": "rest", "role": "scene", "mask": rest_m, "area": int(rest_m.sum()), "box": [0, 0, 120, 120]},
            {"name": "harp", "role": "object", "mask": frame, "area": int(frame.sum()), "box": [10, 10, 25, 110]},
        ]
        tree = {"width": 120, "height": 120, "parts": [{"name": "rest", "role": "scene"}, {"name": "harp", "role": "object"}]}
        rows, added = layer_leftovers.scene_paint(rows, tree, strings)
        self.assertEqual(added, int(strings.sum()))
        items, _ = layer_leftovers.describe(rgb, rows)
        numbered = [p for p in items if "piece" in p]
        self.assertEqual(len(numbered), 1)
        self.assertEqual(numbered[0]["pixels"], int(strings.sum()))
        moved = layer_leftovers.place(rgb, rows, tree, None, items, [{"piece": 1, "to": "harp"}])
        harp_after = next(r for r in moved if r["name"] == "harp")
        self.assertTrue(harp_after["mask"][strings].all())

    def test_only_scope_keeps_touching_and_inside_hull_drops_distant_scenery(self):
        import layer_leftovers

        h, w = 160, 220
        named = np.zeros((h, w), bool)
        # Open U-shaped frame (like a harp frame) so its convex hull encloses the interior
        named[20:130, 20:32] = True
        named[20:32, 20:90] = True
        named[118:130, 20:90] = True
        cast = np.zeros((h, w), bool)
        cast[128:145, 35:105] = True

        touching_thing = np.zeros((h, w), bool)
        touching_thing[22:45, 92:112] = True   # 2 px from right tip of top bar
        inside_hull = np.zeros((h, w), bool)
        inside_hull[45:105, 50:56] = True      # floating inside the U-frame's convex hull
        touching_cast = np.zeros((h, w), bool)
        touching_cast[146:156, 60:95] = True   # 1 px below cast
        distant = np.zeros((h, w), bool)
        distant[15:55, 165:205] = True         # far-away cabana / scenery

        cand = touching_thing | inside_hull | touching_cast | distant
        kept, away = layer_leftovers.keep_relevant(cand, [named], [cast], gap=3)
        self.assertTrue(kept[touching_thing].all())
        self.assertTrue(kept[inside_hull].all())
        self.assertTrue(kept[touching_cast].all())
        self.assertFalse(kept[distant].any())
        self.assertTrue(away[distant].all())

    def test_unplaced_scene_paint_folds_back_into_rest_on_export(self):
        import layer_cleanup
        import layer_leftovers
        import layer_tree

        source, second, ground, rows, tree, ball, box = scene()
        yy, xx = np.indices(ball.shape)
        scenery = (xx > 368) & (xx < 395) & (yy > 179) & (yy < 208) & ~ball & ~box
        source[scenery] = second[scenery] = ground[scenery] = (156, 38, 27)
        rows, added = layer_leftovers.scene_paint(rows, tree, scenery)
        self.assertEqual(added, int(scenery.sum()))
        # Simulate loading from elements.json + tree.json where rest_of lives only on tree["parts"]
        for r in rows:
            if r["name"].endswith("_paint"):
                r.pop("rest_of", None)
        paint_part = next(p for p in tree["parts"] if p["name"].endswith("_paint"))
        paint_part.setdefault("open", []).append({"check": "note", "at": [368, 179, 395, 208], "tried": 0, "say": "carried"})
        with tempfile.TemporaryDirectory() as tmp:
            layers, out_tree = layer_rounds.run(source, rows, tree, runner=Model(Path(tmp), [second, ground]))
        self.assertFalse(any(n.endswith("_paint") for n in layers.names()))
        self.assertFalse(any(p["name"].endswith("_paint") for p in out_tree["parts"]))
        self.assertEqual(layer_cleanup.rest_error(layers, source)["max"], 0)
        self.assertEqual(layer_tree.problems(out_tree, layers), [])
        bg = next(p for p in out_tree["parts"] if p["name"] == "wall")
        self.assertTrue(any(o.get("say") == "carried" for o in bg.get("open", ())))

    def test_large_draft_drift_away_from_thing_emits_one_note_and_no_pieces(self):
        ground = wall("stone")
        ball = disc(110, 140, 38)
        cast = disc(150, 165, 24) & ~ball
        before = ground.copy()
        before[cast] = np.clip(np.rint(ground[cast] * 0.72), 0, 255).astype(np.uint8)
        before = thing(before, ball, (215, 170, 50))
        # Draft removes ball + cast, AND erroneously repaints a large unrelated patch far away
        after_drift = ground.copy()
        drift_patch = np.zeros(ball.shape, bool)
        drift_patch[30:95, 310:395] = True
        after_drift[drift_patch] = (240, 220, 120)
        rows = [
            {"name": "wall", "word": "wall", "role": "scene", "mask": ~ball, "parent": None, "depth": [.1, .2], "score": 1.0},
            {"name": "ball", "word": "ball", "role": "object", "mask": ball, "parent": None, "depth": [.8, .9], "score": 1.0},
        ]
        tree = {
            "schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [],
            "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
            "orders": [{"front": "ball", "behind": "wall", "at": [72, 102, 148, 178], "by": "test", "sure": .9}],
        }
        step = layer_rounds.lift(before, after_drift, [rows[1]], [rows[0]], hole=ball | cast | drift_patch, went=cast | drift_patch, tree=tree)
        self.assertFalse(step["unowned"].any())
        self.assertGreater(int(step["drift"][drift_patch].sum()), 500)
        np.testing.assert_array_equal(step["after"][drift_patch], before[drift_patch])
        drift_faults = [f for _, f in step["faults"] if f.get("check") == "draft_drift"]
        self.assertEqual(len(drift_faults), 1)
        self.assertEqual(drift_faults[0]["at"], [310, 30, 395, 95])
        self.assertIn("away from ball", drift_faults[0]["say"])
        self.assertIn("pick another draft in picks", drift_faults[0]["say"])

        # Contrast: a solid missed neighbour touching ball still goes to unowned with no draft_drift note
        neighbour = np.zeros(ball.shape, bool)
        neighbour[125:165, 140:185] = True
        neighbour &= ~ball
        before_nb = before.copy()
        before_nb[neighbour] = (150, 20, 20)
        step_nb = layer_rounds.lift(before_nb, ground, [rows[1]], [rows[0]], hole=ball | cast | neighbour, went=cast | neighbour, tree=tree)
        self.assertGreater(int(step_nb["unowned"][neighbour].sum()), 500)
        self.assertEqual([f for _, f in step_nb["faults"] if f.get("check") == "draft_drift"], [])

    def test_a_stopped_split_goes_on_from_its_last_round(self):
        import layer_saves

        first, second, ground, rows, tree, *_ = scene()
        whole, told = layer_rounds.run(first, rows, tree, runner=self.model([second, ground]), cut=coloured)
        draw = self.model([second])

        def stops(steps, seed):
            if draw.asked:
                raise KeyboardInterrupt
            return draw(steps, seed)
        with self.assertRaises(KeyboardInterrupt):
            layer_rounds.run(first, rows, tree, runner=stops, cut=coloured, saves=layer_saves.Saves(self.root / "a"), settings={"seed": 17})
        self.assertEqual(sorted(f.name for f in (self.root / "a").glob("*.json")), ["00.json", "01.json"])
        rest = self.model([ground])
        saves = layer_saves.Saves(self.root / "b", self.root / "a/01.json")
        self.assertEqual(saves.start["settings"], {"seed": 17})
        layers, again = layer_rounds.run(first, [], {}, runner=rest, cut=coloured, saves=saves)
        self.assertEqual(rest.calls, 1)
        self.same(whole, layers)
        def decisions(result):
            return [(row["lifted"], row["edits"],
                     [(attempt["thing"], attempt["drawing"], attempt["seed"])
                      for attempt in row["tries"] if attempt.get("taken")])
                    for row in result["rounds"]]

        self.assertEqual(decisions(told), decisions(again))
        self.assertTrue(all(any(attempt.get("comparison") for attempt in row["tries"]) for row in again["rounds"]))
        self.assertEqual(sorted(f.name for f in (self.root / "b").glob("*.json")), ["00.json", "01.json", "02.json"])
        with self.assertRaisesRegex(ValueError, "another picture"):
            layer_rounds.run(second, [], {}, runner=rest, saves=layer_saves.Saves(self.root / "c", self.root / "a/01.json"))
        (self.root / "x.json").write_text('{"schema": "artpipe.parttree/1"}')
        with self.assertRaisesRegex(ValueError, "no saved round"):
            layer_saves.Saves(self.root / "d", self.root / "x.json")

    def test_a_round_of_an_older_version_starts_again_and_one_of_this_goes_on(self):
        import json
        import layer_saves
        from capabilities.layerise import plan

        first, second, ground, rows, tree, *_ = scene()
        layer_rounds.run(first, rows, tree, runner=self.model([second, ground]), cut=coloured, saves=layer_saves.Saves(self.root / "a"), settings={"seed": 17})
        now = self.root / "a/00.json"
        self.assertEqual(plan.resumed_settings({"kind": "layerise"}, now)["seed"], 17)
        layers, _ = layer_rounds.run(first, [], {}, runner=self.model([second, ground]), cut=coloured, saves=layer_saves.Saves(self.root / "b", now))
        self.assertGreater(len(layers.layers), 1)
        old = self.root / "a/old.json"                    # planned before the rule about what stays on a person
        old.write_text(json.dumps({**json.loads(now.read_text()), "version": 1}))
        for way in (lambda: plan.resumed_settings({"kind": "layerise"}, old), lambda: layer_saves.Saves(self.root / "c", old)):
            with self.assertRaisesRegex(ValueError, "^old.json was saved by an older version, so start the step again without resume$"):
                way()
        self.assertEqual(list((self.root / "c").iterdir()), [])

    def test_a_drawing_asked_for_before_comes_from_disk_and_another_does_not(self):
        import layer_saves

        first, second, ground, rows, tree, *_ = scene()
        saves, one = layer_saves.Saves(self.root / "a"), self.model([second, ground])
        whole, _ = layer_rounds.run(first, rows, tree, runner=saves.runner(one), saves=saves)
        # Each thing's 4 edits go out in ONE runner call (2 calls total for ball + box, not 8).
        self.assertEqual(one.calls, 2)
        self.assertEqual(len(one.asked), 8)
        none = self.model([])
        saves = layer_saves.Saves(self.root / "b", self.root / "a/00.json")
        layers, _ = layer_rounds.run(first, [], {}, runner=saves.runner(none), saves=saves)
        self.assertEqual((len(none.asked), saves.reused), (0, len(one.asked)))
        self.same(whole, layers)
        for changed in ({"prompt": "other"}, {"seed": 3}):
            step = {"id": "a", "kind": "edit", "prompt": "one", "seed": 2}
            self.assertNotEqual(layer_saves.asked(step, 1), layer_saves.asked({**step, **changed}, 1))
        self.assertEqual(layer_saves.asked(step, 1), layer_saves.asked({**step, "id": "b"}, 1))

    def test_edits_batch_up_to_eight_keep_card_and_save_on_mid_batch_stop(self):
        from unittest import mock
        import layer_fill_model
        import layer_saves
        import step_measure

        # 1. Batch cap: 11 unsaved steps go out as [8, 3]; cached ones skip inner altogether.
        saves = layer_saves.Saves(self.root / "cap")
        batches = []

        def fake_inner(steps, seed):
            batches.append([s["id"] for s in steps])
            reps, dirs = {}, {}
            for s in steps:
                d = self.root / "out" / s["id"]
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((16, 16, 3), s["seed"] % 255, np.uint8)).save(d / "pass-01.png")
                reps[s["id"]] = {"id": s["id"], "state": "ok"}
                dirs[s["id"]] = d
            return reps, dirs

        wrapped = saves.runner(fake_inner)
        eleven = [{"id": f"s_{k}", "kind": "edit", "engine": "klein", "prompt": f"p{k}", "seed": 100 + k} for k in range(11)]
        wrapped(eleven, 17)
        self.assertEqual([len(b) for b in batches], [8, 3])
        batches.clear()
        wrapped(eleven, 17)
        self.assertEqual((batches, saves.reused), ([], 11))

        # 2. Mid-batch stop inside render_runner keeps already-finished drawings on disk AND sets followed_by.
        saves2 = layer_saves.Saves(self.root / "mid")
        seen_followed = []
        four = [{"id": f"e_{k}", "kind": "edit", "engine": "klein", "input": str(self.root / "in.png"), "prompt": f"p{k}", "seed": 20 + k} for k in range(4)]
        Image.fromarray(np.full((16, 16, 3), 80, np.uint8)).save(self.root / "in.png")

        def fake_visual(st, sub, resolve, pinned_render):
            obs = step_measure.current.get()
            lease = step_measure.run_lease(obs) if obs else None
            seen_followed.append((st["id"], lease.get("followed_by") if lease else None))
            if st["id"] == "e_2":
                raise KeyboardInterrupt("stopped mid-batch")
            out_p = sub / "pass-01.png"
            Image.fromarray(np.full((16, 16, 3), st["seed"], np.uint8)).save(out_p)
            return out_p

        rr = layer_fill_model.render_runner(self.root / "paint", lambda g: None)
        obs = step_measure.Observation(scope="run/layerise_1", run_lease={"step": "layerise_1", "priority": 3})
        tok = step_measure.current.set(obs)
        try:
            with mock.patch("visual.visual", side_effect=fake_visual), \
                 mock.patch("broker_runner.place", side_effect=lambda *a, **kw: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *e: False)):
                with self.assertRaises(KeyboardInterrupt):
                    saves2.runner(rr)(four, 20)
            # Lease followed_by was set on e_0, e_1, e_2 and cleanly cleared on exception.
            self.assertEqual(seen_followed, [("e_0", "layerise_1"), ("e_1", "layerise_1"), ("e_2", "layerise_1")])
            self.assertNotIn("followed_by", obs.run_lease)
            # e_0 and e_1 were already persisted to disk despite KeyboardInterrupt on e_2!
            self.assertIsNotNone(saves2.cached(four[0], 20))
            self.assertIsNotNone(saves2.cached(four[1], 20))
            self.assertIsNone(saves2.cached(four[2], 20))
            # Resuming sends ONLY [e_2, e_3] in one call, with followed_by set on e_2 and cleared on e_3.
            seen_followed.clear()

            def fake_visual_ok(st, sub, resolve, pinned_render):
                lease = step_measure.run_lease(step_measure.current.get())
                seen_followed.append((st["id"], lease.get("followed_by")))
                out_p = sub / "pass-01.png"
                Image.fromarray(np.full((16, 16, 3), st["seed"], np.uint8)).save(out_p)
                return out_p

            with mock.patch("visual.visual", side_effect=fake_visual_ok), \
                 mock.patch("broker_runner.place", side_effect=lambda *a, **kw: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *e: False)):
                reps, _ = saves2.runner(rr)(four, 20)
            self.assertEqual(seen_followed, [("e_2", "layerise_1"), ("e_3", None)])
            self.assertEqual(saves2.reused, 2)
            self.assertTrue(all(reps[s["id"]]["state"] == "ok" for s in four))
        finally:
            step_measure.current.reset(tok)

    def test_resumed_run_keeps_choice_pictures_leaves_later_rounds_and_refuses_a_change_to_what_left(self):
        import layer_saves
        import layer_steps

        # Build a tiny two-round Saves folder with choice PNGs for rounds 1 and 2 + a stale 03.json.
        src = np.full((32, 32, 3), 120, np.uint8)
        state = {"size": (32, 32), "source": src, "rows": [], "tree": {"parts": [], "orders": []}, "budget": 4,
                 "todo": {"rounds": [], "slivers": [], "short": []}, "now": src, "left": [], "root": {},
                 "given": [], "made": {}, "bounds": {}, "ways": [], "stack": [{"name": "ball"}], "facts": [{"round": 1, "lifted": ["ball"]}]}
        sa = layer_saves.Saves(self.root / "runA")
        sa.save(0, state, {"rounds": 4})
        sa.save(1, state, {"rounds": 4})
        sa.save(2, state, {"rounds": 4})
        sa.choice(1)("ball", "whole_1", src)
        sa.choice(2)("box", "whole_1", src)
        (self.root / "runA/03.json").write_text('{"stale": true}', encoding="utf-8")
        # 1. Resuming from 01.json into a new folder links round 1's choice PNGs and skips round 2's.
        sb = layer_saves.Saves(self.root / "runB", self.root / "runA/01.json")
        self.assertEqual(sorted(p.name for p in (self.root / "runB/choice").glob("*.png")), ["01_ball_whole_1.png"])
        self.assertEqual(sorted(p.name for p in (self.root / "runB").glob("*.json")), ["00.json", "01.json"])
        # 2. Resuming in-place removes nothing silently and reports later rounds in `later`.
        sc = layer_saves.Saves(self.root / "runA", self.root / "runA/01.json")
        self.assertEqual(sc.later, ["02.json", "03.json"])
        self.assertTrue((self.root / "runA/03.json").is_file())
        self.assertTrue((self.root / "runA/choice/02_box_whole_1.png").is_file())
        # 3. A change to a lifted thing names the checkpoint to go back to.
        Image.fromarray(src).save(self.root / "in.png")
        step = {"id": "r", "kind": "layerise", "input": "in.png", "resume": "runA/01.json",
                "changes": [{"drop": "ball"}], "look": False, "fill": "cpu", "formats": ["png"]}
        with self.assertRaisesRegex(ValueError, r"ball was lifted in round 1.*00\.json, the checkpoint before that round"):
            layer_steps.run_rounds(step, self.root / "out", lambda p: self.root / p)

    def test_made_supports_more_than_255_ways_in_layerset_and_rounds(self):
        import layerset

        # 1. LayerSet stores, validates, saves and reloads >255 ways in uint16 without wraparound.
        h, w = 20, 20
        rgba = np.full((h, w, 4), (100, 120, 140, 255), np.uint8)
        made = np.zeros((h, w), np.uint16)
        ways = [{"way": "redraw", "seed": i} for i in range(300)]
        for i in range(300):
            made[i // w, i % w] = i + 1
        ls = layerset.LayerSet(w, h, profile="scene")
        ls.add("wall", rgba, z=0.0, role="background", made=made, ways=ways)
        ls.add("cover", np.full((h, w, 4), (50, 60, 70, 255), np.uint8), z=1.0, role="element")
        self.assertEqual(ls.validate(), [])
        ls.save(self.root / "ls300")
        reloaded = layerset.load(self.root / "ls300/layerset.json")
        self.assertEqual(reloaded.get("wall").made.dtype, np.uint16)
        self.assertEqual(int(reloaded.get("wall").made.max()), 300)
        np.testing.assert_array_equal(reloaded.get("wall").made, made)
        # 2. layer_rounds.run with >255 global ways (via resumed state) preserves way 260 without uint8 wraparound.
        import layer_saves
        bg = np.full((64, 64, 3), (180, 180, 180), np.uint8)
        obj = np.zeros((64, 64), bool)
        obj[16:48, 16:48] = True
        pic = bg.copy()
        pic[obj] = (200, 50, 50)
        rows = [{"name": "wall", "word": "wall", "role": "scene", "mask": ~obj, "parent": None, "depth": [.1, .2], "score": 1.0},
                {"name": "box", "word": "box", "role": "object", "mask": obj, "parent": None, "depth": [.8, .9], "score": 1.0}]
        tree = {"schema": "artpipe.parttree/1", "width": 64, "height": 64, "questions": [], "orders": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows]}
        prior_ways = [{"way": "redraw", "seed": i} for i in range(260)]
        sa = layer_saves.Saves(self.root / "w260")
        sa.save(0, {"size": (64, 64), "source": pic, "rows": rows, "tree": tree, "budget": 4,
                    "todo": {"rounds": [["box"]], "bottom": ["wall"], "slivers": [], "short": []},
                    "now": pic, "left": rows, "root": {"wall": "wall", "box": "box"}, "given": ["wall", "box"],
                    "made": {}, "bounds": {}, "ways": prior_ways, "stack": [], "facts": []}, {"rounds": 4})
        layers, _ = layer_rounds.run(pic, [], {}, runner=None, saves=layer_saves.Saves(self.root / "w260_r", self.root / "w260/00.json"))
        wall_la = layers.get("wall")
        self.assertIsNotNone(wall_la.made)
        self.assertTrue((wall_la.made[obj] > 0).all())
        self.assertEqual(wall_la.ways[0]["way"], "continue")


class LayeriseTest(unittest.TestCase):
    """The kind itself, from a finished proposal to the files, and back again for one layer."""

    def test_empty_translucent_rounds_report_compares_source_alpha(self):
        import json
        from unittest.mock import patch
        import layer_steps

        source = np.full((43, 69, 4), (23, 156, 190, 101), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.fromarray(source).save(root / "src.png")
            step = {"kind": "layerise", "input": "src.png", "look": False, "fill": "cpu", "formats": []}
            with patch("layer_discover.propose", return_value=([], {"parts": [], "orders": []})):
                layer_steps.run_layerise(step, root / "out", lambda p: root / p)
            report = json.loads((root / "out/report.json").read_text())
            self.assertEqual(report["export"]["files"], {"layerset": "layerset.json"})
        self.assertTrue(report["rest"]["ok"])
        self.assertEqual(report["recomposite_max"], 0)
        self.assertFalse(any(f["check"] == "rest" for f in report["checks"]["findings"]))

    def test_a_role_set_by_the_caller_decides_what_a_person_takes_off(self):
        import json
        from unittest.mock import patch
        import layer_steps

        body, hat = disc(200, 200, 60), np.zeros((H, W), bool)
        hat[120:160, 150:250] = True
        picture = thing(thing(wall("paint"), body, (90, 60, 40)), hat, (40, 60, 200))
        row = lambda name, role, mask, parent: dict(name=name, word=name, role=role, mask=mask, parent=parent, of=None, depth=[0, 1], score=1.0)  # noqa: E731
        item = [{"set": "hat", "role": "item"}]                 # `item` takes off only what the finder knows to be no garment
        for asked, finder, first in (([], True, ["man"]), (item, True, ["hat"]), (item, False, ["man"])):
            rows = [row("wall", "scene", ~body & ~hat, None), row("man", "character", body & ~hat, None), dict(row("hat", "object", hat, "man"), source="caller")]
            tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "orders": [], "parts": [
                {"name": r["name"], "word": r["word"], "say": r["word"], "role": r["role"], "parent": r["parent"], "over": over}
                for r, over in zip(rows, ([], ["wall"], ["man", "wall"]))]}
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                Image.fromarray(picture).save(root / "in.png")
                step = {"kind": "layerise", "input": "in.png", "look": False, "depth": False, "fill": "cpu", "formats": ["png"], **({"changes": asked} if asked else {})}
                seen = [dict(word="hat", mask=hat, score=.9, source="watch")] if finder else []
                with patch("layer_discover.propose", return_value=(rows, tree)), patch("layer_discover.look_for_all", side_effect=lambda asks, **_: [seen for _ in asks]), \
                        patch("layer_depth.estimate", side_effect=lambda files, **_: [np.zeros((H, W), np.float32) for _ in files]):
                    layer_steps.run_layerise(step, root / "out", lambda p: root / p)
                told = json.loads((root / "out/tree.json").read_text())
            self.assertEqual(told["rounds"][0]["lifted"], first)

    def test_what_fills_the_picture_stays_as_its_ground(self):
        body = disc(200, 200, 60)
        picture = thing(wall("paint"), body, (90, 60, 40))
        row = lambda name, role, mask: dict(name=name, word=name, role=role, mask=mask, parent=None, of=None, depth=[0, 1], score=1.0)  # noqa: E731
        for lawn, lifted, names in ((~body, [["man"]], {"man", "grass"}),
                                    (~body & (np.arange(W) < 260), [["man"], ["grass"]], {"man", "grass", "background"})):
            rows = [row("grass", "object", lawn), row("man", "character", body)]
            tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "orders": [], "parts": [
                {"name": r["name"], "word": r["word"], "say": r["word"], "role": r["role"], "parent": None, "over": over}
                for r, over in zip(rows, ([], ["grass"]))]}
            layers, told = layer_rounds.run(picture, rows, tree)
            self.assertEqual([r["lifted"] for r in told["rounds"]], lifted)
            self.assertEqual({la.name for la in layers.ordered() if not layers.rest_patch_carrier(la)}, names)

    def test_files_report_and_redo(self):
        import json
        from unittest import mock
        import layer_discover
        import layer_fill_model
        import layer_steps
        import layerset

        first, second, ground, rows, tree, ball, box = scene()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("found", "out", "again", "m1", "m2"):
                (root / name).mkdir()
            Image.fromarray(first).save(root / "in.png")
            layer_discover.save_elements([{**r, "kind": "scene", "role": "element", "mask": r["mask"].astype(np.float32)} for r in rows],
                                         root / "found", size=(W, H), source="in.png")
            # As a newer layerfind writes it: IDs, one of them given twice by a split, and the depth and settings it read.
            for part, lid in zip(tree["parts"], ("L4", "L2", "L2")):
                part["id"] = lid
            Image.fromarray(np.full((H, W), 30000, np.uint16)).save(root / "found/depth.png")
            elements = json.loads((root / "found/elements.json").read_text())
            sha = hashlib.sha256((root / "in.png").read_bytes()).hexdigest()
            (root / "found/elements.json").write_text(json.dumps({**elements, "source_sha256": sha, "depth": "depth.png", "recipe": {"prompt": "a ball"}}))
            (root / "found/tree.json").write_text(json.dumps(tree))
            step = {"id": "a", "kind": "layerise", "input": "in.png", "tree": "found/tree.json", "look": False, "depth": False,
                    "formats": ["png", "psd"], "seed": 5}
            flat = lambda files, **_: [np.zeros((H, W), np.float32) for _ in files]  # noqa: E731
            model1 = Model(root / "m1", [second, ground])
            with mock.patch.object(layer_fill_model, "render_runner", return_value=model1), \
                    mock.patch("layer_depth.estimate", side_effect=flat), \
                    mock.patch("layer_discover.look_for_all", side_effect=lambda asks: [[] for _ in asks]), \
                    mock.patch("layer_discover._salient", side_effect=lambda files, _: coloured([np.asarray(Image.open(f)) for f in files])):
                layer_steps.run_layerise(step, root / "out", lambda p: root / p, render=object())
            self.assertEqual((model1.calls, len(model1.asked)), (2, 8))
            report = json.loads((root / "out/report.json").read_text())
            self.assertIn("findings", report["checks"])
            self.assertLessEqual(report["recomposite_max"], 1)
            self.assertEqual([r["lifted"] for r in report["rounds"]], [["ball"], ["box"]])
            self.assertTrue(report["open"] and all(any(w in o for w in ("not looked at", "may still stand", "its mask was wider")) for o in report["open"]), report["open"])
            self.assertEqual(report["spent"]["depth"], 0)
            self.assertTrue((root / "out/tree.json").is_file() and (root / "out/layers.psd").is_file())
            none = Model(root / "m2", [])
            on = {"id": "c", "kind": "layerise", "input": "in.png", "resume": "out/steps/rounds/01.json", "look": False, "formats": ["png"], "seed": 5,
                  "picks": [{"round": 2, "thing": "nobody", "take": "whole_2", "sheet": "1f3a90c2"}]}
            with mock.patch.object(layer_fill_model, "render_runner", return_value=none), mock.patch("layer_depth.estimate", side_effect=flat), \
                    mock.patch("layer_discover.propose", side_effect=AssertionError("nothing is looked for again")), \
                    mock.patch("layer_discover.look_for_all", side_effect=lambda asks: [[] for _ in asks]), \
                    mock.patch("layer_discover._salient", side_effect=lambda files, _: coloured([np.asarray(Image.open(f)) for f in files])):
                layer_steps.run_layerise(on, root / "on", lambda p: root / p, render=object())
            went = json.loads((root / "on/report.json").read_text())
            self.assertEqual((none.asked, went["resumed"]["round"], went["spent"]["edits"]), ([], 1, 0))
            self.assertTrue(went["resumed"]["settings"]["places"])       # a round saved without this keeps the words of before
            self.assertEqual(went["rounds"], report["rounds"])
            self.assertIn("nobody", str(went["warnings"]))
            late = {**on, "id": "l", "picks": [{"round": 1, "thing": "ball", "take": "whole_1", "sheet": "1f3a90c2"}]}
            with mock.patch("layer_rounds.run", side_effect=AssertionError("said before any round begins")), self.assertRaisesRegex(ValueError, "Round 1 was finished"):
                layer_steps.run_layerise(late, root / "late", lambda p: root / p, render=object())
            for la in layerset.load(root / "out/layerset.json").layers:
                np.testing.assert_array_equal(la.rgba, layerset.load(root / "on/layerset.json").get(la.name).rgba)
            old = layerset.load(root / "out/layerset.json")
            self.assertEqual((old.id_problems(), old.get("wall").id, old.get("box").id), ([], "L4", "L2"))
            self.assertEqual(len({la.id for la in old.layers} - {None}), len(old.layers))
            self.assertEqual((int(old.depth[0, 0]), old.source["recipe"]["prompt"], old.source["source_sha256"]), (30000, "a ball", sha))
            step = {"id": "b", "kind": "layerise", "layerset": "out/layerset.json", "redo": [{"name": "box"}], "look": False, "formats": ["png"]}
            with mock.patch.object(layer_fill_model, "render_runner", return_value=Model(root / "m2", [thing(ground, box, (190, 160, 60))])):
                layer_steps.run_layerise(step, root / "again", lambda p: root / p, render=object())
            new = layerset.load(root / "again/layerset.json")
            self.assertEqual([la.name for la in old.layers if not np.array_equal(la.rgba, new.get(la.name).rgba)], ["box"])
            self.assertEqual([new.get(la.name).id for la in old.layers], [la.id for la in old.layers])
            self.assertTrue(all(new.rest_patch_carrier(new.get(n)) == "ball" for n in new.names() - old.names()))
            np.testing.assert_array_equal(new.composite(), old.composite())

    def test_what_another_picture_gave_is_left_out(self):
        import json
        import layer_steps

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.fromarray(wall("brick")).save(root / "in.png")
            Image.fromarray(np.zeros((H, W), np.uint16)).save(root / "depth.png")
            (root / "elements.json").write_text(json.dumps({"source_sha256": "other", "depth": "depth.png", "recipe": {"prompt": "stale"}}))
            tree = {"source_sha256": "other", "recipe": {"prompt": "stale"}, "parts": []}
            depth, recipe, _ = layer_steps.read_before(root / "tree.json", root / "in.png", tree)
        self.assertEqual((depth, recipe, "recipe" in tree), (None, None, False))

    def test_a_round_that_draws_much_leaves_the_later_ones_their_share(self):
        import json
        from unittest import mock
        import layer_discover
        import layer_fill_model
        import layer_steps

        first, second, ground, rows, tree, ball, box = scene()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("found", "out", "m1"):
                (root / name).mkdir()
            Image.fromarray(first).save(root / "in.png")
            layer_discover.save_elements([{**r, "kind": "scene", "role": "element", "mask": r["mask"].astype(np.float32)} for r in rows],
                                         root / "found", size=(W, H), source="in.png")
            (root / "found/tree.json").write_text(json.dumps(tree))
            step = {"id": "a", "kind": "layerise", "input": "in.png", "tree": "found/tree.json", "look": False, "formats": ["png"], "seed": 5}
            model = Model(root / "m1", [second, ground])
            with mock.patch.object(layer_fill_model, "render_runner", return_value=model), mock.patch.object(layer_steps, "ROUND_PASSES", .5), \
                    mock.patch("layer_depth.estimate", side_effect=lambda files, **_: [np.zeros((H, W), np.float32) for _ in files]), \
                    mock.patch("layer_discover.look_for_all", side_effect=lambda asks: [[] for _ in asks]), \
                    mock.patch("layer_discover._salient", side_effect=lambda files, _: coloured([np.asarray(Image.open(f)) for f in files])):
                layer_steps.run_layerise(step, root / "out", lambda p: root / p, render=object())
            report = json.loads((root / "out/report.json").read_text())
        self.assertEqual((len(model.asked), report["spent"]["edits"]), (2, 2))      # one for each round, the other of the two was refused
        self.assertEqual([sum("taken" in t and t.get("base") != "draft" for t in r["tries"])
                          for r in report["rounds"]], [1, 1])
        self.assertEqual([sum(t.get("base") == "draft" for t in r["tries"]) for r in report["rounds"]], [1, 1])

    def test_a_named_thing_is_carried_by_who_is_said_to_carry_it(self):
        import layer_steps

        rows = [{"name": "blue_bag", "word": "blue bag", "role": "object", "mask": disc(200, 200, 20), "parent": None},
                {"name": "man", "word": "man", "role": "character", "mask": disc(170, 170, 40), "parent": None},
                {"name": "tree", "word": "tree", "role": "object", "mask": disc(400, 60, 30), "parent": None}]
        tree = {"parts": [{"name": r["name"], "parent": None} for r in rows]}
        for carrier in ("man", "figure"):               # `figure` is what the finder called every person before
            for r in (*rows, *tree["parts"]):
                r["parent"] = None
            self.assertEqual(layer_steps.carry([{"name": "blue_bag", "prompt": "blue bag", "carried_by": carrier}], rows, tree), [])
            self.assertEqual((rows[0]["parent"], tree["parts"][0]["parent"]), ("man", "man"))
        self.assertIn("nothing here", layer_steps.carry([{"name": "blue_bag", "carried_by": "horse"}], rows, tree)[0])

    def test_wrong_fields_are_refused_in_words(self):
        import registry

        check = registry.hook("layerise", "validate")
        for step, words in (({}, "needs input"), ({"input": "a.png", "redo": [{"name": "b"}]}, "needs layerset"),
                            ({"input": "a.png", "fill": "sdxl", "changes": []}, "only with profile coarse or rig"),
                            ({"input": "a.png", "profile": "rig", "tree": "t.json"}, "leave profile out")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                check({"kind": "layerise", **step})


class EyesTest(unittest.TestCase):
    def test_round_findings_follow_contents_and_keep_labels(self):
        import layer_discover
        import layer_saves
        import layer_steps
        from unittest import mock

        picture = np.full((8, 8, 3), 17, np.uint8)

        def finder(asks):
            for _, _, dest in asks:
                dest.mkdir(parents=True, exist_ok=True)
                Image.fromarray(picture).save(dest / "labels.png")
            return [[{"word": "person", "score": .9, "mask": picture[..., 0] / 255}] for _ in asks]

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_discover, "look_for_all", side_effect=finder) as looked:
            root = Path(tmp)
            source, model = root / "source", root / "model"
            source.write_bytes(b"source-a")
            model.write_bytes(b"model-a")

            def bind(saves, seed, field, version):
                with (mock.patch("execution.fingerprint", return_value={"code": version}),
                      mock.patch("segment.find_sam3_weights", return_value=model)):
                    saves.bind_findings(source, seed=seed, settings={"seam": field}, engine="feynobg")

            original = layer_saves.Saves(root / "old")
            original.save(0, {})
            bind(original, 17, "auto", "code-a")
            full = layer_steps._Eyes(root / "full", saves=original)(picture)
            self.assertEqual(looked.call_count, 1)
            for index, (seed, field, code, new_picture) in enumerate([
                (17, "auto", "code-a", picture),
                (17, "auto", "code-a", picture),
                (17, "auto", "code-a", picture),
                (17, "auto", "code-b", picture),
                (17, "hard", "code-a", picture),
                (18, "auto", "code-a", picture),
                (17, "auto", "code-a", picture + 1),
            ]):
                with self.subTest(index=index):
                    # Give each case its own source/model files, retaining the originals in the other cases.
                    if index == 1:
                        source = root / "changed-source"
                        source.write_bytes(b"source-b")
                    else:
                        source = root / "source"
                    if index == 2:
                        alternate = root / "changed-model"
                        alternate.write_bytes(b"model-b")
                        model = alternate
                    else:
                        model = root / "model"
                    resume = layer_saves.Saves(root / f"case{index}", original.folder / "00.json")
                    bind(resume, seed, field, code)
                    here = root / f"look{index}"
                    result = layer_steps._Eyes(here, saves=resume)(new_picture)
                    self.assertEqual(looked.call_count, 1 + index)
                    self.assertEqual(result[0][:2], full[0][:2])
                    np.testing.assert_array_equal(result[0][2], full[0][2])
                    self.assertEqual((here / "000_0/labels.png").read_bytes(), (root / "full/000_0/labels.png").read_bytes())

    def test_one_load_answers_each_picture_of_a_round(self):
        """No picture is loaded for twice, and the answers are those of single asks."""
        import layer_discover
        import layer_steps
        from unittest import mock

        loads = []

        def segment(batch, **_):
            loads.append([(e["image"], [p["phrases"][0] for p in e["parts"].values()]) for e in batch])
            docs = []
            for e in batch:
                with Image.open(e["image"]) as im:
                    level = int(np.asarray(im)[0, 0, 0])
                Path(e["out"]).mkdir(parents=True, exist_ok=True)
                parts = []
                for name, part in e["parts"].items():
                    mask = np.zeros((8, 8), np.uint8)
                    mask[: 1 + len(part["phrases"][0]) % 7] = 100 + level
                    Image.fromarray(mask).save(Path(e["out"]) / f"{name}.png")
                    parts.append({"name": name, "found": True, "mask": f"{name}.png", "confidence": 0.9})
                docs.append({"parts": parts})
            return docs

        before, drawn, lifted = (np.full((8, 8, 3), v, np.uint8) for v in (1, 2, 3))
        real, staying = layer_discover.look_for_all, ["table", "vase"]
        plain = lambda finds: [tuple(v.tolist() if isinstance(v, np.ndarray) else v for v in (f.values() if isinstance(f, dict) else f)) for f in finds]  # noqa: E731
        with mock.patch.object(layer_discover, "look_for_all", lambda asks: real(asks, segment=segment)), tempfile.TemporaryDirectory() as td:
            for end, count in ((lifted, 2), (drawn, 1)):            # the lifted picture is a new one, or the drawing as it was
                loads.clear()
                eyes, alone = (layer_steps._Eyes(Path(td) / f"{k}{count}", staying) for k in "ab")
                eyes.expect(staying)
                eyes.ahead(before, drawn, last=True)
                got = [eyes(before), eyes(drawn), eyes.search(end, staying), eyes(end)]     # the next round begins with `end`
                self.assertEqual((len(loads), len(eyes.seen)), (count, count + 1), loads)
                self.assertEqual(len({image for load in loads for image, _ in load}), count + 1)
                self.assertEqual([plain(g) for g in got], [plain(g) for g in (alone(before), alone(drawn), alone.search(end, staying), alone(end))])
                self.assertEqual({f["word"] for f in got[2]}, set(staying))
            few = layer_steps._Eyes(Path(td) / "few", most=1)
            few.ahead(before, drawn)
            self.assertEqual((len(few(before)), few(drawn), few.search(drawn, staying)), (2, [], []))


class AgainstTest(unittest.TestCase):
    def test_a_place_that_shows_the_shaded_ground_is_opened_and_one_that_does_not_waits(self):
        import layer_matte
        import layer_steps
        import layer_work
        import layerset

        def tried(inside, *, solid=False, looked=True, thing_paint=(120, 80, 50), ground=(200, 190, 170)):
            """The places left and the opened ones of a plate with a hole that shows `inside`, over a wall of `ground`."""
            y, x = np.mgrid[:160, :200]
            thing, hole = (x > 40) & (x < 160) & (y > 30) & (y < 130), (x > 80) & (x < 120) & (y > 60) & (y < 100)
            twig = hole & (x > 98) & (x < 102)
            wall = np.full((160, 200, 3), ground, np.uint8)
            source = wall.copy()
            source[thing], source[hole], source[twig] = thing_paint, inside, (30, 60, 20)
            places = layer_matte.gap_places(hole, coverage=np.where(hole & (not solid), 0, thing).astype(np.float32))
            layers = layerset.LayerSet(200, 160)
            layers.add("wall", np.dstack([wall, np.full((160, 200), 255, np.uint8)]), z=0, role="background")
            layers.add("plate", np.dstack([source, thing * np.uint8(255)]), z=1, role="element")
            layers.tree = {"parts": [{"name": "wall", "role": "scene"}, {"name": "plate", "role": "object", "open": [layer_rounds.may_open(places, has_cutout=looked)]}]}
            full = np.dstack([source, np.full((160, 200), 255, np.uint8)])
            with tempfile.TemporaryDirectory() as tmp:
                got, opened = layer_steps.open_places(full, layers, tmp)
            self.assertLessEqual(np.abs(got.composite().astype(int) - full)[..., :3].max(), 1)
            left = [p["id"] for o in layer_work.row(got.tree, "plate").get("open") or () if o["check"] == "may_open" for p in o["places"]]
            alpha = got.get("plate").rgba[..., 3]
            return left, list(opened.get("plate", ())), alpha[ndimage.binary_erosion(hole & ~twig, iterations=4)].mean(), alpha[ndimage.binary_erosion(twig) & (y > 66) & (y < 94)].mean()

        for inside in ((200, 190, 170), (140, 133, 119)):               # the wall, and the wall in shade; a twig before it stays
            left, opened, empty, twig = tried(inside)
            self.assertEqual((left, opened, empty), ([], ["P1"], 0))
            self.assertGreater(twig, 200)
        for case in (dict(inside=(90, 110, 170)), dict(inside=(200, 190, 170), solid=True), dict(inside=(200, 190, 170), looked=False),
                     dict(inside=(15, 14, 12), ground=(24, 23, 20)),    # nearly black: a shelf and a wall in the dark look the same
                     dict(inside=(190, 180, 161), thing_paint=(188, 179, 160))):        # a light stretch without an edge
            left, opened, alpha, _ = tried(**case)
            self.assertEqual((left, opened, alpha), (["P1"], [], 255), case)

    def test_see_through_never_opens_in_silence_and_asks_with_may_open(self):
        ground, ring = wall("grass"), disc(220, 160, 70)
        gap = disc(220, 160, 40)
        picture = thing(ground, ring & ~gap, (200, 60, 160))
        # Direct against() opens nothing in silence when gaps is omitted; explicit gaps still open cleanly.
        solid_a, _ = layer_matte.against(picture, ground, ring)
        self.assertGreater(solid_a[disc(220, 160, 34)].min(), .98)
        inferred = layer_matte.see_through(picture, ground, ring)
        self.assertGreater(inferred[disc(220, 160, 34)].mean(), .9)
        opened_a, _ = layer_matte.against(picture, ground, ring, gaps=inferred)
        self.assertLess((opened_a[disc(220, 160, 34)] > .5).mean(), .02)
        self.assertGreater(opened_a[ring & ~disc(220, 160, 46) & disc(220, 160, 64)].min(), .98)
        whole = thing(ground, ring, (200, 60, 160))
        self.assertFalse(layer_matte.see_through(whole, ground, ring).any())

        # lift() leaves >= 30 px see_through solid as a numbered may_open question (sorted by size)
        # and counts < 30 px see_through places in one small_openings note.
        big_box = np.zeros((H, W), bool)
        big_box[130:190, 180:250] = True
        small_gap = np.zeros((H, W), bool)
        small_gap[150:157, 255:261] = True               # ~24 px after blur+opening (< 30 px, >= 20 px)
        pic2 = np.where((ring & ~big_box & ~small_gap)[..., None], (200, 60, 160), ground).astype(np.uint8)
        res = layer_rounds.lift(pic2, ground, [dict(name="ring", mask=ring)],
                                [dict(name="bg", mask=~ring, role="scene")],
                                hole=ring, pixel_art=False)
        rgba = res["lifted"][0]["rgba"]
        self.assertEqual(int(rgba[big_box, 3].min()), 255)
        self.assertEqual(int(rgba[small_gap, 3].min()), 255)
        may = [f for n, f in res["faults"] if n == "ring" and f["check"] == "may_open"]
        small = [f for n, f in res["faults"] if n == "ring" and f["check"] == "small_openings"]
        self.assertEqual(len(may), 1)
        self.assertEqual([p["id"] for p in may[0]["places"]], ["P1"])
        self.assertGreaterEqual(may[0]["places"][0]["pixels"], 30)
        self.assertEqual(len(small), 1)
        self.assertEqual(small[0]["count"], 1)
        self.assertLess(small[0]["pixels"], 30)
        # Dead helpers are gone
        self.assertFalse(hasattr(layer_matte, "unconfirmed"))
        self.assertFalse(hasattr(layer_rounds, "CLOSED"))
        self.assertFalse(hasattr(layer_rounds, "OPENED"))
        self.assertFalse(hasattr(layer_rounds, "opened_by_itself"))

    def test_edges_of_any_width_carry_the_things_own_colour_and_opacity(self):
        far, colour, other = np.hypot(*np.ogrid[-160:H - 160, -220:W - 220]), np.array([200, 60, 30]), np.array([20, 120, 220])
        for style in ("grass", "brick", "lines"):
            ground = wall(style)
            for wide in (1, 3, 10):
                true = np.clip((70 - far) / wide + .5, 0, 1)[..., None]
                picture = np.rint(true * colour + (1 - true) * ground).astype(np.uint8)
                drawn = np.where((far < 80)[..., None], np.roll(ground, 3, axis=1), ground)      # ground drawn anew beside it
                with self.subTest(style=style, wide=wide):
                    alpha, rgb = layer_matte.against(picture, ground, true[..., 0] > .5)
                    a, edge = alpha[..., None], ((true > 0) & (true < 1))[..., 0]
                    self.assertLessEqual(np.abs(a * rgb + (1 - a) * ground - picture).max(), 1.01)
                    self.assertLess(np.abs(a * rgb + (1 - a) * other - true * colour - (1 - true) * other)[edge].mean(), 1)
                    reach = layer_matte.soft_reach(picture, drawn, true[..., 0] > .5, 2, 12).max()
                    self.assertEqual(reach > 0, wide == 10)
            shade = 1 - .7 * np.clip(1 - np.hypot(*np.ogrid[-160:H - 160, -226:W - 226]) / 84, 0, 1) ** .5     # a shadow to one side
            crisp = far < 70
            picture = np.where(crisp[..., None], (40, 20, 20), ground * shade[..., None]).astype(np.uint8)
            self.assertFalse(layer_matte.soft_reach(picture, ground, crisp, 2, 12).any())

    def test_edge_is_solved_against_the_completed_scene(self):
        import cv2
        ground = wall("lines")
        soft = cv2.GaussianBlur(disc(220, 160, 50).astype(np.float32), (0, 0), 1.2)
        colour = np.array([180, 60, 150], np.float32)
        picture = np.rint(ground * (1 - soft[..., None]) + colour * soft[..., None]).astype(np.uint8)
        alpha, rgb = layer_matte.against(picture, ground, soft > .5)
        self.assertLess(np.abs(alpha - soft).mean(), .004)
        self.assertLess(np.abs(rgb[alpha > .3].astype(float) - colour).max(axis=1).mean(), 6)
        back = np.rint(rgb * alpha[..., None] + ground * (1 - alpha[..., None]))
        self.assertLessEqual(np.percentile(np.abs(back - picture), 99.9), 2)

    def test_pixel_art_keeps_hard_edges_and_nearest_resampling(self):
        # 64x64 pixel-art grid upscaled 4x -> 256x256
        gy, gx = np.mgrid[:64, :64]
        g_small = np.where(((gx + gy) % 2 == 0)[..., None], (90, 140, 80), (40, 80, 160)).astype(np.uint8)
        sp_small = ((gx - 32) ** 2 + (gy - 32) ** 2) < 12 ** 2
        bg_px = np.repeat(np.repeat(g_small, 4, axis=0), 4, axis=1)
        sp_px = np.repeat(np.repeat(sp_small, 4, axis=0), 4, axis=1)
        src_px = bg_px.copy()
        src_px[sp_px] = (220, 60, 50)
        # 1. Auto-detected pixel art through layer_rounds.run on CPU keeps strictly 0/255 alpha.
        rows = [{"name": "ground", "word": "ground", "role": "scene", "mask": ~sp_px, "parent": None, "depth": [.1, .2], "score": 1.0},
                {"name": "sprite", "word": "slime", "role": "object", "mask": sp_px, "parent": None, "depth": [.8, .9], "score": 1.0}]
        tree = {"schema": "artpipe.parttree/1", "width": 256, "height": 256, "questions": [], "orders": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows]}
        layers, _ = layer_rounds.run(src_px, rows, tree, runner=None)
        sa = layers.get("sprite").alpha
        self.assertEqual(int(((sa > 0) & (sa < 255)).sum()), 0)
        self.assertEqual(int(((sa > 0) & ~sp_px).sum()), 0)
        np.testing.assert_array_equal(layers.composite()[..., :3], src_px)
        # 2. layer_matte.against directly with altered adjacent cell stays hard on pixel art,
        #    while explicit pixel_art=False overrides auto-detection and pixel_art=True forces hard edges.
        bg_alt = bg_px.copy()
        bg_alt[120:136, 70:90] = (90, 140, 80)
        a_auto, _ = layer_matte.against(src_px, bg_alt, sp_px)
        self.assertEqual(int(((a_auto > 0) & (a_auto < 1)).sum()), 0)
        a_off, _ = layer_matte.against(src_px, bg_alt, sp_px, pixel_art=False)
        self.assertGreater(int(((a_off > 0) & (a_off < 1)).sum()), 0)
        smooth_bg = wall("brick")
        smooth_pic = thing(smooth_bg, disc(220, 160, 40), (200, 60, 40))
        a_forced, _ = layer_matte.against(smooth_pic, np.roll(smooth_bg, 4, axis=1), disc(220, 160, 40), pixel_art=True)
        self.assertEqual(int(((a_forced > 0) & (a_forced < 1)).sum()), 0)
        # 3. layer_paint._whole uses NEAREST for pixel art (no interpolated off-palette colours).
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw.png"
            Image.fromarray(g_small).save(raw)
            up = layer_paint._whole({"raw_path": str(raw)}, bg_px, pixel_art=True)
            np.testing.assert_array_equal(up, bg_px)

    def test_draft_base_pick_reuses_drawings_and_recomposes_exactly(self):
        import layer_saves

        first, second, ground, rows, tree, ball, box = scene()
        with tempfile.TemporaryDirectory() as td:
            model = Model(td, [second, ground])
            saves = layer_saves.Saves(Path(td) / "rounds")
            runner = saves.runner(model)
            _, original = layer_rounds.run(first, rows, tree, runner=runner, saves=saves, cut=coloured)
            rows_of_first = original["rounds"][0]["tries"]
            draft = next(row for row in rows_of_first if row.get("base") == "draft")
            source = next(row for row in rows_of_first if row["drawing"] + "_draft_base" == draft["drawing"])
            self.assertEqual(draft["comparison"], source["comparison"])
            self.assertTrue((saves.folder / "choice" / Path(draft["comparison"]).name).is_file())
            checkpoint = saves.folder / "00.json"
            resumed = layer_saves.Saves(saves.folder, checkpoint)
            replay_model = Model(td, [ground])
            layers, replay = layer_rounds.run(
                first, rows, tree, runner=resumed.runner(replay_model), saves=resumed, cut=coloured,
                picks={1: {"ball": draft["drawing"]}},
            )
        picked = next(row for row in replay["rounds"][0]["tries"] if row.get("taken"))
        self.assertEqual(picked["base"], "draft")
        self.assertGreater(resumed.reused, 0)
        receiver = layers.get("box")
        self.assertTrue((ball & box & (receiver.alpha > 0) & (receiver.made > 0)).any())
        np.testing.assert_array_equal(layers.composite()[..., :3], first)

    def test_lift_keeps_round_paint_provenance_and_rest(self):
        first, second, ground, rows, tree, _ball, _box = scene()
        with tempfile.TemporaryDirectory() as td:
            model = Model(td, [second, ground])
            layers, out_tree = layer_rounds.run(first, rows, tree, runner=model, cut=coloured)
        wall_layer = layers.get("wall")                 # paint of round 1 that round 2 gives to the wall is still paint
        other = (wall_layer.rgba[..., :3] != first).any(axis=2) & (wall_layer.alpha > 0)
        self.assertGreater(other.sum(), 1000)
        self.assertFalse((other & (wall_layer.made == 0)).any())
        self.assertGreaterEqual(len(wall_layer.ways), 2)
        self.assertTrue(all(way.get("group_join") for way in wall_layer.ways))
        self.assertIsNone(layers.get("ball").made)
        self.assertEqual({p["name"] for p in out_tree["parts"] if not layers.rest_patch_carrier(layers.get(p["name"]))},
                         {"wall", "box", "ball"})
        np.testing.assert_allclose(layers.composite()[..., :3], first, atol=1)



class FromFile(unittest.TestCase):
    """Layers from a file are read-only; the mends at the end of a lift may touch any of them."""

    def test_the_last_mends_write_into_layers_from_a_file(self):
        import layer_cleanup

        picture = wall("brick")
        layers = layerset.LayerSet(W, H)
        layers.add("wall", np.dstack([picture, np.full((H, W), 255, np.uint8)]), z=0, made=np.ones((H, W), np.uint8), ways=[{"way": "fill_behind"}])
        ball = disc(180, 190, 52)
        off = picture.copy()
        off[ball] = np.clip(off[ball].astype(int) + 9, 0, 255)      # a layer the lift itself does not write to
        layers.add("ball", np.dstack([off, np.where(ball, 230, 0).astype(np.uint8)]), z=1)
        with tempfile.TemporaryDirectory() as td:
            layers = layerset.load(layers.save(Path(td) / "set"))
            self.assertFalse(layers.get("ball").rgba.flags.writeable)
            self.assertGreater(layer_cleanup.restore_exact(layers, picture, 1), 0)
            layer_rounds._only_hidden(layers)
        self.assertTrue(layer_cleanup.rest_error(layers, picture)["ok"])
        self.assertFalse(layers.get("wall").made[~ball].any())


class Lift(unittest.TestCase):
    """Who gets the new paint, and which gaps open, on a thing under a roof before a brick wall and a tree before a sky."""

    def bell(self):
        rng = np.random.default_rng(3)
        wall = np.full((200, 160, 3), 150, np.int16) + rng.integers(-12, 12, (200, 160, 1))
        wall[::12] = 60
        after = wall.astype(np.uint8)
        bell = np.zeros((200, 160), bool)
        bell[40:120, 40:120] = True
        after[bell] = (190, 150, 40)
        rows, cols = np.mgrid[:200, :160]
        roof = rows > 60 + cols
        before = after.copy()
        before[roof] = (90, 40, 30)
        brick = np.zeros_like(bell)
        brick[120:150, 90:118] = True                   # wall that the first look gave to the bell
        held = (bell | brick) & ~roof
        rows = [dict(name="wall", mask=~held & ~roof, word="wall", role="scene", score=.9),
                dict(name="bell", mask=held, word="bell", role="object", score=.9)]
        inside = [dict(name="roof", mask=roof, word="roof", role="object", score=.9)]
        band = np.zeros_like(bell)
        band[120:160, 30:130] = True
        finds = [dict(word="bell", source="caller", role="object", score=.6, mask=bell.astype(np.float32)),
                 dict(word="wall", source="caller", role="scene", score=.6, mask=band.astype(np.float32))]
        return before, after, inside, rows, finds, bell, brick, roof

    def cupboard(self, *finds, covered=True):
        """A cupboard of three doors behind a crate; the ground holds its middle door and a hole in its first one."""
        after = np.full((160, 240, 3), 180, np.uint8)
        doors = [np.zeros((160, 240), bool) for _ in range(3)]
        for k, door in enumerate(doors):
            door[60:140, 30 + 60 * k:88 + 60 * k] = True
            after[door] = (80 + 5 * k, 50, 40)
        crate = np.zeros((160, 240), bool)
        crate[80:140, 70:130] = True
        if not covered:
            crate = np.roll(crate, -80, axis=0)
        before = after.copy()
        before[crate] = (30, 90, 160)
        held = doors[0] & ~crate
        held[90:96, 36:44] = False
        rows = [dict(name="wall", mask=~held & ~crate, word="wall", role="scene", score=.9), dict(name="cupboard", mask=held, word="cupboard", role="object", score=.9)]
        looked = [dict(word="cupboard", source="caller", role="object", score=.6, mask=doors[k].astype(np.float32)) for k in finds]
        got = layer_rounds.lift(before, after, [dict(name="crate", mask=crate, word="cupboard", role="object", score=.9)], rows, hole=crate, search=lambda *_: looked)["rest"]
        self.assertTrue((np.sum([r["mask"] for r in got], axis=0) == 1).all())          # one owner for each pixel
        return next(r["mask"] for r in got if r["name"] == "cupboard"), doors, held

    def bench(self):
        """A bench with a can on it that the wall's layer holds, and its shade; behind it a jug. The drawing without the bench draws the jug anew."""
        y, x = np.mgrid[:200, :300]
        wall = np.full((200, 300, 3), (228, 210, 172), np.uint8)
        bench, can, jug = y >= 130, (y >= 96) & (y < 130) & (x >= 120) & (x < 150), (y >= 60) & (y < 110) & (x >= 200) & (x < 240)
        shade = (y >= 90) & (y < 130) & (x >= 150) & (x < 172)
        before, after = wall.copy(), wall.copy()
        before[jug], after[jug & (x >= 203)] = (150, 80, 60), (165, 90, 70)
        before[shade] = np.rint(wall[shade] * .7)
        before[can] = (150, 90, 50)
        before[can & ((x < 122) | (x >= 148) | (y < 98))] = 12
        before[bench] = (110, 70, 40)
        rows = [dict(name="wall", mask=~bench, word="wall", role="scene", score=.9)]
        return before, after, [dict(name="bench", mask=bench, word="bench", role="object", score=.9)], rows, can, shade, jug

    def test_what_nobody_owned_and_left_with_a_thing_is_a_layer_of_its_own(self):
        before, after, inside, rows, can, shade, jug = self.bench()
        gone = (before != after).any(axis=2)
        got = layer_rounds.lift(before, after, inside, rows, accepted=gone, went=shade)
        self.assertEqual([s["name"] for s in got["lifted"]], ["beside_bench_1", "bench"])          # it stands on the bench, so before it
        alone, alpha = (s["rgba"][..., 3] for s in got["lifted"])
        self.assertTrue(alone[ndimage.binary_erosion(can)].min() == 255 and not alpha[ndimage.binary_erosion(can, iterations=3)].any())
        beside = got["own"]["beside_bench_1"] & ~can                    # not the shade beside it, nor the jug that was only drawn anew
        self.assertTrue(got["own"]["beside_bench_1"][can].all() and beside.sum() < 40 and not (beside & jug).any())
        self.assertLess(max(alpha[jug].mean(), alone[jug].mean()), 128)
        anew = np.where(jug[..., None], np.uint8((70, 110, 160)), after)
        got = layer_rounds.lift(before, anew, inside, rows, accepted=(before != anew).any(axis=2), went=shade)
        self.assertEqual(list(got["own"]), ["beside_bench_1"])
        self.assertGreater(got["noted"]["bench"][jug].mean(), .8)       # drawn in another colour it stays too, with a number
        inner = ndimage.binary_erosion(jug, iterations=6)
        np.testing.assert_array_equal(got["after"][inner], before[inner])           # as it was, or the bench keeps a copy of it
        self.assertFalse(any(np.asarray(s["matte_rim"])[inner].any() for s in got["lifted"] if s.get("matte_rim") is not None))
        had = np.zeros_like(jug)
        had[150:180, 40:80] = had[70:100, 40:80] = True                 # an earlier round made a layer of what was here
        later = after.copy()
        later[had & ~inside[0]["mask"]] = (60, 120, 90)
        got = layer_rounds.lift(before, later, inside, rows, accepted=(before != later).any(axis=2), went=shade, apart=had)
        self.assertFalse(any(np.asarray(s["matte_rim"])[had].any() for s in got["lifted"] if s.get("matte_rim") is not None))
        rows[0]["mask"], owned = rows[0]["mask"] & ~can, dict(name="can", mask=can, word="can", role="object", score=.9)
        self.assertEqual(layer_rounds.lift(before, after, inside, [*rows, owned], accepted=gone, went=shade)["own"], {})      # it has an owner

    def test_loose_pixels_are_no_layer_and_no_question(self):
        import layer_leftovers

        y, x = np.mgrid[:400, :1200]
        square = lambda n, a, b: (x >= a) & (x < a + n) & (y >= b) & (y < b + n)  # noqa: E731
        self.assertFalse(layer_leftovers.pieces(square(14, 50, 50) | square(12, 90, 50)).any())      # as wide as an outline there
        np.testing.assert_array_equal(layer_leftovers.pieces(square(14, 50, 50) | square(20, 90, 50)), square(20, 90, 50))
        ground = np.full((400, 1200, 3), (190, 180, 160), np.uint8)
        man, crumb, can = disc(300, 200, 70, 400, 1200), square(12, 400, 200), square(30, 395, 260)
        before = ground.copy()
        for m, colour in ((man, (70, 90, 150)), (crumb, (150, 20, 30)), (can, (150, 20, 30))):
            before[m] = colour
        rows, inside = [dict(name="wall", role="scene", mask=~man)], [dict(name="man", mask=man, word="man", role="object", score=.9)]
        gone = layer_paint.grown(man, .004) | layer_paint.grown(crumb | can, .003)
        got = layer_rounds.lift(before, ground, inside, rows, accepted=gone, went=man & False)
        self.assertEqual([s["name"] for s in got["lifted"] if s["name"] != "man"], ["beside_man_1"])
        self.assertGreater((got["own"]["beside_man_1"] & can).sum(), .95 * can.sum())
        self.assertFalse(got["own"]["beside_man_1"][crumb].any() or any(m[crumb].any() for m in got["noted"].values()))
        man_ = next(s for s in got["lifted"] if s["name"] == "man")
        np.testing.assert_array_equal(got["after"][crumb], before[crumb])
        self.assertFalse(np.asarray(man_["matte_rim"])[crumb].any())
        self.assertFalse((man_["rgba"][..., 3][crumb] > 0).any())

    def test_small_thin_shapes_stay_apart_but_a_connected_edge_leaves(self):
        h, w = 400, 1200
        y, x = np.mgrid[:h, :w]
        cover = (x >= 210) & (x < 369) & (y >= 140) & (y < 260)
        edge = (x >= 369) & (x < 372) & (y >= 196) & (y < 208)
        gap = (x >= 400) & (x < 408) & (y >= 196) & (y < 204)
        strokes = (abs(y - 196 - np.abs(x - 428) * .6) < 2) & (abs(x - 428) < 9)
        plate = np.full((h, w, 3), (190, 180, 160), np.uint8)
        before = plate.copy()
        before[cover | edge | gap | strokes] = (70, 90, 150)
        inside = [dict(name="cover", mask=cover, word="cover", role="object", score=.9)]
        rest = [dict(name="wall", mask=~cover, role="scene")]
        got = layer_rounds.lift(before, plate, inside, rest, accepted=cover | edge | gap | strokes,
                                went=cover & False, pixel_art=False)
        np.testing.assert_array_equal(got["after"][gap | strokes], before[gap | strokes])
        np.testing.assert_array_equal(got["after"][edge], plate[edge])
        self.assertTrue((got["lifted"][0]["rgba"][..., 3][edge] > 0).any())
        self.assertEqual((got["own"], got["noted"]), ({}, {}))
    def test_what_the_edge_leaves_of_an_unnamed_piece_is_no_layer(self):
        import layer_matte

        ground = np.full((400, 1200, 3), (190, 180, 160), np.uint8)
        y, x = np.mgrid[:400, :1200]
        man, can = disc(300, 200, 70, 400, 1200), (abs(x - 420) < 15) & (abs(y - 270) < 15)
        before = ground.copy()
        before[man], before[can] = (70, 90, 150), (150, 20, 30)
        rows, inside = [dict(name="wall", role="scene", mask=~man)], [dict(name="man", mask=man, word="man", role="object", score=.9)]
        edge = layer_matte.against

        def splinters(*args, **kwargs):                 # only every fifth column of the can shows
            alpha, colour = edge(*args, **kwargs)
            red = (args[0][..., 0] > 140) & (args[0][..., 1] < 40)
            return np.where(red & (np.indices(red.shape)[1] % 5 > 0), 0, alpha), colour
        gone = layer_paint.grown(man, .004) | layer_paint.grown(can, .003)
        with unittest.mock.patch.object(layer_matte, "against", side_effect=splinters):
            got = layer_rounds.lift(before, ground, inside, rows, accepted=gone, went=man & False)
        self.assertEqual(([s["name"] for s in got["lifted"]], got["own"], set(got["bounds"])), (["man"], {}, {"man"}))
        np.testing.assert_array_equal(got["after"][can], before[can])
        self.assertFalse(np.asarray(got["lifted"][0]["matte_rim"])[can].any())
        whole = layer_rounds.lift(before, ground, inside, rows, accepted=gone, went=man & False)
        self.assertEqual(set(whole["own"]), {"beside_man_1"})

    def test_a_few_pixels_that_come_into_view_open_no_layer(self):
        y, x = np.mgrid[:400, :1200]
        man, tin, bag = disc(300, 200, 70, 400, 1200), (abs(x - 300) < 5) & (abs(y - 200) < 5), (abs(x - 320) < 20) & (abs(y - 230) < 15)
        after = np.full((400, 1200, 3), (190, 180, 160), np.uint8)
        after[tin], after[bag & ~tin] = (20, 30, 40), (150, 20, 30)
        before = after.copy()
        before[man] = (70, 90, 150)
        rows, inside = [dict(name="wall", word="wall", role="scene", mask=~man)], [dict(name="man", mask=man, word="man", role="object", score=.9)]
        tree = {"parts": [dict(name=n, word=n, role="object", parent=None, over=[]) for n in ("tin", "bag")]}
        for small in (tin, bag):
            sees = lambda picture, words: [dict(word="tin", role="object", score=.9, source="test", mask=small.astype(np.float32), box=[0, 0, 1, 1])]  # noqa: B023, E731
            with unittest.mock.patch.object(layer_rounds, "_staying_words", return_value={"tin": "object", "wall": "scene"}):
                got = layer_rounds.lift(before, after, inside, rows, accepted=layer_paint.grown(man, .004), search=sees, tree=tree)
            self.assertEqual(sorted(r["name"] for r in got["rest"]), ["wall"] if small is tin else ["tin", "wall"])
            self.assertTrue(np.any([r["mask"] for r in got["rest"]], axis=0)[man].all())

    def test_on_bricks_the_outline_of_what_left_does_not_stay(self):
        """Lines are everywhere there, so an edge in the drawing does not say that the thing still stands in it."""
        import layer_leftovers

        y, x = np.mgrid[:400, :1200]

        def bricks(off):
            row = (y + off) // 12
            tone = np.random.default_rng(4).integers(-14, 15, (60, 60))[row, (x + off + 14 * (row % 2)) // 28]
            wall = np.uint8(np.clip(np.array((196, 92, 66)) + tone[..., None], 0, 255))
            wall[((y + off) % 12 < 2) | ((x + off + 14 * (row % 2)) % 28 < 2)] = (60, 34, 30)
            return wall
        before, after = bricks(0), bricks(1)            # the drawing has the wall a pixel off
        man, outline = disc(150, 150, 70, 400, 1200), disc(150, 150, 79, 400, 1200)
        jug, can = (abs(x - 300) < 16) & (abs(y - 90) < 20), (abs(x - 300) < 16) & (abs(y - 220) < 20)
        before[outline], before[man], before[can] = (20, 40, 120), (70, 90, 150), (20, 60, 110)
        before[jug], after[jug] = (60, 84, 150), (77, 101, 150)      # drawn anew, a little lighter
        rows = [dict(name="wall", role="scene", mask=~man)]
        own, _, unsure, anew = layer_leftovers.went_along(before, after, man, rows)
        self.assertFalse(anew[outline & ~jug].any())    # else black scraps stay on the wall
        self.assertEqual(len(own), 1)                   # the can; no scrap of the outline is a thing
        self.assertGreater((own[0] & can).sum(), .95 * can.sum())
        self.assertFalse((unsure & (outline | can)).any())
        self.assertGreater((anew & jug).sum(), .9 * jug.sum())

    def test_a_part_in_the_colour_of_the_ground_that_the_outline_missed_is_a_note(self):
        """The reader's cups: a pale part of a dark thing before a pale wall, first named with it, then left out of its outline."""
        y, x = np.mgrid[:200, :300]
        for wall, dark, light in (((230, 230, 230), (175, 160, 160), (251, 251, 251)), ((150, 150, 150), (90, 86, 81), (108, 108, 108)),
                                  ((200, 150, 105), (90, 55, 30), (150, 113, 79))):
            before = np.full((200, 300, 3), wall, np.uint8)
            after, body, tip = before.copy(), (x >= 106) & (x < 145) & (y >= 73) & (y < 135), (x >= 145) & (x < 166) & (y >= 92) & (y < 123)
            before[body], before[tip] = dark, light
            for known in (body | tip, body):
                got = layer_rounds.lift(before, after, [dict(name="cup", role="object", mask=known, score=.9)],
                                        [dict(name="wall", role="scene", mask=~known, score=.9)], accepted=(before != after).any(axis=2))
                told = np.any([*got["own"].values(), *got["noted"].values()] or [tip & False], axis=0)
                self.assertEqual(bool((told & tip).sum() > .5 * tip.sum()), known is body, (wall, known is body))

    def test_what_the_drawing_kept_in_the_middle_of_what_left_stays(self):
        before, after, inside, rows, can, shade, jug = self.bench()
        y, x = np.mgrid[:200, :300]
        kept = (y >= 106) & (y < 118) & (x >= 129) & (x < 141)
        before[kept] = after[kept] = (67, 147, 223)
        got = layer_rounds.lift(before, after, inside, rows, accepted=(before != after).any(axis=2), went=shade)
        alpha, along = np.max([s["rgba"][..., 3] for s in got["lifted"]], axis=0), np.any(list(got["own"].values()), axis=0)
        self.assertFalse(along[kept].any() or alpha[kept].any())
        self.assertTrue(along[can & ~kept].all() and alpha[can & ~kept].min() == 255)

    def test_a_wall_that_the_drawing_made_lighter_or_darker_stays_with_the_ground(self):
        """Beside the can stands a dark post, and the wall between them is lit anew: in lines all round, and wall all the same."""
        y, x = np.mgrid[:200, :300]
        for light in (.93, .7, 1.09):                   # as before the removal; the drawing shows the plain wall
            before, after, inside, rows, can, shade, jug = self.bench()
            before[shade] = after[shade]
            post, wall = (y >= 60) & (y < 130) & (x >= 166) & (x < 178), (y >= 60) & (y < 130) & (x >= 150) & (x < 166)
            before[post], roof = (40, 70, 110), (y >= 56) & (y < 60) & (x >= 120) & (x < 178)
            before[roof], before[wall] = 12, np.clip(np.rint(after[wall] * light), 0, 255)
            got = layer_rounds.lift(before, after, inside, rows, accepted=(before != after).any(axis=2))
            alpha, along = np.max([s["rgba"][..., 3] for s in got["lifted"]], axis=0), np.any(list(got["own"].values()), axis=0)
            inner = wall & (y >= 64) & (y < 124) & (x >= 154) & (x < 162)
            self.assertFalse(along[inner].any() or alpha[inner].any(), light)
            self.assertTrue(along[can].all() and along[post].all(), light)
            settled = np.any([s["matte_rim"] for s in got["lifted"] if s.get("matte_rim") is not None], axis=0)
            self.assertTrue(settled[inner].all())       # at rest the picture's own paint is laid there

    def test_what_went_on_behind_a_thing_gets_its_whole_outline(self):
        mine, doors, _ = self.cupboard(0)
        self.assertTrue(mine[doors[0]].all())
        self.assertFalse(mine[doors[2]].any())

    def test_a_piece_that_opens_no_layer_belongs_to_the_thing_it_goes_on_from(self):
        mine, doors, _ = self.cupboard(0, 1)
        self.assertTrue(mine[doors[0] | doors[1]].all())

    def test_what_nothing_lay_over_keeps_the_outline_it_was_given(self):
        mine, _, held = self.cupboard(0, covered=False)
        np.testing.assert_array_equal(mine, held)

    def test_paint_nobody_claimed_goes_to_the_wall_and_the_bell_gives_back_its_bricks(self):
        before, after, inside, rows, finds, bell, brick, roof = self.bell()
        got = layer_rounds.lift(before, after, inside, rows, hole=roof, search=lambda *_: finds)["rest"]
        mine = next(r for r in got if r["name"] == "bell")
        beside = np.ones_like(bell)
        beside[37:123, 37:123] = False                  # the rim may be a little off
        self.assertFalse((mine["mask"] & beside).any())
        self.assertGreater(np.count_nonzero(mine["mask"] & bell), .99 * bell.sum())
        self.assertTrue((sum(r["mask"].astype(int) for r in got) == 1).all())
        self.assertFalse(any((r["made"] & ~roof).any() for r in got))     # what changed hands was not painted

    def test_a_thing_the_finder_does_not_meet_again_keeps_what_it_had(self):
        before, after, inside, rows, finds, bell, brick, roof = self.bell()
        got = layer_rounds.lift(before, after, inside, rows, hole=roof, search=lambda *_: finds[1:])["rest"]
        mine = next(r for r in got if r["name"] == "bell")
        self.assertTrue(mine["mask"][brick & ~roof].all())

    def tree(self):
        sky = np.full((320, 320, 3), (228, 243, 252), np.uint8)
        after, before = sky.copy(), sky.copy()
        crown = np.zeros((320, 320), bool)
        crown[60:260, 60:260] = True
        gap, sign = np.zeros_like(crown), np.zeros_like(crown)
        gap[68:84, 68:84] = sign[236:252, 236:252] = True
        after[crown] = (216, 230, 250)                  # the painted sky is a shade off
        before[crown & ~gap & ~sign] = (30, 90, 30)
        inside = [dict(name="tree", mask=crown, word="tree", role="object", score=.9)]
        rows = [dict(name="sky", mask=~crown, word="sky", role="scene", score=.9)]
        return before, after, inside, rows, crown, gap, sign

    def test_a_gap_that_shows_the_sky_beside_stays_solid_and_asks_though_the_paint_is_a_shade_off(self):
        before, after, inside, rows, crown, gap, sign = self.tree()
        cover = (crown & ~gap).astype(np.float32)       # the cutout shows the gap, and the light sign as part of the tree

        def cut(crops):
            y, x = layer_paint.window(crown, .03)
            return [cover[y, x]]
        got = layer_rounds.lift(before, after, inside, rows, hole=crown, cut=cut)
        alpha = got["lifted"][0]["rgba"][..., 3]
        self.assertEqual(alpha[70:82, 70:82].min(), 255)
        self.assertEqual(alpha[238:250, 238:250].min(), 255)
        may = [f for _, f in got["faults"] if f["check"] == "may_open"]
        self.assertEqual(len(may), 1)
        self.assertEqual(len(may[0]["places"]), 2)
        self.assertEqual([p["id"] for p in may[0]["places"]], ["P1", "P2"])

    def test_without_a_cutout_such_a_gap_stays_solid_and_is_asked(self):
        before, after, inside, rows, *_ = self.tree()
        got = layer_rounds.lift(before, after, inside, rows, hole=inside[0]["mask"])
        self.assertEqual(got["lifted"][0]["rgba"][70:82, 70:82, 3].min(), 255)
        self.assertEqual([f["check"] for _, f in got["faults"]], ["may_open"])
        self.assertEqual(len(got["faults"][0][1]["places"]), 2)


class Worn(unittest.TestCase):
    """What a person wears comes off by itself, and the person stays its parent."""

    def figure(self):
        ground = wall("brick")
        body = np.zeros((H, W), bool)
        body[60:300, 170:280] = True
        shirt, coat, hat, glasses = (np.zeros((H, W), bool) for _ in range(4))
        shirt[140:260, 170:280] = coat[150:300, 160:230] = hat[30:75, 180:270] = True
        glasses[92:97, 200:216] = True                  # 80 px, under the least that a sliver has at this size
        face = thing(ground, body, (225, 180, 150))
        face[93:96, 203:213] = (20, 60, 160)            # the eyes
        dressed = thing(face, shirt, (230, 230, 240))
        whole = thing(thing(thing(dressed, coat, (60, 70, 60)), hat, (120, 30, 40)), glasses, (10, 10, 10))
        rows, left = [], np.ones((H, W), bool)
        for name, role, mask in (("glasses", "item", glasses), ("hat", "item", hat), ("coat", "clothing", coat),
                                 ("shirt", "clothing", shirt), ("person", "character", body), ("wall", "scene", left.copy())):
            rows.append(dict(name=name, word=name, role=role, mask=mask & left, depth=[.1, .2], score=1.,
                             parent=None if name in ("person", "wall") else "person"))
            left &= ~mask
            if name in ("glasses", "hat", "coat"):          # as `layer_signs.settle` found them
                rows[-1]["worn"] = "over" if name == "coat" else "free"
        rows = rows[::-1]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H,
                "parts": [{"name": r["name"], "role": r["role"], "parent": r["parent"], "say": r["name"], "depth": [.1, .2]} for r in rows],
                "orders": [{"front": a, "behind": b} for a, b in (("hat", "person"), ("coat", "shirt"), ("coat", "person"), ("shirt", "person"), ("person", "wall"))]}
        next(p for p in tree["parts"] if p["name"] == "glasses")["over"] = ["person"]
        return whole, rows, tree, face, dressed, hat, coat, glasses, ground

    def test_items_and_outer_clothes_leave_first_and_the_innermost_stay_on(self):
        _, rows, tree, *_ = self.figure()
        self.assertGreater(layer_rounds.SLIVER * H * W, 79)
        got = layer_rounds.plan(rows, tree)
        self.assertEqual([sorted(r) for r in got["rounds"]], [["coat", "glasses", "hat"], ["person"]])
        self.assertEqual(got["slivers"], [])

    def test_a_part_whose_role_is_open_stays_with_the_person_and_is_named(self):
        whole, rows, tree, *_ = self.figure()
        for r in [*rows, *tree["parts"]]:
            if r["name"] in ("hat", "coat"):
                r["role"] = "object"
        self.assertEqual([sorted(r) for r in layer_rounds.plan(rows, tree)["rounds"]], [["glasses"], ["person"]])
        self.assertEqual(layer_rounds._worn_alone(rows, tree), {"coat": layer_rounds.TOLD_ON, "hat": layer_rounds.TOLD_ON, "shirt": layer_rounds.WORN})

    def test_what_leaves_with_a_belt_is_not_said_to_stay_on_the_person(self):
        said = dict(role="item", found="caller", source="caller")
        man, belt, bag = (np.zeros((H, W), bool) for _ in range(3))
        man[20:220, 60:140], belt[120:130, 60:140], bag[131:170, 66:90] = True, True, True
        rows = [dict(name="man", role="object", person=True, parent=None, mask=man & ~belt & ~bag), dict(said, name="belt", worn="over", parent="man", mask=belt),
                dict(said, name="bag", role="object", worn="free", parent="belt", part="bag", mask=bag)]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "parts": [{k: v for k, v in r.items() if k != "mask"} for r in rows],
                "orders": [{"front": a, "behind": b} for a, b in (("bag", "belt"), ("belt", "man"), ("bag", "man"))]}
        self.assertEqual("belt", layer_rounds._roots(rows, tree)["bag"])
        self.assertEqual({}, layer_rounds._worn_alone(rows, tree))

    def test_the_eyes_are_painted_beneath_the_glasses_and_the_person_stays_the_parent(self):
        whole, rows, tree, face, dressed, hat, coat, glasses, ground = self.figure()
        with tempfile.TemporaryDirectory() as td:
            layers, out = layer_rounds.run(whole, rows, tree, runner=Model(td, [dressed] * 8 + [ground]), cut=None)
        person = layers.get("person")
        self.assertTrue((person.made[glasses] > 0).all())
        self.assertLess(np.abs(person.rgba[94, 205:211, :3].astype(int) - (20, 60, 160)).max(), 30)
        self.assertGreater((layers.get("shirt").made[coat & (np.arange(H)[:, None] < 258) & (np.arange(W) > 172)] > 0).mean(), .9)
        parents = {p["name"]: p.get("parent") for p in out["parts"]}
        self.assertEqual({parents[n] for n in ("glasses", "hat", "coat", "shirt")}, {"person"})


class Wearers(unittest.TestCase):
    def test_a_second_strap_keeps_its_own_when_the_first_one_leaves_and_the_coat_beneath_does_not(self):
        def row(name, x0, y0, x1, y1, parent=None):
            m = np.zeros((100, 100), bool)
            m[y0:y1, x0:x1] = True
            return {"name": name, "mask": m, "parent": parent}

        rows = [row("rest", 0, 0, 100, 100), row("man", 20, 5, 80, 95), row("hair", 30, 5, 70, 12, "man"), row("belt", 20, 70, 80, 76, "man"),
                row("strap_1", 40, 20, 46, 70, "belt"), row("strap_2", 25, 40, 75, 46, "belt")]
        coat = [row("coat", 24, 15, 76, 66, "man"), row("collar", 30, 18, 70, 26, "man")]
        root = {"hair": "man"}

        def seen(rows):                                     # each pixel belongs to the last row that has it
            return [{**r, "mask": r["mask"] & ~np.any([np.zeros((100, 100), bool), *(b["mask"] for b in rows[k + 1:])], axis=0)} for k, r in enumerate(rows)]

        self.assertEqual({"man", "hair"}, layer_rounds._wearers(seen(rows), ["strap_1"], root))
        rows = seen(rows[:3] + coat)
        self.assertEqual({"man", "hair", "coat"}, layer_rounds._wearers(rows, ["collar"], root))


class Owner(unittest.TestCase):
    """Whose the new paint is."""

    def give(self, boxes, finds, hole, picture=None, **more):
        import layer_build

        rows, left = [], np.ones((200, 300), bool)
        for name, role, at in boxes:
            m = np.zeros_like(left)
            m[at] = True
            rows.append(dict(name=name, word=name.split("_")[0], role=role, mask=m & left, score=.9))
            left &= ~m
        rows.append(dict(name="wall", word="wall", role="scene", mask=left, score=.9))
        gone = np.zeros_like(left)
        gone[hole] = True
        seen = []
        for word, role, *at in finds:
            m = np.zeros_like(left, np.float32)
            for a in at:
                m[a] = 1
            seen.append(dict(word=word, source="caller", role=role, score=.8, mask=m))
        grey = np.full((200, 300, 3), 120, np.uint8) if picture is None else picture
        rows = [dict(r, mask=r["mask"] & ~gone) for r in rows]
        return {r["name"]: r for r in layer_build.owners(grey, grey, gone, rows, finds=seen, **more)}

    def test_what_comes_into_view_is_not_the_cushion_it_showed_on_before(self):
        cat = np.s_[80:120, 90:125]                     # its last fifth showed on the cushion
        got = self.give([("cushion", "object", np.s_[80:120, 118:138])], [("cat", "object", cat)], np.s_[50:150, 20:118])
        self.assertTrue(got["cat"]["made"][80:120, 90:118].all())
        self.assertEqual(int(got["cushion"]["made"][cat].sum()), 0)

    def test_a_claim_hangs_together_with_its_thing_or_is_one_of_its_own(self):
        got = self.give([("lamp_1", "object", np.s_[20:60, 10:40])], [("lamp", "object", np.s_[20:60, 10:40], np.s_[100:140, 200:240])], np.s_[80:160, 150:280])
        self.assertEqual(int(got["lamp_1"]["made"].sum()), 0)
        self.assertTrue(got["lamp"]["made"][100:140, 200:240].all())

    def test_a_road_seen_through_a_fence_stays_one_road(self):
        got = self.give([("road", "scene", np.s_[150:200, :])], [("road", "scene", np.s_[150:200, :], np.s_[60:80, 60:200])], np.s_[50:120, 40:220])
        self.assertTrue(got["road"]["made"][60:80, 60:200].all())
        self.assertNotIn("road_2", got)

    def test_one_find_over_two_pieces_is_shared_by_them(self):
        got = self.give([("bench_1", "object", np.s_[90:110, 20:80]), ("bench_2", "object", np.s_[90:110, 200:260])],
                        [("bench", "object", np.s_[90:110, 20:260])], np.s_[60:140, 80:200])
        self.assertEqual([int(got[n]["made"][90:110, 80:200].sum()) for n in ("bench_1", "bench_2")], [1200, 1200])

    def test_a_find_that_fits_nobody_is_named(self):
        unclear = []
        got = self.give([("sofa", "object", np.s_[60:140, 100:250])], [("cloth", "object", np.s_[80:120, 92:130])], np.s_[60:140, 60:100], unclear=unclear)
        self.assertEqual([u["word"] for u in unclear], ["cloth"])
        self.assertNotIn("cloth", got)

    def test_a_pole_as_thin_as_the_painted_border_stays(self):
        ground = wall("flat")
        big, pole = np.zeros((H, W), bool), np.zeros((H, W), bool)
        big[80:240, 100:200], pole[40:280, 200:202] = True, True
        after = ground.copy()
        before = thing(thing(ground, pole, (20, 20, 20)), big, (190, 60, 60))
        rows = [dict(name="wall", word="wall", role="scene", mask=~big & ~pole), dict(name="pole", word="pole", role="object", mask=pole)]
        got = layer_rounds.lift(before, after, [dict(name="big", mask=big, role="object")], rows, hole=layer_paint.grown(big | pole, 4 / W))
        self.assertTrue(next(r for r in got["rest"] if r["name"] == "pole")["mask"][pole].all())
        np.testing.assert_array_equal(got["after"][pole], before[pole])

    def test_the_finder_searches_only_staying_words_and_blocks_lifted_place_duplicates(self):
        ground = wall("brick")
        box, twin = np.zeros((H, W), bool), np.zeros((H, W), bool)
        box[80:240, 100:260], twin[120:200, 140:220] = True, True
        after = thing(ground, twin, (60, 90, 190))
        asked = []

        def search(_, words):
            asked.extend(words)
            return [dict(word="box", source="caller", role=None, score=.9, mask=twin.astype(np.float32))]
        tree = {"parts": [{"name": "lamp", "word": "lamp", "role": "object"}], "orders": []}
        got = layer_rounds.lift(thing(ground, box, (190, 60, 60)), after, [dict(name="box", word="box", mask=box, role="object")],
                                [dict(name="wall", word="wall", role="scene", mask=~box)], hole=box, search=search, tree=tree, used_names={"box"})
        self.assertEqual(asked, ["wall"])
        self.assertEqual([r["name"] for r in got["rest"]], ["wall"])


class BehindWhatLeft(unittest.TestCase):
    """New paint goes to what lies behind the thing that left, never to what the caller set in front of it."""

    def lifted(self, orders):
        h, w = 160, 200
        sky, cliff, river = (np.zeros((h, w), bool) for _ in range(3))
        cliff[60:120, 40:160] = True
        river[120:] = True
        sky[:] = ~(cliff | river)
        before = np.zeros((h, w, 3), np.uint8)
        before[sky], before[cliff], before[river] = (150, 190, 230), (170, 80, 50), (40, 110, 120)
        after = before.copy()
        after[cliff] = (44, 112, 122)                    # the draft took the river's colours up behind the cliff
        rows = [{"name": n, "mask": m, "role": "scene", "depth": [d, d]} for n, m, d in (("sky", sky, 0.), ("river", river, .8))]
        out = layer_rounds.lift(before, after, [{"name": "cliff", "mask": cliff, "role": "object", "depth": [.5, .5]}], rows,
                                hole=cliff, tree={"parts": [], "orders": orders})
        return cliff, {r["name"]: r for r in out["rest"]}

    def test_a_thing_in_front_of_what_left_gets_no_paint_behind_it(self):
        cliff, rest = self.lifted([{"front": "river", "behind": "cliff", "by": "caller", "sure": 1.}])
        self.assertFalse((rest["river"]["mask"] & cliff).any())
        self.assertFalse(rest["river"]["made"].any())
        self.assertTrue(rest["sky"]["made"][cliff].all())

    def test_no_place_stays_without_an_owner(self):
        cliff, rest = self.lifted([{"front": "river", "behind": "cliff", "by": "caller"}, {"front": "sky", "behind": "cliff", "by": "caller"}])
        self.assertTrue((rest["river"]["mask"] | rest["sky"]["mask"])[cliff].all())      # nothing lies behind: no place without owner

    def test_without_a_word_of_the_caller_the_paint_decides(self):
        cliff, rest = self.lifted([])
        self.assertTrue((rest["river"]["made"] & cliff).any())


class Border(unittest.TestCase):
    """What of the border is the thing's."""

    def test_bricks_the_drawing_moved_stay_on_the_wall(self):
        ground = wall("brick")
        moved = np.roll(ground, 6, axis=1)
        ball = disc(200, 160, 60)
        before = thing(ground, ball, (40, 60, 200))
        hole = layer_paint.grown(ball, 8 / W)
        after = np.where(hole[..., None], moved, ground)
        got = layer_rounds.lift(before, after, [dict(name="ball", mask=ball, role="object")], [dict(name="wall", mask=~ball, role="scene")], hole=hole)
        alpha = got["lifted"][0]["rgba"][..., 3]
        old = np.zeros((H, W), np.uint8)
        with unittest.mock.patch.object(layer_matte, "only_ground", lambda p, a, m, b: b & False):
            old = layer_rounds.lift(before, after, [dict(name="ball", mask=ball, role="object")], [dict(name="wall", mask=~ball, role="scene")], hole=hole)["lifted"][0]["rgba"][..., 3]
        self.assertGreater(int((old[~ball] > 80).sum()), 100)             # the fault is there without the rule
        self.assertLess(int((alpha[~ball] > 80).sum()), int((old[~ball] > 80).sum()) / 3)
        self.assertGreater(int(alpha[ball].min()), 200)
        np.testing.assert_array_equal(got["after"][hole & ~ball & (alpha == 0) & ~got["hole"]], before[hole & ~ball & (alpha == 0) & ~got["hole"]])

    def lifted(self, before, after, mask, true, cut, rest=()):
        rows = [dict(name="wall", mask=~mask & ~np.any([r["mask"] for r in rest] or [mask & False], axis=0), role="scene"), *rest]
        hole = layer_paint.grown(mask, 12 / W) | true
        return layer_rounds.lift(before, np.where(hole[..., None], after, before), [dict(name="man", mask=mask, role="object")], rows, hole=hole, cut=cut)

    def test_the_cutout_of_the_picture_is_the_outline_where_the_drawing_moved_the_ground(self):
        ground = wall("brick")
        moved = np.roll(ground, 6, axis=1)
        man, basket = disc(200, 160, 60), disc(255, 160, 30)
        basket &= ~man
        strip = np.zeros_like(man)
        strip[150:175, 120:143] = True                    # wall that the finder gave to the man
        rope = np.zeros_like(man)
        rope[90:104, 199:202] = True                      # the cutout misses it, but the ground has no such colour
        before = thing(thing(ground, man | rope, (40, 60, 200)), basket, (60, 190, 60))
        covers = lambda crops: [((c[..., 2].astype(int) > c[..., 0].astype(int) + 40) | (c[..., 1].astype(int) > c[..., 0].astype(int) + 40)).astype(np.float32) for c in crops]  # noqa: E731
        no_rope = lambda crops: [np.where(np.cumsum(m.any(axis=1)) > 30, m.T, 0).T if m.shape[0] > 100 else m for m in covers(crops)]  # noqa: E731
        mask, rest = man | strip, [dict(name="basket", mask=basket, role="object")]
        by = {}
        for name, cut in (("none", None), ("whole", covers), ("other thing", lambda crops: [1 - m for m in covers(crops)])):
            got = self.lifted(before, moved, mask, man | rope, cut, rest)
            by[name] = (got["lifted"][0]["rgba"][..., 3], got)
        far = ~layer_paint.grown(man | rope, 3 / W)
        for name in ("none", "other thing"):              # the fault is there without a cutout of the man
            self.assertGreater(int((by[name][0][far] > 80).sum()), 300, name)
        alpha, got = by["whole"]
        self.assertLess(int((alpha[far] > 80).sum()), 30)
        self.assertGreater(int(alpha[man].min()), 200)                    # nothing of the man goes, though the basket hides him
        self.assertGreater((alpha[rope & ~man] > 80).mean(), .9)
        note = [f for n, f in got["faults"] if f["check"] == "outline"]
        self.assertEqual(len(note), 1)
        self.assertLess(note[0]["at"][2], 146)
        given = next(r for r in got["rest"] if r["name"] == "wall")
        self.assertTrue(given["mask"][strip & far].all())                 # and nobody lies about where it came from
        self.assertFalse(given["made"][strip & far].any())
        np.testing.assert_array_equal(got["after"][strip & far], before[strip & far])
        self.assertFalse(any(f["check"] == "outline" for _, f in self.lifted(before, ground, man, man | rope, covers, rest)["faults"]))
        blind = self.lifted(before, moved, mask, man | rope, no_rope, rest)["lifted"][0]["rgba"][..., 3]
        self.assertGreater((blind[rope & ~man] > 80).mean(), .9)

    def test_no_ring_of_loose_hair_stays_where_the_thing_stood(self):
        ground = wall("brick")
        man, hair, post = disc(200, 160, 60), np.zeros((H, W), bool), np.zeros((H, W), bool)
        for x in range(176, 224, 8):
            hair[88:110, x:x + 2] = True                  # far out of the painted border, over a thing behind and over the wall
        hair &= ~man
        post[60:200, 270:308] = True                      # a neighbour that the cutout takes along as a solid body
        before = thing(thing(ground, post, (60, 190, 60)), man | hair, (120, 90, 60))
        after = np.where(post[..., None], before, ground)
        after[60:200, 270:272] = 90                       # and that the drawing changed a little
        shows = man * 1.0 + hair * .3 + post * 1.0

        def cut(crops):
            y, x = (int(np.flatnonzero(man.any(axis=k)).min()) for k in (1, 0))
            pad = round(max(H, W) * .03) + 2
            return [shows[max(0, y - pad):, max(0, x - pad):][:c.shape[0], :c.shape[1]].astype(np.float32) for c in crops]
        behind = np.zeros((H, W), bool)
        behind[:, 150:205] = True
        rows = [dict(name="wall", mask=~man & ~behind & ~post, role="scene"), dict(name="tree", mask=behind & ~man, role="object"), dict(name="post", mask=post, role="object")]
        stays = {}
        for name, use in (("without", None), ("with", cut)):
            got = layer_rounds.lift(before, after, [dict(name="man", mask=man, role="object")], rows, hole=layer_paint.grown(man, 4 / W), cut=use)
            far = hair & ~layer_paint.grown(man, 6 / W)
            stays[name] = float((np.abs(got["after"][far].astype(int) - ground[far]).max(axis=1) > 8).mean())
            alpha = got["lifted"][0]["rgba"][..., 3]
            self.assertFalse(alpha[post].any(), name)
            np.testing.assert_array_equal(got["after"][post], before[post])
        self.assertGreater(stays["without"], .9)          # the fault is there without the rule
        self.assertLess(stays["with"], .02)
        self.assertGreater((alpha[far] > 20).mean(), .95) # brown over brown is half clear

    def test_the_whole_of_a_soft_edge_leaves_not_only_its_first_pixels(self):
        from scipy import ndimage

        ground = np.full((H, W, 3), (150, 140, 130), np.uint8)
        ball = disc(220, 160, 70)
        soft = ndimage.gaussian_filter(ball.astype(np.float32), 5)[..., None]
        before = np.rint(ground * (1 - soft) + np.array((90, 110, 170)) * soft).astype(np.uint8)
        found = layer_paint.halo(before, ground, ball)
        beside = ~ball & (np.abs(before.astype(int) - ground).max(axis=2) > 3)
        self.assertGreater((found & beside).sum() / beside.sum(), .95)
        crisp = thing(ground, ball, (90, 110, 170))
        self.assertFalse(layer_paint.halo(crisp, ground, ball).any())
        shaded = crisp.copy()
        shaded[230:245, 160:300] = shaded[230:245, 160:300] // 2          # a shadow below is no soft edge
        shaded[ball] = crisp[ball]
        self.assertFalse(layer_paint.halo(shaded, ground, ball).any())


class ShadeThatStays(unittest.TestCase):
    """`layerfill` has one drawing and lifts no shade, so it says where some stays."""

    def test_a_shadow_that_also_touches_a_neighbour_is_named_and_a_clean_floor_is_not(self):
        import layer_steps
        import layerset
        floor = np.full((H, W, 3), (190, 180, 160), np.uint8)
        car, cone, shade = np.zeros((H, W), bool), np.zeros((H, W), bool), np.zeros((H, W), bool)
        car[80:200, 80:220] = cone[150:240, 262:300] = shade[200:235, 90:262] = True
        for dark in (True, False):
            empty = np.where(cone[..., None], np.uint8([230, 120, 30]), floor)
            picture = np.where(car[..., None], np.uint8([200, 40, 40]), np.where((shade & dark)[..., None], empty // 4, empty))
            layers = layerset.LayerSet(W, H)
            for z, (name, mask) in enumerate((("floor", ~car & ~cone), ("cone", cone), ("car", car))):
                layers.add(name, np.dstack([picture, mask * np.uint8(255)]), id=f"L{z + 1}", z=float(z), role="background" if not z else "element")
            got = layer_steps._apply_lift_to_layerset(layers, picture, "car", empty, candidate_id="whole_1", engine="klein", seed=1, look=False)
            told = [o for o in got["open"] if o.get("check") == "shade"]
            self.assertEqual(len(told), int(dark))
            if dark:
                np.testing.assert_allclose(told[0]["at"], [90, 200, 262, 235], atol=12)


class Given(unittest.TestCase):
    """Shadows and mirror images the caller hands over."""

    def mirror(self):
        ground = np.full((H, W, 3), (40, 70, 110), np.uint8)
        man, image = np.zeros((H, W), bool), np.zeros((H, W), bool)
        man[80:260, 90:160], image[80:260, 260:330] = True, True          # in a glass beside, not upside down
        whole = thing(thing(ground, man, (200, 90, 60)), image, (150, 100, 90))
        rows = [dict(name="glass", word="glass", role="scene", mask=~man), dict(name="man", word="man", role="object", mask=man),
                dict(name="man_image", word="image", role="reflection", of="man", mask=image)]
        for r in rows:
            r.update(parent=None, depth=[.1, .2], score=1.)
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "orders": [{"front": "man", "behind": "glass"}],
                "parts": [{"name": r["name"], "role": r["role"], "of": r.get("of"), "say": r["name"], "depth": [.1, .2], "parent": None} for r in rows]}
        return whole, ground, rows, tree, image

    def test_a_given_mirror_image_is_a_layer_of_its_own_with_and_without_a_model(self):
        whole, ground, rows, tree, image = self.mirror()
        with tempfile.TemporaryDirectory() as td:
            for runner in (None, Model(td, [ground])):
                layers, out = layer_rounds.run(whole, rows, tree, runner=runner)
                self.assertEqual("smear" in str(out["rounds"]), runner is None)
                mine = next(la for la in layers.ordered() if la.role == "effect")
                self.assertEqual(mine.blend, "normal")
                self.assertGreater((mine.alpha[image] > 200).mean(), .95)
                self.assertLess(np.abs(layers.get("glass").rgba[..., :3][image].astype(int) - ground[image]).mean(), 12)
                self.assertFalse([la.name for la in layers.ordered() if la.role == "shadow"])

    def test_a_shadow_that_belongs_to_nobody_or_to_the_ground_is_named(self):
        whole, ground, rows, tree, image = self.mirror()
        for of in (None, "glass"):
            rows[2].update(role="shadow", of=of)
            tree["parts"][2].update(role="shadow", of=of)
            _, out = layer_rounds.run(whole, rows, tree)
            note = next(p for p in out["parts"] if p["name"] == "glass")["open"]
            self.assertIn(("shade", [260, 80, 330, 260]), [(o["check"], o["at"]) for o in note])

    def test_four_unfit_drafts_still_propose_best_image_in_rejoin_and_rounds(self):
        """Checks are notes: 4 drafts all carrying join_not_fit still return best image (not looked at) in rejoin and rounds."""
        import layer_fill_shared as lfs

        ground = wall("brick")
        ball = disc(200, 150, 48)
        shade = disc(245, 195, 34) & ~ball
        before = ground.copy()
        before[shade] = np.clip(before[shade].astype(int) // 2, 0, 255).astype(np.uint8)
        before = thing(before, ball, (200, 65, 55))
        # Draft removes ball + shadow, with a sharp +46 brightness shift over the hole + 18px border.
        from scipy import ndimage
        shift_zone = ndimage.binary_dilation(ball | shade, iterations=18)
        unfit_draft = ground.copy()
        unfit_draft[shift_zone] = np.clip(ground[shift_zone].astype(int) + 46, 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Direct rejoin_behind(..., unattended=True) with 4 drafts that all carry join_not_fit
            res = lfs.fill_behind(
                before, ball, "ball", behind="brick wall",
                runner=Model(td, [unfit_draft]), stage=td_p / "fill", include_unfit=True,
            )
            rj = lfs.rejoin_behind(
                res, source=before, thing_mask=ball, thing_name="ball",
                neighbours=~(ball | shade), goes_too=shade, include_unfit=True, unattended=True, stage=td_p / "rejoin",
            )
            self.assertEqual(len(rj["candidates"]), 4, [(c["id"], c["notes"]) for c in rj["candidates"]])
            self.assertTrue(all("join_not_fit" in c["notes"] for c in rj["candidates"]),
                            [(c["id"], c["notes"]) for c in rj["candidates"]])
            self.assertEqual(rj["status"], "not looked at")
            self.assertEqual(rj["review_state"], "not looked at")
            self.assertIn(rj["proposal"], {c["id"] for c in rj["candidates"]})
            self.assertIsNotNone(rj["image"])
            self.assertEqual(rj["image"].shape, before.shape)

            # 2. Through layer_rounds.run: never falls back to smear and keeps the ball's shadow layer
            rows = [
                {"name": "wall", "word": "wall", "role": "scene", "mask": ~ball, "parent": None, "depth": [.1, .2], "score": 1.0},
                {"name": "ball", "word": "ball", "role": "object", "mask": ball, "parent": None, "depth": [.1, .2], "score": 1.0},
            ]
            tree = {
                "schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
                "orders": [{"front": "ball", "behind": "wall", "at": [152, 102, 248, 198], "by": "test", "sure": .9}],
            }
            import draft_join
            joined = draft_join.join

            def not_fitting(*args, **kwargs):
                *images, facts = joined(*args, **kwargs)
                return (*images, {**facts, "fits": False})

            with unittest.mock.patch.object(draft_join, "join", side_effect=not_fitting):
                layers, out = layer_rounds.run(before, rows, tree, runner=Model(td, [unfit_draft]), budget=1, seed=17)
            tries = out["rounds"][0]["tries"]
            self.assertCountEqual([t["base"] for t in tries], ["source", "draft"] * 4)
            self.assertTrue(all("join_not_fit" in t["notes"] for t in tries), tries)
            taken = [t["base"] for t in tries if t.get("taken")]
            self.assertEqual(taken, ["draft"], tries)
            self.assertFalse(any(o.get("check") == "smear" for o in out["rounds"][0].get("open", ())), out["rounds"][0])
            # These drafts light the wall round the shadow as well, so they do not show where it ends: it stays and is asked about.
            self.assertFalse(any(la.role == "shadow" for la in layers.ordered()), [la.name for la in layers.ordered()])
            asked = [o for o in out["rounds"][0].get("open", ()) if o["check"] == "shade"]
            self.assertTrue(asked, out["rounds"][0].get("open"))
            # Wall behind ball comes from the drawn background, not a flat colour smear
            wall_rgb = layers.get("wall").rgba[..., :3]
            self.assertGreater(float(wall_rgb[ball].std()), 10.0)

    def test_rounds_shadow_is_rest_only_and_never_moves_with_thing(self):
        """Rounds keep removing the shadow from the ground, mark the Multiply layer rest_only in layerset.json
        and tree.json, restore the picture at rest, and switch the layer off whenever the thing moves."""
        import json
        import layer_check
        import layer_motion
        import layer_move
        import layer_tree
        import layerset

        ground = wall("brick")
        ball = disc(160, 140, 42)
        shade = disc(208, 178, 30) & ~ball
        before = ground.copy()
        before[shade] = np.clip(before[shade].astype(int) // 2, 0, 255).astype(np.uint8)
        before = thing(before, ball, (200, 65, 55))

        rows = [
            {"name": "wall", "word": "wall", "role": "scene", "mask": ~ball, "parent": None, "depth": [.1, .2], "score": 1.0},
            {"name": "ball", "word": "ball", "role": "object", "mask": ball, "parent": None, "depth": [.1, .2], "score": 1.0},
        ]
        tree = {
            "schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [],
            "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
            "orders": [{"front": "ball", "behind": "wall", "at": [118, 98, 202, 182], "by": "test", "sure": .9}],
        }
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            layers, out_tree = layer_rounds.run(before, rows, tree, runner=Model(td, [ground]), budget=1, seed=17)
            self.assertEqual(layer_tree.problems(out_tree, layers), [])
            sh = next(la for la in layers.ordered() if la.role == "shadow")
            self.assertEqual(sh.blend, "multiply")
            self.assertTrue(sh.extra.get("rest_only"))
            self.assertTrue(sh.source.get("rest_only"))
            self.assertIn("layershadow", sh.source.get("note", ""))

            # Ground under the shadow has the shadow removed (brightened back to lit brick)
            self.assertLess(np.abs(layers.get("wall").rgba[shade, :3].astype(int) - ground[shade].astype(int)).mean(), 8.0)

            # Saved layerset.json and tree.json both mark it rest_only and round-trip cleanly
            ls_path = layers.save(td_p / "set")
            doc = json.loads(ls_path.read_text(encoding="utf-8"))
            sh_doc = next(row for row in doc["layers"] if row["name"] == sh.name)
            self.assertTrue(sh_doc.get("rest_only"))
            self.assertTrue(sh_doc["source"].get("rest_only"))
            sh_part = next(p for p in out_tree["parts"] if p["name"] == sh.name)
            self.assertTrue(sh_part.get("rest_only"))
            self.assertEqual(sh_part.get("shadow_move"), "rest_only")

            reloaded = layerset.load(ls_path)
            self.assertTrue(reloaded.get(sh.name).extra.get("rest_only"))
            # At rest the stack puts the source picture back together within 1/255
            self.assertLessEqual(np.abs(reloaded.composite()[..., :3].astype(int) - before.astype(int)).max(), 1)

            import xml.etree.ElementTree as ET
            import zipfile
            import psd

            psd_doc = psd.read(reloaded.export_psd(td_p / "labelled.psd"))
            self.assertIn(f"{sh.name} (rest only)", {r["name"] for r in psd_doc["layers"]})
            with zipfile.ZipFile(reloaded.export_ora(td_p / "ora")) as ora:
                layer_names = {r.get("name") for r in ET.fromstring(ora.read("stack.xml")).iter("layer")}
            self.assertIn(f"{sh.name} (rest only)", layer_names)

            # Free shift (as used by check pictures): rest-only shadow switches off and never moves with the ball
            stack = layer_move.Stack(reloaded)
            moved_p, _ = stack.moved(sh.name, {}, shift={"ball": (45, 0)})
            self.assertEqual(float(moved_p[..., 3].max()), 0.0)
            shifted_comp = np.rint(stack.stack({}, [0, 0, W, H], shift={"ball": (45, 0)})[..., :3] * 255).astype(np.uint8)
            # Neither old shadow spot nor shifted shadow spot (away from shifted ball) is darkened by the rest-only shadow
            old_spot = shade & ~np.roll(ball, 45, axis=1)
            new_spot = np.roll(shade, 45, axis=1) & ~np.roll(ball, 45, axis=1)
            self.assertLess(np.abs(shifted_comp[old_spot].astype(int) - ground[old_spot].astype(int)).mean(), 8.0)
            self.assertLess(np.abs(shifted_comp[new_spot].astype(int) - ground[new_spot].astype(int)).mean(), 8.0)

            # Slide joint motion: shadow_motion switches it off (mode='off', opacity=0.0)
            slide_tree = {**out_tree, "parts": [
                ({**p, "motion": {"kind": "slide", "to": [240, 140], "range": [0, 80]}} if p["name"] == "ball" else p)
                for p in out_tree["parts"]
            ]}
            q = layer_motion.shadow_motion(slide_tree, sh.name, {"ball": 45.0})
            self.assertEqual(q["mode"], "off")
            self.assertEqual(q["opacity"], 0.0)

            # Check-picture sheets succeed with the rest-only shadow switched off when moved
            sheets = layer_check.sheets(stack, td_p / "sheets", clip=False)
            self.assertTrue(sheets["move"])

    def test_shadow_attachment_rejects_ambiguous_or_invalid_results_before_writing(self):
        import layerset

        layers = layerset.LayerSet(4, 4)
        rgba = np.full((4, 4, 4), 255, np.uint8)
        for name in ("cup", "bowl"):
            layers.add(name, rgba, role="element")
        good = layerset.LayerSet(4, 4)
        good.add("shade", rgba, role="shadow")
        duplicate = good.copy()
        duplicate.add("second", rgba, role="shadow")
        hidden = good.copy()
        hidden.get("shade").opacity = 0
        resting = good.copy()
        resting.get("shade").extra["rest_only"] = True
        wrong_size = layerset.LayerSet(6, 4)
        wrong_size.add("shade", np.full((4, 6, 4), 255, np.uint8), role="shadow")
        bad_crop = wrong_size.copy()
        bad_crop.tree = {"picture": [4, 0, 8, 4]}
        wrong_thing = good.copy()
        wrong_thing.tree = {"parts": [{"name": "shade", "of": "cup"}]}
        before = layers.names()
        for invalid, message in ((duplicate, "two or more"), (hidden, "no separated shadow"),
                                 (resting, "resting"), (wrong_size, "expected 4x4"),
                                 (bad_crop, "outside"), (wrong_thing, "'cup'.*'bowl'")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                layer_rounds.attach_shadows(layers, None, {"cup": good, "bowl": invalid}, in_place=True)
            self.assertEqual(layers.names(), before)
        with self.assertRaisesRegex(ValueError, "no thing.*'missing'"):
            layer_rounds.attach_shadows(layers, None, {"missing": good})
        result, tree = layer_rounds.attach_shadows(layers, None, {"cup": good})
        self.assertEqual(result.get("cup_shadow").role, "shadow")
        self.assertTrue(result.moved_shadow(result.get("cup_shadow")))
        self.assertFalse(result.get("cup_shadow").visible)
        self.assertEqual(tree["parts"][-1]["of"], "cup")

    def test_attachment_without_paint_has_no_segmentation_or_depth_dependencies(self):
        import block_needs
        step = {"kind": "layerise", "layerset": "old.json", "shadow_layers": {"object": "cast.json"}}
        self.assertEqual(block_needs.groups(step), [])
        self.assertIn("sam3", block_needs.groups(dict(step, input="picture.png")))

    def test_legacy_shadow_by_name_without_a_tree_row_is_linked_to_its_caster(self):
        import layer_move
        import layerset

        def patch(color, x0, y0, x1, y1):
            out = np.zeros((30, 60, 4), np.uint8)
            out[y0:y1, x0:x1] = color
            return out

        layers = layerset.LayerSet(60, 30)
        layers.add("ground", patch((220, 220, 220, 255), 0, 0, 60, 30), role="background")
        layers.add("box_shadow", patch((100, 100, 100, 255), 10, 20, 22, 24), role="shadow", blend="multiply")
        layers.add("box", patch((180, 40, 40, 255), 10, 8, 22, 20), role="element")
        layers.add("other", patch((20, 40, 180, 255), 4, 2, 8, 6), role="element")
        tree = {"parts": [{"name": "ground", "role": "scene"},
                          {"name": "box", "role": "object", "joint": [16, 15],
                           "motion": {"kind": "slide", "range": [0, 30], "to": [46, 15]}},
                          {"name": "other", "role": "object", "motion": {"kind": "slide", "range": [0, 8], "to": [1, 0]}}]}
        cast = layerset.LayerSet(60, 30)
        cast.add("shade", patch((0, 0, 0, 128), 10, 20, 22, 24), role="shadow")
        attached, _ = layer_rounds.attach_shadows(layers, tree, {"box": cast})
        np.testing.assert_array_equal(attached.composite(), layers.composite())
        stack = layer_move.Stack(attached)
        for moved in (stack.stack({"box": 30}, [0, 0, 60, 30]),
                      stack.stack({"other": 4}, [0, 0, 60, 30], shift={"box": (30, 0)})):
            self.assertAlmostEqual(float(moved[22, 16, 0] * 255), 220, delta=1)
            self.assertAlmostEqual(float(moved[22, 46, 0] * 255), 220*127/255, delta=1)

    def test_a_resting_shadow_of_an_older_set_goes_off_when_the_new_one_moves(self):
        import layer_move
        import layerset

        def patch(color, x0, y0, x1, y1):
            out = np.zeros((40, 60, 4), np.uint8)
            out[y0:y1, x0:x1] = color
            return out

        layers = layerset.LayerSet(60, 40)
        layers.add("ground", patch((200, 200, 200, 255), 0, 0, 60, 40), role="background")
        layers.add("box_shadow", patch((100, 100, 100, 255), 10, 26, 22, 30), role="shadow", blend="multiply")
        layers.add("box", patch((180, 40, 40, 255), 10, 12, 22, 26), role="element")
        layers.tree = {"schema": "artpipe.parttree/1", "width": 60, "height": 40, "parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "box", "role": "object", "parent": None, "joint": [16, 20], "motion": {"kind": "slide", "range": [0, 30], "to": [46, 20]}},
            {"name": "box_shadow", "role": "shadow", "of": "box", "on": "ground", "parent": None}]}
        cast = layerset.LayerSet(60, 40)
        cast.add("shade", patch((0, 0, 0, 128), 10, 26, 22, 30), role="shadow")
        rest = np.asarray(layers.composite())
        out, tree = layer_rounds.attach_shadows(layers, layers.tree, {"box": cast})
        self.assertTrue(out.rest_shadow(out.get("box_shadow")))
        self.assertFalse(layers.rest_shadow(layers.get("box_shadow")), "the given set stays as it was")
        self.assertEqual(next(p for p in tree["parts"] if p["name"] == "box_shadow")["shadow_move"], "rest_only")
        np.testing.assert_array_equal(np.asarray(out.composite()), rest)
        moved = np.asarray(layer_move.Stack(out).stack({"box": 30}, [0, 0, 60, 40]))[..., 0]*255
        self.assertAlmostEqual(moved[28, 16], 200, delta=1)
        self.assertAlmostEqual(moved[28, 46], 200*(1-128/255), delta=1.5)      # one shadow, not two

    def test_finished_layershadow_attaches_beside_resting_shadow_keeping_exact_rest(self):
        """Reader probe turned into a test: attaching a finished layershadow result keeps the resting Multiply
        layer (rest_only) intact so rest stays exact, adds the movable layer beside it (moved_only, hidden at
        rest and named '(when moved)' in exports), and shows only the movable shadow when the caster moves."""
        import json
        import xml.etree.ElementTree as ET
        import zipfile
        import layer_cleanup
        import layer_join_effect
        import layer_motion
        import layer_move
        import layer_steps
        import layer_tree
        import layerset
        import psd

        ground = wall("brick")
        ball = disc(150, 140, 38)
        shade = disc(194, 174, 28) & ~ball
        before = ground.copy()
        before[shade] = np.clip(before[shade].astype(int) // 2, 0, 255).astype(np.uint8)
        before = thing(before, ball, (200, 65, 55))

        rows = [
            {"name": "wall", "word": "wall", "role": "scene", "mask": ~ball, "parent": None, "depth": [.1, .2], "score": 1.0},
            {"name": "ball", "word": "ball", "role": "object", "mask": ball, "parent": None, "depth": [.1, .2], "score": 1.0},
        ]
        tree = {
            "schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [],
            "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
            "orders": [{"front": "ball", "behind": "wall", "at": [112, 102, 188, 178], "by": "test", "sure": .9}],
        }
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            layers, out_tree = layer_rounds.run(before, rows, tree, runner=Model(td, [ground]), budget=1, seed=17)
            rest_sh = next(la for la in layers.ordered() if la.role == "shadow")
            rest_id = rest_sh.id
            rounds_ls_path = layers.save(td_p / "rounds_set")
            self.assertTrue(layer_cleanup.rest_error(layers, before)["ok"])

            # Build a real finished layershadow (joined_edit + plain_plate) result for ball
            src_rgba = np.dstack([before, np.full((H, W), 255, np.uint8)])
            clean_rgba = np.dstack([ground, np.full((H, W), 255, np.uint8)])
            plain_rgba = np.full((H, W, 4), (242, 240, 236, 255), np.uint8)
            plain_rgba[shade, :3] = (120, 122, 126)
            plain_rgba[ball, :3] = (200, 65, 55)
            sh_stack, sh_facts = layer_join_effect.separate_joined(
                src_rgba, clean_rgba, ball, name="ball", caster_matte=ball.astype(np.float32),
                plain_plate=plain_rgba, plain_matte=ball.astype(np.float32),
            )
            self.assertEqual(sh_facts["status"], "separated")
            sh_ls_path = sh_stack.save(td_p / "sh_ball")

            # 1) Direct attach_shadows API: BOTH resting and movable shadow stay in the set
            attached, att_tree = layer_rounds.attach_shadows(layers, out_tree, {"ball": sh_ls_path})
            self.assertEqual(layer_tree.problems(att_tree, attached), [])
            self.assertEqual(attached.validate(), [])

            # Resting layer stays intact, visible, Multiply, rest_only
            kept_rest = attached.get(rest_sh.name)
            self.assertEqual(kept_rest.id, rest_id)
            self.assertEqual(kept_rest.blend, "multiply")
            self.assertTrue(kept_rest.visible)
            self.assertTrue(attached.rest_shadow(kept_rest))

            # Movable layer sits beside it, hidden at rest, normal blend, moved_only
            moved_sh = next(la for la in attached.ordered() if la.role == "shadow" and la.name != rest_sh.name)
            self.assertEqual(moved_sh.blend, "normal")
            self.assertFalse(moved_sh.visible)
            self.assertTrue(attached.moved_shadow(moved_sh))
            self.assertFalse(attached.rest_shadow(moved_sh))
            self.assertEqual(moved_sh.source.get("step"), "layershadow")
            moved_part = next(p for p in att_tree["parts"] if p["name"] == moved_sh.name)
            self.assertTrue(moved_part.get("moved_only"))
            self.assertEqual(moved_part.get("shadow_move"), "auto")

            # EXACT REST: both LayerSet.composite() and Stack.rest() match the source picture within 1/255!
            rest_check = layer_cleanup.rest_error(attached, before)
            self.assertTrue(rest_check["ok"], rest_check)
            self.assertEqual(rest_check["over"], 0, rest_check)
            stack = layer_move.Stack(attached)
            stack_rest_rgb = np.rint(stack.rest()[..., :3] * 255).astype(np.uint8)
            self.assertLessEqual(int(np.abs(stack_rest_rgb.astype(int) - before.astype(int)).max()), 1)
            # At rest in Stack: resting layer is ON, movable layer is OFF
            self.assertGreater(float(stack.moved(kept_rest.name, {})[0][..., 3].max()), 0.2)
            self.assertEqual(float(stack.moved(moved_sh.name, {})[0][..., 3].max()), 0.0)

            # MOVED (free shift): resting layer switches OFF, ONLY the movable layer shows & moves with ball!
            rest_moved, _ = stack.moved(kept_rest.name, {}, shift={"ball": (45, 0)})
            mov_moved, _ = stack.moved(moved_sh.name, {}, shift={"ball": (45, 0)})
            self.assertEqual(float(rest_moved[..., 3].max()), 0.0)
            self.assertGreater(float(mov_moved[..., 3].max()), 0.2)
            shifted_comp = np.rint(stack.stack({}, [0, 0, W, H], shift={"ball": (45, 0)})[..., :3] * 255).astype(np.uint8)
            old_spot = shade & ~np.roll(ball, 45, axis=1) & ~np.roll(shade, 45, axis=1)
            new_spot = np.roll(shade, 45, axis=1) & ~np.roll(ball, 45, axis=1)
            # Old shadow place is clean lit wall (resting shadow is off), new shadow place is darkened by movable shadow
            self.assertLess(np.abs(shifted_comp[old_spot].astype(int) - ground[old_spot].astype(int)).mean(), 8.0)
            self.assertGreater(float((ground[new_spot].astype(int) - shifted_comp[new_spot].astype(int)).mean()), 15.0)

            # MOVED (joint slide): layer_motion.shadow_motion is the one switch for both layers
            slide_tree = {**att_tree, "parts": [
                ({**p, "motion": {"kind": "slide", "to": [230, 140], "range": [0, 80]}} if p["name"] == "ball" else p)
                for p in att_tree["parts"]
            ]}
            self.assertEqual(layer_motion.shadow_motion(slide_tree, kept_rest.name, {})["opacity"], 1.0)
            self.assertEqual(layer_motion.shadow_motion(slide_tree, moved_sh.name, {})["opacity"], 0.0)
            q_rest = layer_motion.shadow_motion(slide_tree, kept_rest.name, {"ball": 45.0})
            q_mov = layer_motion.shadow_motion(slide_tree, moved_sh.name, {"ball": 45.0})
            self.assertEqual((q_rest["mode"], q_rest["opacity"]), ("off", 0.0))
            self.assertEqual((q_mov["mode"], q_mov["opacity"]), ("shift", 1.0))

            # 2) Through layerise rounds capability with layerset + shadow_layers + PSD/ORA/parts exports
            from capabilities.layerise import plan as layerise_plan
            step = {
                "kind": "layerise",
                "layerset": str(rounds_ls_path),
                "shadow_layers": {"ball": str(sh_ls_path)},
                "formats": ["png", "psd", "ora", "parts"],
            }
            layerise_plan.validate(step)
            self.assertEqual(layerise_plan.needs(step), {"group": "cpu"})
            out_dir = td_p / "layerise_attached"
            out_dir.mkdir()
            out_ls_path = layer_steps.run_layerise(step, out_dir, Path, None)
            out_doc = json.loads(out_ls_path.read_text(encoding="utf-8"))
            rest_row = next(r for r in out_doc["layers"] if r["name"] == rest_sh.name)
            mov_row = next(r for r in out_doc["layers"] if r["name"] == moved_sh.name)
            self.assertTrue(rest_row.get("rest_only"))
            self.assertTrue(rest_row.get("visible"))
            self.assertTrue(mov_row.get("moved_only"))
            self.assertFalse(mov_row.get("visible"))
            self.assertEqual(mov_row["blend"], "normal")
            self.assertEqual(mov_row["source"]["step"], "layershadow")

            # Report confirms exact rest with zero mismatch warning!
            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["rest"]["ok"], report["rest"])
            self.assertEqual(report["rest"]["over"], 0, report["rest"])

            # PSD and ORA exports hide the movable shadow and name it '(when moved)' while resting stays '(rest only)'
            psd_layers = {row["name"]: row for row in psd.read(out_dir / "layers.psd")["layers"]}
            self.assertIn(f"{rest_sh.name} (rest only)", psd_layers)
            self.assertTrue(psd_layers[f"{rest_sh.name} (rest only)"]["visible"])
            self.assertIn(f"{moved_sh.name} (when moved)", psd_layers)
            self.assertFalse(psd_layers[f"{moved_sh.name} (when moved)"]["visible"])
            with zipfile.ZipFile(out_dir / "layers.ora") as zf:
                stack_xml = ET.fromstring(zf.read("stack.xml"))
            ora_layers = {el.attrib["name"]: el.attrib for el in stack_xml.iter("layer")}
            self.assertEqual(ora_layers[f"{rest_sh.name} (rest only)"].get("visibility", "visible"), "visible")
            self.assertEqual(ora_layers[f"{moved_sh.name} (when moved)"].get("visibility"), "hidden")

            # 3) Empty layershadow result (status not done / no shadow layer) is refused cleanly
            empty_sh = layerset.LayerSet(W, H)
            empty_sh.add("ground", clean_rgba, role="background")
            with self.assertRaisesRegex(ValueError, "no separated shadow layer"):
                layer_rounds.attach_shadows(layers, out_tree, {"ball": empty_sh})


class SharedHeadsMendsTests(unittest.TestCase):
    """Part B: six shared mends verified on small made-up pictures."""

    def test_b1_only_staying_words_searched_and_no_lifted_place_reopens(self):
        ground = wall("brick")
        ear_l, ear_r, head = disc(120, 160, 32), disc(320, 160, 32), disc(220, 160, 65)
        ear_l &= ~head
        ear_r &= ~head
        after = thing(thing(ground, head, (210, 170, 140)), ear_r, (200, 140, 110))
        before = thing(after, ear_l, (200, 140, 110))
        asked = []

        def search(_, words):
            asked.extend(words)
            # Re-finding 'ear' over the lifted ear_l spot must NOT open ear_2, while extending head works!
            return [
                dict(word="ear", source="caller", role=None, score=0.92, mask=ear_l.astype(np.float32)),
                dict(word="head", source="caller", role=None, score=0.95, mask=head.astype(np.float32)),
            ]

        inside = [dict(name="ear_left", word="ear", role="object", mask=ear_l)]
        rest = [
            dict(name="ear_right", word="ear", role="object", mask=ear_r),
            dict(name="head", word="head", role="character", mask=head),
            dict(name="wall", word="wall", role="scene", mask=~(ear_l | ear_r | head)),
        ]
        tree = {"parts": [dict(name="hat", word="hat", role="item")], "orders": []}
        got = layer_rounds.lift(before, after, inside, rest, hole=ear_l, search=search, tree=tree, used_names={"ear_left", "hat"})
        self.assertEqual(asked, ["ear", "head", "wall"])
        self.assertNotIn("hat", asked)
        self.assertEqual(sorted(r["name"] for r in got["rest"]), ["ear_right", "head", "wall"])

    def test_b2_role_scene_and_item_consistent_in_tree_and_rows_no_extra_bg_round(self):
        import layer_tree

        ground = wall("flat")
        head = disc(220, 160, 60)
        glasses = disc(220, 150, 22)
        bg = ~head
        rows = [
            dict(name="backdrop", word="backdrop", role="object", parent=None, mask=bg),
            dict(name="head", word="head", role="character", parent=None, mask=head & ~glasses),
            dict(name="glasses", word="glasses", role="object", parent="head", mask=glasses),
        ]
        tree = {
            "schema": layer_tree.SCHEMA, "width": W, "height": H,
            "parts": [
                {"name": "backdrop", "word": "backdrop", "role": "object", "parent": None, "over": []},
                {"name": "head", "word": "head", "role": "character", "parent": None, "over": ["backdrop"]},
                {"name": "glasses", "word": "glasses", "role": "object", "parent": "head", "over": ["head"], "worn": "free"},
            ],
            "orders": [{"front": "glasses", "behind": "head"}, {"front": "head", "behind": "backdrop"}],
        }
        t2, r2, _ = layer_tree.apply(tree, rows, [
            {"set": "backdrop", "role": "scene"},
            {"set": "glasses", "role": "item"},
        ])
        self.assertEqual({r["name"]: r["role"] for r in r2}["backdrop"], "scene")
        self.assertEqual({r["name"]: r["role"] for r in r2}["glasses"], "item")
        p = layer_rounds.plan(r2, t2)
        self.assertEqual(p["rounds"], [["glasses"], ["head"]])
        self.assertEqual(p["bottom"], ["backdrop"])
        with tempfile.TemporaryDirectory() as td:
            pic = thing(thing(ground, head, (215, 175, 145)), glasses, (30, 150, 150))
            no_gl = thing(ground, head, (215, 175, 145))
            ls, out_t = layer_rounds.run(pic, r2, t2, runner=Model(td, [no_gl, ground]))
        self.assertNotIn("background_2", ls.names())
        self.assertIn("backdrop", ls.names())
        self.assertEqual(ls.get("backdrop").role, "background")
        self.assertGreater(int(ls.get("backdrop").rgba[..., :3].mean()), 20)

    def test_b3_front_removes_opposite_over_entry(self):
        import layer_tree

        head, hair = disc(220, 160, 60), disc(220, 120, 48)
        rows = [
            dict(name="wall", word="wall", role="scene", parent=None, mask=~(head | hair)),
            dict(name="head", word="head", role="character", parent=None, mask=head & ~hair),
            dict(name="hair", word="hair", role="character", parent="head", mask=hair),
        ]
        tree = {
            "schema": layer_tree.SCHEMA, "width": W, "height": H,
            "parts": [
                {"name": "wall", "role": "scene", "parent": None, "over": []},
                {"name": "head", "role": "character", "parent": None, "over": ["hair", "wall"]},
                {"name": "hair", "role": "character", "parent": "head", "over": ["wall"], "worn": "free"},
            ],
            "orders": [{"front": "head", "behind": "hair"}],
        }
        t2, r2, _ = layer_tree.apply(tree, rows, [{"front": ["hair", "head"]}])
        head_p = next(p for p in t2["parts"] if p["name"] == "head")
        self.assertNotIn("hair", head_p["over"])
        self.assertNotIn(("head", "hair"), layer_rounds._orders(t2))
        self.assertIn(("hair", "head"), layer_rounds._orders(t2))
        self.assertEqual(layer_rounds.plan(r2, t2)["rounds"], [["hair"], ["head"]])

    def test_b4_part_lifted_in_own_round_keeps_parent_for_motion(self):
        import layer_tree

        ground = wall("flat")
        head = disc(220, 170, 58)
        hair = disc(220, 125, 44)
        no_hair = thing(ground, head, (215, 175, 145))
        pic = thing(no_hair, hair, (30, 30, 38))
        rows = [
            dict(name="wall", word="wall", role="scene", parent=None, mask=~(head | hair)),
            dict(name="head", word="head", role="character", parent=None, mask=head & ~hair),
            dict(name="hair", word="hair", role="character", parent="head", mask=hair),
        ]
        tree = {
            "schema": layer_tree.SCHEMA, "width": W, "height": H,
            "parts": [
                {"name": "wall", "word": "wall", "role": "scene", "parent": None, "over": []},
                {"name": "head", "word": "head", "role": "character", "parent": None, "over": ["wall"]},
                {"name": "hair", "word": "hair", "role": "character", "parent": "head", "over": ["wall"], "worn": "free"},
            ],
            "orders": [{"front": "head", "behind": "wall"}],
        }
        t2, r2, _ = layer_tree.apply(tree, rows, [{"front": ["hair", "head"]}])
        with tempfile.TemporaryDirectory() as td:
            ls, out_t = layer_rounds.run(pic, r2, t2, runner=Model(td, [no_hair, ground]))
        hair_row = next(p for p in out_t["parts"] if p["name"] == "hair")
        self.assertEqual(hair_row["parent"], "head")
        self.assertGreater(int((ls.get("head").made[hair & head] > 0).sum()), 50)

    def test_b5_plan_estimate_counts_rounds_after_changes(self):
        import layer_discover
        import layer_tree
        from capabilities.layerise import plan as layerise_plan

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            head, hair, hat = disc(220, 170, 60), disc(220, 130, 45), disc(220, 95, 38)
            rows = [
                dict(name="wall", word="wall", role="scene", mask=(~(head | hair | hat)).astype(np.float32)),
                dict(name="head", word="head", role="character", mask=(head & ~hair & ~hat).astype(np.float32)),
                dict(name="hair", word="hair", role="character", mask=(hair & ~hat).astype(np.float32)),
                dict(name="hat", word="hat", role="item", mask=hat.astype(np.float32)),
            ]
            layer_discover.save_elements(rows, root, size=(W, H))
            tree = {
                "schema": layer_tree.SCHEMA, "width": W, "height": H,
                "parts": [
                    {"name": "wall", "word": "wall", "role": "scene", "parent": None, "over": []},
                    {"name": "head", "word": "head", "role": "character", "parent": None, "over": ["wall"]},
                    {"name": "hair", "word": "hair", "role": "character", "parent": "head", "over": ["wall"], "worn": "free"},
                    {"name": "hat", "word": "hat", "role": "item", "parent": "head", "over": ["wall"], "worn": "free"},
                ],
                "orders": [],
            }
            layer_tree.save(tree, root)
            note = layerise_plan._estimate({
                "kind": "layerise",
                "tree": str(root / "tree.json"),
                "changes": [{"front": ["hat", "hair"]}, {"front": ["hair", "head"]}],
            })
            self.assertIn("3 rounds:", note)
            self.assertIn("hat", note)
            self.assertIn("hair", note)
            self.assertIn("head", note)

    def test_b6_empty_working_folder_and_zero_byte_done_do_not_fail_acceptance(self):
        import acceptance
        import layer_saves

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_work = root / "steps"
            empty_work.mkdir()
            rep = {}
            gates = acceptance.Gates({"kind": "layerise"}, rep)
            info = gates.inspect(empty_work, leaf="steps", primary=False, allow_empty=True)
            self.assertEqual(info, {"files": 0})
            self.assertTrue(all(c["ok"] for c in rep.get("checks", ())))
            # Resuming from an older saved round with a 0-byte `done` marker upgrades it to non-empty.
            old_dir = root / "old_rounds"
            (old_dir / "drawings" / "abc").mkdir(parents=True)
            (old_dir / "drawings" / "abc" / "done").touch()
            s_old = layer_saves.Saves(old_dir)
            s_old.save(0, {"ok": True}, {"rounds": 1})
            new_dir = root / "new_rounds"
            layer_saves.Saves(new_dir, old_dir / "00.json")
            self.assertGreater((new_dir / "drawings" / "abc" / "done").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
