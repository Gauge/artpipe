"""One thing taken apart: canvases, choice of parts, owners, tree. Small drawn pictures and a stand-in for the segmenter."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_discover  # noqa: E402
import layer_parts  # noqa: E402

H, W = 240, 320


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


DOOR, PANE, KNOB = box(100, 40, 200, 220), box(120, 60, 180, 110), box(182, 130, 190, 138)
RGB = np.full((H, W, 3), 200, np.uint8)
RGB[DOOR], RGB[PANE], RGB[KNOB] = (120, 80, 40), (150, 190, 220), (220, 190, 60)
DEPTH = np.where(DOOR, .5, .2).astype(np.float32)


def seen(word, mask, score=.9, canvas="alone", source="caller", cut=False):
    return {"word": word, "source": source, "score": score, "canvas": canvas, "cut": cut, "mask": mask.astype(np.float32)}


def rows():
    out = []
    for name, mask, role in (("wall", ~DOOR, "scene"), ("door", DOOR, "object")):
        out.append({"name": name, "word": name, "words": {name: .9}, "source": "caller", "role": role, "mask": mask, "whole": mask,
                    "soft": mask.astype(np.float32), "parent": None, "score": .9, **layer_parts.measured(mask, DEPTH)})
    return out


def segmenter(known):
    """Answers a batch as SAM 3 would, from {word: mask of the picture} and the canvases' places."""
    places = {name: at for name, at, _ in layer_parts.canvases(RGB, DOOR)}

    def segment(batch, **_):
        for step in batch:
            out = Path(step["out"])
            out.mkdir(parents=True)
            x0, y0, x1, y1 = places[Path(step["image"]).stem.split("-")[1]]
            with Image.open(step["image"]) as im:
                size, parts = im.size, []
            for name, row in step["parts"].items():
                mask = known.get(row["phrases"][0])
                hit = mask is not None and mask[y0:y1, x0:x1].any()
                if hit:
                    Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8)*255).resize(size).save(out / f"{name}.png")
                parts.append({"name": name, "found": bool(hit), "mask": f"{name}.png", "confidence": .9})
            yield {"parts": parts}
    return segment


class PartsTest(unittest.TestCase):
    def test_ming_answers_keep_source_coverage_and_ids_without_drawing_again(self):
        import layer_ming
        import layer_steps

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            picture = root / "door.png"
            # The outside, panel and a handle each have distinct paint.
            source = np.dstack((RGB, DOOR.astype(np.uint8) * 255))
            Image.fromarray(source).save(picture)
            elements = [{"name": "door", "group": True},
                        {"name": "pane", "parent": "door"}, {"name": "panel", "parent": "door"}]
            other = box(150, 150, 159, 157)
            everywhere = np.ones((H, W), bool)                 # the background that is added last
            draft = {"A": [PANE, DOOR & ~KNOB, everywhere], "B": [PANE | KNOB | other, DOOR & ~KNOB, everywhere]}
            one, two = root / "one", root / "two"
            one.mkdir()
            two.mkdir()
            with patch("layer_splitter.outline_takes", return_value=draft) as model:
                earlier = layer_ming.run({"elements": elements}, one, picture)
                model.assert_called_once()
            before, meta = layer_discover.load_elements(earlier)
            self.assertEqual(meta["review"], "not looked at")
            self.assertEqual({r["name"]: r["id"] for r in before}["pane"], "L2")
            self.assertTrue(all(r["role"] == "element" for r in before))
            self.assertTrue((one / "take-A.png").is_file() and (one / "take-B.png").is_file())
            rest = next(q for q in json.loads((one / "find.json").read_text())["questions"] if q["reason"] == "rest")
            with patch("layer_splitter.outline_takes", side_effect=AssertionError("unexpected model call")):
                later = layer_ming.run({"rename": {"pane": "panel", "panel": "pane"}, "pick": {"pane": "B"},
                                        "give_to": [{"piece": rest["id"], "name": "handle", "parent": "panel"}]},
                                       two, picture, previous=earlier)
            rows, tree = layer_steps.proposal(later)
            self.assertEqual(tree["review"], "answered")
            by_name = {r["name"]: r for r in rows}
            self.assertEqual(by_name["panel"]["id"], "L2")
            self.assertTrue(by_name["panel"]["mask"][other].all())
            self.assertTrue(np.array_equal(by_name["handle"]["mask"], KNOB))
            self.assertEqual(by_name["handle"]["parent"], "panel")
            self.assertGreater(by_name["handle"]["order"], by_name["panel"]["order"])
            self.assertEqual(next(r for r in tree["parts"] if r["name"] == "handle")["parent"], "panel")
            self.assertTrue(np.array_equal(np.sum([r["mask"] for r in rows], axis=0), DOOR))
            self.assertEqual(tree["within"]["panel"], {"parent": "door"})
            wrong = root / "wrong.png"
            Image.fromarray(np.zeros_like(source)).save(wrong)
            with self.assertRaisesRegex(ValueError, "exact source"):
                layer_ming.run({}, two, wrong, previous=later)
            (root / "words").mkdir()
            with self.assertRaisesRegex(ValueError, "only a Ming proposal"):
                layer_ming.run({}, two, picture, previous=root / "words" / "elements.json")

    def test_scattered_book_is_not_a_part(self):
        book = np.zeros_like(DOOR)
        for y in range(47, 207, 25):
            for x in range(107, 193, 21):
                book[y:y+6, x:x+6] = True
        parts, told = layer_parts.choose([seen("book", book), seen("knob", KNOB)], DOOR)
        self.assertEqual([p["word"] for p in parts], ["knob"])
        self.assertIn(("book", "scattered patches", [107, 47, 197, 203]), [(d["word"], d["why"], d["box"]) for d in told if d.get("box")])

    def test_small_remainder_is_not_the_raster_carrier(self):
        wide, slim = box(100, 40, 190, 220), box(190, 40, 200, 220)
        out, _ = layer_parts.take_apart(RGB, rows(), "door", ["leaf"], DEPTH, [seen("leaf", wide)])
        by_name = {r["name"]: r for r in out}
        self.assertNotIn("door", by_name)
        self.assertEqual(by_name["door_leaf"]["parent"], "door")
        remaining = next(r for r in out if np.array_equal(r["mask"], slim))
        self.assertEqual(remaining["parent"], "door")
        np.testing.assert_array_equal(sum(r["mask"].astype(int) for r in out), 1)

    def test_a_prior_tree_must_name_each_published_raster_layer(self):
        import layer_tree

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = layer_discover.save_elements(rows(), tmp, size=(W, H))
            layer_tree.save({"width": W, "height": H, "parts": [{"name": "wall"}]}, tmp / "tree.json")
            with self.assertRaisesRegex(ValueError, "tree has no row for door"):
                layer_discover.proposed(path)

    def test_a_virtual_carrier_keeps_its_rasters_in_one_round(self):
        import layer_build

        rows = [{"name": "left", "parent": "group"}, {"name": "right", "parent": "group"}, {"name": "post"}]
        tree = {"parts": [{"name": "group", "role": "object"}], "orders": [{"front": "post", "behind": "left"}]}
        self.assertEqual(layer_build.first(rows, tree), ["post"])

    def test_failed_preview_does_not_publish_a_proposal_without_a_tree(self):
        from capabilities.layerfind import run as layerfind

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            tree = {"round": [], "questions": [], "words": []}
            proposed = [{**r, "say": r["name"]} for r in rows()]
            with patch("layer_discover.propose", return_value=(proposed, tree)), \
                 patch("layer_steps.load_source", return_value=RGB), \
                 patch.object(layerfind, "_sheet", side_effect=RuntimeError("failed preview")):
                with self.assertRaisesRegex(RuntimeError, "failed preview"):
                    layerfind._propose({}, dest, dest / "input.png")
            self.assertFalse((dest / "elements.json").exists())
            self.assertFalse((dest / "tree.json").exists())

    def test_no_word_is_asked_by_its_made_up_name(self):
        import layer_again
        import layer_discover
        import segment

        asked = []

        def nothing(batch, **_):
            for step in batch:
                asked.append(segment.normalize_parts(step["parts"]))
                yield {"parts": []}
        words = [{"word": w, "source": "caller", "role": "object"} for w in ("shadow on the ground", "a red mill, old")]
        with tempfile.TemporaryDirectory() as tmp:
            picture = Image.fromarray(RGB)
            picture.save(Path(tmp) / "p.png")
            layer_discover.look_for(Path(tmp) / "p.png", words, tmp, segment=nothing)
            layer_again.look(picture, words, tmp, segment=nothing)
            layer_parts.look_for(RGB, [{"mask": DOOR, "words": [w["word"] for w in words], "whole": "door"}], tmp, segment=nothing)
        phrases = [p["phrases"] for parts in asked for p in (parts.values() if isinstance(parts, dict) else parts)]
        self.assertFalse([p for ps in phrases for p in ps if re.fullmatch(r"w\d+", p)])
        self.assertIn(["shadow on the ground", "shadow"], phrases)                               # the shortened form is asked still
        self.assertIn(["a red mill, old", "red mill, old", "red mill"], phrases)

    def test_a_part_found_narrow_and_wide_is_one_part(self):
        def settled(wide, narrow, words=("spoke", "spoke")):
            owner = np.zeros((100, 100), int)
            owner[wide], owner[narrow] = 1, 2
            layer_parts.seen_twice([dict(mask=m, words={w: 1}) for m, w in zip((wide, narrow), words)], owner)
            return [int((owner == k).sum()) for k in (1, 2)]

        at = lambda x0, y0, x1, y1: np.s_[y0:y1, x0:x1]
        def mask(*boxes):
            out = np.zeros((100, 100), bool)
            for b in boxes:
                out[at(*b)] = True
            return out
        wide, narrow = mask((20, 20, 26, 70)), mask((22, 20, 26, 70))
        self.assertEqual(settled(wide, narrow), [0, 300])                                       # the edge along a spoke is the spoke
        self.assertEqual(settled(wide, narrow, ("rim", "spoke")), [100, 200])                    # two words, two parts
        self.assertEqual(settled(mask((20, 20, 40, 70)), mask((28, 20, 40, 70))), [400, 600])    # a board beside a board
        self.assertEqual(settled(mask((20, 20, 26, 90)), narrow), [220, 200])                    # it goes on past the other's end

    def test_a_proposal_without_questions_is_whole(self):
        import registry
        from capabilities.layerfind import run as layerfind

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            tree = {"round": [], "questions": [], "words": []}
            with patch("layer_discover.propose", return_value=([{**r, "say": r["name"]} for r in rows()], tree)), \
                 patch("layer_steps.load_source", return_value=RGB):
                layerfind._propose({}, dest, dest / "input.png")
            missing = {n for n in registry.outputs({"kind": "layerfind", "input": "a.png"}) if not (dest / n).exists()}
        self.assertEqual(missing, {"questions", "offers", "depth.png"})        # there is no input.png to measure
        self.assertTrue(registry.outputs({"kind": "layerfind", "input": "a.png"})["questions"]["optional"])

    def test_a_word_that_found_nothing_is_known(self):
        rows = [dict(word="chest", words={"chest": .9}), dict(word="lamp", words={"lamp": .9, "lantern": .5})]
        self.assertEqual(layer_discover._lost(["chest", "lantern", "lock"], rows), ["lock"])

    def test_small_part_is_found_on_the_enlarged_canvas_and_laid_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            finds = layer_parts.look_for(RGB, [{"mask": DOOR, "words": ["knob"]}], tmp, segment=segmenter({"knob": KNOB}))[0]
        parts, _ = layer_parts.choose(finds, DOOR)
        self.assertEqual([p["word"] for p in parts], ["knob"])
        self.assertGreater(np.count_nonzero(parts[0]["mask"] & KNOB)/np.count_nonzero(parts[0]["mask"] | KNOB), .7)

    def test_tile_edge_does_not_cut_a_part_where_its_parent_ends(self):
        tile = (100, 40, 200, 100)
        soft = np.zeros((60, 100), np.float32)
        soft[-10:, 60:85] = 1
        below_at_other_end = box(100, 95, 125, 115)
        parent = box(100, 40, 200, 100) | below_at_other_end
        self.assertFalse(layer_parts.on_picture(soft, tile, parent)["cut"])
        self.assertTrue(layer_parts.on_picture(soft, tile, parent | box(170, 100, 190, 115))["cut"])

    def test_a_word_is_also_asked_as_part_of_the_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            finds = layer_parts.look_for(RGB, [{"mask": DOOR, "words": ["knob"], "whole": "door"}], tmp, segment=segmenter({"knob of the door": KNOB}))[0]
        self.assertEqual({(f["word"], f["source"]) for f in finds}, {("knob", "caller")})

    def test_every_pixel_of_the_thing_keeps_one_owner_and_the_rest_its_name(self):
        out, _ = layer_parts.take_apart(RGB, rows(), "door", ["pane", "knob"], DEPTH, finds=[seen("pane", PANE), seen("knob", KNOB)])
        self.assertEqual(np.sum([r["mask"] for r in out], axis=0).tolist(), np.ones((H, W), int).tolist())
        by_name = {r["name"]: r for r in out}
        self.assertEqual(set(by_name), {"wall", "door_rest", "door_pane", "door_knob"})
        self.assertEqual((by_name["door_knob"]["of"], by_name["door_knob"]["parent"]), ("door", "door"))
        self.assertFalse((by_name["door_rest"]["mask"] & (PANE | KNOB)).any())

    def test_part_on_a_part_is_carried_by_it(self):
        bar = box(145, 62, 150, 108)
        out, _ = layer_parts.take_apart(RGB, rows(), "door", ["pane", "bar"], DEPTH, finds=[seen("pane", PANE), seen("bar", bar)])
        self.assertEqual({r["name"]: r["parent"] for r in out}["door_bar"], "door_pane")

    def test_word_for_several_parts_and_cut_finds_are_no_parts(self):
        left, right = box(105, 45, 145, 120), box(150, 45, 195, 120)
        parts, told = layer_parts.choose([seen("left", left), seen("right", right), seen("panes", left | right, .95),
                                          seen("half", box(105, 150, 150, 160), cut=True)], DOOR)
        self.assertEqual({p["word"] for p in parts}, {"left", "right"})
        self.assertEqual({t["why"] for t in told}, {"a group", "cut by a tile"})

    def test_faint_find_stays_only_for_a_word_of_the_callers_and_says_so(self):
        finds = [seen("pane", PANE, .2), seen("hinge", KNOB, .2, source="vocabulary")]
        out, told = layer_parts.take_apart(RGB, rows(), "door", ["pane"], DEPTH, finds=finds)
        self.assertEqual([r["name"] for r in out if r.get("of")], ["door_pane"])
        self.assertEqual([r["open"][0]["check"] for r in out if r.get("of")], ["part"])
        self.assertIn("too unsure", [t["why"] for t in told])

    def test_find_without_a_sure_outline_is_no_part(self):
        parts, told = layer_parts.choose([seen("panel", PANE*.6)], DOOR)
        self.assertEqual((parts, told[0]["why"]), ([], "no sure outline"))

    def test_what_is_seen_through_can_be_named(self):
        out, _ = layer_parts.take_apart(RGB, rows(), "door", [{"say": "pane", "role": "effect"}], DEPTH, finds=[seen("pane", PANE)])
        self.assertEqual({r["name"]: r["role"] for r in out}["door_pane"], "effect")

    def test_word_that_found_the_whole_thing_is_answered_by_it(self):
        _, told = layer_parts.take_apart(RGB, rows(), "door", ["leaf"], DEPTH, finds=[seen("leaf", KNOB & False), seen("leaf", DOOR), seen("pane", PANE)])
        self.assertEqual(layer_discover.heard(["leaf"], [], told, "door")[0]["rows"], ["door"])

    def test_nothing_found_leaves_the_thing_whole(self):
        out, _ = layer_parts.take_apart(RGB, rows(), "door", ["pane"], DEPTH, finds=[])
        self.assertEqual([r["name"] for r in out], ["wall", "door"])

    def test_what_the_thing_carried_is_held_once(self):
        old = rows()
        old[1]["mask"] = DOOR & ~PANE
        old.append({**old[1], "name": "window", "word": "window", "mask": PANE, "soft": PANE.astype(np.float32), "parent": "door"})
        out, _ = layer_parts.take_apart(RGB, old, "door", ["pane"], DEPTH, finds=[seen("pane", PANE)])
        self.assertEqual([r["name"] for r in out], ["wall", "door_rest", "door_pane"])

    def test_only_the_caller_ties_a_thing_to_another_by_word(self):
        old, bell = rows(), box(200, 100, 215, 115)
        old[0]["mask"], old[1]["whole"] = old[0]["mask"] & ~bell, old[1]["mask"] | bell
        old.append({**old[1], "name": "door_bell", "word": "door bell", "words": {"door bell": .8}, "mask": bell, "soft": bell.astype(np.float32), "area": int(bell.sum()), "parent": None})
        self.assertEqual(layer_parts.carried(old, "door"), [])
        old[-1]["part_of"] = "door"
        self.assertEqual([r["name"] for r in layer_parts.carried(old, "door")], ["door_bell"])

    def test_matching_prefix_does_not_move_a_part_off_its_known_carrier(self):
        old = rows()
        flap = box(200, 100, 215, 115)
        wall, door = old
        wall["mask"] &= ~flap
        panel = {**door, "name": "door_panel", "word": "door panel", "mask": flap,
                 "soft": flap.astype(np.float32), "parent": "wall", **layer_parts.measured(flap, DEPTH)}
        self.assertEqual(layer_parts.carried([wall, door, panel], "door"), [])

    def test_resuming_preserves_the_root_of_a_fully_divided_thing(self):
        import layer_tree
        from capabilities.layerfind.run import _soft

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            picture = tmp / "picture.png"
            Image.fromarray(RGB).save(picture)
            original = [{**r, "mask": r["soft"]} for r in rows()]
            left, right = box(100, 40, 150, 220), box(150, 40, 200, 220)
            with patch.object(layer_parts, "search", return_value={"door": [seen("left", left), seen("right", right)]}):
                divided, tree = layer_discover.propose(picture, finds=original, depth=DEPTH, apart={"door": ["left", "right"]})
            self.assertNotIn("door", {r["name"] for r in divided})
            self.assertEqual(layer_tree.problems(tree), [])
            path = layer_discover.save_elements([{**r, "mask": _soft(r)} for r in divided], tmp, size=(W, H))
            layer_tree.save(tree, tmp / "tree.json")
            resumed, tree = layer_discover.propose(picture, found=path, depth=DEPTH)
            self.assertEqual(layer_tree.problems(tree), [])
            np.testing.assert_array_equal(np.sum([r["mask"] for r in resumed], axis=0), np.ones((H, W)))
            self.assertEqual({r["of"] for r in resumed if r["name"] != "wall"}, {"door"})

    def test_dividing_a_carrier_keeps_a_shadow_casters_tree_row(self):
        import layer_tree
        from capabilities.layerfind.run import _soft

        old = rows()
        old[1]["mask"] = DOOR & ~PANE
        old[1]["soft"] = old[1]["mask"].astype(np.float32)
        old[1].update(layer_parts.measured(old[1]["mask"], DEPTH))
        shadow = box(101, 65, 119, 112)
        old.extend([
            {**old[1], "name": "window", "word": "window", "parent": "door", "mask": PANE,
             "soft": PANE.astype(np.float32), **layer_parts.measured(PANE, DEPTH)},
            {**old[1], "name": "shadow", "role": "shadow", "of": "window", "on": "door",
             "mask": shadow, "soft": shadow.astype(np.float32), **layer_parts.measured(shadow, DEPTH)},
        ])
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "parts": [
            {k: r[k] for k in ("name", "role", "parent", "of", "on", "box", "depth") if k in r} for r in old]}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            picture = tmp / "picture.png"
            Image.fromarray(RGB).save(picture)
            path = layer_discover.save_elements([{**r, "mask": _soft(r)} for r in old], tmp, size=(W, H))
            layer_tree.save(tree, tmp / "tree.json")
            with patch.object(layer_parts, "search", return_value={"door": [seen("pane", PANE)]}):
                parts, tree = layer_discover.propose(picture, depth=DEPTH, found=path, apart={"door": ["pane"]})
        self.assertIn("door_pane", {r["name"] for r in parts})
        self.assertEqual(layer_tree.problems(tree), [])

    def test_proposal_feeds_models_the_displayed_pixels(self):
        import layer_depth
        import layer_tree
        import segment

        cases = ("alpha", "rotated")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                picture = tmp / "picture.png"
                image = Image.new("RGBA", (80, 48), (200, 30, 70, 255))
                if case == "alpha":
                    image.paste((200, 30, 70, 0), (0, 0, 40, 48))
                exif = image.getexif()
                if case == "rotated":
                    exif[274] = 6
                image.save(picture, exif=exif)
                size = (48, 80) if case == "rotated" else image.size
                pixel = (255, 255, 255) if case == "alpha" else (200, 30, 70)

                def scan(path, *_args, **_kwargs):
                    rgba = segment.load_rgba8(path)
                    self.assertEqual(rgba.shape[:2], size[::-1] if case == "rotated" else (48, 44))     # a cutout is looked at in its own window
                    self.assertEqual(tuple(rgba[0, 0, :3]), pixel)
                    self.assertTrue((rgba[..., 3] == 255).all())
                    return []

                def depth(paths, **_kwargs):
                    scan(paths[0])
                    return [np.zeros(size[::-1] if case == "rotated" else (48, 44), np.float32)]

                quarters = []
                with patch.object(layer_discover, "look_for", side_effect=scan), patch.object(layer_depth, "estimate", side_effect=depth), \
                     patch("layer_again.look", side_effect=lambda picture, words, *a, **k: quarters.append(picture.size) or []):
                    rows, tree = layer_discover.propose(picture, tiles=True)
                self.assertEqual(quarters, [size if case == "rotated" else (44, 48)])          # the quarters are those of the paint too
                np.testing.assert_array_equal(np.sum([r["mask"] for r in rows], axis=0), np.asarray(image)[..., 3] > 0 if case == "alpha" else np.ones(size[::-1]))
                self.assertEqual(layer_tree.problems(tree), [])

    def test_an_earlier_proposal_is_taken_apart_without_a_new_search(self):
        def finds(word, mask, role):
            return {"word": word, "source": "caller", "role": role, "score": .9, "mask": mask.astype(np.float32)}

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(RGB).save(tmp / "picture.png")
            first, tree = layer_discover.propose(tmp / "picture.png", words=["wall", "door"], depth=DEPTH,
                                                 finds=[finds("wall", ~DOOR, "scene"), finds("door", DOOR, "object")])
            layer_discover.save_elements([{**r, "mask": r["soft"]} for r in first], tmp, size=(W, H))
            (tmp / "tree.json").write_text(json.dumps(tree))
            look = layer_parts.look_for
            layer_parts.look_for = lambda *a, **k: [[seen("pane", PANE), seen("knob", KNOB)]]
            try:
                again, tree = layer_discover.propose(tmp / "picture.png", depth=DEPTH, found=tmp / "elements.json",
                                                     apart={"door": ["pane", "knob", "lock"], "gate": []})
            finally:
                layer_parts.look_for = look
        self.assertEqual({r["name"] for r in again}, {"wall", "door_rest", "door_pane", "door_knob"})
        self.assertEqual({p["name"]: p.get("of") for p in tree["parts"]}["door_pane"], "door")
        self.assertEqual([w["rows"] for w in tree["apart"]["door"]], [["door_pane"], ["door_knob"], []])
        self.assertEqual(tree["apart"]["gate"][0]["why"], "no such thing here")
        self.assertEqual([w["word"] for w in tree["words"]], ["wall", "door"])
        import layer_tree
        self.assertEqual(layer_tree.problems(tree), [])


class TwoSides(unittest.TestCase):
    """What a nearer bar cuts in two, and what hangs loose."""
    BAR = box(145, 40, 155, 220)

    def cut(self, first, second, *, near=.9, cover=None, extra=(), words=("sail",)):
        bar = self.BAR if cover is None else cover
        old = rows()
        old[1]["mask"] = DOOR & ~bar
        old[0]["mask"] = old[0]["mask"] & ~bar
        old.append({**old[1], "name": "bar", "word": "bar", "mask": bar, "soft": bar.astype(np.float32)})
        rgb, depth = RGB.copy(), np.where(bar, near, DEPTH).astype(np.float32)
        rgb[first | second], rgb[bar] = (68, 113, 102), (9, 9, 10)
        out, told = layer_parts.take_apart(rgb, old, "door", list(words), depth, [seen("sail", first), seen("sail", second), *extra])
        return [r for r in out if r.get("of")], told

    def test_two_sides_of_a_nearer_bar_outside_the_thing_are_one_part(self):
        got, _ = self.cut(box(110, 60, 145, 100), box(155, 60, 190, 100))
        self.assertEqual([int(r["mask"].sum()) for r in got], [2800])
        self.assertEqual(len(got[0]["joined"]), 1)

    def test_same_rail_with_two_words_joins_from_the_picture(self):
        first, second = box(104, 120, 145, 138), box(155, 120, 196, 138)
        bar = self.BAR
        rgb, depth = RGB.copy(), np.where(bar, .9, DEPTH).astype(np.float32)
        rgb[first | second], rgb[bar] = (68, 113, 102), (9, 9, 10)
        old = rows()
        old[1]["mask"] = DOOR & ~bar
        old.append({**old[1], "name": "bar", "word": "bar", "mask": bar})
        got, _ = layer_parts.take_apart(rgb, old, "door", ["rail", "beam"], depth,
                                        [seen("rail", first), seen("beam", second)])
        self.assertEqual([r["area"] for r in got if r.get("of") == "door"], [1476])

    def test_not_over_a_farther_surface_or_an_open_gap(self):
        self.assertEqual(len(self.cut(box(110, 60, 145, 100), box(155, 60, 190, 100), near=.1)[0]), 2)
        self.assertEqual(len(self.cut(box(110, 60, 145, 100), box(155, 60, 190, 100), cover=box(150, 200, 155, 210))[0]), 2)

    def test_long_things_side_by_side_stay_two_and_are_asked_about(self):
        got, _ = self.cut(box(130, 60, 145, 200), box(155, 60, 170, 200))
        self.assertEqual(len(got), 2)
        self.assertTrue(any("one part or two" in o["say"] for r in got for o in r.get("open", ())))

    def test_what_two_parts_lie_on_is_no_cover(self):
        face, one, two = box(105, 50, 195, 130), box(112, 70, 142, 80), box(158, 70, 188, 80)
        rgb = RGB.copy()
        rgb[face], rgb[one | two] = (230, 190, 160), (60, 40, 30)
        got, _ = layer_parts.take_apart(rgb, rows(), "door", ["face", "brow"], DEPTH, [seen("face", face), seen("brow", one), seen("brow", two)])
        self.assertEqual(sorted(r["word"] for r in got if r.get("of")), ["brow", "brow", "face"])

    def test_long_ones_that_meet_at_a_hub_stay_apart(self):
        up = seen("sail", box(146, 45, 154, 112))
        hub = box(142, 116, 158, 132)
        got, _ = self.cut(box(104, 120, 141, 128), box(159, 120, 196, 128), cover=hub, extra=[up])
        self.assertEqual(len(got), 3)

    def test_a_post_of_the_same_word_is_the_cover_not_a_third_rail(self):
        post = box(145, 45, 155, 215)
        first, second = box(104, 120, 145, 138), box(155, 120, 196, 138)
        rgb, depth = RGB.copy(), np.where(post, .9, DEPTH).astype(np.float32)
        rgb[first | second], rgb[post] = (68, 113, 102), (9, 9, 10)
        got, _ = layer_parts.take_apart(rgb, rows(), "door", ["plank"], depth, [seen("plank", m) for m in (first, second, post)])
        self.assertEqual(sorted(int(r["mask"].sum()) for r in got if r.get("of")), [1476, 1700])

    def test_a_loose_patch_needs_a_second_canvas(self):
        part, flap = box(110, 60, 145, 100), box(180, 120, 194, 137)
        one, told = layer_parts.take_apart(RGB, rows(), "door", ["sail"], DEPTH, [seen("sail", part | flap)])
        self.assertFalse((next(r for r in one if r.get("of"))["mask"] & flap).any())
        self.assertTrue(any("loose" in t["why"] for t in told))
        two, _ = layer_parts.take_apart(RGB, rows(), "door", ["sail"], DEPTH,
                                        [seen("sail", part | flap), seen("sail", part | flap, canvas="tile0")])
        self.assertTrue((next(r for r in two if r.get("of"))["mask"] & flap).any())
        half = box(150, 60, 185, 100)            # as large as the rest, like hair on both sides of a strap
        big, _ = layer_parts.take_apart(RGB, rows(), "door", ["sail"], DEPTH, [seen("sail", box(105, 60, 140, 100) | half)])
        self.assertTrue((next(r for r in big if r.get("of"))["mask"] & half).any())
        for out in (one, two, big):
            self.assertTrue((sum(r["mask"].astype(int) for r in out) == 1).all())


class Rims(unittest.TestCase):
    def test_a_shared_line_needs_local_front_order_and_its_own_paint(self):
        line, right, left = box(150, 60, 152, 110), box(152, 60, 190, 110), box(110, 60, 150, 110)
        rgb = np.full_like(RGB, 80)
        rgb[left] = 140
        parts = [{"name": "right", "soft": (right | line).astype(np.float32)}, {"name": "left"}]
        owner = np.full((H, W), -1, np.int32)
        owner[line], owner[right], owner[left] = 0, 1, 2
        for orders, want in (([], 0), ([{"front": "left", "behind": "right", "by": "caller"}], 0),
                             ([{"front": "right", "behind": "left", "at": [0, 0, 50, 50], "sure": 1}], 0),
                             ([{"front": "right", "behind": "left", "at": [140, 55, 180, 120], "sure": 1}], 1)):
            with self.subTest(orders=orders):
                trial = owner.copy()
                layer_parts.claim_remainder(trial, parts, rgb=rgb, orders=orders)
                self.assertTrue((trial[line] == want).all())
                np.testing.assert_array_equal(trial[~line], owner[~line])

    def test_smallest_part_scales_with_canvas_area(self):
        self.assertEqual(layer_parts._smallest((1024, 1024)), 24)
        self.assertEqual(layer_parts._smallest((512, 512)), 6)
        self.assertEqual(layer_parts._smallest((2048, 2048)), 96)


class Kept(unittest.TestCase):
    """Fine things and unnamed ones outlast the taking apart."""

    def test_a_thing_nobody_named_comes_along(self):
        there = rows()
        badge = box(130, 140, 160, 170)
        there[1].update(mask=DOOR & ~badge, area=int((DOOR & ~badge).sum()))
        there.append(dict(there[1], name="unnamed", word="unnamed", words={}, source="unnamed", role=None, mask=badge, whole=badge, soft=badge.astype(np.float32),
                          parent="door", score=0., **layer_parts.measured(badge, DEPTH)))
        got, _ = layer_parts.take_apart(RGB, there, "door", ["pane"], DEPTH, [seen("pane", PANE), seen("pane", PANE, canvas="tile0")])
        kept = [r for r in got if r["source"] == "unnamed"]
        self.assertEqual([(r["of"], int(r["mask"].sum())) for r in kept], [("door", 900)])
        self.assertIn("door_pane", [r["name"] for r in got])

    def test_a_small_part_of_the_callers_stays_in_a_large_picture(self):
        side = 2048
        thing, knob = np.zeros((side, side), bool), np.zeros((side, side), bool)
        thing[200:1800, 400:1200] = True
        knob[900:906, 1100:1107] = True                 # 42 px, where an unnamed part needs 96
        for source, count in (("caller", 1), ("vocabulary", 0)):
            parts, told = layer_parts.choose([seen("knob", knob, source=source, canvas=c) for c in ("alone", "tile0")], thing)
            self.assertEqual((len(parts), len(told)), (count, 2-2*count))
    def test_a_spoke_one_canvas_missed_comes_back(self):
        import layer_own
        hub, spoke = box(140, 100, 170, 130), box(170, 114, 215, 116)
        rgb = np.full((H, W, 3), 220, np.uint8)
        rgb[hub | spoke] = (60, 40, 20)
        def f(mask, canvas):
            return dict(seen("wheel", mask, canvas=canvas), hard=mask, box=layer_own.box(mask), area=int(mask.sum()), at=(0, 0, W, H))
        whole, part = f(hub | spoke, "tile0"), f(hub, "alone")
        got = layer_parts.agreed(layer_own.to_lab(rgb), part, [part, whole])
        self.assertGreater(np.count_nonzero(got["hard"] & spoke), .8*spoke.sum())

    def test_look_for_deduplicates_case_variants_and_repeated_shadow_fallbacks(self):
        import tempfile
        import layer_discover

        rgb = np.full((64, 64, 3), 120, np.uint8)
        thing = box(8, 8, 56, 56)[:64, :64]
        seen_part_phrases = []

        def fake_seg(batch, **_kw):
            for step in batch:
                if step["image"].endswith("-alone.png"):
                    for p in step["parts"].values():
                        seen_part_phrases.extend(p["phrases"])
            return [{"parts": []} for _ in batch]

        with tempfile.TemporaryDirectory() as td:
            layer_parts.look_for(rgb, [{"mask": thing, "words": ["Door", " door ", "House"], "whole": "house", "figure": False}], td, segment=fake_seg)
        self.assertEqual(seen_part_phrases.count("door"), 1)
        self.assertNotIn("house of the house", seen_part_phrases)

        disc_phrases = []
        def fake_disc_seg(batch, **_kw):
            for step in batch:
                for p in step["parts"].values():
                    disc_phrases.extend(p["phrases"])
            return [{"parts": []} for _ in batch]

        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "a.png"
            from PIL import Image
            Image.fromarray(rgb).save(img)
            layer_discover.look_for(img, layer_discover.asked(), td, segment=fake_disc_seg)
        self.assertEqual(disc_phrases.count("shadow"), 1)


class NothingLeftOver(unittest.TestCase):
    """Rest pieces remain editable and uncertain placement needs a caller."""

    def test_no_colour_or_soft_agreement_leaves_an_outer_line_in_rest(self):
        line, part = box(150, 60, 151, 110), box(151, 60, 190, 110)
        owner = np.full((H, W), -1, np.int32)
        owner[line], owner[part] = 0, 1
        layer_parts.claim_remainder(owner, [{"name": "panel", "soft": part}], rgb=RGB)
        self.assertTrue((owner[line] == 0).all())
        result = layer_parts.claim_remainder(owner, [{"name": "panel", "soft": part | line}], rgb=RGB)
        self.assertEqual(result["claimed_px"], 50)

    def test_different_colour_cuff_never_merges(self):
        h, w = 220, 220
        owner = np.full((h, w), -1, np.int32)
        rgb = np.full((h, w, 3), 240, np.uint8)
        hand = np.zeros((h, w), bool)
        hand[70:130, 80:130] = True
        cuff = np.zeros((h, w), bool)
        cuff[58:70, 80:130] = True               # 12px dark green cuff strip touching pale peach hand
        rgb[hand] = (242, 196, 165)
        rgb[cuff] = (46, 72, 40)
        owner[hand] = 1
        owner[cuff] = 0
        soft_hand = hand.astype(np.float32)
        soft_hand[cuff] = 0.45                   # even soft bleed must not swallow another colour/material
        stats = layer_parts.claim_remainder(owner, [{"name": "courier_hand", "soft": soft_hand}], rgb=rgb)
        self.assertEqual(stats["claimed_px"], 0)
        self.assertTrue((owner[cuff] == 0).all(), "dark cuff at pale hand must never merge")
    def test_remainder_decisions_are_independent_of_canvas_size(self):
        seen_results = set()
        for side in (128, 256, 512, 1024, 1536, 2048, 4096):
            own = np.full((side, side), -1, np.int32)
            own[32:74, 28:48] = 1
            own[45:57, 48:72] = 0
            stats = layer_parts.claim_remainder(own, [{"name": "arm"}])
            seen_results.add((int((own == 0).sum()), stats["claimed_px"]))
        self.assertEqual(len(seen_results), 1, f"canvas padding changed remainder decision: {seen_results}")

    def test_moves_with_followed_by_motion_move_rounds_and_tree(self):
        import layer_motion
        import layer_move
        import layer_rounds
        import layer_tree
        from layerset import LayerSet

        w, h = 120, 120
        arm_m = np.zeros((h, w), bool)
        arm_m[30:90, 40:60] = True
        rivet_m = np.zeros((h, w), bool)
        rivet_m[55:63, 46:54] = True
        arm_m &= ~rivet_m
        tree = {
            "schema": layer_tree.SCHEMA, "width": w, "height": h,
            "parts": [
                {"name": "hero", "role": "character", "parent": None},
                {"name": "hero_arm", "role": "item", "parent": "hero", "of": "hero",
                 "joint": {"x": 50, "y": 35},
                 "motion": {"kind": "turn", "range": [-30, 30]}},
                {"name": "hero_rivet", "role": "object", "parent": None, "of": "hero",
                 "moves_with": {"to": "hero_arm", "why": "caller placement"}},
            ],
            "orders": [{"front": "hero_arm", "behind": "hero"}],
            "questions": [], "offers": [],
        }
        self.assertEqual(layer_tree.problems(tree), [])
        chain = [r["name"] for r in layer_motion.motion_chain(tree, "hero_rivet")]
        self.assertEqual(chain, ["hero_rivet", "hero_arm", "hero"])

        stack_ls = LayerSet(w, h)
        arm_px = np.zeros((h, w, 4), np.uint8); arm_px[arm_m] = (180, 60, 60, 255)
        riv_px = np.zeros((h, w, 4), np.uint8); riv_px[rivet_m] = (220, 200, 40, 255)
        stack_ls.add("hero_arm", arm_px)
        stack_ls.add("hero_rivet", riv_px)
        stack = layer_move.Stack(stack_ls, tree=tree)
        self.assertIn("hero_rivet", stack.carried("hero_arm"))
        moved_rivet, _ = stack.moved("hero_rivet", {"hero_arm": 15.0})
        self.assertTrue(moved_rivet[..., 3].any())
        self.assertFalse(np.array_equal(moved_rivet[..., 3] > 0.5, rivet_m[55:63, 46:54]))

        rows_r = [
            {"name": "hero", "role": "character", "parent": None, "mask": arm_m | rivet_m},
            {"name": "hero_arm", "role": "item", "parent": "hero", "mask": arm_m},
            {"name": "hero_rivet", "role": "object", "parent": None, "moves_with": {"to": "hero_arm"}, "mask": rivet_m},
        ]
        roots = layer_rounds._roots(rows_r, tree)
        self.assertEqual(roots["hero_rivet"], roots["hero_arm"])

    def test_preview_sheet_groups_linked_pieces_and_roundtrips_moves_with(self):
        from capabilities.layerfind import run as lf_run

        h, w = 180, 240
        rgb = np.full((h, w, 3), 210, np.uint8)
        arm_m = np.zeros((h, w), bool); arm_m[40:140, 60:140] = True
        rows_s = [{"name": "arm", "id": "L1", "role": "object", "parent": None, "mask": arm_m,
                   "soft": arm_m.astype(np.float32), "box": [60, 40, 140, 140], "area": int(arm_m.sum())}]
        for i in range(6):
            pm = np.zeros((h, w), bool)
            pm[50 + i * 10:56 + i * 10, 142:150] = True
            rows_s.append({
                "name": f"fig_rem_{i + 1}", "id": f"L{i + 2}", "role": "object", "parent": "arm",
                "moves_with": {"to": "arm", "why": "caller placement"},
                "mask": pm, "soft": pm.astype(np.float32), "box": [142, 50 + i * 10, 150, 56 + i * 10],
                "area": int(pm.sum()),
            })
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sheet_p = td / "preview.png"
            nums = lf_run._sheet(rgb, rows_s, sheet_p)
            self.assertEqual(nums["L1"], "arm")
            self.assertTrue(sheet_p.is_file())
            from PIL import Image
            with Image.open(sheet_p) as im:
                # Six tiny linked pieces of one target collapse into ONE footer line, not six!
                self.assertLess(im.height, h + 100)
            el_p = layer_discover.save_elements(
                [{**r, "mask": r["mask"].astype(np.float32)} for r in rows_s], td, size=(w, h),
            )
            loaded, _ = layer_discover.load_elements(el_p)
            self.assertEqual(loaded[1]["moves_with"], {"to": "arm", "why": "caller placement"})

    def test_take_apart_keeps_two_disconnected_pieces_in_one_layer(self):
        from layer_leftovers import describe

        bar = box(100, 110, 200, 150)
        out, _ = layer_parts.take_apart(RGB, rows(), "door", ["bar"], DEPTH, [seen("bar", bar)])
        rests = [r for r in out if r.get("rest_of")]
        self.assertEqual([r["name"] for r in rests], ["door_rest"])
        self.assertNotIn("moves_with", rests[0])
        review, _ = describe(RGB, out)
        self.assertEqual(len(review), 2)
        self.assertEqual({p["layer"] for p in review}, {"door_rest"})
        np.testing.assert_array_equal(sum(r["mask"].astype(int) for r in out), 1)

    def test_give_to_by_preview_number_and_point_in_one_line_keeps_rest_exact(self):
        from PIL import Image
        import layer_tree
        from capabilities.layerfind import plan as lf_plan

        step = {"goal": "layerfind", "input": "p.png", "within": "e.json",
                "give_to": [{"piece": "L3", "to": "door_bar"}]}
        lf_plan.validate(step)
        self.assertEqual(lf_plan.needs(step), {}, "within + give_to needs no GPU")

        bar = box(100, 110, 200, 150)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(RGB).save(tmp / "p.png")
            out, _ = layer_parts.take_apart(RGB, rows(), "door", ["bar"], DEPTH, [seen("bar", bar)])
            for idx, r in enumerate(out, 1):
                r["id"] = f"L{idx}"
            tree = {
                "schema": layer_tree.SCHEMA,
                "width": W,
                "height": H,
                "parts": [
                    {"name": "door", "role": "object", "parent": None},
                    *[{"name": r["name"], "id": r["id"], "role": r["role"], "parent": r.get("parent"),
                       "depth": r["depth"], **({"of": r["of"]} if r.get("of") else {})} for r in out],
                ],
                "orders": [],
                "questions": [],
                "offers": [],
            }
            el_path = layer_discover.save_elements(
                [{**{k: v for k, v in r.items() if k not in ("soft", "whole")}, "mask": r["mask"].astype(np.float32)} for r in out],
                tmp, size=(W, H), extra={"tree": "tree.json"},
            )
            layer_tree.save(tree, tmp / "tree.json")

            from layer_leftovers import describe
            rest = next(r for r in out if r["name"] == "door_rest")
            next(p for p in tree["parts"] if p["name"] == rest["name"])["rest_of"] = "door"
            layer_tree.save(tree, tmp / "tree.json")
            pieces, _ = describe(RGB, out)
            moved_rows, moved_tree = layer_discover.propose(
                tmp / "p.png", depth=DEPTH, found=el_path,
                give_to=[{"piece": pieces[0]["piece"], "moves_with": "door_bar", "name": "guard"},
                         {"piece": pieces[1]["piece"], "to": "door_bar"}],
            )
            names = [r["name"] for r in moved_rows]
            self.assertNotIn("door_rest", names)
            self.assertIn("guard", names)
            self.assertEqual(next(r for r in moved_rows if r["name"] == "guard")["moves_with"]["to"], "door_bar")
            self.assertIn("door_bar", names)
            np.testing.assert_array_equal(sum(r["mask"].astype(int) for r in moved_rows), 1)
            self.assertEqual(layer_tree.problems(moved_tree), [])


    def test_name_pieces_asks_only_its_words_and_changes_only_that_piece(self):
        import layer_leftovers
        bar = box(100, 110, 200, 150)
        got, _ = layer_parts.take_apart(RGB, rows(), "door", ["bar"], DEPTH, [seen("bar", bar)])
        tree = {"parts": [{"name": "door"}, *[{"name": r["name"], "role": r["role"]} for r in got]]}
        pieces, _ = layer_leftovers.ledger(RGB, got, tree)
        original = {r["name"]: r["mask"].copy() for r in got}
        piece = pieces[0]
        target = layer_leftovers.selection(next(r for r in got if r["name"] == piece["layer"]), piece)
        proposed = target & box(110, 50, 170, 90)
        # A spill into another named layer must never be published.
        with patch.object(layer_parts, "look_for", return_value=[[seen("handle", proposed | bar)]]) as finder:
            changed, report = layer_leftovers.name_pieces(RGB, got, tree, DEPTH, pieces,
                                                         [{"piece": piece["piece"], "words": ["handle"]}], None, 1)
        request = finder.call_args.args[1][0]
        self.assertEqual((request["words"], request["only"], request["context"]), (["handle"], True, True))
        np.testing.assert_array_equal(request["mask"], target)
        after = {r["name"]: r["mask"] for r in changed}
        np.testing.assert_array_equal(after["door_handle"], proposed)
        np.testing.assert_array_equal(after["door_bar"], original["door_bar"])
        np.testing.assert_array_equal(after["door_rest"], original["door_rest"] & ~proposed)
        self.assertEqual(report[0]["named"], ["door_handle"])

    def test_name_pieces_splits_two_overlapping_words_by_confidence_not_order(self):
        import layer_leftovers

        bar = box(100, 110, 200, 150)
        got, _ = layer_parts.take_apart(RGB, rows(), "door", ["bar"], DEPTH, [seen("bar", bar)])
        tree = {"parts": [{"name": "door"}, *[{"name": r["name"], "role": r["role"]} for r in got]]}
        pieces, _ = layer_leftovers.ledger(RGB, got, tree)
        piece = pieces[0]
        target = layer_leftovers.selection(next(r for r in got if r["name"] == piece["layer"]), piece)
        tie_m = target & box(130, 50, 165, 95)
        neck_soft = np.where(target, 0.55, 0.0).astype(np.float32)  # broad weak find covering both
        tie_soft = np.where(tie_m, 0.92, 0.0).astype(np.float32)    # crisp strong find on tie
        finds = [[
            {"word": "neck", "mask": neck_soft, "score": 0.55},
            {"word": "tie", "mask": tie_soft, "score": 0.92},
        ]]
        with patch.object(layer_parts, "look_for", return_value=finds):
            changed, report = layer_leftovers.name_pieces(
                RGB, got, tree, DEPTH, pieces, [{"piece": piece["piece"], "words": ["neck", "tie"]}], None, 1,
            )
        after = {r["name"]: r["mask"] for r in changed}
        self.assertEqual(report[0]["named"], ["door_neck", "door_tie"])
        np.testing.assert_array_equal(after["door_tie"], tie_m)
        np.testing.assert_array_equal(after["door_neck"], target & ~tie_m)

    def test_rest_sheets_order_by_size_and_gather_tiny_thin_pieces(self):
        import layer_leftovers

        rest_m = np.zeros((H, W), bool)
        rest_m[20:70, 20:70] = True       # 2500 px big unnamed piece (no touching part -> "note")
        rest_m[100:160, 100:160] = True   # 3600 px larger piece (must come #1 even without note!)
        rest_m[180:181, 20:55] = True     # 35 px 1-px thin sliver -> gathered in summary flecks
        rest_m[190:194, 20:24] = True     # 16 px speck (<24 px) -> gathered in summary flecks
        part_m = np.zeros((H, W), bool)
        part_m[100:160, 160:240] = True   # 4800 px named part touching the 3600 px piece
        rows_s = [
            {"name": "fig_part", "role": "object", "of": "fig", "parent": "fig", "mask": part_m, "area": int(part_m.sum())},
            {"name": "fig_rest", "role": "object", "parent": "fig", "rest_of": "fig", "mask": rest_m, "area": int(rest_m.sum())},
        ]
        items, _ = layer_leftovers.describe(RGB, rows_s)
        numbered = [p for p in items if "piece" in p]
        flecks = [p for p in items if "flecks" in p]
        self.assertEqual([p["pixels"] for p in numbered], [3600, 2500])
        self.assertEqual([p["piece"] for p in numbered], [1, 2])
        self.assertEqual([(f["flecks"], f["pixels"]) for f in flecks], [(2, 51)])
        with tempfile.TemporaryDirectory() as td:
            rep = layer_leftovers.sheets(RGB, rows_s, {"parts": []}, Path(td) / "rest")
            self.assertEqual(len(rep["sheets"]), 1)
            self.assertTrue((Path(td) / "rest" / "sheet-1.png").is_file())

    def test_give_to_rejects_stale_ids_and_empty_or_outside_selections(self):
        import layer_own

        owner = np.array([[0, 1, 2], [0, 1, -1]], dtype=np.int32)
        names = ["ground", "strap", "hat"]
        pieces = {1: owner == 0, 4: owner == 1, 6: owner == 2}
        for move, message in [
            ({"piece": 5}, "unknown piece"),
            ({"piece": "L5"}, "unknown piece"),
            ({"point": [0, 0]}, "on ground"),
            ({"point": [-1, 0]}, "outside"),
            ({"point": [2, 1]}, "not on an owned part"),
            ({"point": [1, 0], "from": "ground"}, "not on source"),
            ({"box": [10, 10, 20, 20]}, "no pixels"),
        ]:
            with self.subTest(move=move), self.assertRaisesRegex(ValueError, message):
                layer_own.give_to_owners(None, owner, names, {"to": "hat", **move},
                                         pieces=pieces, scene={"ground"})

    def test_give_to_finished_layers_preserves_rest_and_empties_source(self):
        import layer_own
        from layerset import LayerSet

        src = np.array([[[12, 45, 70, 255], [36, 80, 99, 128]]], dtype=np.uint8)
        stack = LayerSet(2, 1)
        stack.add("strap", np.array([[src[0, 0], [0, 0, 0, 0]]], dtype=np.uint8), id="L4")
        stack.add("hat", np.array([[[0, 0, 0, 0], src[0, 1]]], dtype=np.uint8))
        out, report = layer_own.give_to_layers(stack, src, {"to": "hat", "piece": 4})
        self.assertEqual(report["moved_px"], 1)
        self.assertFalse(out.ordered()[0].alpha.any())
        self.assertEqual(report["emptied"], ["strap"])
        np.testing.assert_array_equal(out.composite(), src)
        self.assertEqual(report["rest"]["max"], 0)


    def test_layerfind_give_to_mask_is_an_input_and_is_resolved(self):
        from unittest.mock import patch
        import contract
        from capabilities.layerfind import run as finder

        step = {"kind": "layerfind", "input": "picture.png", "within": "@previous/elements.json",
                "give_to": {"to": "hat", "mask": "@masks/mask.png"}}
        self.assertIn((step["give_to"], "mask"), list(contract.paths(step)))
        resolve = lambda ref: Path("/saved") / ref.removeprefix("@")
        with patch.object(finder, "_propose") as propose:
            finder.run(step, Path("out"), resolve, None)
        self.assertEqual(propose.call_args.args[0]["give_to"]["mask"], Path("/saved/masks/mask.png"))
        self.assertEqual(step["give_to"]["mask"], "@masks/mask.png")

    def test_layerfind_normalized_followup_omits_whole_picture_options(self):
        import registry

        step = {"kind": "layerfind", "input": "picture.png", "within": "@previous/elements.json",
                "give_to": [{"to": "hat", "piece": "L4"}]}
        registry.validate(registry.normalize(step))
        with self.assertRaisesRegex(ValueError, "small_size applies only to a whole-picture search"):
            registry.validate(registry.normalize({**step, "small_size": 0.03}))


if __name__ == "__main__":
    unittest.main()
