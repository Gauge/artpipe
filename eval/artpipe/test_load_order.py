"""One load for the drafts of several parts: the order of a job's stages, the stop before the choice, and what is found by words."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import layer_matte
import layer_rounds
import layer_work
import load_order
import removal_drafts
from capabilities.layerwork import plan as work_plan
from test_layer_work import H, W, scene
from test_removal_drafts import Card, Failing


def part(name, **more):
    return {"id": name, "kind": "layerwork", "layerset": "set.json", "input": "a.png", "do": "whole", "layer": name, "covers": ["post"],
            "neighbours": ["old lamp"], "seed": 17, **more}


def six(**more):
    return {"id": "job", "steps": [part(f"part{i}", **more) for i in range(6)]}


def no_card(*_a, **_k):
    raise AssertionError("a model was asked again")


class Order(unittest.TestCase):
    def test_six_parts_load_the_edit_model_once(self):
        doc = six()
        self.assertEqual(load_order.count(doc["steps"]), {"sam3": 12, "klein": 6, "vitmatte_base": 6})
        out = load_order.arrange(doc)
        self.assertEqual(load_order.count(out["steps"]), {"sam3": 2, "klein": 1, "vitmatte_base": 6})
        self.assertEqual([m for m, _ in load_order.turns(out["steps"])], ["sam3", "klein", "sam3", "vitmatte_base"])
        self.assertEqual([s["id"] for s in out["steps"]][-6:], [f"part{i}" for i in range(6)])
        for step in out["steps"]:
            work_plan.validate({**step})
        self.assertEqual(doc, six())                                    # the caller's job is not touched
        self.assertEqual(load_order.arrange(out), out)                  # a saved plan stays as it is

    def test_without_words_the_finder_loads_once(self):
        out = load_order.arrange(six(neighbours=None))
        self.assertEqual(load_order.count(six(neighbours=None)["steps"]), {"sam3": 6, "klein": 6, "vitmatte_base": 6})
        self.assertEqual(load_order.count(out["steps"]), {"sam3": 1, "klein": 1, "vitmatte_base": 6})

    def test_drafts_only_is_one_load(self):
        steps = load_order.arrange(six(neighbours=None, stop_at="drafts"))["steps"]
        self.assertEqual((len(steps), load_order.count(steps)), (6, {"klein": 1}))
        self.assertEqual(load_order.told(steps)["loads"], {"klein": 1})

    def test_drafts_only_with_words_is_one_load_of_each(self):
        doc = six(stop_at="drafts")
        self.assertEqual(load_order.count(doc["steps"]), {"sam3": 6, "klein": 6})
        out = load_order.arrange(doc)
        self.assertEqual(load_order.count(out["steps"]), {"sam3": 1, "klein": 1})
        self.assertEqual([s["id"] for s in out["steps"]][-6:], [s["id"] for s in doc["steps"]])
        for step in out["steps"]:
            work_plan.validate({**step})
        self.assertEqual(load_order.arrange(out), out)
        one = {"id": "job", "steps": doc["steps"][:1]}
        self.assertIs(load_order.arrange(one), one)

    def test_a_step_that_reads_another_stays_behind_it(self):
        doc = {"id": "job", "steps": [part("a"), part("b", layerset="@a"), part("c", layerset="@b/layerset.json")]}
        self.assertIs(load_order.arrange(doc), doc)                     # nothing to gain, so nothing moves
        mixed = {"id": "job", "steps": [part("a"), part("b"), part("c", layerset="@a")]}
        ids = [s["id"] for s in load_order.arrange(mixed)["steps"]]
        first = min(i for i, name in enumerate(ids) if name.partition("_")[0] == "c")
        self.assertLess(ids.index("a"), first)

    def test_other_and_faulty_jobs_stay_as_they_are(self):
        for steps in ([part("a")], [{"id": "a", "kind": "layerstack"}, {"id": "b", "kind": "nothing"}], [part("a"), part("a")],
                      [part("a"), {"kind": "layerwork"}], [part("a", covers=3), part("b", neighbours=5)]):
            with self.subTest(steps=steps):
                doc = {"id": "job", "steps": steps}
                self.assertEqual(load_order.arrange(doc), doc)

    def test_wrong_stops_are_named(self):
        for more, says in (({"do": "gaps", "covers": None, "neighbours": None, "stop_at": "drafts"}, "goes with do=whole or do=hidden"),
                           ({"stop_at": "drafts", "pick": "whole_1"}, "comes after the drafts"),
                           ({"stop_at": "drafts", "emptied": "peel_state.json"}, "already drawn"),
                           ({"outline": "outline.png"}, "drafts it was found on"),
                           ({"regions": "regions.json", "stop_at": "regions"}, "before its drafts")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, says):
                work_plan.validate(part("a", **more))


class Stops(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.layers, self.picture = scene()
        y, x = np.mgrid[0:H, 0:W]
        wall = np.dstack([90 + x // 2, 120 + y // 2, np.full_like(x, 150)]).astype(np.uint8)
        self.cart = ((x - 70) / 45) ** 2 + ((y - 60) / 30) ** 2 <= 1
        self.emptied = np.where(self.cart[..., None], np.dstack([np.full((H, W), 200), 60 + x, 40 + y]).astype(np.uint8), wall)
        self.asked = []

    def finder(self, rgb, specs, **_):
        self.asked.append({k: v.get("phrases") or v.get("prompt") for k, v in specs.items()})
        return {k: [self.cart.astype(np.float32)] if k == "target" else [] for k in specs}

    @staticmethod
    def matte(jobs, **_):
        for _, rows in jobs:
            for row in rows:
                row["alpha"] = row["mask"].astype(np.float32)
        return [{}]

    def work(self, dest, do="whole", layer="cart", **more):
        with mock.patch.object(layer_rounds, "_run_segment_specs", self.finder), mock.patch.object(layer_matte, "refine", self.matte):
            return layer_work.run(self.layers, self.picture, do, layer, dest=self.tmp / dest, **more)

    def same(self, one, two):
        self.assertEqual(one.names(), two.names())
        for name in one.names():
            np.testing.assert_array_equal(one.get(name).rgba, two.get(name).rgba)

    def test_the_stages_give_what_one_step_gives(self):
        ask = dict(covers=["post"], neighbours=["old lamp"], behind_say="the cart")
        whole, told = self.work("once", runner=Card(self.tmp / "c1", self.emptied), **ask)
        self.assertIn("cart", told["changed"])
        card = Card(self.tmp / "c2", self.emptied)
        out, one = self.work("regions", stop_at="regions", runner=no_card, **ask)
        self.same(out, self.layers)
        out, two = self.work("drafts", stop_at="drafts", regions=one["whole"]["regions"], runner=card, **ask)
        self.same(out, self.layers)
        self.assertEqual((len(card.calls), two["whole"]["status"], two["changed"]), (1, "choose", []))
        self.assertIn("draws nothing again", layer_work.words(self.layers, out, two))
        late = dict(ask, emptied=two["whole"]["peel_state"], runner=no_card)
        out, three = self.work("outline", stop_at="outline", **late)
        self.same(out, self.layers)
        asked = len(self.asked)
        out, _ = self.work("last", found=three["whole"]["outline"], **late)
        self.assertEqual(len(self.asked), asked)                        # the last stage needs the matte alone
        self.same(out, whole)

    def test_a_chosen_draft_is_taken_later_without_a_card(self):
        _, two = self.work("drafts", stop_at="drafts", covers=["post"], runner=Card(self.tmp / "c", self.emptied))
        other = next(c for c in two["whole"]["candidates"] if c != two["whole"]["unattended_pick"])
        _, done = self.work("last", covers=["post"], emptied=two["whole"]["peel_state"], pick=other, runner=no_card)
        self.assertEqual(done["whole"]["candidate_id"], other)

    def test_hidden_stops_in_the_same_way(self):
        import layerset

        mask = np.zeros((H, W), bool)
        mask[40:80, 50:90] = True
        full = np.full((H, W), 255, np.uint8)
        seen = np.where(mask[..., None], np.uint8([210, 40, 35]), self.emptied)
        layers = layerset.LayerSet(W, H, profile="scene")
        layers.add("wall", np.dstack([np.where(mask[..., None], 90, self.emptied).astype(np.uint8), full]), z=0.0, role="background",
                   made=mask.astype(np.uint8), ways=[{"way": "continue", "engine": "cpu", "seed": 1}])
        layers.add("box", np.dstack([seen, mask.astype(np.uint8) * 255]), z=1.0)
        layers.tree = {"parts": [{"name": n, "word": n, "role": r, "parent": None} for n, r in (("wall", "scene"), ("box", "object"))], "orders": []}
        self.layers, self.picture = layers, np.dstack([seen, full])
        out, told = self.work("one", "hidden", "wall", stop_at="drafts", runner=Card(self.tmp / "c", self.emptied))
        self.same(out, layers)
        self.assertEqual((told["hidden"]["status"], told["changed"]), ("choose", []))
        self.assertTrue(Path(told["hidden"]["candidates_sheet"]).is_file())
        _, done = self.work("two", "hidden", "wall", emptied=told["hidden"]["peel_state"], pick="whole_2", runner=no_card)
        self.assertEqual([c["drawing"] for c in done["hidden"]["candidates"] if c["taken"]], ["whole_2"])

    def test_under_stops_and_goes_on_from_the_saved_drafts(self):
        import layerset

        def piece(box, colour):
            out = np.zeros((H, W, 4), np.uint8)
            y0, y1, x0, x1 = box
            out[y0:y1, x0:x1] = [*colour, 255]
            return out
        wall = np.dstack([self.emptied, np.full((H, W), 255, np.uint8)])
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "parts": [
            {"name": "wall", "role": "scene"}, {"name": "sleeve", "role": "clothing", "parent": "hero"},
            {"name": "forearm", "role": "part", "parent": "sleeve", "joint": {"x": 40.0, "y": 50.0, "half": 8.0}, "motion": {"kind": "turn", "range": [-12.0, 12.0]}}]}
        layers = layerset.LayerSet(W, H, tree=tree)
        layers.add("wall", wall, role="background", z=0.0)
        layers.add("sleeve", piece((25, 50, 25, 55), (165, 175, 190)), role="element", z=1.0)
        layers.add("forearm", piece((50, 70, 35, 85), (195, 130, 95)), role="element", z=2.0)
        self.layers, self.picture = layers, layers.composite()[..., :3]
        ask = dict(parent="sleeve", about=[40, 50, 8], range_deg=[-12, 12], joint_kind="divided", behind_say="plain wall", finder="cpu")
        card = Card(self.tmp / "c", self.emptied)
        out, one = self.work("one", "under", "forearm", stop_at="drafts", runner=card, **ask)
        self.same(out, layers)
        behind = one["under"]["behind"]
        self.assertEqual((behind["status"], len(card.calls), one["changed"]), ("choose", 1, []))
        self.assertTrue(Path(behind["peel_state"]).is_file())
        given = {k: v for k, v in ask.items() if k != "behind_say"}             # what was asked is in the state
        done, two = self.work("two", "under", "forearm", emptied=behind["peel_state"], pick={"behind": behind["candidates"][0]}, runner=no_card, **given)
        self.assertEqual((two["under"]["behind"]["status"], two["under"]["behind"]["not_looked_at"]), ("ok", False))
        once, alone = self.work("three", "under", "forearm", runner=Card(self.tmp / "c3", self.emptied), **ask)
        self.assertEqual((alone["under"]["behind"]["status"], alone["under"]["behind"]["not_looked_at"]), ("ok", True))     # nobody chose
        self.assertIn("forearm", alone["changed"])
        self.assertRegex(layer_work.words(layers, once, alone), r'by itself, because .*`pick` as {"behind": ID}')
        self.assertNotIn("taken_because", two["under"]["behind"])
        if alone["under"]["behind"]["chosen_id"] == behind["candidates"][0]:
            self.same(once, done)

    def test_under_draws_only_the_failed_asks_again(self):
        import removal_drafts

        self.three()
        row = next(p for p in self.layers.tree["parts"] if p["name"] == "disc_left")
        row.update(parent="left", joint={"x": 30.0, "y": 60.0, "half": 6.0}, motion={"kind": "turn", "range": [-10.0, 10.0]})
        asks = removal_drafts.asks({"drafts": [{"edit_model": "klein-4b"}, {"edit_model": "flux3-klein"}]})
        first = self.work("one", "under", "disc_left", stop_at="drafts", runner=Failing(self.tmp / "c1", self.emptied), drafts=asks,
                          joint_kind="divided", behind_say="plain panel", finder="cpu")
        behind, lost = first[1]["under"]["behind"], first[1]["under"]["failed_drafts"]["behind"]
        self.assertEqual({r["edit_model"] for r in lost}, {"flux3-klein"})
        self.assertIn("failed", layer_work.words(self.layers, first[0], first[1]))
        step = {"kind": "layerwork", "id": "a", "layerset": "set.json", "do": "under", "layer": "disc_left", "emptied": behind["peel_state"], "redraw": "failed"}
        self.assertEqual((removal_drafts.models(step), work_plan.loads({**step, "stop_at": "drafts"})), (["flux3-klein"], ["flux3-klein"]))
        self.assertEqual([r["id"] for r in removal_drafts.failed({**step, "emptied": str(self.tmp / "one")})], [r["id"] for r in lost])
        card = Card(self.tmp / "c2", self.emptied)
        out, more = self.work("two", "under", "disc_left", emptied=behind["peel_state"], redraw="failed", stop_at="drafts", runner=card,
                              joint_kind="divided", finder="cpu")
        self.same(out, self.layers)
        self.assertEqual((len(card.calls), len(card.calls[0])), (1, len(lost)))
        again = more["under"]["behind"]
        self.assertNotIn("failed_drafts", more["under"])
        self.assertEqual(set(again["candidates"]) - set(behind["candidates"]), {c for c in again["candidates"] if c.removesuffix("_own").removesuffix("_tight_join") in {r["id"] for r in lost}})
        _, done = self.work("three", "under", "disc_left", emptied=again["peel_state"], pick={"behind": lost[0]["id"]}, runner=no_card,
                            joint_kind="divided", finder="cpu")
        self.assertEqual((done["under"]["behind"]["status"], done["under"]["behind"]["chosen_id"]), ("ok", lost[0]["id"]))

    def test_whole_redraws_and_stops_with_what_the_drafts_were_drawn_for(self):
        import removal_drafts

        asks = removal_drafts.asks({"drafts": [{"edit_model": "klein-4b"}, {"edit_model": "flux3-klein"}]})
        one = self.work("one", covers=["post"], stop_at="drafts", drafts=asks, runner=Failing(self.tmp / "c1", self.emptied))[1]["whole"]
        two = self.work("two", covers=["post"], stop_at="drafts", emptied=one["peel_state"], redraw="failed", runner=Card(self.tmp / "c2", self.emptied))[1]
        self.assertEqual(two["whole"]["status"], "choose")
        self.assertLess(set(one["candidates"]), set(two["whole"]["candidates"]))
        self.assertTrue((Path(two["whole"]["peel_state"]).parent / "standing.json").is_file())
        lost = min(set(two["whole"]["candidates"]) - set(one["candidates"]))
        done = self.work("three", covers=["post"], emptied=two["whole"]["peel_state"], pick=lost, runner=no_card)[1]
        self.assertEqual(done["whole"]["candidate_id"], lost)

    def warm(self):
        """What a model draws that sees every colour a little warmer and sets everything three pixels to the right."""
        moved = np.pad(self.emptied, ((0, 0), (3, 0), (0, 0)), mode="edge")[:, :-3]
        return np.clip(moved.astype(int) + (8, -9, -20), 0, 255).astype(np.uint8)

    def as_shown(self, layer, before, sheet):
        """The new paint of `layer` is what the sheet shows, within one level."""
        new = (layer.alpha == 255) & (layer.made > 0) & ((before.alpha == 0) | np.any(layer.rgba != before.rgba, axis=2))
        self.assertGreater(int(new.sum()), 200)
        self.assertLessEqual(int(np.abs(layer.rgba[new][:, :3].astype(int) - sheet[new]).max()), 1)
        # the case is one: the raw drawing is another colour there
        self.assertGreater(np.abs(self.warm()[new].astype(int) - sheet[new]).max(axis=1).mean(), 3)

    def test_whole_lays_the_paint_that_the_sheet_shows(self):
        import seam_cut

        with mock.patch.object(seam_cut, "find_seam", wraps=seam_cut.find_seam) as cuts:
            out, told = self.work("one", covers=["post"], runner=Card(self.tmp / "c", self.warm()))
        self.assertTrue(cuts.call_args_list and all(c.kwargs["joined"] for c in cuts.call_args_list))      # never laid over or matched twice
        folder = Path(told["whole"]["peel_state"]).parent
        rows = {c["id"]: folder / c["image"] for c in json.loads((folder / "peel_state.json").read_text())["candidates"]}
        for name, pick in ((told["whole"]["candidate_id"], None), *((n, n) for n in rows)):
            with self.subTest(pick=pick):
                if pick:
                    out, _ = self.work(f"again_{pick}", covers=["post"], emptied=folder, pick=pick, runner=no_card)
                self.as_shown(out.get("cart"), self.layers.get("cart"), np.asarray(Image.open(rows[name]).convert("RGB")))

    def test_a_picture_the_caller_brings_is_laid_over_and_matched(self):
        import seam_cut

        true = self.emptied
        with mock.patch.object(seam_cut, "find_seam", wraps=seam_cut.find_seam) as cuts:
            out, _ = self.work("one", covers=["post"], behind_rgb=self.warm(), runner=no_card)
        self.assertEqual([c.kwargs["joined"] for c in cuts.call_args_list], [False])
        layer, before = out.get("cart"), self.layers.get("cart")
        new = (layer.alpha == 255) & (layer.made > 0) & (before.alpha == 0)
        self.assertGreater(int(new.sum()), 200)
        off = lambda paint: np.abs(paint[new].astype(int) - true[new]).max(axis=1).mean()  # noqa: E731
        # the cart runs from colour to colour, and what stands nowhere beside the post stays as drawn
        self.assertLess(off(layer.rgba[..., :3]), .75 * off(self.warm()))

    def test_hidden_lays_the_paint_that_the_sheet_shows(self):
        import hidden_drafts

        self.three()
        with mock.patch.object(hidden_drafts, "save", wraps=hidden_drafts.save) as save:
            out, told = self.work("one", "hidden", "left", runner=Card(self.tmp / "c", self.warm()))
        shown, before = save.call_args.args[4], self.layers.get("left")
        taken = {c["cover"]: c["drawing"] for c in told["hidden"]["candidates"] if c["taken"]}
        sheet = shown["disc_left", taken["disc_left"]]
        layer = out.get("left").copy() if hasattr(out.get("left"), "copy") else out.get("left")
        under = self.layers.get("disc_left").alpha == 0
        layer.rgba = np.where(under[..., None], before.rgba, layer.rgba)       # what the other disc hides is on its own sheet
        self.as_shown(layer, before, sheet)

    def test_under_lays_the_paint_that_the_sheet_shows(self):
        self.three()
        row = next(p for p in self.layers.tree["parts"] if p["name"] == "disc_left")
        row.update(parent="left", joint={"x": 30.0, "y": 60.0, "half": 6.0}, motion={"kind": "turn", "range": [-10.0, 10.0]})
        out, told = self.work("one", "under", "disc_left", runner=Card(self.tmp / "c", self.warm()), joint_kind="divided",
                              behind_say="plain panel", finder="cpu")
        chosen = told["under"]["behind"]["chosen_id"]
        sheet = np.asarray(Image.open(next((self.tmp / "one/candidates").glob(f"behind_*_{chosen}.png"))).convert("RGB"))
        painted = [n for n in told["changed"] if n in ("left", "wall")]
        self.assertIn("left", painted)
        self.as_shown(out.get("left"), self.layers.get("left"), sheet)

    def test_a_lift_keeps_the_joined_paint_of_its_draft(self):
        import layer_paint

        self.three()
        disc = self.layers.get("disc_left").alpha > 127
        things = [{"id": "disc_left", "name": "disc", "mask": disc, "belongs": None, "behind": "the panel"}]
        picture = self.picture[..., :3]
        out, record = layer_paint.hidden(picture, things, runner=Card(self.tmp / "c", self.warm()), save_drafts=True)
        (_, (a, b, c, d), patch), = record["drafts"]
        self.assertGreater(int((patch != picture[b:d, a:c]).any(axis=2).sum()), 200)
        np.testing.assert_array_equal(patch, out[b:d, a:c])

    def test_whole_takes_no_drafts_of_another_picture_layer_or_time(self):
        _, told = self.work("one", covers=["post"], stop_at="drafts", runner=Card(self.tmp / "c", self.emptied))
        folder = Path(told["whole"]["peel_state"]).parent
        with self.assertRaisesRegex(layer_work.Refused, "made for cart, not for post"):
            self.work("two", layer="post", emptied=folder, runner=no_card)
        self.picture, was = np.dstack([np.roll(self.picture[..., :3], 1, axis=2), self.picture[..., 3:]]), self.picture
        with self.assertRaisesRegex(layer_work.Refused, "another source picture"):
            self.work("three", covers=["post"], emptied=folder, runner=no_card)
        self.picture = was
        for leaf in ("standing.json", "standing.npz"):
            (folder / leaf).unlink()
        for covers in (["post"], None):
            with self.assertRaisesRegex(layer_work.Refused, "kept by an older version. Draw the drafts again"):
                self.work("four", covers=covers, emptied=folder, runner=no_card)

    def test_whole_goes_on_when_all_drafts_failed(self):
        asks = removal_drafts.asks({"drafts": [{"edit_model": "flux3-klein"}]})
        out, told = self.work("one", covers=["post"], stop_at="drafts", drafts=asks, runner=Failing(self.tmp / "c1", self.emptied))
        self.same(out, self.layers)
        state, lost = told["whole"]["peel_state"], told["whole"]["failed_drafts"]
        says = layer_work.words(self.layers, out, told)
        self.assertIn("No draft for cart was drawn", says)
        self.assertIn(state, says)
        step = {"kind": "layerwork", "emptied": state, "redraw": "failed"}
        self.assertEqual([r["id"] for r in removal_drafts.failed(step)], [r["id"] for r in lost])
        with self.assertRaisesRegex(layer_work.Refused, "no draft was drawn"):
            self.work("without", covers=["post"], emptied=state, runner=no_card)
        with self.assertRaisesRegex(layer_work.Refused, "What was asked is kept in"):
            self.work("through", covers=["post"], drafts=asks, runner=Failing(self.tmp / "c2", self.emptied))
        card = Card(self.tmp / "c3", self.emptied)
        _, again = self.work("two", covers=["post"], emptied=state, redraw="failed", stop_at="drafts", runner=card)
        self.assertEqual((len(card.calls), len(card.calls[0])), (1, len(lost)))
        _, done = self.work("three", covers=["post"], emptied=again["whole"]["peel_state"], runner=no_card)
        self.assertIn("cart", done["changed"])

    def test_the_draft_taken_by_itself_comes_with_the_reason(self):
        import joint_under

        row = lambda name, **more: {"id": name, "engine": "klein-4b", "passed": True, "removal_gone": True, "remaining_share": .01,  # noqa: E731
                                    "outside_drift_share": .02, **more}
        for best, other, says in ((row("a"), row("b", removal_gone=False), "gone in it, and not in the others"),
                                  (row("a"), row("b", moved_stays=["arm"]), "in its place"),
                                  (row("a"), row("b", passed=False), "passed the checks"),
                                  (row("a"), row("b", remaining_share=.05), r"least of the removed thing is left in it \(1.0% on average\)"),
                                  (row("a"), row("b", outside_drift_share=.3), "changes least beside"),
                                  (row("a", score=1.), row("b", score=2.), "join is the closest"), (row("a"), row("b"), "measure the same")):
            for rows in ([best, other], [other, best] if says != "measure the same" else [best, other]):
                with self.subTest(says=says):
                    chosen, _ = joint_under._pick_fill_candidate({"candidates": rows})
                    self.assertEqual(chosen["id"], "a")
                    self.assertRegex(joint_under.taken_because(rows, chosen), says)
        self.assertIn("only one", joint_under.taken_because([row("a")], row("a")))
        told = lambda one, two: joint_under.taken_because([one, two], joint_under._pick_fill_candidate({"candidates": [one, two]})[0])  # noqa: E731
        says = told(row("a", removal_gone=False), row("b", removal_gone=None))
        self.assertRegex(says, "others could not be checked .* still stands in part in this one")
        self.assertIn("(4.0% on average)", told(row("a", mean_remaining_share=.04, remaining_share=.12), row("b", mean_remaining_share=.09, remaining_share=.08)))
        self.assertIn("left in it (6.0%)", told(row("a", mean_remaining_share=.04, remaining_share=.06), row("b", mean_remaining_share=.04, remaining_share=.09)))
        self.assertIn("only taken by name", told(row("a"), row("b", engine="flux3-klein")))

    def three(self):
        """Three panels on a wall, each behind its own disc. The first two panels touch, and so do their discs."""
        import layerset

        y, x = np.mgrid[0:H, 0:W]
        full = np.full((H, W), 255, np.uint8)
        wall = np.dstack([90 + x // 2, 120 + y // 2, np.full_like(x, 150)]).astype(np.uint8)
        clean, layers = wall.copy(), layerset.LayerSet(W, H, profile="scene")
        boxes = {"left": (10, 50), "middle": (50, 90), "right": (110, 150)}
        for n, (name, (a, b)) in enumerate(boxes.items()):
            clean[30:90, a:b] = (200 - 50 * n, 70 + 40 * n, 60)
        discs = {name: (x - (a + b) / 2) ** 2 + (y - 60) ** 2 <= (20 if name != "right" else 14) ** 2 for name, (a, b) in boxes.items()}
        layers.add("wall", np.dstack([wall, full]), z=0.0, role="background")
        for n, (name, (a, b)) in enumerate(boxes.items()):
            body = np.zeros((H, W), bool)
            body[30:90, a:b] = True
            hidden = np.any([d for d in discs.values()], axis=0) & body
            paint = np.where(hidden[..., None], 90, clean).astype(np.uint8)
            layers.add(name, np.dstack([paint, body * full]), z=1.0 + n, made=hidden.astype(np.uint8), ways=[{"way": "continue", "engine": "cpu", "seed": 1}])
        for n, (name, disc) in enumerate(discs.items()):
            layers.add(f"disc_{name}", np.dstack([np.full((H, W, 3), 40 + 60 * n, np.uint8), disc * full]), z=5.0 + n)
        layers.tree = {"parts": [{"name": la.name, "word": la.name.replace("_", " "), "role": "scene" if la.name == "wall" else "object", "parent": None}
                                 for la in layers.ordered()], "orders": []}
        self.layers, self.picture, self.emptied = layers, layers.composite(), clean
        return list(boxes)

    def test_three_hidden_parts_from_one_set_are_finished_one_after_another(self):
        names, start = self.three(), self.layers
        kept = {n: self.work(f"draft_{n}", "hidden", n, stop_at="drafts", runner=Card(self.tmp / f"c_{n}", self.emptied))[1]["hidden"]["peel_state"] for n in names}
        for n in names:
            self.layers, told = self.work(f"done_{n}", "hidden", n, emptied=kept[n], pick="whole_1", runner=no_card)
            self.assertEqual({c["drawing"] for c in told["hidden"]["candidates"] if c["taken"]}, {"whole_1"})
            hidden = start.get(n).made > 0
            self.assertLess(np.abs(self.layers.get(n).rgba[hidden][:, :3].astype(int) - self.emptied[hidden]).mean(), 12)
        self.assertEqual(self.layers.names() & start.names(), start.names())

    def test_three_whole_parts_from_one_set_are_finished_one_after_another(self):
        names = self.three()
        start = self.layers = self.layers.copy()
        for n in names:                                                         # what the discs hide is not there yet
            start.get(n).rgba = start.get(n).rgba.copy()
            start.get(n).rgba[start.get(n).made > 0, 3] = 0
            start.get(n).made = None
        self.cart = None
        bodies = {n: (np.mgrid[0:H, 0:W][0] >= 30) & (np.mgrid[0:H, 0:W][0] < 90) & (np.mgrid[0:H, 0:W][1] >= a) & (np.mgrid[0:H, 0:W][1] < b)
                  for n, (a, b) in {"left": (10, 50), "middle": (50, 90), "right": (110, 150)}.items()}
        kept = {n: self.work(f"draft_{n}", "whole", n, covers=[f"disc_{n}"], stop_at="drafts",
                             runner=Card(self.tmp / f"c_{n}", self.emptied))[1]["whole"]["peel_state"] for n in names}
        for n in names:
            self.cart = bodies[n]
            self.layers, told = self.work(f"done_{n}", "whole", n, covers=[f"disc_{n}"], emptied=kept[n], runner=no_card)
            self.assertIn(n, told["changed"])
            self.assertGreater(int((self.layers.get(n).alpha > 127).sum()), int((start.get(n).alpha > 127).sum()))

    def test_hidden_paint_is_drawn_again_under_a_soft_cover_that_carries_its_own_rest(self):
        import layer_cleanup
        import layerset
        from scipy.ndimage import gaussian_filter

        y, x = np.mgrid[:128, :128]
        byte = lambda v: np.rint(v).clip(0, 255).astype(np.uint8)  # noqa: E731
        self.cart, ball = (x >= 30) & (x < 100) & (y >= 40) & (y < 105), (x - 62) ** 2 + (y - 44) ** 2 < 400
        box, ball = (gaussian_filter(m.astype(float), 1.2) for m in (self.cart, ball))
        over = lambda under, share, colour: under * (1 - share[..., None]) + np.array(colour) * share[..., None]  # noqa: E731
        wall = np.dstack([120 + x // 4, 150 - y // 4, 110 + (x + y) // 8]).astype(float)
        clean = over(wall, box, (180, 120, 60))
        self.picture = byte(over(clean, ball, (60, 70, 160)))
        self.layers = layerset.LayerSet(128, 128, profile="scene")
        flat = lambda colour, alpha: np.dstack([np.full((128, 128, 3), colour, np.uint8), byte(alpha)])  # noqa: E731
        self.layers.add("wall", np.dstack([byte(wall), np.full((128, 128), 255, np.uint8)]), z=0.0, role="background")
        self.layers.add("box", flat((180, 120, 60), np.where(byte(ball * 255) == 255, 0, box * 255)), z=1.0)
        self.layers.add("ball", flat((60, 70, 160), ball * 255), z=2.0)
        self.layers.tree = {"parts": [{"name": n, "word": n, "role": "scene" if n == "wall" else "object", "parent": None} for n in ("wall", "box", "ball")], "orders": []}
        layer_cleanup.restore_exact(self.layers, self.picture)
        soft = lambda jobs, **_: [r.update(alpha=box.astype(np.float32)) for _, rows in jobs for r in rows] and [{} for _ in jobs]  # noqa: E731
        with mock.patch.object(self, "matte", soft):
            self.layers, told = self.work("whole", "whole", "box", covers=["ball"], behind_rgb=byte(clean + [7, 3, -6]))
        rest = next(la.name for la in self.layers.layers if self.layers.rest_patch_carrier(la) == "ball")
        self.assertEqual([n for n, _ in layer_rounds.redo_fronts(self.layers, self.layers.get("box"))], ["ball"])
        self.work("warm", "hidden", "box", runner=Card(self.tmp / "w", byte(clean + [7, 3, -6])))      # its rest is held to the picture as well
        out, told = self.work("again", "hidden", "box", runner=Card(self.tmp / "c", byte(clean)))
        self.assertFalse(np.array_equal(out.get(rest).rgba, self.layers.get(rest).rgba))
        self.assertIn(rest, told["changed"])                                    # the cover's rest went along, and the result says so
        self.assertIn(rest, layer_work.words(self.layers, out, told))
        self.assertTrue(all(out.get(n).rgba.any() and out.rest_patch_carrier(out.get(n)) == "ball" for n in told["new"]), told["new"])
        self.assertLessEqual(told["rest"]["max"], 1)

    def test_a_finished_piece_with_the_accepted_picture_takes_no_fields_of_the_drafts(self):
        step = dict(id="a", kind="layerwork", do="whole", layer="left", covers=["disc_left"], piece="p.json", behind="b.png", layerset="set.json")
        work_plan.validate({**step})
        for key, value in dict(regions="r.json", edit_model="klein-9b", prompt="Remove the disc.", drafts=[{"prompt": "Remove the disc."}]).items():
            with self.subTest(key), self.assertRaisesRegex(ValueError, f"`{key}`"):
                work_plan.validate({**step, key: value})

    def test_three_under_parts_from_one_set_are_finished_one_after_another(self):
        names = self.three()
        for i, n in enumerate(names):
            row = next(p for p in self.layers.tree["parts"] if p["name"] == f"disc_{n}")
            row.update(parent=n, joint={"x": [30.0, 70.0, 130.0][i], "y": 60.0, "half": 6.0}, motion={"kind": "turn", "range": [-10.0, 10.0]})
        ask = dict(joint_kind="divided", behind_say="plain panel", finder="cpu")
        kept = {n: self.work(f"draft_{n}", "under", f"disc_{n}", stop_at="drafts", runner=Card(self.tmp / f"c_{n}", self.emptied), **ask)[1]["under"]["behind"]["peel_state"]
                for n in names}
        for n in names:
            self.layers, told = self.work(f"done_{n}", "under", f"disc_{n}", emptied=kept[n], pick={"behind": "whole_1"}, runner=no_card, **ask)
            self.assertEqual((told["under"]["behind"]["status"], told["under"]["behind"]["chosen_id"]), ("ok", "whole_1"))

    def test_a_change_where_the_draft_was_drawn_is_told_by_name_and_does_not_stop(self):
        self.three()
        _, told = self.work("draft", "hidden", "left", stop_at="drafts", runner=Card(self.tmp / "c", self.emptied))
        first = self.work("first", "hidden", "left", emptied=told["hidden"]["peel_state"], pick="whole_1", runner=no_card)[1]
        self.assertNotIn("notes", first["hidden"])
        moved = self.layers = self.layers.copy()
        disc = moved.get("disc_middle")
        disc.rgba = np.roll(disc.rgba, -3, axis=1)
        out, then = self.work("then", "hidden", "left", emptied=told["hidden"]["peel_state"], pick="whole_1", runner=no_card)
        self.assertIn("disc_middle", then["hidden"]["notes"][0])
        self.assertNotIn("disc_right", then["hidden"]["notes"][0])
        self.assertIn("Since the drafts were drawn", layer_work.words(moved, out, then))
        again = self.work("again", "hidden", "left", emptied=then["hidden"]["peel_state"], pick="whole_2", runner=no_card)[1]
        self.assertIn("disc_middle", again["hidden"]["notes"][0])               # a taken state still tells of the first drafts

    def test_states_of_an_older_version_are_refused_in_a_sentence(self):
        self.three()
        old = self.tmp / "old"
        old.mkdir()
        for do, layer, more in (("hidden", "left", {}), ("whole", "left", {"covers": ["disc_left"]}),
                                ("under", "disc_left", {"parent": "left", "about": [30, 60, 6], "range_deg": [-5, 5], "behind_say": "wall"})):
            for text in (None, "{}", json.dumps({do: layer, "standing": "abc", "candidates": [{"id": "a", "image": "gone.png"}]})):
                with self.subTest(do=do, text=text), self.assertRaisesRegex(layer_work.Refused, "Draw the drafts again|made for other work"):
                    (old / "peel_state.json").unlink(missing_ok=True)
                    if text:
                        (old / "peel_state.json").write_text(text)
                    self.work("x", do, layer, emptied=old, runner=no_card, **more)
        report = {"do": "under", "layer": "arm", "under": {"behind": {"status": "choose", "sheet": "candidates/behind_sheet.png", "choices": ["whole_1"]}}}
        self.assertIn("were not kept", layer_work.words(self.layers, self.layers, report))

    def test_a_neighbour_is_a_layer_first_then_a_search_and_a_miss_is_a_note(self):
        with mock.patch.object(layer_rounds, "_run_segment_specs", self.finder):
            near, _, notes = layer_rounds._whole_fill_regions(self.picture[..., :3], (["Old_Post", "red lamp"], None), {"old post", "cart"}, find_fn=None, priority=2)
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(list(self.asked[0].values()), ["red lamp"])
        self.assertIn("red lamp", " ".join(notes))
        self.assertEqual(near, ["old post"])
        _, told = self.work("run", covers=["post"], neighbours=["red lamp"], runner=Card(self.tmp / "c", self.emptied))
        self.assertIn("cart", told["changed"])
        self.assertIn("red lamp", json.dumps(told["whole"]))


class MingBackground(unittest.TestCase):
    def test_a_marked_background_goes_last_and_else_one_is_added(self):
        import layer_ming

        for given, names, added in ((["arm", "coat"], ["arm", "coat", "background"], "background"), (["arm", "background"], ["arm", "background"], None),
                                    (["background", "arm"], ["arm", "background"], None), (["arm", "wall"], ["arm", "wall", "background"], "background"),
                                    ([{"name": "sky", "role": "scene"}, "arm"], ["arm", "sky"], None)):
            with self.subTest(given=given):
                rows, more = layer_ming.with_background(layer_ming.parts(given))
                self.assertEqual(([r["name"] for r in rows], rows[-1]["role"], more), (names, "scene", added))

    def test_a_background_in_other_words_is_known_by_what_it_shows(self):
        import layer_ming
        import layer_steps
        from PIL import Image

        h, w = 120, 160
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        arm, button, every = (x < 60) & (y > 20) & (y < 90), (x > 100) & (x < 104) & (y > 50) & (y < 54), np.ones((h, w), bool)
        rgb = np.full((h, w, 3), 200, np.uint8)
        rgb[arm], rgb[button] = (190, 90, 70), (20, 30, 160)
        # as measured on four pictures: empty in one draft and hidden behind the things in the other
        for word, a, b, same in (("plain_background", every & False, arm & (x < 20), True), ("brick_wall", every & False, every & False, True),
                                 ("sky", y < 15, y < 5, False), ("button", button, button, False)):
            with self.subTest(word=word), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch("layer_splitter.outline_takes", return_value={"A": [arm, a, every], "B": [arm, b, every]}):
                tmp = Path(tmp)
                Image.fromarray(rgb).save(tmp / "a.png")
                (tmp / "one").mkdir()
                (tmp / "two").mkdir()
                first = layer_ming.run({"elements": ["arm", word]}, tmp / "one", tmp / "a.png")
                rows = {r["name"]: r for r in layer_steps.proposal(first)[0]}
                self.assertEqual(set(rows), {"arm", word} if same else {"arm", word, "background"})
                ground = rows[word if same else "background"]["mask"]
                self.assertGreater(ground.mean(), .6)
                self.assertIn(f"`{word}` showed nothing" if same else "was added", json.loads((tmp / "one/find.json").read_text())["notes"][0])
                again = layer_ming.run({"elements": ["arm", word]}, tmp / "two", tmp / "a.png", archive=tmp / "one/takes.json")
                self.assertEqual({r["name"] for r in layer_steps.proposal(again)[0]}, set(rows))

    def test_the_last_named_part_keeps_its_own_outline(self):
        import layer_ming
        from PIL import Image

        def box(x0, y0, x1, y1):
            m = np.zeros((120, 160), bool)
            m[y0:y1, x0:x1] = True
            return m

        def takes(_source, asks, _dest, runner=None):
            masks = {"arm": box(20, 20, 50, 60), "coat": box(20, 60, 90, 110)}
            drawn = [masks.get(a["name"], box(0, 0, 160, 120)) for a in asks]
            drawn[-1] = box(0, 0, 160, 120)                             # what Ming does with its last entry
            return {"A": drawn, "B": [m.copy() for m in drawn]}
        rgb = np.full((120, 160, 3), 200, np.uint8)
        rgb[box(20, 20, 50, 60)], rgb[box(20, 60, 90, 110)] = (190, 90, 70), (40, 60, 120)
        for cut in (False, True):
            with self.subTest(cut=cut), tempfile.TemporaryDirectory() as tmp, mock.patch("layer_splitter.outline_takes", side_effect=takes):
                tmp = Path(tmp)
                alpha = (box(20, 20, 50, 60) | box(20, 60, 95, 110)) if cut else np.ones((120, 160), bool)
                Image.fromarray(np.dstack([rgb, alpha.astype(np.uint8) * 255])).save(tmp / "a.png")
                (tmp / "one").mkdir()
                (tmp / "two").mkdir()
                first = layer_ming.run({"elements": ["arm", "coat"]}, tmp / "one", tmp / "a.png")
                import layer_steps

                rows = {r["name"]: r["mask"] for r in layer_steps.proposal(first)[0]}
                np.testing.assert_array_equal(rows["coat"], box(20, 60, 90, 110))
                self.assertEqual("background" in rows, not cut)
                self.assertIn("`background` was added", json.loads((tmp / "one/find.json").read_text())["notes"][0])
                again = layer_ming.run({"elements": ["arm", "coat"]}, tmp / "two", tmp / "a.png", archive=tmp / "one/takes.json")
                self.assertEqual({r["name"] for r in layer_steps.proposal(again)[0]}, set(rows))


if __name__ == "__main__":
    unittest.main()
