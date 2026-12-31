"""Unit tests for the one shared front-to-back ordering resolver (`tools/artpipe/layer_order.py`)
and its integration into `layerfind`, `layerorder`, `layer_rounds`, and `layer_work` (`whole`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_build
import layer_cleanup
import layer_order
import layer_rounds
import layer_work
import layerset
from capabilities.layerwork import plan as layerwork_plan


def _box_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def _row(name: str, mask: np.ndarray, *, role: str = "object", word: str | None = None,
         depth: np.ndarray | None = None, stratum: str | None = None, source: str = "caller",
         parent: str | None = None, whole: np.ndarray | None = None) -> dict:
    ys, xs = np.nonzero(mask)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else [0, 0, 1, 1]
    dvals = [round(float(np.percentile(depth[mask], q)), 3) for q in (10, 90)] if (depth is not None and mask.any()) else [0.5, 0.5]
    row = {
        "name": name,
        "role": role,
        "word": word or name,
        "parent": parent,
        "stratum": stratum,
        "source": source,
        "mask": mask,
        "area": int(mask.sum()),
        "box": box,
        "depth": dvals,
    }
    if whole is not None:
        row["whole"] = whole
    return row


class CallerPrecedenceTest(unittest.TestCase):
    def test_unboxed_caller_overrides_reverse_inferred_and_over(self):
        tree = {
            "parts": [
                {"name": "excavator_arm", "role": "object", "over": ["excavator_bucket"]},
                {"name": "excavator_bucket", "role": "object", "over": []},
            ],
            "orders": [
                {"front": "excavator_arm", "behind": "excavator_bucket", "by": "lies in it", "sure": 0.97, "at": [10, 10, 80, 80]},
                {"front": "excavator_bucket", "behind": "excavator_arm", "by": "caller", "sure": 1.0},
            ],
        }
        eff = layer_order.effective_orders(tree)
        self.assertEqual(len(eff), 1)
        self.assertEqual((eff[0]["front"], eff[0]["behind"], eff[0]["by"]), ("excavator_bucket", "excavator_arm", "caller"))
        self.assertEqual(layer_order.pairs(tree), [("excavator_bucket", "excavator_arm")])
        ordered = layer_order.stack_order(["excavator_bucket", "excavator_arm"], tree)
        self.assertEqual(ordered, ["excavator_arm", "excavator_bucket"])

    def test_boxed_caller_overrides_overlapping_and_unboxed_reverse_edges(self):
        tree = {
            "parts": [
                {"name": "arm", "role": "object", "over": ["bucket"]},
                {"name": "bucket", "role": "object", "over": []},
            ],
            "orders": [
                {"front": "arm", "behind": "bucket", "by": "depth", "sure": 0.99, "at": [20, 20, 90, 90]},
                {"front": "arm", "behind": "bucket", "by": "depth", "sure": 0.95, "at": [200, 200, 260, 260]},
                {"front": "bucket", "behind": "arm", "by": "caller", "sure": 1.0, "at": [30, 30, 80, 80]},
            ],
        }
        eff = layer_order.effective_orders(tree)
        # Overlapping inferred [20,20,90,90] and unboxed part['over'] are dropped; disjoint [200,200,260,260] stays in effective_orders
        self.assertEqual(eff[0]["by"], "caller")
        self.assertEqual((eff[0]["front"], eff[0]["behind"]), ("bucket", "arm"))
        self.assertFalse(any(e["front"] == "arm" and e.get("at") == [20, 20, 90, 90] for e in eff))
        self.assertTrue(any(e["front"] == "arm" and e.get("at") == [200, 200, 260, 260] for e in eff))
        # For stack/round ordering, caller direction wins over inferred reverse edge!
        self.assertEqual(layer_order.pairs(tree), [("bucket", "arm")])
        self.assertEqual(layer_order.stack_order(["bucket", "arm"], tree), ["arm", "bucket"])

    def test_caller_order_on_virtual_divided_thing_expands_to_strata(self):
        tree = {
            "parts": [
                {"name": "basket", "role": "object", "over": []},
                {"name": "basket_front", "role": "object", "stratum": "front", "stratum_of": "basket", "over": []},
                {"name": "basket_back", "role": "object", "stratum": "back", "stratum_of": "basket", "over": []},
                {"name": "coffee_machine", "role": "object", "over": ["basket_back"]},
            ],
            "orders": [
                {"front": "coffee_machine", "behind": "basket_back", "by": "depth", "sure": 0.99},
                {"front": "basket", "behind": "coffee_machine", "by": "caller", "sure": 1.0},
            ],
        }
        raster_names = ["coffee_machine", "basket_back", "basket_front"]
        eff = layer_order.effective_orders(tree, names=raster_names)
        self.assertEqual({(e["front"], e["behind"], e["by"]) for e in eff},
                         {("basket_front", "coffee_machine", "caller"), ("basket_back", "coffee_machine", "caller")})
        self.assertEqual(set(layer_order.pairs(tree, names=raster_names)),
                         {("basket_front", "coffee_machine"), ("basket_back", "coffee_machine")})
        ordered = layer_order.stack_order(["basket_back", "coffee_machine", "basket_front"], tree)
        self.assertGreater(ordered.index("basket_back"), ordered.index("coffee_machine"))
        self.assertGreater(ordered.index("basket_front"), ordered.index("coffee_machine"))

    def test_rounds_honors_caller_order_in_finished_layerset(self):
        h, w = 80, 100
        bg = np.full((h, w, 3), 180, dtype=np.uint8)
        arm_m = _box_mask(h, w, 15, 20, 60, 65)
        bucket_m = _box_mask(h, w, 45, 25, 85, 65)
        arm_vis = arm_m & ~bucket_m
        ground_m = ~(arm_vis | bucket_m)
        bg[arm_vis] = (180, 120, 40)
        bg[bucket_m] = (90, 70, 50)
        rows = [
            _row("ground", ground_m, role="scene"),
            _row("excavator_arm", arm_vis, role="object", parent="excavator"),
            _row("excavator_bucket", bucket_m, role="object", parent="excavator"),
        ]
        # Conflicting tree: inferred arm over bucket, caller bucket over arm
        tree = {
            "schema": "artpipe.parttree/1",
            "width": w,
            "height": h,
            "parts": [
                {"name": "ground", "role": "scene", "parent": None, "over": []},
                {"name": "excavator", "role": "object", "parent": None, "over": []},
                {"name": "excavator_arm", "role": "object", "parent": "excavator", "over": ["excavator_bucket"]},
                {"name": "excavator_bucket", "role": "object", "parent": "excavator", "over": []},
            ],
            "orders": [
                {"front": "excavator_arm", "behind": "excavator_bucket", "by": "lies in it", "sure": 0.97},
                {"front": "excavator_bucket", "behind": "excavator_arm", "by": "caller", "sure": 1.0},
            ],
        }
        layers, _ = layer_rounds.run(bg, rows, tree, runner=None)
        names = [la.name for la in layers.ordered()]
        self.assertGreater(names.index("excavator_bucket"), names.index("excavator_arm"))
        self.assertLessEqual(layer_cleanup.rest_error(layers, bg)["max"], 1)

    def test_assemble_honors_caller_order_over_reverse_inferred(self):
        h, w = 80, 100
        rgb = np.full((h, w, 3), 200, dtype=np.uint8)
        m_a = _box_mask(h, w, 10, 10, 50, 60)
        m_b = _box_mask(h, w, 50, 10, 90, 60)
        rgb[m_a] = (200, 80, 60)
        rgb[m_b] = (60, 120, 200)
        rows = [
            {"name": "bg", "role": "scene", "mask": (~(m_a | m_b)).astype(np.float32), "order": 0},
            {"name": "arm", "role": "element", "mask": m_a.astype(np.float32), "order": 2},
            {"name": "bucket", "role": "element", "mask": m_b.astype(np.float32), "order": 1},
        ]
        tree = {
            "schema": "artpipe.parttree/1",
            "width": w,
            "height": h,
            "parts": [{"name": "bg", "role": "scene"}, {"name": "arm", "role": "object"}, {"name": "bucket", "role": "object"}],
            "orders": [
                {"front": "arm", "behind": "bucket", "by": "depth", "sure": 0.99},
                {"front": "bucket", "behind": "arm", "by": "caller", "sure": 1.0},
            ],
        }
        out, rep = layer_build.assemble(rgb, rows, tree=tree)
        order = [la.name for la in out.ordered()]
        self.assertGreater(order.index("bucket"), order.index("arm"))
        self.assertLessEqual(rep["rest"]["max"], 1)


class ResolveRegressionTest(unittest.TestCase):
    def test_sun_with_back_stratum_stays_in_front_of_sky(self):
        h, w = 200, 300
        rgb = np.full((h, w, 3), (140, 190, 240), dtype=np.uint8)
        yy, xx = np.ogrid[:h, :w]
        sun = ((xx - 150) ** 2 + (yy - 90) ** 2) <= 32 ** 2
        sky = ~sun
        rgb[sun] = (255, 245, 200)
        depth = np.zeros((h, w), dtype=np.float32)
        depth[sun] = 0.004
        for bg, dot in (("sky", "sun"), ("fondo", "disco")):
            rows = [
                _row(bg, sky, role="scene", depth=depth, source="vocabulary"),
                _row(dot, sun, role="object", depth=depth, stratum="back", source="caller"),
            ]
            ordered, tree = layer_order.resolve(rgb, rows, {"parts": []}, depth)
            self.assertEqual([bg, dot], [r["name"] for r in ordered])
            self.assertTrue(any(o["front"] == dot and o["behind"] == bg for o in tree["orders"]))

    def test_foreground_water_and_sand_stay_in_front_of_distant_canyon_wall(self):
        h, w = 240, 320
        rgb = np.full((h, w, 3), (180, 90, 60), dtype=np.uint8)
        cliff = _box_mask(h, w, 0, 0, w, 120)
        water = _box_mask(h, w, 0, 120, w, h)
        rgb[water] = (60, 180, 200)
        depth = np.zeros((h, w), dtype=np.float32)
        depth[cliff] = 0.23
        # Gradual shoreline depth: near border ~0.232, closer at bottom ~0.48
        y_ramp = np.linspace(0.231, 0.48, h - 120, dtype=np.float32)[:, None]
        depth[120:, :] = y_ramp
        rows = [
            _row("canyon_wall", cliff, role="object", word="canyon wall", depth=depth),
            _row("water", water, role="scene", word="water", depth=depth, source="vocabulary"),
        ]
        ordered, tree = layer_order.resolve(rgb, rows, {"parts": []}, depth)
        names = [r["name"] for r in ordered]
        self.assertGreater(names.index("water"), names.index("canyon_wall"))

    def test_raw_whole_outline_vs_visible_resolves_front(self):
        h, w = 200, 260
        rgb = np.full((h, w, 3), 220, dtype=np.uint8)
        m_a = _box_mask(h, w, 40, 60, 220, 150)
        m_b = _box_mask(h, w, 100, 80, 160, 130)
        vis_a = m_a & ~m_b
        rgb[vis_a] = (100, 120, 160)
        rgb[m_b] = (200, 120, 80)
        depth = np.full((h, w), 0.5, dtype=np.float32)
        # Raw whole mask of A covers B, while raw whole mask of B stays only on B -> B is in front of A!
        rows = [
            _row("table", vis_a, role="object", depth=depth, whole=m_a),
            _row("book", m_b, role="object", depth=depth, whole=m_b),
        ]
        ordered, _ = layer_order.resolve(rgb, rows, {"parts": []}, depth)
        names = [r["name"] for r in ordered]
        self.assertGreater(names.index("book"), names.index("table"))

    def test_parent_rim_wins_where_child_ends_inside_it(self):
        h = w = 100
        child = _box_mask(h, w, 42, 8, 58, 68)
        parent = _box_mask(h, w, 25, 54, 75, 91) & ~child
        rgb = np.zeros((h, w, 3), np.uint8)
        depth = .1 + .8 * child.astype(np.float32)
        rows = [_row("stem", child, depth=depth, parent="rim"), _row("rim", parent, depth=depth)]
        stack, tree = layer_order.resolve(rgb, rows, {}, depth)
        self.assertEqual(["stem", "rim"], [r["name"] for r in stack])
        self.assertEqual("ends inside the parent's rim", tree["orders"][0]["by"])

    def test_a_band_that_crosses_its_carrier_has_no_rim_there(self):
        # A belt on a coat ends inside the skirt below it, as a stem ends inside a vase. The coat goes on above it.
        h, w = 160, 120
        for turned in (False, True):
            belt = _box_mask(h, w, 28, 60, 92, 74)
            belt[70:74, :34] = belt[70:74, 86:] = False           # the lower edge is bowed, so coat stands beside its end
            coat = (_box_mask(h, w, 30, 20, 90, 60) | _box_mask(h, w, 24, 70, 96, 150)) & ~belt
            shears = _box_mask(h, w, 40, 56, 48, 84)
            belt, coat = belt & ~shears, coat & ~shears
            if turned:
                belt, coat, shears = belt.T[:, ::-1], coat.T[:, ::-1], shears.T[:, ::-1]
            depth = np.full(belt.shape, .5, np.float32)
            rows = [_row("belt", belt, parent="coat"), _row("coat", coat), _row("shears", shears)]
            stack, tree = layer_order.resolve(np.zeros((*belt.shape, 3), np.uint8), rows, {}, depth)
            names = [r["name"] for r in stack]
            self.assertLess(names.index("coat"), names.index("belt"))
            self.assertNotIn("ends inside the parent's rim", [o["by"] for o in tree["orders"]])

    def test_the_order_is_told_in_words_and_what_nothing_settled_apart(self):
        parts = [{"name": n, "role": "object"} for n in ("coat", "leather_belt", "rose", "vase", "tag")] + [{"name": "wall", "role": "scene"}]
        orders = [{"front": "leather_belt", "behind": "coat", "by": "outline", "sure": .99, "at": [0, 0, 50, 9]},
                  {"front": "vase", "behind": "rose", "by": "ends inside the parent's rim", "sure": .97, "at": [0, 0, 9, 9]},
                  {"front": "coat", "behind": "tag", "by": "whole depth", "sure": .7, "at": [0, 0, 9, 9]},
                  {"front": "coat", "behind": "vase", "by": "caller", "sure": 1.0, "at": [0, 0, 9, 9]},
                  {"front": "coat", "behind": "wall", "by": "scene", "sure": .97, "at": [0, 0, 9, 9]}]
        lines, assumed = layer_order.words({"parts": parts, "orders": orders})
        self.assertEqual(["leather_belt in front of coat (by the outlines)", "vase in front of rose (the farther one ends inside its outline)",
                          "coat in front of tag (nothing in the picture showed it clearly)", "coat in front of vase (you said so)"], lines)
        self.assertEqual(lines[1:3], assumed)
        self.assertEqual(([], []), layer_order.words({}))

    def test_a_pair_that_lies_both_ways_tells_both_places_and_every_sign_has_true_words(self):
        parts = [{"name": n, "role": "object"} for n in ("arm", "strap")]
        orders = [{"front": "arm", "behind": "strap", "by": "caller", "sure": 1.0, "at": [0, 0, 50, 9]},
                  {"front": "strap", "behind": "arm", "by": "outline", "sure": .99, "at": [60, 0, 90, 9]}]
        lines, assumed = layer_order.words({"parts": parts, "orders": orders})
        self.assertEqual(["arm in front of strap (you said so), but behind it at 60, 0, 90, 9 (by the outlines)"], lines)
        self.assertEqual(lines, assumed)
        self.assertIn('["THE NEARER", "THE FARTHER"]', layer_order.to_check(assumed))
        self.assertEqual("", layer_order.to_check([]))
        for by, said in (("an edge could be resting against the lower surface", "it may only stand on the other"),
                         ("depth against the whole", "as a whole it lies farther away"), ("lies lower", "(it lies lower)")):
            self.assertIn(said, layer_order.words({"parts": parts, "orders": [{**orders[1], "by": by}]})[0][0])

    def _order(self, rows, depth=None):
        flat = np.full(rows[0]["mask"].shape, .5, np.float32) if depth is None else depth
        stack, tree = layer_order.resolve(np.zeros((*flat.shape, 3), np.uint8), rows, {}, flat)
        return [r["name"] for r in stack], layer_order.words(tree), {o["by"] for o in tree["orders"]}

    def test_what_ends_inside_another_thing_is_told_as_open_until_the_depth_shows_it(self):
        coat = _box_mask(200, 120, 20, 20, 100, 150)
        hand, arm = _box_mask(200, 120, 50, 45, 70, 95), _box_mask(200, 120, 50, 0, 70, 95)
        yy, xx = np.mgrid[:200, :120]
        badge = (yy - 60) ** 2 + (xx - 60) ** 2 < 144
        belt = _box_mask(200, 120, 10, 70, 110, 84)
        for thing, parent, open_ in ((hand, "coat", True), (hand, None, True), (badge, "coat", False), (belt, "coat", False)):
            rows = [_row("coat", coat & ~thing), _row("thing", thing, parent=parent)]
            stack, (lines, assumed), _ = self._order(rows)
            self.assertEqual(["coat", "thing"], stack)
            self.assertEqual(lines if open_ else [], assumed)
        jacket = coat & (np.arange(200)[:, None] >= 40)         # an arm that comes from outside and ends on the coat, or in its pocket
        _, (lines, assumed), _ = self._order([_row("coat", jacket & ~arm), _row("arm", arm, parent="coat")])
        self.assertEqual(lines, assumed)
        near = np.where(hand, .8, .5).astype(np.float32)
        stack, (_, assumed), _ = self._order([_row("coat", coat & ~hand), _row("hand", hand, parent="coat")], near)
        self.assertEqual((["coat", "hand"], []), (stack, assumed))

    def test_a_strap_in_two_pieces_runs_behind_what_lies_between_them(self):
        pouch = _box_mask(160, 120, 38, 60, 82, 104)
        strap = _box_mask(160, 120, 52, 15, 68, 145) & ~pouch
        for turned in (False, True):
            masks = (pouch.T, strap.T) if turned else (pouch, strap)
            for parents in ((None, None), ("strap", None), (None, "pouch")):
                rows = [_row(n, m, parent=p) for n, m, p in zip(("pouch", "strap"), masks, parents)]
                stack, (_, assumed), _ = self._order(rows)
                self.assertEqual((["strap", "pouch"], []), (stack, assumed))
        shirt = _box_mask(160, 120, 50, 20, 70, 140)                # the halves of an open coat have the shirt between them too
        coat = _box_mask(160, 120, 20, 20, 100, 140) & ~shirt
        self.assertIsNone(layer_order._runs_behind(shirt, coat))
        near = np.where(strap, .9, .3).astype(np.float32)         # the depth says the other way round: told, not settled
        stack, (_, assumed), _ = self._order([_row("pouch", pouch), _row("strap", strap)], near)
        self.assertEqual("strap", stack[0])
        self.assertEqual(1, len(assumed))

    def test_a_flat_depth_is_not_named_as_the_sign(self):
        for thing in (_box_mask(120, 120, 40, 60, 80, 100), _box_mask(120, 120, 20, 60, 60, 90)):
            table = _box_mask(120, 120, 10, 20, 110, 60)
            _, (lines, _), by = self._order([_row("table", table), _row("thing", thing)])
            self.assertNotIn("depth", by)
            self.assertNotIn("depth", lines[0])

    def test_depth_that_runs_over_from_a_nearer_thing_does_not_divide_what_lies_beside_it(self):
        from scipy import ndimage

        wall = np.ones((320, 320), bool)
        jar, cloth = _box_mask(320, 320, 120, 60, 200, 300), _box_mask(320, 320, 60, 20, 260, 280)
        slit = _box_mask(320, 320, 116, 80, 120, 260)              # a strip of the wall that was left between the jar and the cloth
        depth = ndimage.gaussian_filter(np.where(jar, .9, np.where(cloth, .3, .1)).astype(np.float32), 4)
        rows = [_row("wall", (wall & ~jar & ~cloth) | slit, role="scene"), _row("cloth", cloth & ~jar & ~slit), _row("jar", jar)]
        stack, _, _ = self._order(rows, depth)
        self.assertEqual(["wall", "cloth", "jar"], stack)

    def test_tiny_corner_needs_no_question_but_identical_masks_do(self):
        h = w = 100
        a = _box_mask(h, w, 4, 4, 50, 50)
        rgb = np.zeros((h, w, 3), np.uint8)
        depth = np.zeros((h, w), np.float32)
        for b, expected in ((_box_mask(h, w, 50, 50, 96, 96), 0), (_box_mask(h, w, 50, 4, 96, 50), 0), (a, 1)):
            rows = [_row("a", a, depth=depth), _row("b", b, depth=depth)]
            _, tree = layer_order.resolve(rgb, rows, {}, depth)
            self.assertEqual(expected, len(tree["unsure_orders"]))

    def test_things_that_touch_only_since_paint_was_given_get_an_order_and_the_others_keep_theirs(self):
        import layer_order

        y, x = np.mgrid[:200, :300]
        table = (y >= 90) & (x >= 150)
        man = (y >= 20) & (x > 100) & (x < 200) & ~table
        scrap = man & (y >= 80) & (x >= 140)              # nobody's paint, all along the edge where the table covers him
        depth = np.where(table, .9, np.where(man, .4, .1)).astype(np.float32)
        rgb = np.where(table[..., None], (120, 90, 60), np.where(man[..., None], (30, 60, 150), (200, 200, 190))).astype(np.uint8)
        rows = lambda m, t: [{"name": n, "word": n, "role": r, "mask": k, "parent": None, "score": 1.} for n, r, k in  # noqa: E731
                             (("wall", "scene", ~(m | t)), ("man", "object", m), ("table", "object", t))]
        old = {"orders": [{"front": "table", "behind": "wall", "by": "caller", "sure": 1.}]}
        self.assertEqual(layer_order.newly_met(rgb, rows(man & ~scrap, table), old, depth, set()), [])
        met = layer_order.newly_met(rgb, rows(man, table), old, depth, {"man"})
        self.assertIn(("table", "man"), {(o["front"], o["behind"]) for o in met})
        self.assertNotIn({"table", "wall"}, [{o["front"], o["behind"]} for o in met])
        turned = layer_order.newly_met(rgb, [rows(man, table)[i] for i in (0, 2, 1)], old, depth, {"man"})
        self.assertNotIn({"table", "man"}, [{o["front"], o["behind"]} for o in turned])      # the stack says otherwise
        apart = (y >= 23) & (y < 33) & (x >= 80) & (x < 91)                                    # a scrap away from the edge where they met all along
        self.assertEqual(layer_order.newly_met(rgb, rows(man | apart, table), old, depth, {"man"}, rows(man, table)), [])
        asked = {**old, "unsure_orders": [{"front": "table", "behind": "man", "a": "man", "b": "table"}]}
        met = layer_order.newly_met(rgb, rows(man, table), asked, depth, {"man"}, rows(man & ~scrap, table))
        self.assertNotIn({"table", "man"}, [{o["front"], o["behind"]} for o in met])          # still asked about: no second order beside it

    def test_what_lies_on_a_surface_is_in_front_of_it_and_what_stands_behind_its_far_edge_is_not(self):
        import layer_order

        y, x = np.mgrid[:200, :300]
        top = (y >= 80) & (y < 150) & (x >= 20) & (x < 280)
        thing = {"on it": ((x - 140) / 50.) ** 2 + ((y - 66) / 36.) ** 2 < 1, "behind it": (y >= 30) & (y < 80) & (x >= 100) & (x < 180)}
        for name, it in thing.items():
            with self.subTest(name):
                table = top & ~it
                flat = .3 + .6 * (np.clip(y - 80, 0, None) / 70.) ** 3                   # the table is nearer as a whole, not where the thing touches it
                depth = np.where(top | it & (name == "on it"), flat, .1).astype(np.float32)
                rows = [{"name": n, "word": n, "role": r, "mask": m, "parent": None, "score": 1.} for n, r, m in
                        (("wall", "scene", ~(table | it)), ("table", "object", table), ("book", "object", it))]
                rgb = np.where(it[..., None], (180, 60, 50), np.where(table[..., None], (120, 90, 60), (200, 200, 190))).astype(np.uint8)
                _, tree = layer_order.resolve(rgb, rows, {"parts": []}, depth)
                pair = {(o["front"], o["behind"]) for o in tree["orders"]} & {("book", "table"), ("table", "book")}
                self.assertEqual(pair, {("book", "table") if name == "on it" else ("table", "book")})

    def test_unsure_pairs_rendered_on_one_numbered_sheet_without_refusal(self):
        h, w = 200, 300
        rgb = np.full((h, w, 3), 150, dtype=np.uint8)
        left = _box_mask(h, w, 0, 0, 150, h)
        right = _box_mask(h, w, 138, 0, w, h)
        rgb[left] = (120, 130, 140)
        rgb[right] = (140, 125, 110)
        depth = np.full((h, w), 0.5, dtype=np.float32)
        rows = [
            _row("wall_a", left, role="scene", depth=depth),
            _row("wall_b", right, role="scene", depth=depth),
        ]
        ordered, tree = layer_order.resolve(rgb, rows, {"parts": []}, depth)
        self.assertEqual(len(ordered), 2)
        self.assertEqual(len(tree["unsure_orders"]), 1)
        self.assertEqual(tree["unsure_orders"][0]["number"], 1)
        with tempfile.TemporaryDirectory() as td:
            doc = layer_order.render_unsure_sheet(rgb, ordered, tree["unsure_orders"], Path(td))
            self.assertIsNotNone(doc)
            self.assertEqual(doc["count"], 1)
            self.assertTrue((Path(td) / "order_questions.png").is_file())
            self.assertTrue((Path(td) / "order_questions.json").is_file())
            saved = json.loads((Path(td) / "order_questions.json").read_text())
            self.assertIn("answer_if_a", saved["pairs"][0])
            self.assertIn("answer_if_b", saved["pairs"][0])


class WholeCoversFromOrderTest(unittest.TestCase):
    def _make_tower_scene(self):
        h, w = 160, 160
        rgb = np.full((h, w, 3), (40, 60, 110), dtype=np.uint8)
        tower_m = _box_mask(h, w, 50, 30, 110, 130)
        rocks_m = _box_mask(h, w, 35, 105, 125, 145)
        lantern_m = _box_mask(h, w, 65, 55, 95, 85)
        vis_tower = tower_m & ~rocks_m & ~lantern_m

        rgb[vis_tower] = (210, 210, 210)
        rgb[rocks_m] = (80, 80, 90)
        rgb[lantern_m] = (230, 170, 50)

        ls = layerset.LayerSet(w, h, profile="scene")
        bg_rgba = np.dstack([rgb, np.full((h, w), 255, np.uint8)])
        ls.add("sky", bg_rgba, z=0.0, role="background")
        t_rgba = np.zeros((h, w, 4), np.uint8)
        t_rgba[vis_tower, :3] = (210, 210, 210)
        t_rgba[vis_tower, 3] = 255
        ls.add("tower", t_rgba, z=1.0, role="element")
        r_rgba = np.zeros((h, w, 4), np.uint8)
        r_rgba[rocks_m, :3] = (80, 80, 90)
        r_rgba[rocks_m, 3] = 255
        ls.add("rocks", r_rgba, z=2.0, role="element")
        l_rgba = np.zeros((h, w, 4), np.uint8)
        l_rgba[lantern_m, :3] = (230, 170, 50)
        l_rgba[lantern_m, 3] = 255
        ls.add("lantern", l_rgba, z=3.0, role="element")
        ls.tree = {
            "schema": "artpipe.parttree/1",
            "width": w,
            "height": h,
            "parts": [
                {"name": "sky", "role": "scene", "over": []},
                {"name": "tower", "role": "object", "over": ["sky"]},
                {"name": "rocks", "role": "object", "over": ["tower"]},
                {"name": "lantern", "role": "object", "over": ["tower"]},
            ],
            "orders": [
                {"front": "rocks", "behind": "tower", "by": "depth", "sure": 0.99},
                {"front": "lantern", "behind": "tower", "by": "depth", "sure": 0.99},
            ],
        }
        return rgb, ls, tower_m, rocks_m, lantern_m

    def test_covers_over_discovers_unnamed_lantern_and_honors_leave_covers(self):
        rgb, ls, _, _, _ = self._make_tower_scene()
        # Caller named ONLY `rocks`, forgetting `lantern`!
        info = layer_order.covers_over(ls, "tower", named={"rocks"})
        self.assertEqual(info["all_covers"], ["lantern", "rocks"])
        self.assertEqual(info["named_covers"], ["rocks"])
        self.assertEqual(info["unnamed_covers"], ["lantern"])
        self.assertEqual(info["to_remove"], ["lantern", "rocks"])
        self.assertEqual(info["left_on"], [])

        # Caller explicitly leaves `lantern` on!
        info_leave = layer_order.covers_over(ls, "tower", named={"rocks"}, leave=["lantern"])
        self.assertEqual(info_leave["left_on"], ["lantern"])
        self.assertEqual(info_leave["to_remove"], ["rocks"])
        self.assertEqual(info_leave["unnamed_covers"], [])

        with tempfile.TemporaryDirectory() as td:
            sheet_p = layer_order.render_covers_sheet(rgb, ls, "tower", info, Path(td))
            self.assertIsNotNone(sheet_p)
            self.assertTrue(sheet_p.is_file())

    def test_parts_holders_and_adjacent_layers_stay_on_in_cpu_preview(self):
        from PIL import Image
        from capabilities.layerwork import plan, run

        rgb, ls, _, _, lantern = self._make_tower_scene()
        ls.tree["parts"][1]["held_by"] = ["lantern"]
        tile = np.zeros((ls.height, ls.width, 4), np.uint8)
        tile[lantern] = (0, 0, 0, 255)
        ls.add("linked", tile, z=4)
        ls.tree["parts"].append({"name": "linked", "parent": "tower"})
        tile = np.zeros_like(tile)
        tile[35:55, 110:120, 3] = 255
        ls.add("touching", tile, z=5)
        ls.tree["orders"].append({"front": "touching", "behind": "tower", "by": "outline"})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "source.png"
            Image.fromarray(rgb).save(src)
            ls.save(root / "in")
            step = {"do": "whole", "layer": "tower", "cover_preview": True,
                    "layerset": "in/layerset.json", "input": src.name, "covers": ["rocks"], "leave_covers": ["rocks"]}
            self.assertEqual(plan.needs(step), {})
            self.assertEqual(plan.weights(step, []), [])
            with patch.object(layer_rounds, "whole_thing", side_effect=AssertionError("preview drew a draft")):
                self.assertEqual(run.run(step, root / "out", root.joinpath, None).name, "layerset.json")
            facts = json.loads((root / "out/work.json").read_text())["covers"]
            self.assertEqual(facts["left_on"], ["rocks"])
            self.assertEqual(facts["to_remove"], [])
            self.assertEqual(sorted(facts["linked"]), ["lantern", "linked"])     # named, not left on without a word

    def test_whole_takes_all_covers_by_default_and_writes_covers_sheet_before_first_draft(self):
        rgb, ls, tower_m, rocks_m, lantern_m = self._make_tower_scene()
        seen_calls = []

        def fake_whole_thing(picture, seen_mask, thing, tree=None, *, covers=None, dest=None, covers_note=None, **kw):
            # Covers review sheet MUST ALREADY exist before whole_thing draws its first draft!
            self.assertIsNotNone(dest)
            self.assertTrue((Path(dest) / "covers_sheet.png").is_file())
            seen_calls.append({"covers": list(covers or ()), "covers_note": covers_note})
            full = np.zeros((*picture.shape[:2], 4), np.uint8)
            full[tower_m, :3] = (210, 210, 210)
            full[tower_m, 3] = 255
            return {
                "status": "ok",
                "accepted": True,
                "candidate_id": "mock_1",
                "full_rgba": full,
                "cover_mask": rocks_m | lantern_m,
                "draft_rgb": picture,
                "prepared": layer_rounds.connected_whole_plate(picture, picture, thing["cover_mask"], seam="off"),
                "facts": {"candidate_id": "mock_1"},
            }

        orig = layer_rounds.whole_thing
        layer_rounds.whole_thing = fake_whole_thing
        try:
            with tempfile.TemporaryDirectory() as td:
                # 1. Caller only names `rocks`: BOTH `lantern` and `rocks` are passed to whole_thing, and `lantern` is flagged unnamed!
                out, rep = layer_work.run(ls, rgb, "whole", "tower", covers=["rocks"], dest=td)
                self.assertEqual(seen_calls[-1]["covers"], ["lantern", "rocks"])
                self.assertIn("UNNAMED", seen_calls[-1]["covers_note"])
                self.assertEqual(rep["whole"]["covers"]["unnamed"], ["lantern"])
                self.assertEqual(rep["whole"]["covers"]["taking_off"], ["lantern", "rocks"])
                self.assertLessEqual(rep["rest"]["max"], 1)
                self.assertGreater(int((out.get("tower").alpha[lantern_m] > 127).sum()), 0)

                # 2. Caller leaves `lantern` on: ONLY `rocks` is taken off, and `lantern` region stays untouched!
                out2, rep2 = layer_work.run(ls, rgb, "whole", "tower", covers=["rocks"], leave_covers=["lantern"], dest=td)
                self.assertEqual(seen_calls[-1]["covers"], ["rocks"])
                self.assertEqual(rep2["whole"]["covers"]["left_on"], ["lantern"])
                self.assertEqual(int((out2.get("tower").alpha[lantern_m] > 127).sum()), 0)
                self.assertGreater(int((out2.get("tower").alpha[rocks_m & tower_m] > 127).sum()), 0)
                self.assertLessEqual(rep2["rest"]["max"], 1)
        finally:
            layer_rounds.whole_thing = orig

    def test_what_stays_on_gives_no_paint_to_the_target(self):
        import hidden_drafts
        import layer_matte

        def refine(jobs, **kwargs):
            for _picture, rows in jobs:
                for row in rows:
                    row["alpha"] = row["mask"]
            return [{} for _ in jobs]

        rgb, ls, tower, rocks, lantern = self._make_tower_scene()
        next(p for p in ls.tree["parts"] if p["name"] == "lantern")["parent"] = "tower"
        whole = (tower | lantern).astype(np.float32)
        for shown in (True, False):         # the emptied picture still shows the lantern, or something else in its place
            empty = np.where((tower & ~lantern)[..., None], np.uint8(210), rgb)
            if not shown:
                empty[lantern] = 90
            with (tempfile.TemporaryDirectory() as td,
                  patch.object(layer_rounds, "_run_segment_specs", lambda pic, specs, **k: {n: [whole] if n == "target" else [] for n in specs}),
                  patch.object(layer_matte, "refine", side_effect=refine)):
                state, _ = layer_rounds._save_whole_state(Path(td), rocks | lantern, [
                    {"id": "whole_1", "joined_rgb": empty, "edit_mask": (rocks | lantern).astype(np.uint8) * 255}])
                hidden_drafts.stand(Path(td), ls, "tower", rgb, [("rocks", rocks)])
                out, rep = layer_work.run(ls, rgb, "whole", "tower", covers=["rocks"], emptied=str(state), dest=td)
            self.assertEqual(rep["whole"]["covers"]["linked"], ["lantern"])
            self.assertIn("Stays on because it belongs to tower: lantern", layer_work.words(ls, out, rep))
            self.assertLessEqual(rep["rest"]["max"], 1)
            self.assertEqual((out.get("tower").alpha[lantern] > 127).any(), not shown)

    def test_a_cover_at_the_end_counts_when_nobody_names_one(self):
        _, ls, _, _, _ = self._make_tower_scene()
        post = np.zeros((ls.height, ls.width, 4), np.uint8)
        post[35:55, 110:130] = (0, 0, 0, 255)       # beside the tower's outline, touching it
        ls.add("post", post, z=5)
        ls.tree["parts"].append({"name": "post", "role": "object", "over": []})
        self.assertIn("post", layer_order.covers_over(ls, "tower")["to_remove"])
        info = layer_order.covers_over(ls, "tower", named={"rocks"})
        self.assertNotIn("post", info["to_remove"])
        self.assertEqual(info["touching"], ["post"])

    def test_leave_covers_plan_validation(self):
        with self.assertRaises(ValueError):
            layerwork_plan.validate({"do": "gaps", "layer": "tower", "leave_covers": ["lantern"]})
        with self.assertRaises(ValueError):
            layerwork_plan.validate({"do": "whole", "layer": "tower", "leave_covers": "lantern"})
        layerwork_plan.validate({"do": "whole", "layer": "tower", "leave_covers": ["lantern"]})


class OpenQuestions(unittest.TestCase):
    """What a run would decide by itself is a numbered question first."""

    def rows(self, **masks):
        return [{"name": n, "role": "scene" if n in ("sky", "wall") else "character" if n == "man" else "object", "mask": m} for n, m in masks.items()]

    def blank(self):
        return np.zeros((200, 300), bool)

    def room(self):
        """A window of four panes in a wall, the sky in it, and a shelf on the wall."""
        frame, sky, wall, shelf = (self.blank() for _ in range(4))
        frame[20:140, 30:150] = True
        for y in (30, 90):
            for x in (40, 95):
                sky[y:y+40, x:x+45] = True
        frame &= ~sky
        shelf[60:90, 200:260] = True
        wall[:] = True
        wall &= ~(frame | sky | shelf)
        return frame, sky, wall, shelf

    def tree(self, rows, *orders):
        return {"parts": [{"name": r["name"], "role": r["role"]} for r in rows], "questions": [],
                "orders": [dict(front=a, behind=b, by=by, sure=.97, at=at) for a, b, by, at in orders]}

    def test_two_things_in_front_of_each_other_by_turns_are_asked_about_and_an_answer_settles_it(self):
        man, bars = self.blank(), self.blank()
        man[20:180, 100:140] = True
        bars[90:110, 20:280] = True
        rows = self.rows(bars=bars & ~man, man=man)
        tree = self.tree(rows, ("man", "bars", "depth", [95, 85, 105, 115]), ("bars", "man", "outline", [135, 85, 145, 115]))
        asked = layer_order.ask_open(rows, tree)
        (q,), (u,) = asked["questions"], asked["unsure_orders"]
        self.assertEqual((q["number"], q["why"], set(q["about"])), (1, "order", {"man", "bars"}))
        self.assertIn("bars was found in front at 1 places, man at 1", q["ask"])
        self.assertEqual(layer_order.ask_open(rows, asked), asked)                      # not twice
        with tempfile.TemporaryDirectory() as d:
            sheet = layer_order.render_unsure_sheet(np.zeros((200, 300, 3), np.uint8), rows, asked["unsure_orders"], d)
            self.assertTrue((Path(d) / sheet["sheet"]).is_file())
        settled = {**tree, "orders": [*tree["orders"], {"front": "man", "behind": "bars", "by": "caller", "sure": 1.0}]}
        self.assertEqual(layer_order.ask_open(rows, settled)["questions"], [])
        self.assertEqual(layer_order.ask_open(rows, self.tree(rows, ("man", "bars", "depth", [95, 85, 105, 115])))["questions"], [])

    def test_a_window_with_only_the_outdoors_behind_it_is_asked_about_and_a_thing_seen_through_it_ends_that(self):
        frame, sky, wall, shelf = self.room()
        rows = self.rows(sky=sky, wall=wall, frame=frame, shelf=shelf)
        orders = [("frame", "sky", "depth", [40, 30, 85, 70]), ("shelf", "wall", "depth", [200, 60, 260, 90])]
        (q,) = layer_order.ask_open(rows, self.tree(rows, *orders))["questions"]
        self.assertEqual((q["why"], q["about"], q["number"]), ("frame", ["frame", "sky"], 1))
        tree = self.blank()
        tree[50:70, 50:70] = True
        rows = self.rows(sky=sky & ~tree, wall=wall, frame=frame, shelf=shelf, tree=tree)
        orders += [("tree", "sky", "depth", [50, 50, 70, 70]), ("frame", "tree", "depth", [50, 50, 70, 70])]
        self.assertEqual(layer_order.ask_open(rows, self.tree(rows, *orders))["questions"], [])

    @staticmethod
    def changed(rows, tree, answer):
        import layer_steps
        parts = [{**p, "parent": None, "over": [], "say": p["name"]} for p in tree["parts"]]
        full = {"schema": "artpipe.parttree/1", "width": 300, "height": 200, **tree, "parts": parts}
        out = layer_steps.apply_round_changes(full, [dict(r, word=r["name"], parent=None, depth=[.1, .2], score=1.) for r in rows], [answer], lambda n: n)
        return next(x for x in out if isinstance(x, list)), next(x for x in out if isinstance(x, dict))

    def test_an_answered_frame_is_closed_and_no_number_is_given_twice(self):
        frame, sky, wall, shelf = self.room()
        rows = self.rows(sky=sky, wall=wall, frame=frame, shelf=shelf)
        tree = self.tree(rows, ("frame", "sky", "depth", [40, 30, 85, 70]))
        tree["questions"] = [{"number": 1, "why": "one or two", "about": ["shelf"], "ask": "One or two?"}]
        asked = layer_order.ask_open(rows, tree)
        self.assertEqual([q["number"] for q in asked["questions"]], [1, 2])
        (u,) = asked["unsure_orders"]
        self.assertEqual(u["answer_if_room"], {"join": ["frame", "sky"], "role": "scene"})
        for answer in ({"set": "frame", "role": "scene"}, u["answer_if_room"], {"front": ["frame", "sky"]}):
            with self.subTest(answer=answer):
                got_rows, got = self.changed(rows, asked, answer)
                again = layer_order.ask_open(got_rows, got)
                self.assertEqual([q["why"] for q in again["questions"]], ["one or two"])
                self.assertFalse(again.get("unsure_orders"))

    def test_furniture_before_a_wall_at_the_edge_of_the_picture_frames_nothing(self):
        chair, wall, floor = self.blank(), self.blank(), self.blank()
        chair[20:180, 20:60] = chair[140:180, 20:200] = True               # an armchair seen from the side, the wall in its corner
        wall[:140] = True
        floor[140:] = True
        rows = self.rows(wall=wall & ~chair, chair=chair)
        rows.append({"name": "floor", "role": "scene", "mask": floor & ~chair})
        orders = [("chair", "wall", "depth", [20, 20, 60, 140]), ("chair", "floor", "depth", [20, 140, 200, 180])]
        self.assertEqual(layer_order.ask_open(rows, self.tree(rows, *orders))["questions"], [])
        frame, near, far, shelf = self.room()                               # through a rack one sees the wall, but the sky lies farther
        rows = self.rows(wall=near, rack=frame, shelf=shelf)
        rows.append({"name": "sky", "role": "scene", "mask": far})
        for r, d in zip(rows, (.3, .6, .5, .1)):
            r["depth"] = [d, d]
        self.assertEqual(layer_order.ask_open(rows, self.tree(rows, ("rack", "wall", "depth", [40, 30, 85, 70])))["questions"], [])

    def test_a_thing_before_the_sky_or_before_a_wall_is_no_frame(self):
        sky, wall, man = self.blank(), self.blank(), self.blank()
        man[60:200, 100:160] = True
        man[90:110, 120:140] = False                    # the sky shows through under the arm
        sky[:120] = True
        wall[120:] = True
        rows = self.rows(sky=sky & ~man, wall=wall & ~man, post=man)
        self.assertEqual(layer_order.ask_open(rows, self.tree(rows, ("post", "sky", "depth", [100, 60, 160, 120]),
                                                              ("post", "wall", "depth", [100, 120, 160, 200])))["questions"], [])


if __name__ == "__main__":
    unittest.main()
