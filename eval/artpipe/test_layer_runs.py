"""The pieces of one person or thing lie together in the stack (`layer_runs`), and the picture at rest stays what it is."""
from __future__ import annotations

import itertools
import json
import random
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import layer_build  # noqa: E402
import layer_order  # noqa: E402
import layer_cleanup  # noqa: E402
import layer_import  # noqa: E402
import layer_runs  # noqa: E402
import layer_tree  # noqa: E402
import layerset  # noqa: E402
import psd  # noqa: E402


def count(order, thing):
    return len(list(itertools.groupby(thing[n] for n in order)))


class RunsTests(unittest.TestCase):
    def test_never_more_runs_than_the_best_of_all_orders(self):
        rng = random.Random(4)
        for _ in range(150):
            names = [f"p{k}" for k in range(rng.randint(3, 7))]
            thing = {n: rng.choice("abc") for n in names}
            hidden = names[:]
            rng.shuffle(hidden)                 # some order exists that keeps all pairs
            pairs = [(hidden[j], hidden[i]) for i in range(len(names)) for j in range(i + 1, len(names)) if rng.random() < .4]
            got = layer_runs.together(names, thing, pairs)
            keeps = lambda o: all(o.index(f) > o.index(b) for f, b in pairs)  # noqa: E731
            best = min(count(o, thing) for o in itertools.permutations(names) if keeps(o))
            self.assertEqual(sorted(got), sorted(names))
            self.assertTrue(keeps(got))
            self.assertEqual(count(got, thing), best, (names, thing, pairs, got))

    def test_nothing_binds_then_the_given_order_stays_as_far_as_it_can(self):
        thing = {"far": "far", "leg": "man", "crate": "crate", "coat": "man"}
        self.assertEqual(layer_runs.together(["far", "leg", "crate", "coat"], thing, []), ["far", "leg", "coat", "crate"])

    def test_a_ring_of_pairs_ends_and_keeps_every_piece(self):
        got = layer_runs.together(["a", "b", "c"], {}, [("a", "b"), ("b", "c"), ("c", "a")])
        self.assertEqual(sorted(got), ["a", "b", "c"])

    def test_many_pieces_end_in_good_time(self):
        rng = random.Random(1)
        names = [f"p{k}" for k in range(240)]
        thing = {n: f"t{rng.randrange(30)}" for n in names}
        pairs = [(names[b], names[a]) for a, b in (sorted(rng.sample(range(240), 2)) for _ in range(900))]
        got = layer_runs.together(names, thing, pairs)
        at = {n: k for k, n in enumerate(got)}
        self.assertTrue(all(at[f] > at[b] for f, b in pairs) and len(at) == 240)
        self.assertLessEqual(count(got, thing), count(names, thing))

    def test_a_surface_holds_no_thing_and_a_person_without_pixels_does(self):
        rows = [{"name": "wall", "role": "scene"}, {"name": "clock", "parent": "wall"}, {"name": "hand", "parent": "arm"},
                {"name": "arm", "parent": "man"}, {"name": "x", "parent": "y"}, {"name": "y", "parent": "x"}]
        got = layer_runs.things(rows)
        self.assertEqual((got["clock"], got["hand"], got["arm"]), ("clock", "man", "man"))


class StackTests(unittest.TestCase):
    """Two men and a table: the hand of the first lies on the table, his legs stand behind it. Nothing touches the second."""

    def make(self, soft=1):
        h, w = 160, 260
        y, x = np.mgrid[:h, :w].astype(np.float32)

        def box(x0, y0, x1, y1):
            d = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
            return np.clip(d / soft + .5, 0, 1).astype(np.float32)
        parts = [("legs", "man_1", box(40, 80, 70, 150), 1), ("shoes_2", "man_2", box(200, 130, 230, 150), 2),
                 ("table", None, box(20, 95, 120, 125), 3), ("coat_2", "man_2", box(195, 40, 235, 100), 4),
                 ("coat", "man_1", box(35, 30, 75, 82), 5), ("hand", "man_1", box(72, 88, 90, 104), 6),
                 ("legs_2", "man_2", box(200, 98, 230, 132), 7)]
        pic = np.stack([90 + x * .3, 120 + y * .2, 150 - x * .1], -1)
        rows, taken = [], np.zeros((h, w), np.float32)
        for k, (name, _, m, _) in enumerate(parts):
            pic = pic * (1 - m[..., None]) + np.array([(k * 67) % 256, (k * 101 + 40) % 256, (k * 31 + 90) % 256]) * m[..., None]
            taken = np.maximum(taken, m)
        rows = [{"name": "ground", "role": "scene", "mask": 1 - taken, "score": 1., "order": 0, "id": "L1"}]
        rows += [{"name": n, "role": "element", "parent": p, "mask": m, "score": 1., "order": o, "id": f"L{o + 1}"} for n, p, m, o in parts]
        tree = {"schema": layer_tree.SCHEMA, "width": w, "height": h, "orders": [
            {"front": "table", "behind": "legs", "at": [40, 95, 70, 125]}, {"front": "hand", "behind": "table", "at": [72, 95, 90, 104]}],
            "parts": [{"name": "ground", "role": "scene", "id": "L1"},
                      *({"name": n, "role": "element", "id": f"L{o + 1}", **({"parent": p} if p else {})} for n, p, _, o in parts),
                      {"name": "man_1", "role": "element", "id": "L20"}, {"name": "man_2", "role": "element", "id": "L21"}]}
        return np.dstack([np.rint(pic).astype(np.uint8), np.full((h, w), 255, np.uint8)]), rows, tree

    def test_a_person_is_whole_or_split_only_by_what_lies_between(self):
        for soft in (1, 3, 10):
            rgba, rows, tree = self.make(soft)
            stack, report = layer_build.assemble(rgba, rows, tree=tree)
            names = [la.name for la in stack.ordered()]
            thing = layer_runs.things(stack.tree["parts"])
            lies = {t: [list(g) for k, g in itertools.groupby(names, key=thing.get) if k == t] for t in ("man_1", "man_2")}
            self.assertEqual([len(lies["man_1"]), len(lies["man_2"])], [2, 1], names)
            self.assertLess(names.index("legs"), names.index("table"))
            self.assertLess(names.index("table"), names.index("hand"))
            rest = layer_cleanup.rest_error(stack, rgba)
            self.assertEqual((rest["ok"], rest["over"]), (True, 0), soft)
            row = report["runs"][0]
            self.assertEqual((row["thing"], row["between"][0]["piece"], row["between"][0]["at"]), ("man_1", "table", [40, 95, 70, 125]))
            self.assertTrue(any("man_1 lies in 2 runs" in n and "table" in n for n in stack.tree["notes"]))

    def test_the_note_says_where_also_for_pairs_the_finder_did_not_decide(self):
        rgba, rows, tree = self.make()
        stack, report = layer_build.assemble(rgba, rows, tree=dict(tree, orders=[]))
        between = [b for row in report["runs"] for b in row["between"]]
        self.assertTrue(between)
        for b in between:
            x0, y0, x1, y1 = b["at"]
            self.assertTrue(36 <= x0 < x1 <= 94 and 84 <= y0 < y1 <= 129, b)

    def test_psd_and_ora_have_one_folder_for_each_run(self):
        rgba, rows, tree = self.make()
        stack, _ = layer_build.assemble(rgba, rows, tree=tree)
        want = {"legs": ("man_1 1",), "hand": ("man_1 2",), "coat_2": ("man_2",), "legs_2": ("man_2",), "table": (), "ground": ()}
        with tempfile.TemporaryDirectory() as tmp:
            back = layerset.load(stack.save(Path(tmp) / "set"))
            read = psd.read(back.export_psd(Path(tmp) / "x.psd"))
            got = {la["name"]: tuple(la["group"]) for la in read["layers"]}
            for name, path in want.items():
                self.assertEqual(got[name], path)
                self.assertEqual(tuple(layerset.ora_folders(back)[name]), path)
            self.assertLessEqual(int(np.abs(read["merged"][..., :3].astype(int) - rgba[..., :3]).max()), 1)
            self.assertTrue(back.export_ora(Path(tmp) / "ora").is_file())


class MendsTests(unittest.TestCase):
    """Regression tests for points 1..13; every test fails on 2c8a8f59f and passes after mending."""

    @staticmethod
    def _box(h, w, x0, y0, x1, y1):
        m = np.zeros((h, w), np.float32)
        m[y0:y1, x0:x1] = 1.0
        return m

    def test_01_caller_full_order_untouched_and_tree_orders_are_fixed(self):
        h, w = 80, 120
        m_a = self._box(h, w, 10, 10, 35, 35)
        m_b = self._box(h, w, 75, 10, 100, 35)
        m_c = self._box(h, w, 10, 48, 35, 72)
        rgba = np.full((h, w, 4), (120, 120, 120, 255), np.uint8)
        rgba[m_a > 0] = (200, 50, 50, 255)
        rgba[m_b > 0] = (50, 200, 50, 255)
        rgba[m_c > 0] = (50, 50, 200, 255)
        rows = [
            {"name": "ground", "role": "scene", "mask": (1 - np.maximum.reduce([m_a, m_b, m_c])), "score": 1., "order": 0, "id": "L1"},
            {"name": "a_leg", "role": "element", "parent": "man", "mask": m_a, "score": 1., "order": 1, "id": "L2"},
            {"name": "crate", "role": "element", "mask": m_b, "score": 1., "order": 2, "id": "L3"},
            {"name": "a_arm", "role": "element", "parent": "man", "mask": m_c, "score": 1., "order": 3, "id": "L4"},
        ]
        base_tree = {"schema": layer_tree.SCHEMA, "width": w, "height": h, "parts": [
            {"name": "ground", "role": "scene", "id": "L1"},
            {"name": "a_leg", "role": "element", "parent": "man", "id": "L2"},
            {"name": "crate", "role": "element", "id": "L3"},
            {"name": "a_arm", "role": "element", "parent": "man", "id": "L4"},
            {"name": "man", "role": "element", "id": "L5"},
        ]}
        # 1a: full caller order (no tree["orders"]) stays untouched and runs are still reported.
        _, rep = layer_build.assemble(rgba, rows, tree=base_tree)
        self.assertEqual(rep["order"], ["ground", "a_leg", "crate", "a_arm"])
        self.assertEqual(rep["runs"][0]["thing"], "man")
        # 1b: explicit tree["orders"] pairs stay fixed conditions for lay() even without pixel contact.
        tree_orders = {**base_tree, "orders": [{"front": "crate", "behind": "a_leg"}, {"front": "a_arm", "behind": "crate"}]}
        _, rep2 = layer_build.assemble(rgba, rows, tree=tree_orders)
        self.assertLess(rep2["order"].index("a_leg"), rep2["order"].index("crate"))
        self.assertLess(rep2["order"].index("crate"), rep2["order"].index("a_arm"))

    def test_02_fewest_runs_optimal_when_bad_split_unlocks_many_groups(self):
        names = ["x1", "x2", "y1", "y2", "u1", "u2", "v1", "v2", "a1", "a2", "f1", "g1", "h1", "i1", "j1"]
        thing = {
            "x1": "X", "x2": "X", "y1": "Y", "y2": "Y", "u1": "U", "u2": "U", "v1": "V", "v2": "V",
            "a1": "A", "a2": "A", "f1": "F", "g1": "G", "h1": "H", "i1": "I", "j1": "J",
        }
        pairs = [
            ("x2", "y1"), ("y2", "x1"), ("u2", "v1"), ("v2", "u1"),
            ("a2", "x2"), ("a2", "u2"),
            ("f1", "a1"), ("g1", "a1"), ("h1", "a1"), ("i1", "a1"), ("j1", "a1"),
        ]
        got = layer_runs.together(names, thing, pairs)
        self.assertTrue(all(got.index(f) > got.index(b) for f, b in pairs))
        self.assertEqual(count(got, thing), 12)
        self.assertEqual(len([list(g) for k, g in itertools.groupby(got, key=thing.get) if k == "A"]), 1)

    def test_03_role_part_figure_split_gets_numbered_folders_and_others_keep_folders(self):
        h, w = 100, 160
        m_body, m_legs, m_hand = self._box(h, w, 35, 20, 65, 55), self._box(h, w, 35, 55, 65, 95), self._box(h, w, 55, 58, 78, 72)
        m_fig = np.maximum.reduce([m_body, m_legs, m_hand])
        m_tbl = self._box(h, w, 15, 65, 95, 85)
        m_m2a, m_m2b = self._box(h, w, 120, 20, 145, 50), self._box(h, w, 120, 52, 145, 80)
        rgba = np.full((h, w, 4), (140, 140, 140, 255), np.uint8)
        for m, col in ((m_body, (160, 60, 50, 255)), (m_legs, (180, 70, 60, 255)), (m_tbl, (100, 140, 80, 255)),
                       (m_hand, (220, 180, 140, 255)), (m_m2a, (70, 90, 200, 255)), (m_m2b, (60, 80, 180, 255))):
            rgba[m > 0] = col
        rows = [
            {"name": "ground", "role": "scene", "mask": (1 - np.maximum.reduce([m_fig, m_tbl, m_m2a, m_m2b])), "score": 1.},
            {"name": "man_1", "role": "figure", "mask": m_fig, "score": 1.},
            {"name": "legs", "role": "part", "figure": "man_1", "parent": "man_1", "mask": m_legs, "score": 1.},
            {"name": "hand", "role": "part", "figure": "man_1", "parent": "man_1", "mask": m_hand, "score": 1.},
            {"name": "table", "role": "element", "mask": m_tbl, "score": 1.},
            {"name": "m2a", "role": "element", "parent": "man_2", "mask": m_m2a, "score": 1.},
            {"name": "m2b", "role": "element", "parent": "man_2", "mask": m_m2b, "score": 1.},
        ]
        tree = {
            "schema": layer_tree.SCHEMA, "width": w, "height": h,
            "orders": [{"front": "table", "behind": "legs", "at": [35, 65, 65, 85]},
                       {"front": "hand", "behind": "table", "at": [55, 65, 78, 72]}],
            "parts": [{"name": r["name"], "role": r["role"], **({"parent": r["parent"]} if r.get("parent") else {})} for r in rows]
                     + [{"name": "man_2", "role": "element"}],
        }
        stack, _ = layer_build.assemble(rgba, rows, tree=tree)
        want = {"man_1": ("man_1 1",), "legs": ("man_1 1",), "hand": ("man_1 2",),
                "m2a": ("man_2",), "m2b": ("man_2",), "table": (), "ground": ()}
        self.assertEqual(stack.folders(), want)
        with tempfile.TemporaryDirectory() as tmp:
            read = psd.read(stack.export_psd(Path(tmp) / "p.psd"))
            self.assertEqual({la["name"]: tuple(la["group"]) for la in read["layers"]}, want)

    def test_04_split_folder_names_never_collide_with_existing_thing_name(self):
        ls = layerset.LayerSet(32, 32)
        px = np.zeros((32, 32, 4), np.uint8)
        px[4:12, 4:12] = (200, 60, 60, 255)
        for idx, nm in enumerate(("man_leg", "man_foot", "man1_a", "man1_b", "table", "man_hand")):
            ls.add(nm, px.copy(), z=float(idx))
        ls.tree = {"schema": layer_tree.SCHEMA, "width": 32, "height": 32, "parts": [
            {"name": "man_leg", "parent": "man"}, {"name": "man_foot", "parent": "man"},
            {"name": "man1_a", "parent": "man 1"}, {"name": "man1_b", "parent": "man 1"},
            {"name": "table"}, {"name": "man_hand", "parent": "man"},
        ]}
        got = ls.folders()
        self.assertEqual(got["man_leg"], got["man_foot"])
        self.assertEqual(got["man1_a"], ("man 1",))
        self.assertNotEqual(got["man_leg"], got["man1_a"])
        with tempfile.TemporaryDirectory() as tmp:
            ora = ls.export_ora(Path(tmp) / "ora")
            with zipfile.ZipFile(ora) as z:
                root = ET.fromstring(z.read("stack.xml")).find("stack")
                by_folder = {st.get("name"): {c.get("name") for c in st} for st in root.findall("stack")}
            self.assertEqual(by_folder["man 1"], {"man1_a", "man1_b"})

    def test_05_layer_import_compare_checks_exported_run_folders(self):
        rgba, rows, tree = StackTests().make()
        stack, _ = layer_build.assemble(rgba, rows, tree=tree)
        with tempfile.TemporaryDirectory() as tmp:
            read = psd.read(stack.export_psd(Path(tmp) / "x.psd"))
            tree_in = {
                "width": read["width"], "height": read["height"],
                "leaves": [{"name": la["name"], "group": tuple(la["group"]),
                            "x": la["bounds"][1], "y": la["bounds"][0],
                            "mode": "normal", "opacity": la["opacity"], "visible": la["visible"]}
                           for la in read["layers"]],
            }
            cmp = layer_import.compare("gimp", stack, tree_in, read["merged"], offsets=True)
            self.assertEqual(cmp["group_changes"], [])

    def test_06_parent_ring_gets_one_canonical_name_for_all_members(self):
        hug = [
            {"name": "man_a", "role": "figure", "parent": "man_b"},
            {"name": "man_b", "role": "figure", "parent": "man_a"},
            {"name": "arm_a", "role": "element", "parent": "man_a"},
            {"name": "arm_b", "role": "element", "parent": "man_b"},
        ]
        got = layer_runs.things(hug)
        self.assertEqual(set(got.values()), {"man_a"})
        cyc3 = [{"name": "a", "parent": "b"}, {"name": "b", "parent": "c"}, {"name": "c", "parent": "a"}]
        self.assertEqual(set(layer_runs.things(cyc3).values()), {"a"})

    def test_07_back_to_front_keeps_tree_parent_when_rows_omit_parent(self):
        h, w = 64, 96
        m_a, m_b, m_c = self._box(h, w, 5, 5, 25, 25) > 0, self._box(h, w, 50, 5, 70, 25) > 0, self._box(h, w, 5, 35, 25, 55) > 0
        depth = np.full((h, w), 0.5, np.float32)
        depth[m_a], depth[m_c] = 0.2, 0.8
        rows = [{"name": "a_leg", "role": "element", "mask": m_a},
                {"name": "crate", "role": "element", "mask": m_b},
                {"name": "a_arm", "role": "element", "mask": m_c}]
        tree = {"parts": [{"name": "a_leg", "parent": "man"}, {"name": "crate"}, {"name": "a_arm", "parent": "man"}]}
        got = [r["name"] for r in layer_order._back_to_front(rows, [], depth, tree)]
        self.assertEqual(abs(got.index("a_leg") - got.index("a_arm")), 1, got)

    def test_08_300_pieces_with_3000_contacts_under_one_second(self):
        rng = random.Random(7)
        names = [f"p{k:03d}" for k in range(300)]
        thing = {n: f"t{k % 40}" for k, n in enumerate(names)}
        hidden = names[:]
        rng.shuffle(hidden)
        pairs = set()
        while len(pairs) < 3000:
            i, j = sorted(rng.sample(range(300), 2))
            pairs.add((hidden[j], hidden[i]))
        pair_list = list(pairs)
        t0 = time.perf_counter()
        got = layer_runs.together(names, thing, pair_list)
        dt = time.perf_counter() - t0
        at = {n: k for k, n in enumerate(got)}
        self.assertEqual(len(at), 300)
        self.assertTrue(all(at[f] > at[b] for f, b in pair_list))
        self.assertLess(dt, 1.0, f"took {dt:.3f}s")

    def test_09_row_order_invariance_on_equal_depth_and_empty_mask_no_crash(self):
        h, w = 64, 96
        m_a, m_b, m_c = self._box(h, w, 5, 5, 25, 25), self._box(h, w, 50, 5, 70, 25), self._box(h, w, 5, 35, 25, 55)
        rgba = np.full((h, w, 4), (120, 120, 120, 255), np.uint8)
        depth = np.full((h, w), 0.5, np.float32)
        bg = {"name": "ground", "role": "scene", "mask": 1 - np.maximum.reduce([m_a, m_b, m_c]), "score": 1.}
        ra = {"name": "a_leg", "role": "element", "parent": "man", "mask": m_a, "score": 1.}
        rb = {"name": "crate", "role": "element", "mask": m_b, "score": 1.}
        rc = {"name": "a_arm", "role": "element", "parent": "man", "mask": m_c, "score": 1.}
        parts = [{"name": "a_leg", "parent": "man"}, {"name": "crate"}, {"name": "a_arm", "parent": "man"}]
        _, rep1 = layer_build.assemble(rgba, [bg, ra, rb, rc], depth=depth, tree={"schema": layer_tree.SCHEMA, "width": w, "height": h, "parts": parts})
        _, rep2 = layer_build.assemble(rgba, [bg, rc, rb, ra], depth=depth, tree={"schema": layer_tree.SCHEMA, "width": w, "height": h, "parts": list(reversed(parts))})
        self.assertEqual(rep1["order"], rep2["order"])
        # Empty mask in layer_order.resolve must not crash.
        empty = np.zeros((h, w), bool)
        o_rows, _ = layer_order.resolve(rgba[..., :3], [
            {"name": "a", "role": "element", "mask": m_a > 0, "depth": [0.5, 0.5], "box": [5, 5, 25, 25]},
            {"name": "blank", "role": "element", "mask": empty, "depth": [0.0, 0.0], "box": [0, 0, 0, 0]},
        ], {"parts": []}, depth)
        self.assertEqual({r["name"] for r in o_rows}, {"a", "blank"})

    def test_10_lay_only_binds_real_contact_not_one_pixel_gap(self):
        h, w = 80, 160
        m_legs = self._box(h, w, 20, 20, 50, 60)      # x=20..49
        m_gap = self._box(h, w, 51, 20, 100, 60)      # x=51..99 (1px empty gap at x=50)
        m_hand_gap = self._box(h, w, 101, 20, 130, 60)
        m_abut = self._box(h, w, 50, 20, 100, 60)     # x=50..99 (directly abutting at x=49|50)
        m_hand_abut = self._box(h, w, 100, 20, 130, 60)

        def run_case(mt, mh):
            ls = layerset.LayerSet(w, h, tree={"schema": layer_tree.SCHEMA, "width": w, "height": h, "orders": [], "parts": [
                {"name": "legs", "parent": "man"}, {"name": "table"}, {"name": "hand", "parent": "man"},
            ]})
            for z, (nm, m) in enumerate((("legs", m_legs), ("table", mt), ("hand", mh))):
                arr = np.zeros((h, w, 4), np.uint8)
                arr[m > 0] = (180, 90, 70, 255)
                ls.add(nm, arr, z=float(z))
            found = layer_runs.lay(ls)
            return [la.name for la in ls.ordered()], found

        order_gap, found_gap = run_case(m_gap, m_hand_gap)
        self.assertEqual(found_gap, [])
        self.assertEqual(abs(order_gap.index("legs") - order_gap.index("hand")), 1, order_gap)

        order_abut, found_abut = run_case(m_abut, m_hand_abut)
        self.assertEqual(order_abut, ["legs", "table", "hand"])
        self.assertEqual(len(found_abut), 1)

    def test_11_interlocking_persons_note_names_other_person_and_place(self):
        thing = {"body_a": "A", "arm_a": "A", "body_b": "B", "arm_b": "B"}
        pairs = [("arm_a", "body_b"), ("arm_b", "body_a")]
        places = {("arm_b", "body_a"): [10, 20, 30, 40], ("arm_a", "body_b"): [40, 20, 60, 40]}
        got = layer_runs.together(["body_a", "body_b", "arm_a", "arm_b"], thing, pairs)
        found = layer_runs.runs(got, thing, pairs, places)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["between"])
        self.assertEqual(found[0]["between"][0]["piece"], "B")
        self.assertEqual(found[0]["between"][0]["at"], [10, 20, 30, 40])
        note = layer_runs.notes(found)[0]
        self.assertIn("B", note)
        self.assertIn("[10, 20, 30, 40]", note)
        self.assertNotIn("given order", note)

    def test_12_nested_sub_things_stay_together_inside_flat_run_folder(self):
        ls = layerset.LayerSet(64, 64)
        px = np.zeros((64, 64, 4), np.uint8)
        for z, (nm, x0) in enumerate((("coin", 2), ("man_coat", 16), ("box_lid", 30), ("bag", 44))):
            arr = px.copy()
            arr[10:20, x0:x0 + 8] = (150, 120, 90, 255)
            ls.add(nm, arr, z=float(z))
        ls.tree = {"schema": layer_tree.SCHEMA, "width": 64, "height": 64, "orders": [], "parts": [
            {"name": "man", "role": "figure"},
            {"name": "man_coat", "parent": "man"},
            {"name": "bag", "parent": "man"},
            {"name": "box", "parent": "bag"},
            {"name": "coin", "parent": "box"},
            {"name": "box_lid", "parent": "box"},
        ]}
        layer_runs.lay(ls)
        names = [la.name for la in ls.ordered()]
        self.assertEqual(abs(names.index("coin") - names.index("box_lid")), 1, names)
        self.assertEqual(set(ls.folders().values()), {("man",)})

    def test_13_parts_json_uses_same_run_folders_as_psd_and_ora_and_resolved_keeps_caller_order(self):
        rgba, rows, tree = StackTests().make()
        stack, _ = layer_build.assemble(rgba, rows, tree=tree)
        with tempfile.TemporaryDirectory() as tmp:
            parts_path = stack.export_parts(Path(tmp) / "parts")
            doc = json.loads(parts_path.read_text(encoding="utf-8"))
            got = {p["name"]: tuple(p["group"]) for p in doc["parts"]}
            self.assertEqual(got, stack.folders())
        # Resolved part-builder rows keep caller order without layer_runs.lay.
        h, w = 32, 64
        m1, m2, m3 = self._box(h, w, 2, 2, 12, 12), self._box(h, w, 24, 2, 34, 12), self._box(h, w, 46, 2, 56, 12)
        src = np.full((h, w, 4), (100, 100, 100, 255), np.uint8)
        r_rows = [
            {"name": "ground", "role": "scene", "rgba": src.copy(), "order": 0},
            {"name": "m_a", "role": "element", "parent": "man", "rgba": np.where(m1[..., None] > 0, src, 0).astype(np.uint8), "order": 1},
            {"name": "crate", "role": "element", "rgba": np.where(m2[..., None] > 0, src, 0).astype(np.uint8), "order": 2},
            {"name": "m_b", "role": "element", "parent": "man", "rgba": np.where(m3[..., None] > 0, src, 0).astype(np.uint8), "order": 3},
        ]
        _, r_rep = layer_build.assemble(src, r_rows, tree={"schema": layer_tree.SCHEMA, "width": w, "height": h, "parts": [
            {"name": "m_a", "parent": "man"}, {"name": "crate"}, {"name": "m_b", "parent": "man"},
        ]})
        self.assertEqual(r_rep["order"], ["ground", "m_a", "crate", "m_b"])


if __name__ == "__main__":
    unittest.main()
