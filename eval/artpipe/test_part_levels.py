"""Unit tests for part_trees, part_joints and part_levels on drawn figures; no model."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
import part_joints  # noqa: E402
import part_levels  # noqa: E402
import part_split  # noqa: E402
import part_trees  # noqa: E402


def box(x0, y0, x1, y1, shape=(300, 200)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


ARM, UPPER, FORE, HAND = box(100, 60, 130, 240), box(100, 60, 130, 130), box(100, 130, 130, 200), box(100, 200, 130, 240)
TRUNK = box(40, 40, 100, 280)


def picture(line=True):
    rgb = np.full((300, 200, 3), 128, np.uint8)
    rgb[TRUNK] = (40, 60, 160)
    rgb[ARM] = (200, 160, 120)
    if line:
        rgb[129:132, 100:130] = rgb[199:202, 100:130] = (20, 20, 20)
    return rgb


class Trees(unittest.TestCase):
    def test_every_tree_is_closed_and_ordered(self):
        for body in part_trees.TREES:
            for depth in part_trees.DEPTHS:
                seen = {"body"}
                for r in part_trees.tree(body, depth):
                    self.assertIn(r["parent"], seen, (body, depth, r["name"]))
                    self.assertTrue(r["whole"] is None or r["whole"] in seen, (body, r["name"]))
                    seen.add(r["name"])

    def test_trim_keeps_what_the_part_hangs_from(self):
        names = {r["name"] for r in part_trees.tree("person", "joints", ["hand"])}
        self.assertEqual(names, {"arm", "upper_arm", "forearm", "hand"})
        with self.assertRaisesRegex(ValueError, "not in the person tree at depth limbs"):
            part_trees.tree("person", "limbs", ["hand"])


class Step(unittest.TestCase):
    def test_body_and_detail_are_checked(self):
        base = {"input": "a.png", "mask": "m.png"}
        part_split.check_step({**base, "body": "person", "detail": "fine", "parts": ["hand"]})
        part_split.check_step({**base, "body": "quadruped", "phrases": {"crown": "leaf crown"}})
        for bad, why in (({"detail": "fine"}, "mask needs parts"), ({"parts": ["head"], "detail": "fine"}, "detail needs body"),
                         ({"body": "person", "parts": ["hand"]}, "at depth limbs"), ({"body": "ghost"}, "body must be one of"),
                         ({"body": "person", "phrases": {"claws": "claw"}}, "phrases names"),
                         ({"body": "person", "parents": {"hand": None}}, "cannot be set with body")):
            with self.assertRaisesRegex(ValueError, why):
                part_split.check_step({**base, **bad})


class Joints(unittest.TestCase):
    def setUp(self):
        self.rgb = picture()
        self.edge, self.way = part_joints.edges(self.rgb, 3), part_joints.along(ARM, (101, 62))

    def end(self, finds, joint=(), edge=None):
        return part_joints.cut_end(ARM, self.way, self.edge if edge is None else edge, finds, list(joint), [], 3)

    def test_hand_needs_two_signs(self):
        mask, facts = self.end([(HAND, 0.8)])
        self.assertEqual((facts["status"], facts["signs"]), ("found", ["finder", "line"]))
        self.assertGreater((mask & HAND).sum() / (mask | HAND).sum(), 0.95)
        plain = part_joints.edges(picture(line=False), 3)
        mask, facts = self.end([(HAND, 0.8)], edge=plain)
        self.assertEqual((mask, facts["status"]), (None, "unsure"))
        self.assertEqual(self.end([(HAND, 0.8)], [(115, 200, 0.5)], plain)[1]["signs"], ["finder", "point"])

    def test_hand_reasons(self):
        self.assertEqual(self.end([])[1]["status"], "not_found")
        self.assertEqual(self.end([(HAND, 0.3)])[1]["status"], "unsure")
        self.assertEqual(self.end([(ARM, 0.9)])[1]["status"], "joined")
        self.assertEqual(self.end([(UPPER, 0.9)])[1]["why"], "it is not at the free end")
        self.assertIn("2 finds", self.end([(HAND, 0.9), (box(100, 150, 130, 180), 0.8)])[1]["why"])

    def middle(self, uppers, joint):
        return part_joints.cut_middle(self.rgb, ARM, HAND, self.way, self.edge, uppers, [], joint, 3)

    def test_elbow_from_point_and_line_without_a_find(self):
        mask, facts = self.middle([], [(115, 133, 0.6)])
        self.assertEqual((facts["status"], facts["signs"]), ("found", ["point", "line"]))
        self.assertGreater((mask & (FORE | HAND)).sum() / (mask | FORE | HAND).sum(), 0.95)

    def test_no_scrap_is_cut_off_at_the_root(self):
        rgb = picture(line=False)
        rgb[74:77, 100:130] = (20, 20, 20)
        mask, facts = part_joints.cut_middle(rgb, ARM, HAND, self.way, part_joints.edges(rgb, 3), [(box(100, 60, 130, 75), 0.8)], [], [(115, 75, 0.6)], 3)
        self.assertEqual((mask, facts["status"], facts["why"]), (None, "unsure", "one half would be only a scrap"))

    def test_elbow_find_away_from_the_joint_is_refused(self):
        mask, facts = self.middle([(UPPER, 0.8)], [(115, 170, 0.35)])
        self.assertEqual((mask, facts["status"], facts["why"]), (None, "unsure", "the finder's border is away from the joint"))

    def test_same_pixels_two_names(self):
        a = {"name": "ear", "mask": HAND, "score": 0.65}
        self.assertEqual(set(part_joints.one_name([a, {**a, "name": "horn", "score": 0.63}])), {0, 1})
        self.assertEqual(set(part_joints.one_name([a, {**a, "name": "horn", "score": 0.9}])), {0})


class Fingers(unittest.TestCase):
    def hand(self, line):
        """A palm with four fingers that touch; the fingers are 16 px wide."""
        shape = (160, 120)
        rgb = np.full((*shape, 3), 128, np.uint8)
        hand = box(20, 90, 84, 150, shape) | box(20, 20, 84, 90, shape)
        rgb[hand] = (210, 170, 140)
        points = {"hand_wrist": (52, 148, 0.9)}
        for i, f in enumerate(("index", "middle", "ring", "pinky")):
            x = 28 + 16 * i
            if line and i:
                rgb[20:90, x - 9:x - 7] = (60, 30, 20)
            points.update({f"{f}_{j}": (x, y, 0.8) for j, y in enumerate((92, 70, 48, 26), 1)})
        return rgb, hand, points

    def test_touching_fingers_need_a_line_between_them(self):
        got, refused = part_joints.fingers_by_points(*self.hand(True), 2)
        self.assertEqual([f for f, _, _ in got], ["index", "middle", "ring", "pinky"])
        ring = got[2][1]
        self.assertGreater(ring[25:85, 54:66].mean(), 0.95)
        self.assertLess(ring[:, :50].sum() + ring[:, 71:].sum() + ring[110:].sum(), 20)
        got, refused = part_joints.fingers_by_points(*self.hand(False), 2)
        self.assertEqual((got, refused["ring"]), ([], "no line between it and the next finger"))


class FirstFinds(unittest.TestCase):
    def test_weak_and_surplus_limbs_go_and_a_hand_joins_its_arm(self):
        row = lambda name, m, s, **k: {"key": f"p.{name}", "mask": m.astype(np.float32), "score": s, "instance_score": s, **k}
        leg = box(90, 190, 140, 290)                              # its mask swallowed the hand
        rows = [row("arm", UPPER | FORE, 0.8), row("arm", box(10, 60, 30, 200), 0.7), row("arm", box(60, 60, 80, 90), 0.5),
                row("leg", leg, 0.6), row("leg", box(0, 200, 20, 290), 0.2), row("hand", HAND, 0.7)]
        doubts = [[]]
        got = part_levels._limbs([{}], [(rows, {})], [part_trees.tree("person", "joints")], doubts, [{}])[0][0]
        self.assertEqual([r["key"] for r in got], ["p.arm", "p.arm", "p.leg"])
        self.assertTrue(((got[0]["mask"] > 0.5) == ARM).all())
        self.assertFalse((got[2]["mask"][HAND] > 0.5).any())
        self.assertEqual([(d["name"], d["find"]) for d in doubts[0]], [("arm", 0.5), ("leg", 0.2)])

    def test_one_weak_sign_on_a_person_needs_a_joint(self):
        for points, n in (({}, 0), ({"l_elbow": (115, 130, 0.35)}, 0), ({"l_elbow": (115, 130, 0.6)}, 1)):
            rows = [{"key": "p.arm", "mask": ARM.astype(np.float32), "score": 0.42, "instance_score": 0.42, "signs": ["sam3"]}]
            got = part_levels._limbs([{"body": "person"}], [(rows, {})], [part_trees.tree("person")], [[]], [points])
            self.assertEqual(len(got[0][0]), n)

    def test_the_second_of_two_standing_legs_needs_less(self):
        row = lambda name, m, s: {"key": f"p.{name}", "mask": m.astype(np.float32), "score": s, "instance_score": s, "signs": ["sam3"]}
        head, near = row("head", box(80, 10, 120, 50), 0.9), row("leg", box(40, 190, 80, 290), 0.7)
        for other, n in ((box(110, 185, 150, 288), 2), (box(110, 185, 150, 240), 1), (box(110, 260, 130, 290), 1)):
            got = part_levels._limbs([{"body": "person"}], [([head, near, row("leg", other, 0.42)], {})], [part_trees.tree("person")], [[]], [{}])[0][0]
            self.assertEqual(sum(r["key"] == "p.leg" for r in got), n)

    def test_a_hand_that_arm_and_leg_both_hold_is_the_arms(self):
        row = lambda name, m, s: {"key": f"p.{name}", "mask": m.astype(np.float32), "score": s, "instance_score": s}
        rows = [row("arm", ARM, 0.8), row("leg", box(90, 190, 140, 290), 0.6), row("hand", HAND, 0.7)]
        got = part_levels._limbs([{}], [(rows, {})], [part_trees.tree("person", "joints")], [[]], [{}])[0][0]
        self.assertTrue(((got[0]["mask"] > 0.5) == ARM).all())
        self.assertFalse((got[1]["mask"][HAND] > 0.5).any())

    def test_a_paw_between_two_legs_is_not_given_to_either(self):
        row = lambda name, m, s: {"key": f"p.{name}", "mask": m.astype(np.float32), "score": s, "instance_score": s}
        rows = [row("foreleg", box(20, 50, 40, 100), 0.8), row("hindleg", box(60, 50, 80, 100), 0.8), row("forepaw", box(38, 98, 62, 120), 0.9)]
        got = part_levels._limbs([{}], [(rows, {})], [part_trees.tree("quadruped", "joints")], [[]], [{}])[0][0]
        self.assertEqual([int((r["mask"] > 0.5).sum()) for r in got], [1000, 1000])

    def test_a_weak_limb_stays_when_a_second_finder_saw_it(self):
        rows = [{"key": "p.leg", "mask": ARM.astype(np.float32), "score": 0.2, "instance_score": 0.2, "signs": ["sam3", "body_parser"]}]
        self.assertEqual(len(part_levels._limbs([{}], [(rows, {})], [part_trees.tree("person")], [[]], [{}])[0][0]), 1)


class Levels(unittest.TestCase):
    def run_it(self, finds, points, detail="joints", missing=None):
        level = [{"key": "p.arm", "name": "arm", "mask": ARM, "score": 0.9}]
        body = {"name": "man_body", "role": "body", "mask": TRUNK, "parent": None, "joint": None, "stratum": None}
        rows = [body] + [{**r, "role": "part", "parent": "man_body", "stratum": None,
                          "joint": {"x": 101.0, "y": 62.0, "contact_px": 9, "from": "contact"}} for r in level]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            Image.fromarray(picture()).save(path)
            job = {"image": path, "elements": [{"name": "man", "mask": TRUNK | ARM, "role": "figure"}], "element": "man",
                   "body": "person", "detail": detail, "parts": ["arm", "hand"] if detail != "limbs" else ["arm"]}

            def find(asks, folder):
                return [([{"key": f"p.{n}", "mask": m, "score": s, "instance_score": s} for n, m, s in finds if n in a["parts"]],
                         {"finders": {"missing": missing}} if missing else {}) for a in asks]
            with mock.patch.object(part_split, "whole_many", return_value=[(rows, {})]):
                return part_levels.split_figures([job], out_root=tmp, find=find, pose=lambda *a: points)[0]

    def test_arm_becomes_three_pieces_that_fill_it(self):
        points = {"l_shoulder": (105, 65, 0.9), "l_elbow": (115, 131, 0.8), "l_wrist": (115, 199, 0.8)}
        rows, report = self.run_it([("hand", HAND, 0.8)], points)
        by = {r["name"]: r for r in rows}
        self.assertEqual({n: r["parent"] for n, r in by.items()},
                         {"man_body": None, "upper_arm_l": "man_body", "forearm_l": "upper_arm_l", "hand_l": "forearm_l"})
        self.assertTrue((sum(r["mask"].astype(int) for r in rows) == (TRUNK | ARM)).all())
        self.assertEqual(by["upper_arm_l"]["moves"], ["forearm_l", "hand_l"])
        self.assertAlmostEqual(by["hand_l"]["joint"]["x"], 114.5, delta=2)
        self.assertAlmostEqual(by["hand_l"]["joint"]["y"], 200, delta=3)
        self.assertGreater(by["hand_l"]["joint"]["under_px"], 12)
        self.assertEqual(report["points"]["l_elbow"], [115, 131, 0.8])

    def test_a_helper_that_fails_on_the_second_look_is_in_the_report(self):
        _, report = self.run_it([("hand", HAND, 0.8)], {}, missing={"sapiens": "out of memory"})
        self.assertEqual(report["finders"]["missing"], {"sapiens": "out of memory"})

    def test_doubt_leaves_the_limb_whole_and_says_so(self):
        rows, report = self.run_it([("hand", HAND, 0.3)], {})
        self.assertEqual([r["name"] for r in rows], ["man_body", "arm"])
        self.assertTrue((rows[1]["mask"] == ARM).all())
        said = {p["name"]: p for p in report["parts"]}
        self.assertEqual((said["hand"]["status"], said["hand"]["in"]), ("unsure", "arm"))
        self.assertEqual(said["forearm"]["status"], "joined")


if __name__ == "__main__":
    unittest.main()
