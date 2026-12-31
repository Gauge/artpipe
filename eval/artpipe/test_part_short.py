"""A leg cut at the boot gets its trousers; under a skirt it stays short; what is unclear is told with its place."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import part_short

BLUE, GREY, RED = (40, 60, 150), (120, 120, 120), (170, 40, 40)
POINTS = {f"{s}_{n}": (x, y, 0.9) for s, x in (("l", 230), ("r", 170)) for n, y in (("hip", 170), ("knee", 260), ("ankle", 340))}


def block(y0, y1, x0, x1):
    m = np.zeros((400, 400), bool)
    m[y0:y1, x0:x1] = True
    return m


BOOTS = block(280, 360, 155, 185), block(280, 360, 215, 245)
THIGHS = block(180, 280, 150, 190) | block(180, 280, 210, 250) | block(160, 200, 150, 250)
SKIRT = block(160, 280, 130, 270)


def figure(lower):
    rgb = np.full((400, 400, 3), 230, np.uint8)
    trunk = block(60, 160, 150, 250)
    rgb[trunk], rgb[lower] = RED, BLUE
    for m in BOOTS:
        rgb[m] = GREY
    joint = {"x": 0.0, "y": 0.0}
    rows = [{"name": "figure_body", "mask": trunk | lower, "parent": None, "moves": ["leg_1", "leg_2"], "joint": None}]
    rows += [{"name": f"leg_{i}", "part": "leg", "mask": m, "parent": "figure_body", "moves": [], "joint": joint} for i, m in enumerate(BOOTS, 1)]
    return rgb, rows


def mend(lower, found):
    rgb, rows = figure(lower)
    limbs = part_short.short(rows, POINTS)
    return limbs, *part_short.repair(rgb, rows, found, limbs)


class ShortTests(unittest.TestCase):
    def test_boots_get_their_trousers_and_turn_at_the_hip(self):
        limbs, rows, facts, said = mend(THIGHS, {"trousers": [(0.9, THIGHS)]})
        self.assertEqual((sorted(f["row"] for f in limbs), said), (["leg_1", "leg_2"], []))
        self.assertEqual(facts, {"leg_1": "completed", "leg_2": "completed"})
        row = {r["name"]: r for r in rows}
        self.assertTrue(row["leg_1"]["mask"][210:350, 160:180].all() and row["leg_2"]["mask"][210:350, 220:240].all())
        self.assertFalse(row["leg_1"]["mask"][:, 205:].any())
        self.assertLess(row["leg_1"]["joint"]["y"], 200)
        self.assertEqual(int(sum(r["mask"].astype(int) for r in rows).max()), 1)
        self.assertEqual(sum(int(r["mask"].sum()) for r in rows), int((figure(THIGHS)[1][0]["mask"] | BOOTS[0] | BOOTS[1]).sum()))

    def test_under_a_skirt_the_leg_stays_short_and_nothing_is_said(self):
        _, rows, facts, said = mend(SKIRT, {"skirt": [(0.9, SKIRT)], "trousers": [(0.6, SKIRT)]})
        self.assertEqual((facts, said), ({"leg_1": "skirt", "leg_2": "skirt"}, []))
        self.assertTrue((rows[1]["mask"] == BOOTS[0]).all())

    def test_what_no_garment_explains_is_told_with_limb_and_place(self):
        _, rows, facts, said = mend(THIGHS, {})
        self.assertEqual((facts, len(said)), ({}, 2))
        self.assertIn("leg: the right one (leg_1)", said[1])
        self.assertIn("between hip and knee", said[0])
        self.assertTrue((rows[1]["mask"] == BOOTS[0]).all())

    def test_trousers_that_do_not_reach_the_leg_are_told(self):
        cloth = THIGHS & ~block(262, 280, 0, 400)
        _, _, facts, said = mend(THIGHS, {"trousers": [(0.9, cloth)]})
        self.assertEqual(facts, {})
        self.assertIn("not joined to its trousers", said[0])

    def test_a_leg_behind_a_held_thing_is_explained_and_crossed_thighs_part_at_one_hip(self):
        rgb, rows = figure(THIGHS)
        clock = block(165, 280, 140, 260)
        rows[0]["mask"] = rows[0]["mask"] & ~clock
        rows.append({"name": "held", "mask": clock, "parent": "leg_1", "moves": [], "joint": None})
        _, facts, said = part_short.repair(rgb, rows, {}, part_short.short(rows, POINTS))
        self.assertEqual((facts, said), ({"leg_1": "held", "leg_2": "held"}, []))
        a, b = part_short._uncrossed([[(0, 0), (10, 10), (10, 20)], [(10, 0), (0, 10), (0, 20)]])
        self.assertEqual((tuple(a[0]), tuple(b[0]), a[1]), ((5, 0), (5, 0), (10, 10)))

    def test_an_arm_in_no_part_is_made_from_its_sleeve_or_its_hand_stays_with_the_body(self):
        sleeve, hand = block(100, 200, 250, 280), block(200, 220, 252, 278)
        def rows():
            near, other = block(100, 200, 120, 150), block(200, 220, 122, 148)
            return [{"name": n, "part": k, "mask": m, "parent": p, "moves": [], "joint": {"x": 0, "y": 0}} for n, k, m, p in
                    (("figure_body", None, block(80, 260, 150, 250) | sleeve, None), ("arm_1", "arm", near, "figure_body"),
                     ("hand_1", "hand", other, "arm_1"), ("hand_2", "hand", hand, "arm_1"))]
        points = {f"{s}_{n}": (x, y, 0.8) for s, x in (("l", 265), ("r", 135)) for n, y in (("shoulder", 105), ("elbow", 150), ("wrist", 198))}
        lost = part_short.absent(rows(), points)
        self.assertEqual([m["side"] for m in lost], ["l"])
        out, facts, said = part_short.restore(rows(), {"sleeve": [(0.7, sleeve)]}, lost, points)
        row = {r["name"]: r for r in out}
        self.assertEqual((facts, said, row["hand_2"]["parent"], row["hand_1"]["parent"]), ({"arm_2": "made from its sleeve"}, [], "arm_2", "arm_1"))
        self.assertTrue((row["arm_2"]["mask"] == sleeve).all() and not (row["figure_body"]["mask"] & sleeve).any())
        self.assertEqual((row["arm_1"]["moves"], row["arm_2"]["moves"]), (["hand_1"], ["hand_2"]))
        out, facts, said = part_short.restore(rows(), {}, lost, points)
        self.assertEqual((facts, out[3]["parent"], len(out)), ({}, "figure_body", 4))
        self.assertIn("arm: the left one is in no part", said[0])
        self.assertEqual(part_short.absent([r for r in rows() if "arm" not in r["name"]], points), [])

    def test_a_whole_leg_and_an_unsure_pose_are_left_alone(self):
        rows = figure(THIGHS)[1]
        self.assertEqual(part_short.short(rows, {k: (x, y, 0.2) for k, (x, y, _) in POINTS.items()}), [])
        rows[1]["mask"], rows[0]["mask"] = rows[1]["mask"] | block(170, 280, 155, 185), rows[0]["mask"] & ~block(170, 280, 155, 185)
        self.assertEqual([f["row"] for f in part_short.short(rows, POINTS)], ["leg_2"])

    def test_an_arm_already_cut_at_the_elbow_gets_its_sleeve_too(self):
        trunk, sleeve, upper, fore = block(80, 260, 150, 250), block(90, 150, 250, 285), block(150, 165, 254, 281), block(165, 240, 254, 281)
        rows = [{"name": "figure_body", "part": None, "mask": trunk | sleeve, "parent": None, "moves": ["upper_arm_l", "forearm_l"], "joint": None},
                {"name": "upper_arm_l", "part": "arm", "mask": upper, "parent": "figure_body", "moves": ["forearm_l"], "joint": {"x": 267, "y": 150}},
                {"name": "forearm_l", "part": None, "mask": fore, "parent": "upper_arm_l", "moves": [], "joint": {"x": 267, "y": 165, "from": "cut"}}]
        points = {"l_shoulder": (262, 95, .8), "l_elbow": (267, 165, .8), "l_wrist": (267, 235, .8)}
        rgb = np.full((400, 400, 3), 230, np.uint8)
        rgb[trunk | sleeve], rgb[upper | fore] = RED, GREY
        limbs = part_short.short(rows, points)
        self.assertEqual([m["row"] for m in limbs], ["upper_arm_l"])
        out, facts, said = part_short.repair(rgb, rows, {"sleeve": [(.8, sleeve)]}, limbs)
        self.assertEqual((facts, said), ({"upper_arm_l": "completed"}, []))
        self.assertTrue(out[1]["mask"][100:160, 262:275].all() and (out[2]["mask"] == fore).mean() > .999)
        self.assertLess(out[1]["joint"]["y"], 140)

    def test_short_and_absent_work_with_non_english_and_id_names_via_part_field(self):
        for n1, n2 in (("leg_1", "leg_2"), ("p01", "p02"), ("bein_1", "bein_2")):
            rgb, rows = figure(THIGHS)
            rows[1]["name"], rows[2]["name"] = n1, n2
            found = part_short.short(rows, POINTS)
            self.assertEqual(sorted(f["row"] for f in found), sorted([n1, n2]))


if __name__ == "__main__":
    unittest.main()
