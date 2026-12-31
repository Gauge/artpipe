"""What a person holds or wears on a strap becomes a part, moves with the right limb, and is told when unsure."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import part_held

THING = "object in the hands"


def block(y0, y1, x0, x1):
    m = np.zeros((400, 400), bool)
    m[y0:y1, x0:x1] = True
    return m


HANDS = block(200, 220, 100, 120), block(200, 220, 280, 300)
POINTS = {f"{s}_{n}": (x, y, 0.9) for s, k in (("l", 1), ("r", -1)) for n, x, y in
          (("shoulder", 200 + 45 * k, 85), ("elbow", 200 + 90 * k, 140), ("wrist", 200 + 90 * k, 195), ("hip", 200 + 25 * k, 230))}


def rows():
    arms = [{"name": f"arm_{i}", "part": "arm", "mask": m, "parent": "figure_body", "stratum": None}
            for i, m in enumerate((block(80, 220, 100, 120) | block(80, 100, 120, 150), block(80, 220, 280, 300) | block(80, 100, 250, 280)), 1)]
    return [{"name": "figure_body", "mask": block(80, 380, 150, 250), "parent": None, "stratum": None},
            {"name": "head", "part": "head", "mask": block(20, 80, 170, 230), "parent": "figure_body", "stratum": None}, *arms]


def split(*finds, points=POINTS, others=None, rgb=None):
    found = {part_held.HAND: [(0.95, m) for m in HANDS]}
    for phrase, score, mask in finds:
        found.setdefault(phrase, []).append((score, mask))
    rgb = np.full((400, 400, 3), 128, np.uint8) if rgb is None else rgb
    things, said = part_held.pick(rgb, found, rows(), points, others)
    return {r["name"]: r for r in part_held.add(rows(), things, others)}, said


class HeldTests(unittest.TestCase):
    def test_a_thing_in_one_hand_hangs_on_that_arm_and_the_fingers_stay_in_front(self):
        out, said = split((THING, 0.6, block(190, 300, 90, 130)))
        self.assertEqual((out["held"]["parent"], out["held"]["held_by"], said), ("arm_1", ["arm_1"], []))
        self.assertIn("held", out["arm_1"]["moves"])
        self.assertFalse((out["held"]["mask"] & HANDS[0]).any())
        self.assertTrue((out["arm_1"]["mask"] & HANDS[0]).sum() == HANDS[0].sum())
        self.assertEqual(int(sum(r["mask"].astype(int) for r in out.values()).max()), 1, "every pixel has one owner")

    def test_a_thing_in_both_hands_moves_with_the_body(self):
        out, _ = split((THING, 0.6, block(190, 260, 110, 290)))
        self.assertEqual((out["held"]["parent"], out["held"]["held_by"]), ("figure_body", ["arm_1", "arm_2"]))
        self.assertFalse((out["figure_body"]["mask"] & out["held"]["mask"]).any())

    def test_a_bag_on_a_strap_moves_with_the_body_even_when_a_hand_rests_on_it(self):
        bag = block(200, 260, 115, 165) | block(85, 205, 152, 162)
        out, _ = split(("bag", 0.8, bag), (THING, 0.5, block(200, 260, 115, 165)))
        self.assertEqual((out["worn"]["parent"], out["worn"]["held_by"], "held" in out), ("figure_body", [], False))
        self.assertGreater((out["worn"]["mask"] & bag).sum(), 0.95 * (bag & ~HANDS[0]).sum())

    def test_what_no_hand_touches_is_left_alone(self):
        out, said = split((THING, 0.9, block(300, 380, 10, 60)), ("bag", 0.9, block(330, 390, 255, 300)))
        self.assertEqual((list(out), said), (["figure_body", "head", "arm_1", "arm_2"], []))

    def test_the_glove_the_sleeve_and_the_hat_are_no_things(self):
        out, said = split((THING, 0.9, HANDS[0]), (THING, 0.8, block(120, 205, 280, 300)), ("tool", 0.9, block(20, 50, 170, 230)))
        self.assertEqual((list(out), said), (["figure_body", "head", "arm_1", "arm_2"], []))

    def test_a_weak_find_at_a_hand_is_told_and_not_cut(self):
        out, said = split((THING, 0.3, block(190, 300, 90, 130)))
        self.assertNotIn("held", out)
        self.assertEqual(len(said), 1)
        self.assertIn("arm_1", said[0])

    def test_faint_finds_complete_a_sure_one(self):
        pot, plant = block(210, 260, 110, 290), block(130, 260, 130, 270)
        ring = block(215, 255, 125, 145)
        out, _ = split((THING, 0.6, pot & ~ring), ("held object", 0.25, plant), ("tool", 0.1, ring))
        self.assertGreater((out["held"]["mask"] & (pot | plant)).sum(), 0.97 * ((pot | plant) & ~HANDS[0] & ~HANDS[1]).sum())

    def test_another_person_keeps_their_pixels(self):
        other = block(240, 400, 0, 110)
        out, _ = split((THING, 0.6, block(190, 300, 90, 130)), others=other)
        self.assertFalse((out["held"]["mask"] & other).any())

    def test_trousers_seen_through_a_handle_leave_no_hole(self):
        rgb = np.full((400, 400, 3), (90, 170, 230), np.uint8)
        for r in rows():
            rgb[r["mask"]] = (60, 60, 70)
        basket, handle = block(200, 300, 110, 200), block(205, 218, 160, 185)
        rgb[basket] = (200, 150, 60)
        rgb[handle] = (60, 60, 70)
        figure = rows()
        figure[0]["mask"] = figure[0]["mask"] & ~handle       # the segmenter left it out of both
        thing = {"mask": basket & ~handle & ~HANDS[0], "score": 0.8, "by": ["arm_1"], "worn": False}
        out = {r["name"]: r for r in part_held.add(figure, [thing], None, rgb)}
        self.assertGreater((np.any([r["mask"] for r in out.values()], axis=0) & handle).sum(), 0.9 * handle.sum())

    def test_a_hand_nobody_named_is_taken_from_the_pose(self):
        found = {THING: [(0.6, block(190, 300, 90, 130))]}
        things, _ = part_held.pick(np.full((400, 400, 3), 128, np.uint8), found, rows(), POINTS)
        self.assertEqual([t["by"] for t in things], [["arm_1"]])

    def test_pick_uses_part_field_for_any_layer_name(self):
        found = {part_held.HAND: [(0.95, m) for m in HANDS], THING: [(0.6, block(190, 300, 90, 130))]}
        rgb = np.full((400, 400, 3), 128, np.uint8)
        for arm_name, head_name in (("arm_1", "head"), ("p01", "p02"), ("oberarm_1", "kopf")):
            rs = rows()
            rs[1]["name"], rs[2]["name"] = head_name, arm_name
            things, _ = part_held.pick(rgb, found, rs, POINTS)
            self.assertEqual([t["by"] for t in things], [[arm_name]])


if __name__ == "__main__":
    unittest.main()
