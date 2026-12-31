"""Pixel ownership of a moving figure: rims, ears, strands front and back, parents and joints. Drawn figures only."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_discover  # noqa: E402
import part_own  # noqa: E402
import part_split  # noqa: E402

BODY, HEAD, EAR, ARM, HAIR = (60, 90, 170), (200, 150, 110), (120, 60, 40), (70, 160, 80), (235, 225, 150)
SIZE = (500, 400)


def shape(draw):
    m = np.zeros(SIZE, np.uint8)
    draw(m)
    return m > 0


class Figure(unittest.TestCase):
    """A body, a head with two ears the head mask leaves out, and an arm; masks are 4 px too small."""

    def setUp(self):
        self.true = {
            "body": shape(lambda m: cv2.rectangle(m, (130, 210), (270, 460), 1, -1)),
            "arm": shape(lambda m: cv2.rectangle(m, (250, 230), (370, 270), 1, -1)),
            "head": shape(lambda m: cv2.circle(m, (200, 150), 75, 1, -1)),
            "ear": shape(lambda m: [cv2.fillPoly(m, [np.array(p)], 1) for p in ([(130, 110), (120, 30), (180, 85)], [(270, 110), (280, 30), (220, 85)])]),
        }
        self.owner = np.full(SIZE, "", object)
        self.rgb = np.full((*SIZE, 3), 250, np.uint8)
        for name, colour in (("body", BODY), ("arm", ARM), ("ear", EAR), ("head", HEAD)):
            self.owner[self.true[name]] = name
            self.rgb[self.true[name]] = colour
        self.figure = self.owner != ""
        small = lambda n: cv2.erode((self.owner == n).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
        self.parts = [{"name": "head", "mask": small("head")}, {"name": "arm", "mask": small("arm")}]

    def own(self, parts=None, **kw):
        rows, report = part_own.own_parts(self.rgb, self.figure, parts or self.parts, name="toy", **kw)
        total = np.sum([r["mask"] for r in rows], axis=0)
        self.assertTrue((total[self.figure] == 1).all(), "every figure pixel has one owner")
        return {r["name"]: r for r in rows}, report

    def test_rims_and_ears_leave_the_body(self):
        rows, report = self.own()
        head = (self.owner == "head") | (self.owner == "ear")
        self.assertLess((rows["toy_body"]["mask"] & head).sum(), 0.004 * head.sum())
        self.assertLess((rows["toy_body"]["mask"] & (self.owner == "arm")).sum(), 0.02 * (self.owner == "arm").sum())
        self.assertLess((rows["head"]["mask"] & (self.owner == "body")).sum(), 0.004 * head.sum())
        self.assertGreater(report["rim_px"], 0)
        self.assertEqual({g["to"] for g in report["areas_given"]}, {"head"})

    def test_parent_and_joint(self):
        rows, _ = self.own([*self.parts, {"name": "ear_l", "mask": self.owner == "ear"}])
        self.assertEqual(rows["ear_l"]["parent"], "head")
        self.assertEqual(rows["head"]["parent"], "toy_body")
        self.assertIsNone(rows["toy_body"]["parent"])
        self.assertIn("ear_l", rows["toy_body"]["moves"])
        self.assertEqual(rows["head"]["moves"], ["ear_l"])
        joint = rows["arm"]["joint"]
        self.assertLess(np.hypot(joint["x"] - 271, joint["y"] - 250), 15, "the shoulder, in the middle of the arm")
        joint = rows["head"]["joint"]
        self.assertLess(np.hypot(joint["x"] - 200, joint["y"] - 215), 20, "the neck")

    def test_whole_part_retains_the_producers_stratum(self):
        rows, _ = self.own([self.parts[0], {**self.parts[1], "stratum": "back"}])
        self.assertEqual(rows["arm"]["stratum"], "back")
        self.assertEqual(rows["arm"]["parent"], "toy_body")

    def test_each_leg_gets_one_foot(self):
        owner = np.full((200, 100), -1)                      # a walker: the back foot shares 40 px with p01, 15 px with p02
        owner[20:160, 30:50], owner[20:120, 50:70] = 0, 1
        owner[160:180, 25:50], owner[120:160, 50:65] = 2, 3
        rows = [{"name": n} for n in ("p01", "p02", "p03", "p04")]
        tree, qs = part_own._parents(rows, {}, owner, 3)
        self.assertEqual(tree[2], 0)
        self.assertEqual(tree[3], 0, "longest shared border when parent is omitted")
        self.assertTrue(any(q["about"] == "p04" and set(q["choices"]) >= {"p01", "p02"} for q in qs))
        self.assertEqual(part_own._parents(rows, {"p04": "p02"}, owner, 3)[0][3], 1, "the caller field decides")
        owner[120:160, 50:65], owner[150:190, 53:70] = -1, 3
        self.assertNotEqual(part_own._parents(rows, {}, owner, 3)[0][3], 1, "a part it does not touch is not its parent")

    def test_touching_a_limb_does_not_transfer_a_part_from_the_body(self):
        owner = np.full((100, 120), -1)
        owner[20:38, 25:90] = 2  # body
        owner[38:65, 25:50] = 2
        owner[38:83, 50:64] = 0
        owner[38:83, 64:90] = 1
        rows = [{"name": "隣", "parent": "本体"}, {"name": "下"}]
        result, questions = part_own._parents(rows, {}, owner, 1, "本体")
        self.assertEqual(result[1], -1)
        self.assertIn("本体", next(q["choices"] for q in questions if q["about"] == "下"))
        self.assertEqual(part_own._parents(rows, {"下": "隣"}, owner, 1, "本体")[0][1], 0)

    def test_the_joint_stays_at_the_shoulder_when_the_wrist_touches_the_body(self):
        """An arm that hangs down beside the body and touches it again, over a longer stretch, at the wrist."""
        arm = shape(lambda m: cv2.fillPoly(m, [np.array([(250, 225), (300, 225), (330, 330), (318, 440), (271, 440), (271, 380), (290, 330), (250, 260)])], 1))
        body = shape(lambda m: cv2.rectangle(m, (130, 170), (270, 460), 1, -1)) | shape(lambda m: cv2.rectangle(m, (240, 195), (310, 224), 1, -1))
        owner = np.where(body, 1, 0)
        rgb = np.full((*SIZE, 3), 250, np.uint8)
        rgb[body], rgb[arm] = BODY, ARM
        rows, _ = part_own.own_parts(rgb, (owner > 0) | arm, [{"name": "arm", "mask": arm}], name="toy")
        self.assertLess(rows[1]["joint"]["y"], 275)

    def test_caller_parents_fold_and_loops(self):
        ear = {"name": "ear_l", "mask": self.owner == "ear"}
        rows, _ = self.own([*self.parts, ear], parents={"ear_l": None})
        self.assertEqual(rows["ear_l"]["parent"], "toy_body")
        rows, report = self.own([*self.parts, ear], fold=["ear_l"])
        self.assertNotIn("ear_l", rows)
        self.assertEqual(report["folded"], {"ear_l": "head"})
        with self.assertRaisesRegex(ValueError, "loop"):
            self.own(parents={"head": "arm", "arm": "head"})

    def test_a_second_find_of_the_same_part_leaves_no_ring(self):
        big = cv2.dilate((self.owner == "arm").astype(np.uint8), np.ones((3, 3), np.uint8)) * self.figure
        rows, report = self.own([self.parts[0], {"name": "arm", "mask": self.owner == "arm"}, {"name": "leg", "mask": big}])
        self.assertEqual(report["doubles"], ["leg"])
        self.assertNotIn("leg", rows)

    def test_hair_on_both_sides_becomes_two_layers(self):
        lock = shape(lambda m: cv2.rectangle(m, (150, 200), (180, 330), 1, -1))      # over the chest
        behind = shape(lambda m: cv2.rectangle(m, (275, 120), (330, 228), 1, -1))    # ends at the arm it passes behind
        strands = shape(lambda m: [cv2.line(m, (178, 240 + 14 * k), (225, 262 + 14 * k), 1, 2) for k in range(5)])
        hair = lock | behind
        self.rgb[hair | strands] = HAIR
        self.figure |= hair
        rows, report = self.own([*self.parts, {"name": "hair", "mask": hair, "parent": "head", "strands": True}])
        self.assertEqual({rows[n]["parent"] for n in ("hair_back", "hair_front")}, {"head"})
        self.assertGreater((rows["hair_front"]["mask"] & lock).sum(), 0.9 * lock.sum())
        self.assertGreater((rows["hair_back"]["mask"] & behind).sum(), 0.9 * behind.sum())
        self.assertGreater((rows["hair_front"]["mask"] & strands & ~lock).sum(), 0.6 * (strands & ~lock).sum())
        at = {"hair": {"back": [[180, 290]]}}
        rows, report = self.own([*self.parts, {"name": "hair", "mask": hair, "parent": "head", "strands": True}], sides_at=at)
        self.assertNotIn("hair_front", rows, "the caller's point decides")
        self.assertIn("caller", {v["by"] for v in report["strata"]["hair"]})

    def test_the_outline_of_what_is_in_front_does_not_stay_with_the_hair(self):
        owner, light = np.zeros((120, 160), np.int32), np.full((120, 160), 70, np.float32)
        owner[:, 80:] = 1                                          # hair, with a neighbour in front of it on the left
        light[:, 77:83] = 5                                        # the outline, cut in the middle
        light[60, 83:130] = 5                                      # a hair line that ends at it
        none = np.zeros(owner.shape, bool)
        got = part_own._outlines(owner, light, 1, none, 8)[0]
        self.assertTrue(got[:, 80:83].all())
        self.assertLess(got[:, 83:].sum(), 8)
        strands = none.copy()
        strands[:, 80:84] = True
        self.assertFalse(part_own._outlines(owner, light, 1, strands, 8), "hair that crosses over keeps its line")

    def test_a_part_on_split_hair_keeps_a_parent_that_exists(self):
        lock = shape(lambda m: cv2.rectangle(m, (150, 200), (180, 330), 1, -1))
        behind = shape(lambda m: cv2.rectangle(m, (275, 120), (330, 228), 1, -1))
        bow = shape(lambda m: cv2.circle(m, (330, 130), 16, 1, -1))
        self.rgb[lock | behind], self.rgb[bow] = HAIR, (200, 20, 30)
        self.figure |= lock | behind | bow
        parts = [*self.parts, {"name": "hair", "mask": lock | behind, "parent": "head", "strands": True}, {"name": "bow", "mask": bow}]
        rows, report = self.own(parts, parents={"toy_bow": "toy_hair", "bwo": "head"},
                                sides_at={"toy_hair": {"front": [[180, 290]], "back": [[300, 228]]}})
        self.assertEqual(rows["bow"]["parent"], "hair_back")
        self.assertIn("bow", rows["head"]["moves"])
        self.assertEqual(report["unmatched"], ["bwo"])

    def test_a_rim_along_the_picture_edge_is_not_solid(self):
        rim, area = np.zeros((90, 90), bool), np.zeros((90, 90), bool)
        rim[-3:, 10:80], area[50:, 10:80] = True, True
        self.assertFalse(part_own._open(rim, 5).any())
        self.assertGreater(part_own._open(area, 5).sum(), 0.98 * area.sum())

    def test_whiskers_follow_the_head(self):
        lines = shape(lambda m: [cv2.line(m, (270, 150 + 9 * k), (350, 140 + 16 * k), 1, 1) for k in range(3)])
        self.rgb[lines] = (20, 20, 20)
        zone = cv2.dilate(lines.astype(np.uint8), np.ones((5, 5), np.uint8))
        rows, report = part_own.own_parts(self.rgb, self.figure, [*self.parts, {"name": "whisker", "mask": zone, "parent": "head", "strands": "lines"}], fold=["whisker"])
        head = rows[1]["mask"]
        out = lines & ~self.figure
        self.assertGreater((head & out).sum(), 0.9 * out.sum())
        self.assertLess((head & (zone > 0) & ~lines & ~self.figure).sum(), 0.3 * out.sum(), "not the paper between them")

    def test_step_writes_elements_and_a_tree(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp = Path(tmp.name)
        Image.fromarray(self.rgb).save(tmp / "p.png")
        row = lambda name, mask, role, figure: {"name": name, "role": role, "kind": role, "figure": figure, "mask": np.asarray(mask, np.float32), "score": 1.0}
        layer_discover.save_elements([row("toy", self.figure, "figure", None)] + [row("toy_" + p["name"], p["mask"], "part", "toy") for p in self.parts],
                                     tmp / "in", size=SIZE[::-1])
        step = {"input": tmp / "p.png", "elements": tmp / "in/elements.json"}
        part_split.check_step(step)
        out = part_split.run_step(step, tmp / "out", lambda p: p)
        rows, _ = layer_discover.load_elements(out)
        self.assertEqual([r["name"] for r in rows], ["toy", "toy_head", "toy_arm"])
        tree = json.loads((tmp / "out/tree.json").read_text())
        self.assertEqual({p["name"]: p["parent"] for p in tree["parts"]},
                         {"toy_body": None, "toy_head": "toy_body", "toy_arm": "toy_body"})
        import layerset
        self.assertEqual(set(layerset.supplied_pivots(tree)[0]), {"toy_head", "toy_arm"})

    def test_head_things_are_looked_for_and_folded(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        Image.fromarray(self.rgb).save(Path(tmp.name) / "p.png")
        colours = {"head": HEAD, "ear": EAR}

        def by_colour(pil, phrases):
            arr = np.asarray(pil.convert("RGB")).astype(int)
            out = []
            for ph in phrases:
                m = np.abs(arr - colours[ph]).max(2) < 40 if ph in colours else np.zeros(arr.shape[:2], bool)
                out.append(([0.9], [m], [m.astype(np.float32)]) if m.any() else ([], [], []))
            return out

        toy = {"name": "toy", "role": "figure", "figure": None, "mask": self.figure.astype(np.float32), "segment_layer": 0}
        rows, report = part_split.whole_parts(Path(tmp.name) / "p.png", [toy], "toy", ["head"], out_dir=Path(tmp.name) / "w",
                                              predictor=by_colour)
        self.assertEqual([r["name"] for r in rows], ["toy_body", "head"])
        self.assertEqual(report["missing"], [])
        self.assertTrue(report["head_things"])
        self.assertGreater((rows[1]["mask"] & (self.owner == "ear")).sum(), 0.97 * (self.owner == "ear").sum())

    def test_the_lines_of_a_drawing_are_not_loose_hair(self):
        rgb = np.full((200, 200, 3), 235, np.uint8)
        hair, figure = np.zeros((2, 200, 200), bool)
        hair[60:90, 85:115], figure[60:180, 85:115] = True, True
        rgb[figure] = (90, 140, 190)
        rgb[hair] = (30, 30, 30)
        for x in range(10, 190, 9):                     # a drawn wall behind, in the hair's own black
            rgb[20:130, x:x + 2][~figure[20:130, x:x + 2]] = (30, 30, 30)
        rows, report = part_own.own_parts(rgb, figure, [{"name": "hair", "mask": hair.astype(np.float32), "strands": True}])
        self.assertFalse(np.any([r["mask"] & ~figure for r in rows], axis=0).any())
        self.assertGreater(report["drawn_lines_px"], 0)

    def test_bad_steps(self):
        for step in ({}, {"elements": "e", "mask": "m"}, {"mask": "m"}, {"elements": "e", "parents": ["head"]},
                     {"elements": "e", "sides": {"hair": {"left": [[1, 2]]}}}):
            with self.assertRaises(ValueError):
                part_split.check_step(step)

    def test_elements_only_accepts_default_figures_one(self):
        import registry

        step = {"kind": "partsplit", "input": "pic.png", "elements": "elements.json"}
        self.assertEqual(registry.normalize(step)["figures"], 1)
        self.assertIsNone(registry.validate(step))
        with self.assertRaisesRegex(ValueError, "figures needs parts or body"):
            registry.validate(step | {"figures": 2})

    def test_a_horn_tip_outside_the_mask_is_followed_but_not_a_shadow(self):
        rgb = np.full((160, 160, 3), 200, np.uint8)
        head, horn = np.zeros((2, 160, 160), bool)
        head[80:150, 40:120] = True
        horn[40:80, 74:86] = True
        rgb[head], rgb[horn] = (90, 60, 40), (30, 30, 30)
        tip = np.zeros_like(head)
        for y in range(33, 40):
            tip[y, 77 + (40 - y) // 3:83 - (40 - y) // 3] = True
        rgb[tip] = (30, 30, 30)
        rgb[146:149, 120:128] = (150, 150, 150)
        rows, report = part_own.own_parts(rgb, head | horn, [{"name": "head", "mask": head}, {"name": "horn", "mask": horn}], name="imp", band=0.02)
        by = {r["name"]: r["mask"] for r in rows}
        self.assertGreater(by["horn"][tip].mean(), 0.9)
        self.assertFalse(np.any([m[146:149, 121:128] for m in by.values()]))

    def test_name_invariance_and_missing_parent_questions(self):
        lock = shape(lambda m: cv2.rectangle(m, (150, 200), (180, 330), 1, -1))
        behind = shape(lambda m: cv2.rectangle(m, (275, 120), (330, 228), 1, -1))
        hair = lock | behind
        rgb = self.rgb.copy()
        rgb[hair] = HAIR
        fig = self.figure | hair

        def run(nm):
            parts = [
                {"name": nm["head"], "mask": self.parts[0]["mask"], "parent": None},
                {"name": nm["arm"], "mask": self.parts[1]["mask"], "parent": None, "part": "limb"},
                {"name": nm["ear"], "mask": self.owner == "ear", "parent": nm["head"]},
                {"name": nm["hair"], "mask": hair, "parent": nm["head"], "strands": True},
            ]
            rows, rep = part_own.own_parts(rgb, fig, parts, name="f")
            return rows, rep

        en, _ = run({"head": "head", "arm": "arm", "ear": "ear", "hair": "hair"})
        ids, _ = run({"head": "p01", "arm": "p02", "ear": "p03", "hair": "p04"})
        de, _ = run({"head": "kopf", "arm": "oberarm", "ear": "ohr", "hair": "haare"})
        for other in (ids, de):
            self.assertEqual(len(en), len(other))
            for a, b in zip(en, other):
                self.assertEqual(a.get("stratum"), b.get("stratum"))
                self.assertEqual(a.get("joint"), b.get("joint"))
                self.assertTrue(np.array_equal(a["mask"], b["mask"]))
        # Without explicit parent, ear attaches to its longest shared border (head) and emits a question
        rows_q, rep_q = part_own.own_parts(self.rgb, self.figure, [
            {"name": "p01", "mask": self.parts[0]["mask"]},
            {"name": "p03", "mask": self.owner == "ear"},
        ], name="f")
        by_q = {r["name"]: r for r in rows_q}
        self.assertEqual(by_q["p03"]["parent"], "p01")
        self.assertTrue(any(q["about"] == "p03" for q in rep_q["questions"]))


        # Explicit parent=body_label is honoured even when another neighbour shares a longer border.
        explicit_rows, explicit_rep = part_own.own_parts(
            self.rgb, self.figure,
            [{"name": "p01", "mask": self.parts[0]["mask"], "parent": "hero_body"},
             {"name": "p02", "mask": self.owner == "ear", "parent": "hero_body"}],
            name="hero",
        )
        self.assertEqual(dict((r["name"], r["parent"]) for r in explicit_rows)["p02"], "hero_body")
        self.assertEqual(explicit_rep.get("questions"), [])


if __name__ == "__main__":
    unittest.main()
