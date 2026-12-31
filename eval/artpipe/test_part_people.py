"""Several people in one mask, and the check of a person's pieces against the pose. No models: drawn figures only."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layer_discover
import part_held
import part_people
import part_split
import segment

SIZE = (200, 300)
HEAD, HAIR, SHIRT, ARM, JUG = (220, 170, 140), (70, 40, 20), (40, 90, 160), (200, 60, 60), (30, 160, 60)
COLOURS = {"head": (HAIR,), "face": (HEAD,), "hair": (HAIR,), "arm": (ARM,), "person": (HEAD, HAIR, SHIRT, ARM), "object in the hands": (JUG,)}


def person(rgb, x, y, k=1.0):
    """Draw one at the top left corner (x, y) in size k. Returns (box, pose points)."""
    at = lambda x0, y0, x1, y1: (slice(round(y + k * y0), round(y + k * y1)), slice(round(x + k * x0), round(x + k * x1)))  # noqa: E731
    rgb[at(20, 0, 60, 15)] = HAIR
    rgb[at(20, 15, 60, 45)] = HEAD
    rgb[at(18, 45, 62, 150)] = SHIRT
    rgb[at(0, 50, 18, 120)] = ARM
    rgb[at(62, 50, 80, 120)] = ARM
    spots = {"l_eye": (52, 22), "r_eye": (28, 22), "nose": (40, 30), "l_brow_0": (56, 17), "r_brow_0": (24, 17), "mouth_outer_0": (30, 42),
             "mouth_outer_6": (50, 42), "l_shoulder": (62, 52), "r_shoulder": (18, 52), "l_elbow": (71, 85), "r_elbow": (9, 85),
             "l_wrist": (71, 115), "r_wrist": (9, 115)}
    return (x, y, x + 80 * k, y + 150 * k), {n: (x + k * a, y + k * b, 0.9) for n, (a, b) in spots.items()}


def finder(pil, phrases):
    """Finds the drawing's colours; "head" comes back as the hair alone, "person" once for each."""
    arr, out = np.asarray(pil.convert("RGB")).astype(int), []
    for ph in phrases:
        m = np.any([np.abs(arr - c).max(2) < 30 for c in COLOURS.get(ph, ())] or [np.zeros(arr.shape[:2], bool)], axis=0)
        parts = part_split.instances(m.astype(np.float32), 0)       # the shades between two colours cut a person into pieces
        out.append(([0.9] * len(parts), parts, [p.astype(np.float32) for p in parts]))
    return out


class Pose:
    missing = None

    def __init__(self, *people):
        self.rows = people

    def people(self, rgb, least=0):
        return [(box, 0.9) for box, _ in self.rows]

    def points(self, rgb, mask):
        ys, xs = np.nonzero(mask)
        own = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        return max(self.rows, key=lambda r: part_people._iou(r[0], own))[1]


class PeopleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.rgb = np.full((*SIZE, 3), 235, np.uint8)

    def split(self, *people, **options):
        mask = np.any(self.rgb != 235, axis=2) & ~np.all(self.rgb == JUG, axis=2)          # a segmenter's person ends at the jug
        Image.fromarray(self.rgb).save(self.tmp / "p.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(self.tmp / "m.png")
        step = {"input": self.tmp / "p.png", "mask": self.tmp / "m.png", "parts": ["head", "arm", "leg", "hair"], **options}
        part_split.check_step(step)
        real, out = segment.segment_batch, self.tmp / f"out{len(list(self.tmp.iterdir()))}"
        with patch.object(part_people, "Pose", lambda: Pose(*people)), \
                patch.object(segment, "segment_batch", lambda *a, **k: real(*a, **{**k, "predictor": finder})):
            rows, _ = layer_discover.load_elements(part_split.run_step(step, out, lambda p: p))
        return {r["name"]: r["mask"] > 0.5 for r in rows}, json.loads((out / "tree.json").read_text()), part_split.warnings(out)

    def test_a_head_found_as_hair_alone_still_holds_the_face(self):
        rows, tree, said = self.split(person(self.rgb, 110, 20))
        face = np.all(self.rgb == HEAD, axis=2)
        self.assertGreater((rows["figure_head"] & face).sum(), 0.95 * face.sum())
        self.assertEqual(said, [])
        status = {p["name"]: p["status"] for p in tree["report"]["parts"]}
        self.assertEqual(status, {"head": "found", "arm": "found", "leg": "not_visible", "hair": "found"})

    def test_a_mask_of_several_people_gives_the_main_one_and_others_on_request(self):
        big, small = person(self.rgb, 110, 20), person(self.rgb, 10, 60, 0.6)
        rows, tree, _ = self.split(big, small)
        for name, m in rows.items():
            self.assertFalse(m[:, :70].any(), f"{name} holds the other person")
        self.assertEqual((tree["figure"], len(tree["report"]["crowd"]["left_out"])), ("figure", 1))
        rows, tree, _ = self.split(big, small, figures=2)
        self.assertTrue({"figure", "figure_head", "figure_2", "figure_2_head"} <= set(rows))
        for name, m in rows.items():
            other = m[:, 70:] if name.startswith("figure_2") else m[:, :70]
            self.assertTrue(m.any() and not other.any(), name)
        self.assertEqual({p["name"]: p["parent"] for p in tree["parts"]}["figure_2_head"], "figure_2_body")
        self.assertEqual(list(tree["others"]), ["figure_2"])

    def test_a_jug_the_mask_left_out_becomes_a_part(self):
        one = person(self.rgb, 110, 20)
        self.rgb[134:170, 100:122] = JUG
        rows, tree, said = self.split(one)
        jug = np.all(self.rgb == JUG, axis=2)
        self.assertGreater((rows["figure_held"] & jug).sum(), 0.98 * jug.sum())
        self.assertGreater((rows["figure"] & jug).sum(), 0.98 * jug.sum(), "the figure's own mask holds it as well")
        part = next(p for p in tree["parts"] if p["name"] == "figure_held")
        self.assertEqual((part["parent"][:10], part["held_by"], said), ("figure_arm", [part["parent"]], []))
        self.assertNotIn("figure_held", self.split(one, held=False)[0])

    def test_missing_weights_for_the_held_things_are_told_and_the_split_goes_on(self):
        one = person(self.rgb, 110, 20)
        self.rgb[134:170, 100:122] = JUG

        def gone(*a, **k):
            raise FileNotFoundError("sam3.safetensors not found")
        with patch.object(part_held, "finder", lambda *a, **k: gone):
            rows, _, said = self.split(one)
        self.assertTrue({"figure", "figure_head"} <= set(rows) and "figure_held" not in rows, sorted(rows))
        self.assertEqual(len(said), 1)
        self.assertIn("held: not looked for, because the model's files are missing (sam3.safetensors not found)", said[0])

    def test_a_missing_pose_model_is_told_as_well(self):
        one = person(self.rgb, 110, 20)
        with patch.object(Pose, "missing", "no pose weights"), patch.object(Pose, "points", lambda *a: {}):
            rows, _, said = self.split(one)
            quiet = self.split(one, held=False)[2]
        self.assertIn("figure_head", rows)
        self.assertEqual([("no pose weights" in s, "held: not looked for" in s) for s in said if "held" in s], [(True, True)])
        self.assertFalse([s for s in quiet if "held" in s])

    def test_options_that_need_one_figure(self):
        for more in ({"sides": {"hair": {"front": [[1, 2]]}}, "parts": ["hair"]}, {"mask": None, "elements": "e.json"}):
            with self.assertRaisesRegex(ValueError, "figure"):
                part_split.check_step({"mask": "m.png", "figures": 2, **more})


class JoinTests(unittest.TestCase):
    def test_a_third_arm_or_leg_joins_the_one_on_its_side(self):
        points = {f"{s}_{j}": (x, y, 0.9) for s, x in (("l", 70), ("r", 20)) for j, y in (("hip", 10), ("knee", 50), ("ankle", 90))}
        masks = np.zeros((3, 100, 100), np.float32)
        masks[0, 10:40, 15:25] = masks[1, 60:90, 15:25] = masks[2, 10:90, 65:75] = 1
        rows = [{"name": f"leg_{i}", "mask": m} for i, m in enumerate(masks, 1)]
        out = part_people.join_sides(rows, points)
        self.assertEqual([(r["name"], int(r["mask"].sum())) for r in out], [("leg_1", 600), ("leg_2", 800)])
        self.assertEqual(len(part_people.join_sides(rows, {})), 3, "without a pose nothing is joined")


class MissedPersonTests(unittest.TestCase):
    def test_a_sure_pose_inside_the_mask_stands_in_for_the_detector(self):
        mask = np.zeros((60, 60), bool)
        mask[5:55, 10:50] = True
        names = [f"{s}_{n}" for s in "lr" for line in part_people.LINES.values() for n in line]
        sure = {n: (15 + 2 * i, 20, 0.8) for i, n in enumerate(names)}
        for points, ok in ((sure, True), ({**sure, names[0]: (2, 2, 0.8)}, True), ({n: (*p[:2], 0.3) for n, p in sure.items()}, False),
                           ({n: (2, 20, 0.8) for n in names}, False), ({}, False)):
            self.assertEqual(part_people.whole_pose(points, mask), ok)


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((*SIZE, 3), 235, np.uint8)
        self.box, self.points = person(self.rgb, 110, 20)
        self.figure = np.any(self.rgb != 235, axis=2)
        colour = lambda c: np.all(self.rgb == c, axis=2)  # noqa: E731
        self.arms = colour(ARM)
        self.masks = {"head": colour(HEAD) | colour(HAIR), "arm_1": self.arms.copy(), "arm_2": self.arms.copy()}
        self.masks["arm_1"][:, 150:] = False
        self.masks["arm_2"][:, :150] = False

    def check(self, asked=("head", "arm", "leg"), points=None, **masks):
        rows = [{"name": n, "mask": m, "area": int(m.sum()), "moves": []} for n, m in {**self.masks, **masks}.items() if m is not None]
        return part_people.check([{"name": "figure_body"}, *rows], self.figure, self.points if points is None else points, list(asked))

    def test_whole_pieces_pass(self):
        parts, said = self.check()
        self.assertEqual(said, [])
        self.assertEqual([p["status"] for p in parts], ["found", "found", "not_visible"])

    def test_split_legs_count_as_found(self):
        legs = np.zeros(SIZE, bool)
        legs[110:160, 135:167] = True
        self.figure |= legs
        points = {**self.points, "r_knee": (146, 125, .99), "r_ankle": (146, 152, .99)}
        y = np.indices(SIZE)[0]
        parts, said = self.check(asked=("leg",), points=points, upper_leg_r=legs & (y < 134), lower_leg_r=legs & (y >= 134))
        self.assertEqual(parts, [{"name": "leg", "status": "found", "pieces": 2}])
        self.assertFalse(any("not found" in note for note in said))

    def test_what_is_wrong_is_said(self):
        ear = self.masks["head"].copy()
        ear[:, 136:] = False
        stump = self.masks["arm_1"].copy()
        stump[80:] = False
        dots = self.masks["arm_1"].copy()
        dots[::4] = dots[1::4] = False
        for masks, words in (({"head": ear}, "head: it holds only"), ({"head": None}, "head: visible in the picture"),
                             ({"arm_1": None}, "arm: the right one is visible but in no piece"),
                             ({"arm_1": None, "arm_2": None}, "arm: visible in the picture"),
                             ({"arm_1": dots}, "arm_1: it is scattered"), ({"arm_1": stump & (np.indices(SIZE)[0] < 74)}, "arm_1: it is far smaller")):
            with self.subTest(words=words):
                self.assertIn(words, " | ".join(self.check(**masks)[1]))

    def test_a_neighbours_head_beside_the_neck_is_said(self):
        own = self.masks["head"]
        beside = np.roll(own, 70, axis=1) & ~self.figure
        ys, xs = np.nonzero(own)
        beside[int(ys.mean()), int(xs.max()):int(xs.max()) + 40] = True             # the two touch in a thin line
        self.assertGreater(beside.sum(), 0.25 * own.sum())
        self.figure = self.figure | beside
        self.assertIn("a neighbour's head", " | ".join(self.check(head=own | beside)[1]))
        self.assertNotIn("a neighbour's head", " | ".join(self.check(hair=beside)[1]), "loose hair is no head")

    def test_without_a_pose_nothing_is_claimed_about_what_is_visible(self):
        parts, said = self.check(points={}, arm_1=None, arm_2=None)
        self.assertEqual(said, [])
        self.assertEqual([p["status"] for p in parts], ["found", "not_found", "not_found"])


if __name__ == "__main__":
    unittest.main()
