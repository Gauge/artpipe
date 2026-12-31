"""A flat figure walks: view, rest pose, steps, closed joints, and the checks that catch a walk that is none."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.cutoutrig import check, figure, motion, run

SIZE = (200, 240)
FRONT = {"l_shoulder": (120, 70), "l_elbow": (145, 90), "l_wrist": (170, 110), "l_hip": (112, 130), "l_knee": (118, 170),
         "l_ankle": (122, 210), "l_big_toe": (132, 219), "nose": (100, 38), "l_ear": (110, 36)}
FRONT.update({"r" + n[1:]: (200 - x, y) for n, (x, y) in FRONT.items() if n[:2] == "l_"})
SIDE = {"r_shoulder": (100, 70), "r_elbow": (78, 92), "r_wrist": (62, 116), "l_shoulder": (103, 70), "l_elbow": (124, 92), "l_wrist": (144, 108),
        "r_hip": (100, 130), "r_knee": (120, 168), "r_ankle": (134, 208), "r_big_toe": (150, 218),
        "l_hip": (102, 130), "l_knee": (86, 170), "l_ankle": (62, 204), "l_big_toe": (74, 218), "nose": (116, 40), "r_ear": (98, 38)}


def draw(points, shift=0):
    """(picture, {part: mask}) of a jointed doll through the points; arms and legs are one part each."""
    at = {n: (x + shift, y) for n, (x, y) in points.items()}
    picture, masks = Image.new("RGBA", SIZE), {}
    pen = ImageDraw.Draw(picture)

    def shape(name, colour, paint):
        m = Image.new("L", SIZE)
        paint(ImageDraw.Draw(m), 255)
        paint(pen, colour)
        for k in masks:
            masks[k] &= ~(np.asarray(m) > 0)
        masks[name] = np.asarray(m) > 0

    def limb(names, width):
        def paint(pen, colour):
            line = [at[n] for n in names]
            pen.line(line, fill=colour, width=width, joint="curve")
            for x, y in line:
                pen.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=colour)
        return paint
    for side in "lr":
        shape(f"figure_leg_{side}", (40, 40, 120, 255), limb([f"{side}_{n}" for n in ("hip", "knee", "ankle", "big_toe")], 16))
    if points is SIDE:
        shape("figure_arm_l", (200, 90, 40, 255), limb([f"l_{n}" for n in ("shoulder", "elbow", "wrist")], 12))
    shape("figure_body", (220, 110, 60, 255), lambda pen, c: pen.rectangle([82 + shift, 58, 118 + shift, 142], fill=c))
    shape("figure_head", (240, 200, 160, 255), lambda pen, c: pen.ellipse([82 + shift, 20, 118 + shift, 62], fill=c))
    for side in "r" if points is SIDE else "lr":
        shape(f"figure_arm_{side}", (200, 90, 40, 255), limb([f"{side}_{n}" for n in ("shoulder", "elbow", "wrist")], 12))
    return picture, masks


def save(root, points, backdrop=None, contact=None):
    from layer_discover import save_elements
    from part_split import TREE_SCHEMA
    picture, masks = draw(points)
    if backdrop:
        shown = Image.new("RGBA", SIZE, backdrop)
        shown.alpha_composite(picture)
        shown.save(root / "figure.png")
    else:
        picture.save(root / "figure.png")
    masks["figure"] = np.asarray(picture.getchannel("A")) > 0
    save_elements([{"name": n, "mask": m.astype(np.float32), "role": "figure" if n == "figure" else "part"}
                   for n, m in masks.items() if n != "figure_body"], root, size=SIZE, source="figure.png")
    parts = []
    for name in ("figure_body", *(n for n in masks if n not in ("figure", "figure_body"))):
        ys, xs = np.nonzero(masks[name])
        kind = "arm" if "_arm_" in name else "leg" if "_leg_" in name else None
        at = points[f"{name[-1]}_{'shoulder' if kind == 'arm' else 'hip'}"] if kind else (100, 60)
        at = (contact or {}).get(name, at)
        parts.append({"name": name, "parent": None if name == "figure_body" else "figure_body", "stratum": None, "area": len(xs),
                      "joint": None if name == "figure_body" else {"x": at[0], "y": at[1]},
                      "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    (root / "tree.json").write_text(json.dumps({"schema": TREE_SCHEMA, "width": SIZE[0], "height": SIZE[1], "figure": "figure", "parts": parts,
                                                "points": {n: [x, y, .9] for n, (x, y) in points.items()}}))


class WalkTests(unittest.TestCase):
    def rig(self, points, move, backdrop=None, contact=None, change=None, **more):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        save(root, points, backdrop, contact)
        if change:
            change(root)
        step = {"kind": "cutoutrig", "images": ["figure.png"], "part_elements": "elements.json", "part_tree": "tree.json",
                "motion": move, "count": 8, "fps": 12, "loop": True, "spacing": 8, **more}
        dest = root / "out"
        dest.mkdir()
        path = run.run(step, dest, root.joinpath, None)
        return step, path, json.loads(path.read_text())

    def test_front_walk_steps_in_place_with_closed_joints(self):
        step, path, rig = self.rig(FRONT, "walk")
        self.assertEqual((rig["figure"]["view"], rig["figure"]["facing"]), ("front", None))
        self.assertEqual(run.measure(step, path), {"closed_joints": True, "own_outline": True, "whole_figure": True, "walk_steps": True, "why": {}}, rig["check"])
        self.assertGreater(min(rig["check"]["walk"]["lift"].values()), .03)
        self.assertIn("View used: front", run.warnings(step, path.parent)[0])

    def test_rig_keeps_covered_source_joint_as_evidence(self):
        saved = {"subject": 0, "engine": "sam3d_body", "points": {
            "l_wrist": {"x": -4, "y": 75, "seen": False, "in_mask": False, "covered_reason": "out_of_frame"}}}

        def change(root):
            path = root / "tree.json"
            tree = json.loads(path.read_text())
            tree["points"].pop("l_wrist")
            tree["report"] = {"keypoints": saved}
            path.write_text(json.dumps(tree))

        _, _, rig = self.rig(FRONT, "walk", change=change)
        self.assertEqual(rig["figure"]["keypoints"], saved)

    def test_side_walk_strides_and_sees_the_way_it_faces(self):
        step, path, rig = self.rig(SIDE, "walk")
        self.assertEqual((rig["figure"]["view"], rig["figure"]["facing"]), ("side", "right"))
        self.assertEqual(run.measure(step, path), {"closed_joints": True, "own_outline": True, "whole_figure": True, "walk_steps": True, "why": {}}, rig["check"])
        self.assertEqual([rig["figure"]["joints"][f"figure_leg_{s}"]["near"] for s in "rl"], [True, False])
        order = rig["facings"]["walk"]["order"]
        self.assertLess(order.index("figure_leg_l"), order.index("figure_leg_r"))
        self.assertLess(order.index("figure_arm_l"), order.index("figure_body"))
        knee = [k["angle"] for k in rig["bones"]["figure_leg_r_lower"]["keys"]]
        self.assertGreater(max(knee) - min(knee), 40)

    def test_arms_drawn_stretched_out_hang_down_in_idle(self):
        _, path, rig = self.rig(FRONT, "idle")
        for i in range(8):
            alpha = np.asarray(Image.open(path.parent / f"frames/{i:04}.png").getchannel("A"))
            xs = np.nonzero(alpha[90:125].any(0))[0]
            self.assertLess(np.ptp(xs), 85)                   # drawn 152 px from hand to hand
        self.assertEqual(rig["check"], {"loose": [], "gaps": [], "outside": []})

    def test_layers_rebuild_the_drawing_and_belong_to_one_part(self):
        for points in (FRONT, SIDE):
            _, path, rig = self.rig(points, "idle")
            stack = Image.new("RGBA", SIZE)
            for name in rig["facings"]["idle"]["order"]:
                with Image.open(path.parent / f"layers/{name}.png") as layer:
                    stack.alpha_composite(layer)
            self.assertEqual(stack.tobytes(), draw(points)[0].tobytes())

    def test_a_hand_or_foot_cut_as_its_own_part_moves_with_its_limb(self):
        _, masks = draw(FRONT)
        parts = [{"name": "figure_body", "parent": None, "area": 1}]
        rows = np.indices(SIZE[::-1])[0]
        limbs = {n: m.copy() for n, m in masks.items() if "_arm_" in n or "_leg_" in n}
        for name, limb in limbs.items():
            end = name.replace("arm", "hand").replace("leg", "foot")
            low = np.nonzero(limb)[0].max() - 12
            masks[end], masks[name] = limb & (rows > low), limb & (rows <= low)
            parts += [{"name": name, "parent": "figure_body", "area": 1, "box": None}, {"name": end, "parent": name, "area": 1, "box": None}]
        parts.append({"name": "figure_lamp", "parent": "figure_hand_l", "area": 1})
        out = {p["name"]: p for p in figure.whole_limbs(parts, masks)}
        self.assertEqual(set(out), {"figure_body", "figure_lamp", *limbs})
        self.assertEqual(out["figure_lamp"]["parent"], "figure_arm_l")
        for name, limb in limbs.items():
            self.assertTrue((masks[name] == limb).all() and out[name]["area"] == limb.sum(), name)

    def test_typed_limb_and_hand_work_with_opaque_labels(self):
        a = np.zeros((9, 9), bool)
        b = np.zeros_like(a)
        a[1:5, 3:6] = True
        b[5:7, 3:6] = True
        rows = [{"name": "躯", "parent": None}, {"name": "肢", "parent": "躯", "part": "arm"},
                {"name": "端", "parent": "肢", "part": "hand"}]
        masks = {"肢": a, "端": b}
        out = figure.whole_limbs(rows, masks)
        self.assertEqual([p["name"] for p in out], ["躯", "肢"])
        self.assertEqual(figure.classify(out, masks)["肢"], "arm")
        np.testing.assert_array_equal(masks["肢"], a | b)

    def test_non_english_part_names_walk_without_english_words(self):
        rename = {
            "figure": "figur",
            "figure_body": "rumpf",
            "figure_head": "kopf",
            "figure_arm_l": "oberarm_links",
            "figure_arm_r": "oberarm_rechts",
            "figure_leg_l": "bein_links",
            "figure_leg_r": "bein_rechts",
        }

        def translate(root):
            tree = json.loads((root / "tree.json").read_text())
            doc = json.loads((root / "elements.json").read_text())
            tree["figure"] = rename[tree["figure"]]
            for p in tree["parts"]:
                p["name"] = rename[p["name"]]
                if p["parent"] is not None:
                    p["parent"] = rename[p["parent"]]
            for row in doc["elements"]:
                row["name"] = rename[row["name"]]
            (root / "tree.json").write_text(json.dumps(tree))
            (root / "elements.json").write_text(json.dumps(doc))

        step, path, rig = self.rig(SIDE, "walk", change=translate)
        self.assertEqual((rig["figure"]["view"], rig["figure"]["facing"]), ("side", "right"))
        self.assertEqual(run.measure(step, path),
                         {"closed_joints": True, "own_outline": True, "whole_figure": True, "walk_steps": True, "why": {}},
                         rig["check"])
        self.assertIn("bein_links", rig["figure"]["joints"])
        self.assertIn("bein_rechts", rig["figure"]["joints"])

    def test_an_arm_that_holds_something_keeps_its_pose_and_the_thing_goes_with_it(self):
        def held(root, by, parent):
            tree = json.loads((root / "tree.json").read_text())
            doc = json.loads((root / "elements.json").read_text())
            box = [160, 105, 185, 130] if len(by) == 1 else [40, 95, 160, 112]
            mask = np.zeros(SIZE[::-1], np.uint8)
            mask[box[1]:box[3], box[0]:box[2]] = 255
            for row in doc["elements"]:                     # the thing lies over the drawing
                with Image.open(root / row["mask"]) as im:
                    old = np.asarray(im)
                Image.fromarray(old | mask if row["name"] == "figure" else old & ~mask).save(root / row["mask"])
            Image.fromarray(mask).save(root / "masks/held.png")
            doc["elements"].append({**doc["elements"][-1], "name": "figure_held", "role": "part", "mask": "masks/held.png"})
            (root / "elements.json").write_text(json.dumps(doc))
            with Image.open(root / "figure.png") as im:
                im.paste((90, 90, 90, 255), box)
                im.save(root / "figure.png")
            tree["parts"].append({"name": "figure_held", "parent": parent, "held_by": by, "stratum": None, "area": int((mask > 0).sum()),
                                  "joint": {"x": box[0] + 5, "y": box[1] + 5}, "box": box})
            (root / "tree.json").write_text(json.dumps(tree))
        step, path, rig = self.rig(FRONT, "walk", change=lambda root: held(root, ["figure_arm_l"], "figure_arm_l"))
        self.assertEqual(rig["bones"]["figure_held"]["parent"], "figure_arm_l_lower")
        self.assertEqual({k["angle"] for k in rig["bones"]["figure_arm_l_lower"]["keys"] + rig["bones"]["figure_held"].get("keys", [])} - {0}, set())
        self.assertGreater(len({k["angle"] for k in rig["bones"]["figure_arm_l"]["keys"]}), 1, "it still swings a little")
        self.assertTrue(any(n.startswith("figure_arm_l: holding something") for n in run.warnings(step, path.parent)))
        step, path, rig = self.rig(FRONT, "walk", change=lambda root: held(root, ["figure_arm_l", "figure_arm_r"], "figure_body"))
        self.assertEqual(rig["bones"]["figure_held"]["parent"], "figure_body")
        for name in ("figure_arm_l", "figure_arm_r", "figure_held"):        # nor does it nod with the head
            self.assertEqual({k["angle"] for k in rig["bones"][name].get("keys", [])} - {0}, set(), name)

    def test_a_backdrop_is_never_painted_on(self):
        _, clear, _ = self.rig(FRONT, "idle")
        _, path, rig = self.rig(FRONT, "idle", backdrop=(230, 220, 200, 255))
        self.assertEqual(rig["check"], {"loose": [], "gaps": [], "outside": []})
        for name in rig["layers"].values():
            one, two = (Image.open(p.parent / name).convert("RGBa").tobytes() for p in (path, clear))
            self.assertEqual(one, two, name)

    def test_paint_beyond_the_outline_is_reported(self):
        picture, masks = draw(FRONT)
        whole = np.asarray(picture.getchannel("A")) > 0
        disc = picture.copy()
        ImageDraw.Draw(disc).ellipse([2, 2, 22, 22], fill=(230, 220, 200, 255))
        found = check.outside({"figure": picture, "arm": disc}, whole)
        self.assertEqual([o["layer"] for o in found], ["arm"])
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "rig.json"
        path.write_text(json.dumps({"check": {"gaps": [], "outside": found}}))
        got = run.measure({}, path)
        self.assertFalse(got["own_outline"])
        self.assertIn("clear background", got["why"]["own_outline"])

    def test_a_bent_arm_keeps_its_bend_and_takes_its_elbow_from_the_pose(self):
        bent = {**SIDE, "r_elbow": (80, 104), "r_wrist": (126, 104)}
        for move, most in (("idle", 3), ("walk", 25)):
            step, path, rig = self.rig(bent, move, contact={"figure_arm_r": (118, 104)})   # touches the trunk most at the wrist
            self.assertEqual(rig["figure"]["bent"], ["figure_arm_r"])
            arm, lower = rig["bones"]["figure_arm_r"], rig["bones"]["figure_arm_r_lower"]
            self.assertLess(np.hypot(*np.subtract(arm["pivot"], bent["r_shoulder"])), 12)
            self.assertLess(np.hypot(*np.subtract(lower["pivot"], bent["r_elbow"])), 3)
            self.assertEqual({k["angle"] for k in lower["keys"]}, {0})
            self.assertLess(np.ptp([k["angle"] for k in arm["keys"]]), most)
            self.assertEqual(rig["check"]["gaps"], [])
            self.assertIn("bent elbow", " ".join(run.warnings(step, path.parent)))

    def test_a_cape_goes_on_behind_the_legs(self):
        leg, coat = np.zeros((200, 200), bool), np.zeros((200, 200), bool)
        leg[80:180, 90:110] = True
        coat[20:90, 60:140] = True                            # a hem that ends just below the leg's start
        self.assertFalse(figure.before(leg, coat & ~leg)[100:].any())
        coat[20:150, 40:160] = True
        coat[100:104, 80:90] = False                          # a small hole in the mask
        rows = np.flatnonzero(figure.before(leg, coat & ~leg))
        self.assertLessEqual(rows[0], 82)
        self.assertTrue(148 <= rows[-1] <= 152 and len(rows) == np.ptp(rows) + 1)
        down = figure.downwards(figure.before(leg, coat & ~leg))            # its hem never lies over the boots
        self.assertEqual((int(np.flatnonzero(down)[0]), bool(down[rows[0]:].all())), (int(rows[0]), True))
        self.assertFalse(figure.downwards(np.zeros(9, bool)).any())

    def test_a_cape_goes_on_under_an_arm_up_to_the_shoulder(self):
        body, arm = np.zeros((200, 200), bool), np.zeros((200, 200), bool)
        body[20:180, 60:140] = True
        arm[30:120, 130:150] = True                            # it hides the cape's edge, which comes out again below the hand
        for y in range(120, 180):
            body[y, 60:150] = True
        body &= ~arm
        under = figure.cloth_under(body, arm, 160)
        self.assertGreater(under.sum(), .8 * arm.sum())
        self.assertFalse((under & ~arm).any())
        body[120:, 128:] = False                               # with air below the hand nothing goes on there
        self.assertFalse(figure.cloth_under(body, arm, 160).any())

    def test_ink_of_the_arm_does_not_stay_on_the_cape(self):
        body, arm = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
        arm[10:50, 20:30] = True
        body[5:55, 5:55] = True
        body &= ~arm
        lab = np.zeros((60, 60, 3)) + [60, 0, 0]
        lab[10:50, 30:32] = [5, 0, 0]
        ink = figure.outline(lab, body, arm, arm, 3)
        self.assertTrue(ink[12:48, 30:32].all())
        self.assertEqual(ink.sum(), 80)
        self.assertFalse(figure.outline(lab, body, arm, arm & False, 3).any())

    def test_a_sliver_of_cape_on_the_sleeve_goes_back_to_the_cape(self):
        body, arm = np.zeros((80, 80), bool), np.zeros((80, 80), bool)
        arm[10:60, 20:44] = True
        body[60:75, 10:60] = True
        lab = np.zeros((80, 80, 3)) + [30, -30, 20]
        lab[10:60, 24:44] = [35, 30, -40]                      # columns 20-23 of the arm are cape
        got = figure.cloth_on(lab, body, arm, 5)
        self.assertTrue(got[30:58, 20:24].all())
        self.assertFalse(got[:, 24:].any())
        lab[60:75] = [35, 30, -40]                             # a cape in the sleeve's colour takes nothing
        self.assertFalse(figure.cloth_on(lab, body, arm, 5).any())

    def test_the_body_goes_on_behind_what_it_shows_on_both_sides_of(self):
        body, part = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
        part[5:40, 20:40] = True                               # a beard: its upper half is before air
        body[25:55, 5:55] = True
        body &= ~part
        got = figure.across(body, part)
        self.assertTrue(got[25:40, 20:40].all())
        self.assertFalse(got[:25].any())
        body[:, 40:] = False
        body[25:55, 42] = True                                 # a sliver is no body
        self.assertFalse(figure.across(body, part).any())

    def test_a_crumb_at_the_joint_is_not_taken_for_the_limb(self):
        limb = np.zeros((200, 100), bool)
        limb[20:180, 40:60] = limb[4:6, 48:50] = True
        course = figure.Course(limb, np.array([49., 5.]))
        self.assertGreater(course.far, 150)
        self.assertAlmostEqual(course.at(.5)[1], 100, delta=8)

    def test_a_leg_goes_on_behind_a_thing_that_hides_its_middle(self):
        leg, clock = np.zeros((200, 100), bool), np.zeros((200, 100), bool)
        leg[20:180, 40:60] = clock[80:120, 20:90] = True
        under = figure.behind(leg & ~clock, clock)
        self.assertTrue(under[80:120, 40:60].all())
        self.assertEqual(int(under.sum()), 40 * 20)
        self.assertFalse(figure.behind(leg & ~clock, np.zeros_like(leg)).any())

    def test_a_trunk_corner_in_a_bent_elbow_stays_trunk(self):
        arm, trunk = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
        arm[10:60, 10:20] = arm[50:60, 10:70] = True
        trunk[25:50, 20:40] = trunk[60:100, 10:90] = True
        masks = {"arm": arm, "body": trunk}
        figure.pieces([{"name": "arm", "area": 1}, {"name": "body", "area": 1}], masks, "body")
        self.assertEqual(int(masks["arm"].sum()), int(arm.sum()))

    def test_view_and_facing_can_be_set(self):
        _, _, rig = self.rig(SIDE, "walk", view="three_quarter", facing="right")
        self.assertEqual((rig["figure"]["view"], rig["figure"]["from"]), ("three_quarter", "field"))

    def test_joints_from_the_shape_when_there_is_no_pose(self):
        _, masks = draw(FRONT)
        part = {"name": "figure_leg_l", "kind": "leg", "area": 1, "joint": {"x": 112, "y": 140}}
        row, = figure.limbs([part], masks, {}, SIZE)
        self.assertEqual(row["joints"], "shape")
        self.assertLess(np.linalg.norm(row["mid"] - FRONT["l_knee"]), 14)

    def test_hidden_part_uses_its_own_colour_and_only_covered_pixels(self):
        picture, masks = draw(FRONT)
        rgba = np.asarray(picture)
        grown = figure.complete(rgba, masks["figure_body"], figure.capsule(rgba.shape[:2], np.array([120, 70]), np.array([120, 70]), 12))
        new = (grown[..., 3] > 0) & ~masks["figure_body"]
        self.assertTrue(new.any())
        self.assertTrue((rgba[new][:, 3] > 0).all())
        self.assertTrue((grown[new][:, :3] == (220, 110, 60)).all())

    def test_gait_alternates_and_arms_oppose_legs(self):
        near, far = {"word": "leg", "near": True, "side": "r"}, {"word": "leg", "near": False, "side": "l"}
        self.assertAlmostEqual(motion.side("walk", .25, near, 90)["upper"], motion.side("walk", .75, far, 90)["upper"])
        arm = {**near, "word": "arm"}
        self.assertLess(motion.side("walk", 0, arm, 0)["upper"], 0)
        self.assertGreater(motion.side("walk", 0, near, 90)["upper"], 0)


class HiddenPartTests(unittest.TestCase):
    def test_no_frame_is_cut_off_and_both_clips_keep_one_size(self):
        sizes = []
        for move in ("idle", "walk"):
            _, path, rig = WalkTests.rig(self, SIDE, move)
            sizes.append(rig["bones"]["figure_stage"]["scale"])
            for name in rig["clips"][0]["frames"]:
                alpha = np.asarray(Image.open(path.parent / name).getchannel("A"))
                self.assertFalse(alpha[0].any() or alpha[-1].any(), name)
        self.assertEqual(*sizes)

    def test_both_legs_turn_about_one_hidden_hip(self):
        legs = [{"word": "leg", "name": n, "side": n[-1], "joint": np.array(j, float), "mid": np.array(m, float), "tip": np.array(t, float)}
                for n, j, m, t in (("leg_r", (110, 150), (120, 170), (150, 218)), ("leg_l", (90, 150), (80, 170), (60, 218)))]
        body = np.zeros(SIZE[::-1], bool)
        body[60:150, 80:120] = True
        got = figure.share_hip(legs, {}, body, {"view": "side"})
        np.testing.assert_allclose(got["leg_r"], (100, 130))
        np.testing.assert_allclose(got["leg_l"], (100, 130))
        self.assertEqual(figure.share_hip(legs, {}, body, {"view": "front"}), {})

    def test_an_arm_cut_at_the_cuff_gets_its_sleeve(self):
        masks = {"body": np.zeros(SIZE[::-1], bool), "arm_r": np.zeros(SIZE[::-1], bool)}
        masks["body"][60:140, 80:120] = True
        masks["body"][66:78, 120:150] = True                  # the sleeve, in another colour than the shirt
        masks["arm_r"][66:78, 150:180] = True
        lab = np.zeros((*SIZE[::-1], 3))
        lab[66:78, 112:150] = 60
        parts = [{"name": "body", "area": 1, "joint": None}, {"name": "arm_r", "area": 1, "joint": {"x": 150, "y": 72}}]
        points = {"r_shoulder": (116, 72, .9), "r_elbow": (140, 72, .9), "r_wrist": (170, 72, .9)}
        self.assertEqual(figure.sleeves(parts, masks, "body", points, lab), ["arm_r"])
        self.assertTrue(masks["arm_r"][70, 125:180].all())
        self.assertFalse(masks["body"][70, 125:180].any())
        self.assertEqual(parts[1]["joint"], {"x": 116.0, "y": 72.0})

    def test_collar_lines_that_went_to_the_head_come_back_to_the_body(self):
        head, body = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
        head[5:35, 30:70] = True
        body[45:95, 20:80] = True
        body[70, 30:60] = False
        head[70, 30:60] = True
        masks = {"head": head, "body": body}
        figure.strokes([{"name": "body", "area": 1}, {"name": "head", "area": 1}], masks, "body", 4)
        self.assertTrue(masks["body"][70, 30:60].all())
        self.assertFalse(masks["head"][70].any())
        self.assertEqual(int(masks["head"].sum()), 1200)

    def test_a_boot_left_with_the_body_goes_to_its_leg(self):
        masks = {"body": np.zeros((100, 60), bool), "leg_1": np.zeros((100, 60), bool)}
        masks["body"][5:50, 10:50] = masks["body"][80:95, 15:30] = masks["body"][2:4, 50:58] = True
        masks["leg_1"][50:80, 18:28] = True
        parts = [{"name": "body", "area": 1}, {"name": "leg_1", "area": 1}]
        figure.pieces(parts, masks, "body")
        self.assertTrue(masks["leg_1"][80:95, 15:30].all())
        self.assertFalse(masks["body"][80:95].any())
        self.assertTrue(masks["body"][2:4, 50:58].all())          # a scrap that touches no limb stays
        self.assertEqual(parts[1]["area"], 300 + 225)

    def test_trousers_seen_beside_an_apron_stand_straight(self):
        leg = np.zeros((200, 120), bool)
        leg[60:120, 20:30] = leg[120:190, 20:55] = True           # a strip up to the waist, then the whole leg
        points = {"r_hip": (45, 80, .5), "r_knee": (28, 70, .3), "r_ankle": (38, 170, .7)}
        row, = figure.limbs([{"name": "leg_r", "area": 1, "joint": {"x": 25, "y": 60}}], {"leg_r": leg}, points, (120, 200), upright=True)
        self.assertEqual(row["joints"], "shape")                  # that knee lies above the hip
        np.testing.assert_allclose(row["root"], (45, 80))
        np.testing.assert_allclose(row["mid"], (row["root"] + row["end"]) / 2)
        self.assertGreater(row["half"], 12)                       # as wide as the leg, not as the strip

    def test_hidden_thigh_repeats_its_own_cloth_and_never_the_shoe(self):
        rgba, own, room = np.zeros((100, 40, 4), np.uint8), np.zeros((100, 40), bool), np.zeros((100, 40), bool)
        own[50:95, 10:30], room[10:50, 5:35] = True, True
        rgba[10:95, 5:35] = (9, 9, 9, 255)
        rgba[50:80, 10:30] = (200, 180, 90, 255)
        rgba[60:62, 10:30] = (120, 90, 40, 255)
        rgba[80:95, 10:30] = (90, 40, 10, 255)
        out, drawn = figure.extended(rgba, own, room, np.array([20., 50.]), np.array([0., 1.]), 2, 20, 8)
        self.assertTrue(drawn[10:50, 10:30].all())
        self.assertFalse(drawn[:, :10].any() or drawn[:, 30:].any())       # no wider than the leg that is seen
        self.assertEqual({tuple(c) for c in out[drawn][:, :3]}, {(200, 180, 90), (120, 90, 40)})

    def test_a_limb_that_came_off_is_open(self):
        frame = np.zeros((60, 60), np.uint8)
        frame[5:55, 25:35] = 255
        path = np.stack([np.full(40, 30.), np.linspace(8, 50, 40)], 1)
        self.assertEqual(check.breaks([frame], "leg", [path]), [])
        frame[25:32] = 0
        self.assertEqual(check.breaks([frame], "leg", [path])[0]["joint"], "leg")


class CheckTests(unittest.TestCase):
    def test_a_piece_that_leaves_what_it_touched_is_told(self):
        def paint(*boxes):
            a = np.zeros((200, 200), np.uint8)
            for y0, y1, x0, x1 in boxes:
                a[y0:y1, x0:x1] = 255
            return Image.merge("RGBA", [Image.fromarray(a)] * 4)
        # The arm on the left also holds the hand of the arm on the right, which is part of the body here.
        layers = {"body": paint((40, 160, 70, 130), (60, 100, 130, 150)), "arm": paint((60, 100, 40, 70), (100, 115, 132, 148)), "hat": paint((20, 40, 80, 120))}
        bones = {"stage": {"parent": None}, "body": {"parent": "stage"}, "arm": {"parent": "body"}, "hat": {"parent": "body"}}
        found, masks = check.pieces(layers, list(layers), bones, {"arm": (66, 65, 10)})
        self.assertEqual([(p["part"], int(p["mask"].sum())) for p in found], [("arm", 15 * 16), ("hat", 20 * 40)])

        def moved(by):
            return lambda name, mask: np.roll(masks[name] > 127 if mask is None else mask, by if name == "arm" else 0, axis=0)
        self.assertEqual(check.loose(found, moved(0), 0), [])
        self.assertEqual(check.loose(found, moved(20), 3), [{"part": "arm", "frame": 3, "contact": 0.0}])
        rest = np.maximum.reduce(list(masks.values()))
        apart = rest.copy()
        apart[100:115, 132:148], apart[170:185, 132:148] = 0, 255
        self.assertEqual(check.adrift([rest, apart], rest), [{"part": "figure", "frame": 1, "pieces": 2}])

    def test_scissor_walk_is_refused(self):
        swing = [np.sin(2 * np.pi * i / 8) * 20 for i in range(8)]
        feet = {"a": [[80 - s, 220 - abs(s) / 5] for s in swing], "b": [[120 + s, 220 - abs(s) / 5] for s in swing]}
        got = check.steps(feet, 200)
        self.assertFalse(got["ok"])
        self.assertIn("the legs mirror each other", got["why"])
        self.assertEqual(sum("never leaves" in w for w in got["why"]), 2)

    def test_one_dragging_foot_is_refused(self):
        lift = [0, 5, 9, 5, 0, 0, 0, 0]
        feet = {"a": [[80, 220 - v] for v in lift], "b": [[120, 220]] * 8}
        self.assertEqual(check.steps(feet, 200)["why"], ["b never leaves the ground while the other foot stands"])
        self.assertTrue(check.steps({**feet, "b": [[120, 220 - v] for v in lift[4:] + lift[:4]]}, 200)["ok"])

    def test_hard_cut_opens_at_the_joint_and_is_seen(self):
        rest = np.zeros((120, 120), np.uint8)
        rest[20:60, 30:90] = 255
        rest[60:110, 45:75] = 255
        body, leg = Image.fromarray(np.where(np.arange(120)[:, None] < 60, rest, 0)), Image.fromarray(np.where(np.arange(120)[:, None] < 60, 0, rest))
        bones = {"body": {"pivot": [60, 20]}, "leg": {"pivot": [60, 60], "parent": "body", "keys": [{"frame": 0, "angle": 0}, {"frame": 1, "angle": 14}]}}
        step = {"bones": bones, "count": 2, "loop": False}
        joint = {"bone": "leg", "parent": "body", "at": [60, 60], "radius": 15}
        frames, timeline = [], [run.pose(step, i) for i in range(2)]
        for world in timeline:
            inverse = np.linalg.inv(world["leg"])[:2].ravel()
            frames.append(np.maximum(np.asarray(body), np.asarray(leg.transform(leg.size, Image.Transform.AFFINE, tuple(inverse), Image.Resampling.BILINEAR))))
        self.assertEqual({r["frame"] for r in check.gaps(frames, rest, [joint], timeline)}, {1})


if __name__ == "__main__":
    unittest.main()
