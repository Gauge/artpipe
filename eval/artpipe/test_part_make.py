"""part_make: one part off a thing, with what lies beneath it and the run-ons at its joint. Drawn shapes only, no model."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
import part_make  # noqa: E402

H, W = 160, 200


def ground():
    g = np.zeros((H, W, 3), np.uint8)
    g[:] = (190, 200, 210)
    g[..., 0] += (np.arange(W)//10).astype(np.uint8)
    return g


def paint(boxes, base=None):
    """A picture and its masks from {name: (x0, y0, x1, y1, colour)}, back to front."""
    pic, masks = (ground() if base is None else base.copy()), {}
    for name, (x0, y0, x1, y1, colour) in boxes.items():
        pic[y0:y1, x0:x1] = colour
        for m in masks.values():
            m[y0:y1, x0:x1] = False
        masks[name] = np.zeros((H, W), bool)
        masks[name][y0:y1, x0:x1] = True
    return pic, masks


def layer(pic, mask):
    return part_make.cut(pic, mask, hard=True)


def behind_of(pic, body):
    out = ground()
    out[body] = pic[body]
    out[body & (np.abs(pic.astype(int) - ground()).max(axis=2) < 9)] = (150, 90, 40)
    return out


def turned(res, angle, base):
    """The two layers with the part turned about its joint."""
    import cv2
    m = cv2.getRotationMatrix2D(tuple(res["joint"]["at"]), angle, 1)
    a = res["part"].astype(np.float32)
    a[..., :3] *= a[..., 3:]/255
    a = cv2.warpAffine(a, m, (W, H))
    a[..., :3] = np.where(a[..., 3:] > 0, a[..., :3]*255/np.maximum(a[..., 3:], 1e-3), 0)
    p = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    pair = (res["rest"], p) if res["order"] == "part over rest" else (p, res["rest"])
    return part_make.over(base, *pair)


class PartMakeTests(unittest.TestCase):
    def test_wide_joint_draft_keeps_the_hole_and_passes_neighbouring_paint(self):
        from unittest.mock import patch
        import layer_fill_shared

        body = np.zeros((640, 780, 4), np.uint8)
        body[35:600, 70:710] = (160, 90, 55, 255)
        hole = np.zeros(body.shape[:2], bool)
        hole[295:330, 390:423] = True
        words = "Continue the matte metal in the painted place."
        with patch.object(layer_fill_shared, "fill_behind", return_value={}) as fill:
            part_make._drawn(body, hole, {"words": words, "hole_prompt": words, "wide": True})
        args, options = fill.call_args
        self.assertEqual((options["show_target"], options["hole_prompt"]), ("hole", words))
        context = options["crop_context"]
        self.assertFalse(np.any(context & args[1]))
        self.assertTrue(context.any())
        tight, _ = layer_fill_shared.tight_crop_box(args[1], args[0].shape[:2])
        wider, _ = layer_fill_shared.tight_crop_box(args[1], args[0].shape[:2], behind_mask=context)
        self.assertLessEqual(wider[0], tight[0])
        self.assertGreater(wider[2] - wider[0], tight[2] - tight[0])

    def rest_is_source(self, res, pic, base):
        pair = [res["rest"], res["part"]] if res["order"] == "part over rest" else [res["part"], res["rest"]]
        out = part_make.over(base, *pair, *([] if res["at_rest"] is None else [res["at_rest"]]))
        self.assertEqual(int(np.abs(out.astype(int) - pic).max()), 0)

    def knee(self, dx=0):
        pic, m = paint({"leg": (80+dx, 20, 110+dx, 140, (60, 60, 90))})
        part = m["leg"].copy()
        part[:80] = False
        return pic, m["leg"], part

    def test_one_surface_stays_closed_at_both_ends_of_the_turn(self):
        for dx in (0, 40):
            pic, leg, part = self.knee(dx)
            res = part_make.make_part(pic, layer(pic, leg), part, {"at": [95+dx, 80], "front": "rest"}, ground(), hard=True)
            self.rest_is_source(res, pic, ground())
            for angle in (-15, 15):
                out = turned(res, angle, ground())
                self.assertLess(int(out[74:87, 88+dx:102+dx, 0].max()), 100)      # no ground shows in the knee

    def test_a_cover_lends_no_colour_to_what_goes_in_beneath_it(self):
        pic, m = paint({"arm": (30, 70, 120, 90, (200, 140, 110)), "sleeve": (100, 60, 170, 100, (30, 60, 150))})
        res = part_make.make_part(pic, layer(pic, m["arm"] | m["sleeve"]), m["arm"], {"at": [115, 80], "kind": "cover", "front": "rest"}, ground(), hard=True)
        self.rest_is_source(res, pic, ground())
        made = res["made"]["part"]
        self.assertGreater(int(made.sum()), 200)
        self.assertTrue((res["part"][made][:, 0] > 150).all())
        self.assertFalse((made & ~m["sleeve"]).any())
        self.assertEqual(res["order"], "rest over part")

    def test_what_is_far_from_the_part_comes_back_byte_for_byte(self):
        pic, leg, part = self.knee()
        person = layer(pic, leg)
        person[30:40, 80:110, 3] = 77                                        # an earlier round's soft place
        res = part_make.make_part(pic, person, part, {"at": [95, 80], "front": "rest"}, ground(), hard=True)
        np.testing.assert_array_equal(res["rest"][:50], person[:50])
        self.assertIsNone(part_make.make_part(pic, layer(pic, leg), part, {"at": [95, 80], "front": "rest"}, ground(), hard=True)["at_rest"])

    def scene(self):
        body = {"body": (60, 30, 120, 150, (40, 120, 60))}
        behind, _ = paint(body)
        pic, m = paint({**body, "arm": (50, 50, 80, 130, (210, 60, 60))})
        return pic, m, behind

    def test_a_part_over_the_thing_asks_for_a_drawing_and_takes_the_chosen_one(self):
        pic, m, behind = self.scene()
        person = layer(pic, m["body"] | m["arm"])
        joint = {"at": [65, 62]}
        bare = part_make.make_part(pic, person, m["arm"], joint, ground(), hard=True)
        self.assertTrue(bare["needs_drawing"])
        self.assertTrue(bare["covered"][100, 70])
        res = part_make.make_part(pic, person, m["arm"], joint, ground(), behind=behind, hard=True)
        self.assertFalse(res["needs_drawing"])
        self.rest_is_source(res, pic, ground())
        self.assertEqual(tuple(res["rest"][110, 70]), (40, 120, 60, 255))
        self.assertEqual(int(res["rest"][110, 54, 3]), 0)                       # beside the body the ground is no body
        np.testing.assert_array_equal(res["picture"][110, 54], ground()[110, 54])

    def test_an_arm_that_the_draft_drew_anew_is_not_taken_for_the_body(self):
        pic, m, behind = self.scene()
        new, _ = paint({"new": (52, 90, 66, 128, (210, 60, 60))}, behind)
        rest = np.zeros((H, W), bool)
        rest[30:150, 66:120] = True
        res = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), m["arm"], {"at": [65, 62]}, ground(), behind={"picture": new, "rest": rest}, hard=True)
        red = (res["rest"][..., 3] > 0) & (res["rest"][..., 0] > 150) & (np.hypot(*(np.mgrid[:H, :W] - np.array([62, 65])[:, None, None])) > 20)
        self.assertEqual(int(red.sum()), 0)

    def test_a_returned_part_is_divided_again(self):
        pic, m, behind = self.scene()
        arm = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), m["arm"], {"at": [65, 62]}, ground(), behind=behind, hard=True)
        lower = m["arm"].copy()
        lower[:95] = False
        res = part_make.make_part(pic, arm["part"], lower, {"at": [65, 95], "front": "rest"}, arm["picture"], hard=True)
        out = part_make.over(ground(), arm["rest"], res["part"], res["rest"])
        self.assertEqual(int(np.abs(out.astype(int) - pic).max()), 0)

    def test_a_lid_and_a_wheel_turn_whole_and_keep_their_plane(self):
        inside, _ = paint({"chest": (40, 80, 160, 140, (120, 80, 40)), "hollow": (45, 60, 155, 85, (20, 15, 10))})
        pic, m = paint({"chest": (40, 80, 160, 140, (120, 80, 40)), "lid": (40, 50, 160, 85, (150, 100, 50))})
        hollow = {"picture": inside, "rest": (inside != ground()).any(axis=2)}
        plane = [[40, 50], [160, 50], [160, 85], [40, 85]]
        res = part_make.make_part(pic, layer(pic, m["chest"] | m["lid"]), m["lid"],
                                  {"at": [100, 50], "kind": "hinge", "plane": plane, "size": [120, 35], "range": [-90, 0]}, ground(), behind=hollow, hard=True)
        self.assertEqual(res["joint"]["plane"], plane)
        self.assertEqual(res["joint"]["size"], [120, 35])
        self.assertEqual(int(res["made"]["part"].sum()), 0)
        self.assertEqual(tuple(res["rest"][70, 100, :3]), (20, 15, 10))
        self.rest_is_source(res, pic, ground())
        wheel = part_make.make_part(pic, layer(pic, m["chest"] | m["lid"]), m["lid"], {"at": [100, 68], "kind": "axle"}, ground(), behind=hollow, hard=True)
        self.assertEqual(int(wheel["made"]["part"].sum()), 0)
        json.dumps(wheel["joint"])

    def test_the_joint_is_plain_numbers_and_wrong_ones_are_named(self):
        pic, leg, part = self.knee()
        res = part_make.make_part(pic, layer(pic, leg), part, {"at": [95, 80], "front": "rest"}, ground(), hard=True)
        json.dumps(res["joint"])
        for joint, word in (({"at": [95, 80], "kind": "knee"}, "kind"), ({"at": [95]}, "at"), ({"at": [95, 80], "range": [9, 3]}, "range")):
            with self.assertRaisesRegex(ValueError, word):
                part_make.make_part(pic, layer(pic, leg), part, joint, ground(), hard=True)
        with self.assertRaisesRegex(ValueError, "does not lie on the thing"):
            part_make.make_part(pic, layer(pic, leg), np.zeros((H, W), bool), None, ground(), hard=True)

    def test_a_fade_stays_on_the_surface_of_the_seam(self):
        pic, m = paint({"shirt": (50, 90, 150, 150, (30, 60, 150)), "neck": (85, 60, 115, 96, (200, 140, 110)), "head": (75, 20, 125, 70, (200, 140, 110))})
        res = part_make.make_part(pic, layer(pic, m["shirt"] | m["neck"] | m["head"]), m["head"], {"at": [100, 72]}, ground(), hard=False)
        faded = res["made"]["part"]
        self.assertTrue(faded.any())
        self.assertEqual(int((faded & m["shirt"]).sum()), 0)
        self.assertGreater(int((faded & m["neck"]).sum()), 100)

    def test_no_run_on_stands_out_at_either_end_of_the_turn(self):
        import cv2
        shapes = [({"arm": (30, 70, 120, 90, (200, 140, 110)), "sleeve": (100, 60, 170, 100, (30, 60, 150))}, "arm", {"at": [112, 86], "kind": "cover", "front": "rest"}),
                  ({"body": (80, 30, 140, 150, (40, 120, 60)), "arm": (60, 40, 85, 130, (40, 120, 60))}, "arm", {"at": [78, 52]}),
                  ({"neck": (85, 60, 115, 130, (200, 140, 110)), "head": (70, 20, 130, 75, (200, 140, 110))}, "head", {"at": [100, 70], "kind": "cover"})]
        for boxes, name, joint in shapes:
            pic, m = paint(boxes)
            whole = np.logical_or.reduce(list(m.values()))
            res = part_make.make_part(pic, layer(pic, whole), m[name], joint, ground())
            j, front = res["joint"], res["order"] == "part over rest"
            layer_, seen = (res["rest"], whole & ~m[name]) if front else (res["part"], m[name])
            made = ((layer_[..., 3] > 127) & ~seen).astype(np.uint8)
            self.assertTrue(made.any())
            disc = np.hypot(*(np.mgrid[:H, :W] - np.array(j["at"][::-1])[:, None, None])) <= j["radius"] + 1
            for angle in (-15, 15):
                spun = cv2.warpAffine(made, cv2.getRotationMatrix2D(tuple(j["at"]), angle, 1), (W, H), flags=cv2.INTER_NEAREST) > 0
                self.assertLessEqual(int((spun & ~whole & ~disc).sum()), 2, name)

    def test_no_slit_stays_between_a_limb_and_its_run_on(self):
        import cv2
        pic, leg = ground(), np.zeros((H, W), np.uint8)
        cv2.ellipse(leg, (100, 110), (30, 16), 20, 0, 360, 1, -1)
        shoe, trouser = leg > 0, np.zeros((H, W), bool)
        trouser[20:104, 78:122] = True
        shoe &= ~trouser
        pic[shoe], pic[trouser] = (120, 70, 30), (50, 60, 90)
        res = part_make.make_part(pic, layer(pic, shoe | trouser), shoe, {"at": [100, 98], "kind": "cover", "front": "rest"}, ground())
        from scipy import ndimage
        whole = res["part"][..., 3] > 127
        cracks = ndimage.binary_closing(whole, iterations=2) & ~whole & ndimage.binary_dilation(shoe, iterations=4) & trouser
        self.assertLess(int(cracks.sum()), 3)

    def test_a_limb_beside_the_thing_needs_no_drawing(self):
        pic, m = paint({"body": (60, 20, 140, 80, (40, 120, 60)), "other": (110, 80, 135, 150, (40, 120, 60)), "leg": (65, 78, 90, 150, (40, 120, 60))})
        whole = m["body"] | m["other"] | m["leg"]
        self.assertFalse(part_make.make_part(pic, layer(pic, whole), m["leg"], {"at": [77, 80]}, ground(), hard=True)["needs_drawing"])

    def test_a_limb_with_its_pivot_deep_under_a_cover_stays_whole(self):
        pic, m = paint({"leg": (85, 60, 115, 155, (200, 140, 110)), "shirt": (50, 10, 150, 100, (30, 60, 150))})
        res = part_make.make_part(pic, layer(pic, m["leg"] | m["shirt"]), m["leg"], {"at": [100, 60], "kind": "cover", "front": "rest"}, ground())
        for angle in (-15, 15):
            import cv2
            spun = cv2.warpAffine(res["part"][..., 3], cv2.getRotationMatrix2D((100, 60), angle, 1), (W, H))
            row = np.flatnonzero(spun[102] > 127)               # right under the hem it is as wide as farther down
            low = np.flatnonzero(spun[125] > 127)
            self.assertLessEqual(abs(len(row) - len(low)), 2)

    def test_wrong_shapes_are_named_and_an_unused_draft_is_said(self):
        pic, m, _ = self.scene()
        person = layer(pic, m["body"] | m["arm"])
        for joint, more, word in (({"at": 50}, {}, "joint.at"), ({"at": [65, 62], "range": 9}, {}, "joint.range"),
                                  ({"at": [65, 62]}, {"behind": ground()[:20, :20]}, "behind")):
            with self.assertRaisesRegex(ValueError, word):
                part_make.make_part(pic, person, m["arm"], joint, ground(), hard=True, **more)
        with self.assertRaisesRegex(ValueError, "joint must be"):
            part_make.make_part(pic, person, m["arm"], ["at"], ground())
        with self.assertRaisesRegex(ValueError, "'frnot'; did you mean 'front'"):
            part_make.make_part(pic, person, m["arm"], {"at": [65, 62], "frnot": "rest"}, ground())
        with self.assertRaisesRegex(ValueError, "person"):
            part_make.make_part(pic, pic, m["arm"], {"at": [65, 62]}, ground())
        res = part_make.make_part(pic, person, m["arm"], {"at": [65, 62], "front": "rest"}, ground(), behind=ground(), hard=True)
        self.assertTrue(any("behind" in n["text"] for n in res["notes"]))

    def test_every_given_pixel_stays_with_a_hard_part_and_a_tiny_part_stays(self):
        pic, m, _ = self.scene()
        x, y = np.argwhere(m["body"] & ~m["arm"])[-1][::-1]
        two = m["arm"].copy()
        two[y-1:y+1, x-3:x+1] = True
        for hard in (True, False):
            res = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), two, {"at": [65, 62]}, ground(), hard=hard)
            self.assertTrue((res["part"][two & ~m["arm"], 3] > 0).all())
            self.assertTrue(any("too small" in n["text"] for n in res["notes"]))
        one = np.zeros_like(two)
        one[y, x] = True
        res = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), one, None, ground())
        self.assertTrue(res["part"][y, x, 3])

    def test_a_draft_that_changed_the_thing_lends_it_no_colour(self):
        pic, m, _ = self.scene()
        body = m["body"] & ~m["arm"]
        draft, _ = paint({"other": (60, 30, 120, 150, (215, 165, 19))})
        res = part_make.make_part(pic, layer(pic, body | m["arm"]), m["arm"], {"at": [65, 62], "kind": "hinge"}, ground(),
                                  behind={"picture": draft, "rest": m["body"] | m["arm"] & (np.arange(W) >= 60)})
        kept = body & (res["part"][..., 3] == 0)
        self.assertGreater(kept.sum(), .95*body.sum())
        self.assertTrue((res["rest"][kept, :3] == pic[kept]).all())
        res = part_make.make_part(pic, layer(pic, body | m["arm"]), m["arm"], {"at": [65, 62], "kind": "hinge"}, ground(), behind=draft)
        self.assertFalse((res["rest"][..., 3] > 0)[80:120, 62:72].any())
        self.assertTrue(any("colours the rest does not have" in n["text"] for n in res["notes"]))

    def test_a_bar_on_a_narrow_post_leaves_no_bar_behind(self):
        base = ground()
        post, bar = np.zeros(base.shape[:2], bool), np.zeros(base.shape[:2], bool)
        post[40:150, 95:105] = bar[70:80, 40:160] = True
        pic = base.copy()
        post &= ~bar
        pic[post], pic[bar] = (90, 60, 40), (200, 60, 50)
        res = part_make.make_part(pic, layer(pic, post | bar), bar, {"at": [100, 75], "kind": "axle"}, base)
        self.assertFalse((res["rest"][..., 3] > 0)[bar].any())
        self.assertTrue(res["needs_drawing"])

    def test_a_mark_of_the_thing_beside_the_part_stays_with_it(self):
        pic, m, behind = self.scene()
        mark = np.zeros((H, W), bool)
        mark[60:120, 80:83] = True                                  # a blue trim on the body, right beside the arm; the draft lost it
        pic[mark] = (58, 87, 175)
        res = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), m["arm"], {"at": [65, 52], "kind": "hinge"}, ground(),
                                  behind={"picture": behind, "rest": m["body"] | m["arm"] & (np.arange(W) >= 60)})
        self.assertTrue((res["rest"][mark, 3] == 255).all())
        self.assertTrue((res["rest"][mark, :3] == (58, 87, 175)).all())

    def test_the_shoulder_goes_on_in_one_curve(self):
        import cv2
        yy, xx = np.mgrid[:H, :W]
        shape = np.zeros((H, W), np.uint8)
        cv2.fillPoly(shape, [np.array([(40, 40), (80, 40), (105, 46), (122, 60), (134, 90), (146, 140), (118, 140), (110, 96), (110, 150), (40, 150)])], 255)
        whole = cv2.GaussianBlur(shape, (0, 0), 3) > 127
        part = whole & (xx > 94 + (yy - 40)*.27) & (yy < 145) & ((xx > 111) | (yy < 98))
        body = whole & ~part | whole & (xx < 111)
        pic = ground()
        pic[whole] = (150, 90, 40)
        res = part_make.make_part(pic, layer(pic, whole), part, {"at": [115, 74]}, ground(), behind={"picture": behind_of(pic, body), "rest": body})
        for angle in (-15, 15):
            out = np.abs(turned(res, angle, ground()).astype(int) - ground()).max(axis=2) > 40
            band = out[:, 84:122]
            top = np.argmax(band, axis=0)
            self.assertLessEqual(int(np.abs(np.diff(top, 2)).max()), 4, angle)      # no notch and no corner on the way over

    def test_the_dark_line_towards_a_new_arm_is_not_of_the_body(self):
        pic, m, behind = self.scene()
        new, _ = paint({"new": (52, 70, 66, 128, (40, 120, 60)), "line": (66, 70, 69, 128, (5, 12, 6))}, behind)
        rest = m["body"] | m["arm"] & (np.arange(W) >= 67)
        res = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), m["arm"], {"at": [65, 52], "kind": "hinge"}, ground(), behind={"picture": new, "rest": rest})
        fill = res["rest"][80:120, 67:78]
        self.assertGreater(int(fill[fill[..., 3] > 127][:, 1].min()), 90)

    def test_a_draft_of_another_tone_leaves_no_step(self):
        pic, m, behind = self.scene()
        dull = np.where(m["body"][..., None] | m["arm"][..., None] & (np.arange(W) >= 60)[None, :, None], (behind*.8).astype(np.uint8), behind)
        res = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), m["arm"], {"at": [65, 52], "kind": "hinge"}, ground(),
                                  behind={"picture": dull, "rest": m["body"] | m["arm"] & (np.arange(W) >= 60)})
        row = res["rest"][100, 66:100, 1].astype(int)
        self.assertLessEqual(int(np.abs(np.diff(row)).max()), 4)

    def test_the_given_radius_says_how_far_the_thing_goes_on(self):
        pic, m = paint({"post": (60, 70, 140, 150, (60, 60, 90)), "cap": (60, 20, 140, 70, (200, 60, 60))})
        both, made = m["post"] | m["cap"], []
        for r in (None, 12):
            res = part_make.make_part(pic, layer(pic, both), m["cap"], {"at": [100, 72], "kind": "cover", **({"radius": r} if r else {})}, ground(), hard=True)
            self.rest_is_source(res, pic, ground())
            made.append(res["made"]["rest"])
        ys, xs = np.nonzero(made[1])
        self.assertGreater(made[0].sum(), 2*made[1].sum())
        self.assertTrue(len(ys) and (np.hypot(xs - 100, ys - 72) <= 15).all())
        with self.assertRaisesRegex(ValueError, "joint.radius"):
            part_make.make_part(pic, layer(pic, both), m["cap"], {"at": [100, 72], "radius": 0}, ground(), hard=True)

    def test_loose_bits_of_a_part_and_of_a_draft_stay_with_nothing_else(self):
        pic, m, behind = self.scene()
        all_, y, x = m["body"] | m["arm"], 129, 53       # the end of the arm, beside the body
        part = m["arm"].copy()
        part[y-2:y+1, x-1:x+2] = False          # the finder left out a bit at the end of the arm
        rest = m["body"].copy()
        rest[y-8:y-6, x-1:x+1] = True           # and saw a crumb in the draft
        res = part_make.make_part(pic, layer(pic, all_), part, {"at": [65, 62]}, ground(), behind={"picture": behind, "rest": rest}, hard=True)
        self.assertEqual(int((res["rest"][y-10:y+1, x-4:x+5, 3] > 0).sum()), 0)
        self.assertEqual(int(res["part"][y, x, 3]), 255)

    def test_the_line_between_two_belongs_to_the_one_in_front(self):
        ink = (12, 12, 12)
        pic, m = paint({"line_b": (56, 66, 144, 154, ink), "body": (60, 70, 140, 150, (120, 30, 60)),
                        "line_h": (76, 16, 124, 84, ink), "head": (80, 20, 120, 80, (230, 190, 160))})
        body, head = m["line_b"] | m["body"], m["line_h"] | m["head"]
        given = head.copy()
        given[80:84] = False            # the finder gave the line below the head to the body
        given[66:70, 60:76] = True      # and a piece of the line of the body to the head
        res = part_make.make_part(pic, layer(pic, body | head), given, {"at": [100, 80], "kind": "cover", "front": "part"}, ground(), hard=True)
        self.rest_is_source(res, pic, ground())
        self.assertGreater((res["part"][81:83, 82:118, 3] > 0).mean(), .9)
        self.assertLess((res["part"][66:70, 60:70, 3] > 0).mean(), .1)
        self.assertGreater((res["rest"][66:70, 60:70, 3] > 0).mean(), .9)

    def test_a_thing_goes_on_behind_what_stays(self):
        pic, m = paint({"body": (60, 30, 120, 150, (40, 120, 60)), "desk": (20, 100, 180, 160, (90, 70, 50))})
        whole = np.zeros((H, W), bool)
        whole[30:150, 60:120] = True
        clean, _ = paint({"body": (60, 30, 120, 150, (40, 120, 60))})
        res = part_make.carried_behind(pic, layer(pic, m["body"]), m["desk"], {"picture": clean, "rest": whole})
        self.assertTrue((res["person"][102:146, 64:116, 3] == 255).all())
        self.assertLessEqual(int(np.abs(res["person"][102:146, 64:116, :3].astype(int) - (40, 120, 60)).max()), 2)
        self.assertTrue((res["person"][30:97] == layer(pic, m["body"])[30:97]).all())
        torn = layer(pic, m["body"])
        torn[98:100] = 0            # the cutout stopped short of the desk
        mended = part_make.carried_behind(pic, torn, m["desk"], {"picture": clean, "rest": whole})
        self.assertTrue((mended["person"][96:104, 64:116, 3] == 255).all())
        slim, wall = whole.copy(), clean.copy()
        slim[:, 60:63] = False
        wall[:, 60:63] = ground()[:, 60:63]
        narrow = part_make.carried_behind(pic, layer(pic, m["body"]), m["desk"], {"picture": wall, "rest": slim})
        self.assertLessEqual(int(np.abs(narrow["person"][97:100, 61:116, :3].astype(int) - (40, 120, 60)).max()), 3)
        plain = part_make.carried_behind(pic, layer(pic, m["body"]), m["desk"], depth=20)
        self.assertTrue((plain["person"][102:115, 64:116, 3] == 255).all())
        self.assertEqual(int(plain["person"][125:, :, 3].max()), 0)
        self.assertEqual(int(plain["person"][102:, :56, 3].max()), 0)
        self.assertIn("carried on straight", plain["notes"][0]["text"])
        apart = part_make.carried_behind(pic, layer(pic, m["body"]), np.zeros((H, W), bool))
        self.assertFalse(apart["made"].any())

    def test_a_half_clear_rim_stays_half_clear(self):
        pic, m, _ = self.scene()
        all_, rim = m["body"] | m["arm"], np.zeros(pic.shape[:2], bool)
        ys, xs = np.nonzero(m["arm"])
        rim[ys.max(), xs.min():xs.max()] = m["arm"][ys.max(), xs.min():xs.max()]
        clear = np.where(rim, 96, np.where(all_, 255, 0)).astype(np.uint8)
        res = part_make.make_part(np.dstack([pic, clear]), all_, m["arm"], {"at": [65, 62]}, ground(), hard=True)
        out, want = part_make.over(ground(), res["rest"], res["part"]), part_make.over(ground(), np.dstack([pic, clear]))
        self.assertLessEqual(int(np.abs(out[rim].astype(int) - want[rim]).max()), 1)

    def test_drafts_come_back_for_a_choice_and_nothing_is_taken(self):
        from unittest import mock
        import layer_fill_shared

        pic, m, behind = self.scene()
        seen = {}

        def fill(picture, hole, name, **k):
            seen.update(k, shape=picture.shape)
            clean = picture.copy()
            clean[hole] = clean[-1, -1]
            return {"candidates": [{"id": "whole_1", "image": clean}, {"id": "whole_2", "image": picture}]}

        with mock.patch.object(layer_fill_shared, "fill_behind", fill):
            res = part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), m["arm"], {"at": [65, 62]}, ground(), draw={"words": "a green body", "seed": 5, "runner": len})
        self.assertIsNone(res["part"])
        self.assertEqual([d["picture"].shape for d in res["drafts"]], [(H, W, 3)]*2)
        self.assertEqual((seen["seeds"], seen["runner"], seen["shape"][0] < H), ((5, 6), len, False if seen["shape"][0] == H else True))
        self.assertEqual((seen["show_target"], seen["prompt"]), ("hole", None))      # the model does not see the part it would draw again
        with mock.patch.object(layer_fill_shared, "fill_behind", fill):
            for way, prompt in (("hole", None), ("words", "Take it off.")):
                part_make.make_part(pic, layer(pic, m["body"] | m["arm"]), m["arm"], {"at": [65, 62]}, ground(), draw={"words": "a green body", "prompt": "Take it off.", "way": way})
                self.assertEqual((seen["show_target"], seen["prompt"]), (way, prompt))

    def _assert_same_result(self, got, ref, keys=("part", "rest", "picture", "at_rest", "made", "joint", "covered", "order", "needs_drawing", "notes")):
        for k in keys:
            a, b = got.get(k), ref.get(k)
            if isinstance(a, dict) and k == "made":
                self.assertEqual(set(a), set(b))
                for sk in a:
                    np.testing.assert_array_equal(a[sk], b[sk], err_msg=f"made.{sk} differs")
            elif isinstance(a, np.ndarray):
                np.testing.assert_array_equal(a, b, err_msg=f"{k} differs")
            else:
                self.assertEqual(a, b, f"{k} differs")

    def test_windowed_and_widened_match_full_canvas_to_the_byte(self):
        # Large canvas where the part and joint sit in a small window far from the borders.
        h, w = 512, 512
        yy, xx = np.mgrid[:h, :w]
        rng = np.random.default_rng(11)
        bg = rng.integers(120, 150, (h, w, 3), dtype=np.uint8)
        torso = ((xx - 260) ** 2 / 55 ** 2 + (yy - 260) ** 2 / 110 ** 2) <= 1.0
        arm = ((xx - 195) ** 2 / 24 ** 2 + (yy - 245) ** 2 / 72 ** 2) <= 1.0
        sleeve = (xx >= 295) & (xx < 410) & (yy >= 210) & (yy < 252)

        # 1. Cover joint with behind draft + outside-person diff (exercises _toned, _unshaded, _hidden_rest, cut, at_rest)
        pic1 = bg.copy()
        pic1[torso] = (170, 90, 80)
        pic1[arm] = (85, 135, 180)
        pic1[12:30, 12:30] = (240, 210, 40)
        draft1 = bg.copy()
        draft1[torso] = (176, 95, 85)
        person1 = np.zeros((h, w, 4), np.uint8)
        m1 = torso | arm
        person1[m1, :3], person1[m1, 3] = pic1[m1], 255

        # 2. Same joint with dark ink lines + soft alpha rim (exercises _lines, _one_surface, shared)
        pic2 = bg.copy()
        pic2[torso | sleeve] = (110, 145, 185)
        ink = ((np.abs(yy - 211) <= 1) | (np.abs(yy - 250) <= 1)) & (xx >= 295) & (xx < 410)
        pic2[ink] = (20, 22, 24)
        a2 = np.zeros((h, w), np.uint8)
        a2[torso | sleeve] = 255
        a2[209:210, 295:410] = 128
        a2[252:253, 295:410] = 128
        person2 = np.dstack([pic2, a2])

        # 3. Cover joint with front="rest" (exercises carried_on run-on on part)
        joint3 = {"at": [308, 230], "kind": "cover", "front": "rest", "range": [-30, 30]}

        cases = [
            ("cover_behind", pic1, person1, arm, {"at": [210, 195], "kind": "cover", "front": "part", "range": [-20, 20]}, bg, {"behind": draft1}),
            ("same_ink_soft", pic2, person2, sleeve, {"at": [308, 230], "kind": "same", "front": "part", "range": [-25, 25]}, bg, {}),
            ("cover_rest", pic2, person2, sleeve, joint3, bg, {}),
        ]
        old_en, old_ex = part_make._WINDOW_ENABLED, part_make._WINDOW_EXTRA
        try:
            for label, pic, per, pt, jnt, gnd, kw in cases:
                part_make._WINDOW_ENABLED, part_make._WINDOW_EXTRA = False, 0
                ref = part_make.make_part(pic, per, pt, jnt, gnd, **kw)
                for extra in (0, 64, 128):
                    part_make._WINDOW_ENABLED, part_make._WINDOW_EXTRA = True, extra
                    got = part_make.make_part(pic, per, pt, jnt, gnd, **kw)
                    with self.subTest(case=label, extra=extra):
                        self._assert_same_result(got, ref)

            # 4. carried_behind (both straight-on and with draft)
            front = (yy >= 310) & (yy < 390) & (xx >= 180) & (xx < 340)
            body_vis = torso & ~front
            per_cb = np.zeros((h, w, 4), np.uint8)
            per_cb[body_vis, :3], per_cb[body_vis, 3] = pic1[body_vis], 255
            for label, beh in (("straight", None), ("draft", {"picture": draft1, "rest": torso})):
                part_make._WINDOW_ENABLED, part_make._WINDOW_EXTRA = False, 0
                ref_cb = part_make.carried_behind(pic1, per_cb, front, beh)
                for extra in (0, 64):
                    part_make._WINDOW_ENABLED, part_make._WINDOW_EXTRA = True, extra
                    got_cb = part_make.carried_behind(pic1, per_cb, front, beh)
                    with self.subTest(carried_behind=label, extra=extra):
                        np.testing.assert_array_equal(got_cb["person"], ref_cb["person"])
                        np.testing.assert_array_equal(got_cb["made"], ref_cb["made"])
                        self.assertEqual(got_cb["notes"], ref_cb["notes"])
        finally:
            part_make._WINDOW_ENABLED, part_make._WINDOW_EXTRA = old_en, old_ex


if __name__ == "__main__":
    unittest.main()
