"""Peel-only garment reconstruction tests. No card or stored character inputs."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_draw  # noqa: E402
import item_restore as restore  # noqa: E402


class Restoration(unittest.TestCase):
    def test_neckband_preserves_jaw_and_bridges_hair(self):
        row = {"id":"collar","lies":"round","openings":["neck"]}
        photo = np.full((140, 140, 3), (65, 47, 31), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"2-layers"/"collar"
            for k in restore.ANGLES:
                mask = np.zeros((140, 140), np.uint8)
                if k != "180":
                    mask[25:45, 18:121] = 255
                if k == "270":
                    mask[25:45, 61:66] = 0
                item_draw.save(restore.item_profile.labels(folder,k)/"collar.png", mask)
                item_draw.save(folder.parents[1]/"1-sheet"/f"view_{k}.png", photo)
            frames = restore.neckband(folder,row)
            for k in restore.ANGLES:
                self.assertEqual(frames[k][25, 63].tolist(), [65, 47, 31, 255])
                self.assertFalse(frames[k][24, 63, 3])

    def test_waist_repairs_open_gap_and_backdrop_block(self):
        frame = np.zeros((300, 130, 4), np.uint8)
        frame[10:290, 20:110] = (50, 63, 85, 255)
        frame[10:34, 35:50] = 0
        frame[15:30, 60:90] = 255
        frame[151:, 55:81] = 0
        original = frame.copy()
        with self.assertRaisesRegex(ValueError, "waistband"):
            item_draw.check_completion({"000": frame}, {"id":"lower","openings":["waist","ankle"]})
        restore.mend_waist(frame)
        item_draw.check_completion({"000": frame}, {"id":"lower","openings":["waist","ankle"]})
        np.testing.assert_array_equal(frame[90:], original[90:])
        np.testing.assert_allclose(frame[21, 67], [50, 63, 85, 255], atol=4)
        self.assertTrue(np.all(frame[10:34, 35:50, 3] == 255))

    def test_white_trousers_keep_their_highlights(self):
        frame = np.full((300, 130, 4), 245, np.uint8)
        frame[:, :, 3] = 255
        frame[15:30, 60:90] = 255
        self.assertFalse(restore.waistband_gaps(frame).any())

    def test_keep_registered_corduroy_and_drop_neck_specks(self):
        source = np.full((160, 120, 4), (62, 70, 54, 255), np.uint8)
        own = np.zeros((160, 120), bool)
        own[34:157, 14:106] = True
        source[34:51, 40:80, :3] = (31, 47, 74)
        source[105:117, 16:31, :3] = (31, 47, 74)
        trim = restore.garment_trim(source, own, ~own, {"openings":["neck","wrist"]})
        frame = source.copy()
        frame[~own | trim] = 0
        frame[12, 51] = 255
        restore.keep_trim(frame, source, trim)
        self.assertEqual(frame[12, 51, 3], 0)
        self.assertTrue(np.all(frame[40, 50] == source[40, 50]))
        self.assertTrue(np.all(frame[110, 22] == source[110, 22]))

    def test_waist_omits_warm_strip_but_keeps_leg_colour(self):
        frame = np.zeros((400, 150, 4), np.uint8)
        for x in range(20, 130):
            top = 50 + min(x-20, 129-x, 7)
            frame[top:360, x] = (50, 49, 48, 255)
            frame[top:top+7, x] = (30, 40, 55, 255)
        restore.level_waist(frame)
        self.assertEqual(np.ptp(frame[:, 20:130, 3].argmax(0)), 0)
        self.assertFalse((frame[:, :, 2] == 55).any())
        self.assertTrue(np.all(frame[180, 40] == (50, 49, 48, 255)))

    def test_shadow_lift_does_not_bleach_unshaded_knee(self):
        frame = np.full((400, 160, 4), (60, 70, 80, 255), np.uint8)
        frame[150:167, :110, :3] -= 29
        cover = np.zeros(frame.shape[:2], bool)
        cover[:150] = True
        restore.hanging_shadow(frame, cover)
        self.assertLessEqual(frame[157, 146, 2], 80)
        self.assertGreater(frame[157, 47, 2], 70)

    def test_hem_ink_replaced_only_on_supported_columns(self):
        frame = np.full((400, 160, 4), (60, 70, 80, 255), np.uint8)
        frame[150:167, :, :3] -= 29
        frame[151, :, :3] = (9, 21, 48)
        frame[:, 56, :3] -= 5
        cover = np.zeros(frame.shape[:2], bool)
        cover[:150] = True
        restore.hanging_shadow(frame, cover)
        np.testing.assert_array_equal(frame[151, 56, :3], frame[151, 55, :3]-5)
        self.assertEqual(int(frame[151, 55, 2])-int(frame[151, 55, 0]), 20)

    def test_hanging_shadow_preserves_fold_and_chroma(self):
        frame = np.full((400, 160, 4), (80, 90, 100, 255), np.uint8)
        frame[151:167, :, :3] -= 41
        frame[:, 75:80, :3] -= 8
        cover = np.zeros(frame.shape[:2], bool)
        cover[:150] = True
        before = frame.copy()
        restore.hanging_shadow(frame, cover)
        np.testing.assert_array_equal(frame[159, 76], [72, 82, 92, 255])
        np.testing.assert_array_equal(frame[159, 50], [80, 90, 100, 255])
        np.testing.assert_array_equal(frame[194:], before[194:])

    def test_front_hem_sets_length_without_connecting_legs(self):
        front = np.zeros((300, 220), bool)
        front[50:269, 15:96] = front[50:269, 130:200] = True
        frame = np.zeros((300, 220, 4), np.uint8)
        frame[front] = 255
        frame[261:, 30:65] = 0
        frame[269:276, 130:200] = 255
        restore.level_cuffs({"180":frame}, front)
        np.testing.assert_array_equal(frame[:, :, 3] > 127, front)

    def test_connected_hand_shadow_only(self):
        image = np.full((160, 180, 3), 120, np.uint8)
        hole = np.zeros(image.shape[:2], bool)
        hole[50:80, 75:105] = True
        image[50:102, 75:105] = 47
        image[60:74, 46:55] = 47
        before = image.copy()
        restore.hand_light(image, np.ones_like(hole), hole, hole)
        self.assertGreater(image[87, 90, 0], 100)
        np.testing.assert_array_equal(image[65, 50], before[65, 50])
        np.testing.assert_array_equal(image[:30], before[:30])

    def test_fill_only_inside(self):
        pixels = np.random.default_rng(42).integers(30, 130, (120, 180, 3), np.uint8)
        visible = np.zeros(pixels.shape[:2], bool)
        visible[20:105, 20:160] = True
        visible[30:68, 80:115] = False
        visible[3:21, 50] = True
        cover = np.zeros_like(visible)
        cover[25:80, 75:120] = True
        cover[110:] = True
        calls = []

        def paint(k, local, region, instruction):
            calls.append(k)
            self.assertIn("felt insert", instruction)
            return np.full_like(local, 80)

        row = dict(name="coat", take_off={"parts": {"inset": "felt insert"}})
        frames, _ = restore.restore({"000": (pixels, visible, cover)}, row, paint)
        output = frames["000"]
        self.assertEqual(calls, ["000"])
        np.testing.assert_array_equal(output[visible, :3], pixels[visible])
        self.assertTrue((output[visible, 3] == 255).all())
        self.assertTrue((output[110:, :, 3] == 0).all())
        self.assertEqual(output[40, 90, 0], 80)

    def test_keep_opening(self):
        seen = np.zeros((160, 240), bool)
        seen[15:105, 25:100] = seen[15:105, 140:215] = True
        cover = np.zeros_like(seen)
        self.assertFalse(restore.gaps(seen, cover).any())
        cover[20:85, 100:140] = True
        fill = restore.gaps(seen, cover)
        self.assertTrue(fill[55, 110])
        self.assertFalse(fill[seen].any())
        self.assertFalse(fill[~cover].any())

    def test_first_peel_and_inventory_labels(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)/"shirt"
            folder.mkdir()
            row = dict(id="shirt", name="linen panel", _before="_work/00-dressed",
                       take_off={"parts":{"brocade":"woven inset"}})
            image = np.full((80, 90, 4), 255, np.uint8)
            for angle in restore.ANGLES:
                cv.imwrite(str(folder/f"seen_{angle}.png"), image)
                cv.imwrite(str(folder/f"covered_{angle}.png"), np.zeros(image.shape[:2], np.uint8))
            frames, _ = restore.restore(restore.inputs(folder, row), row, None)
            np.testing.assert_array_equal(frames["180"], image)
            labels = folder.parent/row["_before"]/"labels"/"000"
            labels.mkdir(parents=True)
            forearm = np.zeros(image.shape[:2], np.uint8)
            forearm[:, :25] = 255
            cv.imwrite(str(labels/"forearm.png"), forearm)
            forearm[:, :24] = 0
            cv.imwrite(str(labels/"brocade.png"), forearm)
            _, visible, _ = restore.inputs(folder, row)["000"]
            self.assertFalse(visible[:, :24].any())
            self.assertTrue(visible[:, 24].all())

    def test_curve_keeps_collar_and_opening(self):
        image = np.zeros((40, 40, 4), np.uint8)
        image[10:, :] = (155, 120, 60, 255)
        image[:10, 10] = image[10, 10]
        image[10:, 19:21] = 0
        enlarged = restore.enlarge(image, 5, 240)
        self.assertGreater(enlarged[40, 72, 3], 200)
        self.assertEqual(enlarged[130, 120, 3], 0)
        antialias = (enlarged[:, :, 3] > 0) & (enlarged[:, :, 3] < 255)
        self.assertTrue(antialias.any())
        self.assertGreater(enlarged[antialias, 0].min(), 145)

    def test_command_paints_only_covered_profile_and_reuses_it(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            row = dict(id="outer", kind="hard", name="outer garment", form="object")
            item_draw.write(root/"character.json", dict(seed=5, layers=[row]))
            folder = root/"2-layers"/"outer"
            for k in restore.ANGLES:
                visible = np.full((140, 140, 4), (80, 60, 120, 255), np.uint8)
                cover = np.zeros(visible.shape[:2], np.uint8)
                if k == "090":
                    visible[50:90, 60:80] = 0
                    cover[50:90, 60:80] = 255
                item_draw.save(folder/f"seen_{k}.png", visible)
                item_draw.save(folder/f"covered_{k}.png", cover)
            fill = np.full((1024, 1024, 3), (82, 60, 120), np.uint8)
            with patch.object(item_draw, "edit", return_value=fill) as job:
                report = item_draw.draw(root, "outer")
                self.assertEqual(item_draw.draw(root, "outer"), report)
                self.assertEqual(job.call_count, 1)
                self.assertEqual(job.call_args.args[3], "090")
                self.assertTrue(job.call_args.args[1]["_missing"][60, 70])
                frame = cv.imread(str(folder/"object_090.png"), -1)
                self.assertEqual(frame[60, 70, 0], 82)
                self.assertEqual(frame[60, 55, 0], 80)

    def test_wrong_colour_is_rejected_only_in_its_own_gap(self):
        cloth = np.full((48, 52, 3), (99, 70, 52), np.uint8)
        holes = np.zeros(cloth.shape[:2], bool)
        holes[10:25, 8:20] = holes[12:27, 29:46] = True
        proposal = cloth.copy()
        proposal[10:25, 8:20] = (198, 220, 251)
        proposal[12:27, 29:46] += 5
        result, count = restore.material_fill(cloth, ~holes, holes, proposal)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(result[16, 15], cloth[16, 15])
        np.testing.assert_array_equal(result[16, 34], proposal[16, 34])

    def test_arm_edge_and_shadow(self):
        cloth = np.zeros((120, 120), bool)
        cloth[10:100, 10:80] = True
        cloth[30:65, 50:80] = False
        arm = np.zeros_like(cloth)
        arm[30:65, 50:100] = True
        _, cover, rim = restore.limb_cover(cloth, np.zeros_like(cloth), arm)
        self.assertTrue(cover[50, 79])
        self.assertFalse(cover[:, 80:].any())
        self.assertTrue(rim[50, 43])
        self.assertFalse(rim[50, 40])
        cloth[65:] = False
        _, cover, _ = restore.limb_cover(cloth, np.zeros_like(cloth), arm)
        self.assertFalse(cover.any())

    def test_neck_contact_and_detached_scrap(self):
        mask = np.zeros((100, 120), bool)
        mask[12:90, 15:95] = True
        mask[96:98, 12:20] = True
        neck = np.zeros_like(mask)
        neck[5:12, 45:55] = True
        rgb = np.full((100, 120, 3), 180, np.uint8)
        rgb[12:25, 45:55] = rgb[54:62, 45:55] = (80, 110, 165)
        result = restore.neckline(rgb, mask, neck)
        self.assertFalse(result[18, 47])
        self.assertTrue(result[57, 47])
        empty = np.zeros_like(mask)
        self.assertFalse(restore.tidy(result, empty, empty)[96, 14])
        self.assertTrue(restore.tidy(result, mask, empty)[96, 14])

    def test_warm_cloth_at_the_neck_is_no_skin_and_skin_in_its_mark_still_goes(self):
        y, x = np.indices((120, 120))
        neck, mask = (y < 30) & (abs(x-60) < 25), (y >= 30) & (y < 100) & (abs(x-60) < 40)
        light, strip = mask & (y < 60) & (x < 60), mask & (y < 40) & (x > 65) & (x < 80)
        for cloth, skin in (((140, 40, 50), (225, 175, 150)), ((150, 85, 45), (235, 190, 170)), ((190, 90, 30), (150, 105, 85)), ((90, 90, 110), (225, 175, 150))):
            rgb = np.full((120, 120, 3), 190, np.uint8)
            rgb[mask], rgb[light] = cloth[::-1], np.clip(np.multiply(cloth, 1.35), 0, 255)[::-1]     # a lit fold beside the neck
            rgb[neck] = skin[::-1]
            np.testing.assert_array_equal(restore.neckline(rgb, mask, neck, True), mask, str(cloth))
        rgb[strip] = np.multiply(skin, .8)[::-1]       # shaded skin that came along with a grey cloth
        self.assertFalse(restore.neckline(rgb, mask, neck, True)[strip].any())

    def test_lining_and_scale(self):
        cloth = np.zeros((120, 120), bool)
        cloth[10:102, 12:49] = cloth[10:112, 63:108] = True
        cloth[90:101, 53:57] = True
        lining = restore.lining(cloth)
        self.assertEqual(lining.sum(), 44)
        self.assertTrue(restore.tidy(cloth, np.zeros_like(cloth), lining)[95, 55])
        for height in [70, 95]:
            image = np.full((height, 40, 4), 255, np.uint8)
            frame = restore.enlarge(image, 2.5, 300)
            _, _, w, h = cv.boundingRect((frame[:, :, 3] >= 128).astype("uint8"))
            self.assertEqual(w, 100)
            self.assertAlmostEqual(h, height*2.5, delta=1)

    def test_crossing_erased_before_edit_and_other_panel_untouched(self):
        cloth = np.full((260, 320, 3), 112, np.uint8)
        visible = np.ones(cloth.shape[:2], bool)
        visible[:, 70:76] = False
        hole = np.zeros_like(visible)
        hole[85:145, 96:147] = True
        hole[145:157, 110:128] = True
        visible[hole] = False
        cloth[hole] = 255
        cloth[112:119, 147:158] = 43
        rim = (cv.dilate(hole.astype("uint8"), np.ones((17, 17), np.uint8)) != 0) & visible
        calls = []

        def paint(k, local, mask, words, attempt):
            self.assertIn("pocket", words)
            self.assertNotIn("hand", words)
            self.assertTrue(mask[115, 152])
            self.assertFalse(mask[:, :70].any())
            self.assertTrue((local[mask] == 112).all())
            calls.append(mask)
            proposal = local.copy()
            proposal[120, :] = 42
            if attempt == 0:
                proposal[mask] = (84, 138, 194)
            return proposal

        row = dict(name="coat", _crossings={"090": rim})
        frames, _ = restore.restore({"090": (cloth, visible, hole)}, row, paint)
        self.assertEqual(len(calls), 2)
        self.assertEqual(row["_scores"]["090"]["chosen"], 1)
        keep = visible & ~calls[0]
        np.testing.assert_array_equal(frames["090"][keep, :3], cloth[keep])
        self.assertEqual(frames["090"][120, 125, 0], 42)

    def test_contact_shadow_is_connected_and_bounded(self):
        cloth = np.full((220, 240, 3), 160, np.uint8)
        hole = np.zeros(cloth.shape[:2], bool)
        hole[70:135, 75:110] = True
        cloth[89:114, 110:170] = 96
        cloth[88:119, 46:56] = 90
        rim = (cv.dilate(hole.astype("uint8"), np.ones((17, 17), np.uint8)) != 0) & ~hole
        grow = restore.contact_shadow(cloth, ~hole, hole, rim)
        self.assertTrue(grow[100, 148])
        self.assertFalse(grow[100, 159])
        self.assertFalse(grow[100, 51])

    def test_better_profile_mirrored_only_inside_the_opposite_gap(self):
        front = np.ones((60, 80), bool)
        mask = np.zeros_like(front)
        mask[20:40, 12:36] = True
        patches = {"090": mask, "270": mask[:, ::-1]}
        frames = {k: np.full((60, 80, 4), 110, np.uint8) for k in patches}
        for frame in frames.values():
            frame[:, :, 3] = 255
        frames["090"][:, 18:22, :3] = 48
        scores = {"090": dict(loss=0), "270": dict(loss=33)}
        restore.share_pocket(frames, {"000": (None, front, None)}, patches, scores)
        self.assertEqual(frames["270"][24, 60, 0], 48)
        self.assertEqual(frames["270"][16, 60, 0], 110)
        self.assertEqual(scores["270"]["mirrored_from"], "090")

    def test_seam_that_misses_is_penalized(self):
        cloth = np.full((120, 130, 3), 117, np.uint8)
        cloth[40:43] = 31
        gap = np.zeros((120, 130), bool)
        gap[15:100, 30:100] = True
        good = restore.boundary_score(cloth, ~gap, gap, cloth)
        bad = restore.boundary_score(cloth, ~gap, gap, np.roll(cloth, 7, axis=0))
        self.assertEqual(good["missed"], 0)
        self.assertLess(good["loss"], bad["loss"])

    def test_rim_colour_carries_inward_without_blurring_stitches(self):
        image = np.full((100, 120, 4), (80, 90, 100, 255), np.uint8)
        gap = np.zeros(image.shape[:2], bool)
        gap[20:80, 20:100] = True
        image[gap, :3] += 20
        image[48:51, 40:80, :3] -= 35
        before = image.copy()
        restore.match_rim(image, ~gap, gap)
        np.testing.assert_array_equal(image[~gap], before[~gap])
        np.testing.assert_array_equal(image[:, :, 3], before[:, :, 3])
        np.testing.assert_array_equal(image[47, 55], [80, 90, 100, 255])
        np.testing.assert_array_equal(image[49, 55], [45, 55, 65, 255])
