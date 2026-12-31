"""Exercise the five peel hand-offs without a card or a drawing service."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_draw as items  # noqa: E402


class Draw(unittest.TestCase):
    def test_an_edit_retries_an_absent_cached_image_at_the_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            draw = root / "take.png"
            seen = []

            def render(command, **_):
                job = json.loads(Path(command[-1]).read_text())
                seen.append(job["steps"][0]["seed"])
                items.save(draw, np.full((20, 20, 3), 123, np.uint8))
                return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "results": {"draw": draw.name}}))

            source = np.full((20, 20, 4), 255, np.uint8)
            args = (root / "work", {"name": "strap"}, {"seed": 7}, "000", source)
            with patch.object(items, "ROOT", root), patch.object(items, "resolve_runtime_home", return_value=root),                     patch.object(items.subprocess, "run", side_effect=render):
                one = items.edit(*args, 0, "Continue the strap.")
                np.testing.assert_array_equal(items.edit(*args, 0, "Continue the strap."), one)
                draw.unlink()
                np.testing.assert_array_equal(items.edit(*args, 0, "Continue the strap."), one)
                items.edit(*args, 1, "Continue the strap.")
            self.assertEqual(seen, [32507, 32507, 36508])

    def test_band_chroma_and_continuous_rim(self):
        import item_band
        colours = [(50, 72, 107), (29, 43, 70), (63, 84, 118), (50, 70, 98)]
        images = [np.full((52, 200, 3), c, np.uint8) for c in colours]
        support = np.zeros((52, 200), bool)
        support[6:-6, 6:-6] = True
        with patch("item_profile.sheet", side_effect=images), patch("item_profile.labels", return_value=Path(".")), \
             patch("item_profile.mask_at", side_effect=lambda p: support.copy() if p.stem == "strap" else None):
            tile = item_band.leather_strip(Path("."), dict(id="strap", material="leather"))
        labs = cv.cvtColor(np.array([colours],np.float32)/255,cv.COLOR_BGR2LAB)[0]
        target = np.average(labs,axis=0,weights=[2,1,1,1])
        measured = cv.cvtColor(tile.astype(np.float32)/255,cv.COLOR_BGR2LAB)
        np.testing.assert_allclose(np.median(measured,axis=(0,1)),target,atol=.6)
        self.assertLess(measured[6,:,0].max(),.7*target[0])
        self.assertGreater(measured[13,:,0].min(),target[0])

    def test_matte_uppers_share_sheet_colour_and_preserve_alpha(self):
        refs = {k:np.full((100, 100, 4), (40, 60, 90, 255), np.uint8) for k in items.ANGLES}
        refs["000"][:, :, :3] += 10
        image = np.full((100, 100, 4), (35, 45, 70, 255), np.uint8)
        image[25:35, 25:35, :3] = 220
        image[90:, :, :3] = 12
        items.item_tone.matte_uppers({"000":image}, refs)
        np.testing.assert_allclose(image[55, 55, :3], [44, 64, 94], atol=2)
        self.assertLess(image[30, 30, :3].max(), 120)
        self.assertTrue((image[90:, :, :3] == 12).all())
        self.assertTrue((image[:, :, 3] == 255).all())

    def test_fastener_from_sheet_once_per_crop(self):
        import vlm_client
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/"2-layers"/"shoes"
            sheet = np.full((64, 64, 3), 160, np.uint8)
            items.save(folder.parents[1]/"1-sheet/view_000.png", sheet)
            items.save(items.item_profile.labels(folder, "000")/"shoes.png", sheet[:, :, 0])
            row = dict(id="shoes", name="plain shoes")
            with patch.object(vlm_client, "configured", return_value=True), \
                    patch.object(vlm_client, "use_role"), \
                    patch.object(vlm_client, "ask_json", return_value={"fastener":"laces"}) as ask:
                for _ in range(2):
                    self.assertEqual(items.fastening(folder, row, folder/"_work"), "laces")
                self.assertEqual(ask.call_count, 1)

    def test_heel_orientation_and_multiple_sole_words(self):
        foot = np.zeros((80, 150, 4), np.uint8)
        foot[45:] = 255
        foot[:50, :55] = 255
        np.testing.assert_array_equal(items.orient_foot(foot, "090"), foot[:, ::-1])
        np.testing.assert_array_equal(items.orient_foot(foot, "270"), foot)
        result = items.observed_features({"toe":"unclear", "sole":"thick, tread", "heel":["high", "low"]})
        self.assertEqual(result, {"sole":"thick tread"})

    def test_shape_words_only_from_observable_features(self):
        self.assertEqual(items.footwear_words({}), "Footwear as drawn.")
        words = items.footwear_words({"_features":{"opening":"above", "toe":"pointed", "heel":"none"}})
        self.assertIn("above the ankle bone", words)
        self.assertIn("pointed toe", words)
        self.assertIn("no heel", words)
        self.assertNotIn("sole", words)

    def test_profile_collar_rejects_high_rear(self):
        shoe = np.zeros((100, 120, 4), np.uint8)
        shoe[20:] = 255
        shoe[:20, 54:60, 3] = 255
        shoe[:20, 54:60, :3] = 5
        frames = {k:shoe for k in items.ANGLES}
        items.check_uppers(frames)
        frames["180"] = np.full_like(shoe, 255)
        with self.assertRaisesRegex(ValueError, "180 shoe upper"):
            items.check_uppers(frames)

    def test_lining_borrows_texture_without_overwriting_crossed_straps(self):
        rng = np.random.default_rng(30)
        front = np.full((300, 200, 4), (61, 70, 89, 255), np.uint8)
        front[:, :, :3] += rng.integers(0, 13, (300, 200, 1), dtype=np.uint8)
        rear = np.full_like(front, 0)
        rear[:120, 90:110] = (60, 64, 75, 255)
        rear[-1] = 255
        rear[0, [0, -1]] = 255
        straps = np.zeros((300, 200), bool)
        straps[:120, 90:101] = True
        result = items.inside_front(front, rear, straps)
        np.testing.assert_array_equal(result[55, 94], rear[55, 94])
        self.assertFalse(np.array_equal(result[55, 107], rear[55, 107]))
        self.assertGreater(result[180:, 40:160, 0].std(), .5)
        self.assertLess(result[180:, 40:160, 0].mean(), front[:, :, 0].mean())

    def test_skin_touching_hairline_is_excluded(self):
        sheet = np.full((40, 60, 3), 145, np.uint8)
        label = np.zeros((40, 60), bool)
        label[3:25, 5:50] = True
        sheet[22:25, 19:36] = sheet[9, 10] = (98, 125, 173)
        result = items.item_profile.hair_edge(sheet, label)
        self.assertFalse(result[23, 26])
        self.assertTrue(result[9, 10])
        sheet[label] = (47, 69, 95)
        np.testing.assert_array_equal(items.item_profile.hair_edge(sheet, label), label)

    def test_apron_reverse_excludes_trouser_slit_under_ties(self):
        front = np.full((200, 100, 4), (60, 70, 80, 255), np.uint8)
        rear = front.copy()
        rear[160:, 45:55, :3] = (8, 9, 12)
        back = items.inside_front(front, rear)
        np.testing.assert_array_equal(back[193, 49], back[193, 39])
        np.testing.assert_array_equal(back[25, 50], rear[25, 50])

    def test_shoe_keeps_smooth_upper_and_discards_ribbed_sock_as_set(self):
        tile = np.zeros((300, 380, 4), np.uint8)
        tile[100:275, 30:342] = (45, 48, 50, 255)
        tile[15:100, 110:250] = (18, 18, 18, 255)
        images = {k: tile for k in items.ANGLES}
        self.assertIs(items.shoe_edges(images), images)
        tile[15:100, 110:250:4, :3] = 80
        cut = items.shoe_edges(images)
        self.assertIsNot(cut, images)
        for image in cut.values():
            patch = items.crop(image)[0]
            self.assertGreaterEqual(len(patch), 600)
            self.assertGreater(patch.shape[1]/len(patch), 1.55)

    def test_short_hair_rejects_skin_colour_without_erasing_moustache(self):
        sheet = np.full((80, 100, 3), (110, 130, 181), np.uint8)
        jaw = np.zeros((80, 100), bool)
        jaw[20:63, 20:81] = True
        jaw[32:39, 35:63] = False
        sheet[20:28, 25:72] = (61, 64, 66)
        sheet[48:58, 24:77] = (176, 178, 180)
        front = items.stubble(sheet, jaw, "grey hair")
        np.testing.assert_array_equal(front[:, :, 3] > 127, jaw)
        self.assertLessEqual(np.ptp(front[jaw, :3], axis=1).max(), 4)
        self.assertLess(front[24, 45, 1], front[51, 45, 1])
        refs = {k:front.copy() for k in ("000", "090", "270")}
        refs["270"][jaw, :3] -= 20
        items.unify_stubble(refs)
        np.testing.assert_array_equal(refs["090"], refs["270"])

    def test_temples_and_short_beard_follow_registered_hair(self):
        row = dict(id="cloth", kind="hair", form="hair", material="grey hair")
        label = np.zeros(self.tile.shape[:2], np.uint8)
        label[300:360, 200:340] = 255
        original = np.full(self.tile.shape[:2]+(3,), 160, np.uint8)
        items.save(self.root/"1-sheet/view_090.png", original)
        items.save(items.item_profile.labels(self.folder, "090")/"cloth.png", label)
        locks = items.registered_hair(self.folder, row, "090", self.tile)
        self.assertTrue(np.all(locks[330, 270, :3] == 160))
        self.assertEqual(locks[440, 270, 3], 0)
        beard = items.registered_hair(self.folder, dict(row, form="close"), "090", self.tile)
        self.assertFalse(beard[360:, :, 3].any())
        self.assertEqual(beard[330, 270, 3], 255)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "2-layers" / "cloth"
        self.row = dict(id="cloth", name="jacket", kind="cloth")
        self.tile = np.zeros((800, 600, 4), np.uint8)
        self.tile[40:760, 100:500] = (60, 70, 80, 255)
        for k in items.ANGLES:
            items.save(self.folder / f"seen_{k}.png", self.tile)

    def run_form(self, form):
        self.row["form"] = form
        items.write(self.root / "character.json", dict(seed=71, layers=[self.row]))
        return items.draw(self.root, "cloth")

    @staticmethod
    def picture(work, row, character, angle, source, attempt, instruction):
        bgr = np.full((800, 600, 3), 255, np.uint8)
        bgr[40:760, 100:500] = np.random.default_rng(int(angle)).integers(
            35, 105, (720, 400, 3), dtype=np.uint8)
        return bgr

    def test_visible_pixels_and_hidden_fill(self):
        frame = self.tile.copy()
        frame[:, :, :3] = 11
        placed = frame.copy()
        mask = np.zeros(self.tile.shape[:2], np.uint8)
        mask[200:350] = 255
        items.save(self.folder / "covered_000.png", mask)
        items.keep_visible(self.folder, "000", self.tile, frame, placed)
        for image in (frame, placed):
            np.testing.assert_array_equal(image[70, 180], self.tile[70, 180])
            np.testing.assert_array_equal(image[300, 180], [11, 11, 11, 255])

    def test_material_failure_is_one_note_on_resume(self):
        self.row["material"] = "linen"
        with patch.object(items.item_materials, "observe", side_effect=TimeoutError()), \
                patch.object(items, "edit", side_effect=self.picture):
            for _ in range(2):
                result = self.run_form("object")
                self.assertEqual(sum("timed out" in t for t in result["open"]), 1)

    def test_object_and_resume(self):
        with patch.object(items, "edit", side_effect=self.picture) as job:
            report = self.run_form("object")
            self.assertEqual(report["open"], [])
            self.assertEqual(report, self.run_form("object"))
            self.assertEqual(job.call_count, 4)
            self.assertIn("_large/090.png", report["files"])
            self.assertEqual(cv.imread(str(self.folder/"object_180.png"), -1).shape, self.tile.shape)

    def test_retry_only_fault_and_retain_best(self):
        with patch.object(items, "edit", side_effect=self.picture) as job, patch.object(
            items.item_review, "review", return_value={"faults": ["View 090 has insufficient native detail."]}
        ):
            report = self.run_form("limb")
            self.assertEqual([c.args[3] for c in job.call_args_list][4:], ["090"] * 3)
            self.assertIn("_straight/180.png", report["files"])
            self.assertEqual(len(report["open"]), 1)

    def test_surface_inputs(self):
        with patch.object(items, "edit", side_effect=self.picture):
            self.row["fitting"] = False
            self.assertIn("strip.png", self.run_form("band")["files"])
            self.row["openings"] = ["wrist"]
            self.assertIn("outline_palm.png", self.run_form("close")["files"])
            self.row["kind"] = "hair"
            self.assertIn("sample.png", self.run_form("close")["files"])
            self.assertIn("object_270.png", self.run_form("hair")["files"])

    def test_hidden_front_is_not_a_made_up_back(self):
        (self.folder / "seen_000.png").unlink()
        with self.assertRaisesRegex(ValueError, "000"):
            self.run_form("object")

    def test_outline(self):
        narrow = self.tile.copy()
        narrow[:, :150] = 0
        self.assertGreater(items.edge_error(narrow, self.tile), .03)
        self.assertEqual(items.edge_error(items.fit_rows(narrow, self.tile), self.tile), 0)

    def test_staggered_pair_and_straight_placement(self):
        near = self.tile.copy()
        near[:, 240:] = 0
        near[80:680, 380:500] = (20, 40, 60, 255)
        items.save(self.folder / "seen_090.png", near)
        row = dict(self.row, pair=True, form="limb")
        profile = items.reference(self.folder, "090", row)
        self.assertFalse(profile[:, 380:, 3].any())
        placed = items.placed_reference(self.folder, "090", row, {})
        self.assertTrue(placed[:, 380:, 3].any())

    def test_remove_forearm_before_filling(self):
        mask = np.zeros(self.tile.shape[:2], np.uint8)
        mask[40:760, 100:190] = 255
        items.save(self.folder / "labels/000/forearm.png", mask)
        image = items.reference(self.folder, "000", self.row)
        self.assertFalse(image[:, :190, 3].any())

    def test_bad_front_cannot_borrow_unrelated_parent(self):
        self.row["with"] = "missing"
        with self.assertRaisesRegex(ValueError, "parent"):
            self.run_form("object")

    def test_ignore_isolated_tab_only_when_other_cuffs_agree(self):
        body = self.tile[40:760, 100:500]
        high = np.pad(body, ((55, 0), (0, 0), (0, 0)))
        high[:55, 20:30] = 255
        views = {k: body for k in items.ANGLES}
        views["000"] = high
        self.assertEqual(items.cuff_starts(views), {"000": 55})
        views["090"] = high
        self.assertEqual(items.cuff_starts(views), {})

    def test_no_horizontal_tear_at_cuff(self):
        source = self.tile.copy()
        source[600:, 100:210] = 0
        target = self.tile.copy()
        target[610:, 100:210] = 0
        result = items.fit_rows(source, target)
        self.assertFalse(result[562:568, :80, 3].any())

    def test_fitting_profile_uses_rim_and_keeps_height(self):
        ring = np.zeros((200, 200, 4), np.uint8)
        cv.circle(ring, (100, 100), 88, (162, 175, 175, 255), 15)
        guide = items.edge_guide(ring)
        self.assertEqual(guide.shape[0],200)
        self.assertLess(abs(guide.shape[1]-16),4)

    def test_buckle_without_strap(self):
        image = np.zeros((220, 500, 4), np.uint8)
        image[55:165] = (30, 60, 120, 255)
        cv.circle(image, (250, 110), 92, (170, 170, 170, 255), 20)
        buckle = items.hardware(image)
        self.assertLess(buckle.shape[1], 225)
        self.assertEqual(buckle[100, 100, 3], 0)
        self.assertEqual(buckle[100, 12, 3], 255)

    def test_attached_item_uses_labels_from_before_removal(self):
        mark = np.zeros(self.tile.shape[:2], np.uint8)
        mark[150:310, 190:300] = 255
        items.save(self.folder.parent / "_work/00-dressed/labels/000/bag.png", mark)
        item = dict(id="bag", _before="_work/00-dressed", **{"with": "cloth"})
        seen = items.reference(self.folder, "000", item)
        self.assertEqual(items.crop(seen)[1], (190, 150, 110, 160))

    def test_flat_fitting_supplies_only_a_front_crop(self):
        self.row.update(id="pendant",kind="hard",views="flat")
        folder = self.folder.with_name("pendant")
        items.save(folder/"seen_000.png",self.tile)
        items.write(self.root/"character.json",dict(seed=71,layers=[self.row]))
        with patch.object(items,"edit") as edit:
            report = items.draw(self.root,"pendant")
        edit.assert_not_called()
        self.assertIn("_large/000.png",report["files"])
        self.assertNotIn("_large/090.png",report["files"])
        self.assertFalse((folder/"object_090.png").exists())
        import six_run
        import trimesh
        items.write(self.root/"1-sheet/camera.json",dict(distance_m=2,views={"0":{"focal_pixels":2500}}))
        [(row,pictures,dest)] = list(six_run.objects(self.root))
        self.assertEqual(set(pictures),{"front"})
        self.assertTrue(six_run.plate(self.root,row,dest,{"front":"drawing"}))
        self.assertEqual(six_run.six.read(dest/"shape.json")["profile"],"front-only bevel")
        self.assertTrue(trimesh.load_mesh(dest/"painted.glb").is_volume)
        self.assertNotIn(str(folder/"object_090.png"),six_run.to_see(self.root/"2-layers"))

    def test_every_form_of_the_six_steps_can_be_drawn(self):
        import six_steps
        for form in six_steps.FORMS:
            with self.subTest(form), patch.object(items, "edit", side_effect=self.picture):
                try:
                    self.run_form(form)
                except ValueError as fault:      # this plain square may be refused, the form may not
                    self.assertNotIn("Unknown form", str(fault))

    def test_apron_reverse_is_plain_under_the_ties(self):
        front = self.tile.copy()
        front[410:460, 200:260, :3] = 155
        rear = self.tile.copy()
        rear[:, 120:490, 3] = 0
        rear[335:345, 100:500] = (9, 15, 38, 255)
        inside = items.inside_front(front, rear)
        self.assertEqual(inside[337, 250].tolist(), [9, 15, 38, 255])
        self.assertEqual(inside[430, 350].tolist(), inside[480, 350].tolist())
        self.assertEqual(inside[430, 350, 3], 255)
        self.assertEqual(rear[430, 350, 3], 0)

    def test_metal_and_cloth_keep_independent_levels(self):
        import item_tone
        source = np.full((80, 160, 4), (20, 43, 86, 255), np.uint8)
        source[:, :80] = (112, 112, 112, 255)
        image = source.copy()
        image[:, :, :3] += 23
        np.testing.assert_array_equal(item_tone.match(image, source), source)

    def test_shifted_seam(self):
        import item_tone
        images = {k: np.full((200, 200, 4), 255, np.uint8) for k in items.ANGLES}
        src = {k: v.copy() for k, v in images.items()}
        images["090"][98:105, :60, :3] = 0
        self.assertTrue(item_tone.compare(images, src)[1])
        images["000"][98:105, -60:, :3] = 0
        self.assertFalse(item_tone.compare(images, src)[1])

    def test_buckle_and_leather(self):
        import item_band
        image = np.zeros((100, 320, 4), np.uint8)
        leather = (33, 51, 86, 255)
        image[30:70, 20:300] = leather
        image[30:34, 20:300, :3] = 12
        cv.rectangle(image, (132, 24), (188, 76), (88, 163, 190, 255), 7)
        strip, width = item_band.strip(image)
        self.assertTrue((strip == leather[:3]).all())
        _, metal, count, brass = item_band.reference(image, None, width)
        self.assertEqual((count, brass), (1, True))
        frame = items.crop(item_band.finish(image, metal, brass))[0]
        self.assertEqual(item_band.holes(frame), 1)
        self.assertLess(frame.shape[1], 70)
        self.assertTrue((frame[frame[:, :, 3] > 0, 2] > 150).all())

    def test_two_rings(self):
        import item_band
        image = np.zeros((100, 320, 4), np.uint8)
        image[30:70, 20:300] = (33, 51, 86, 255)
        for x in (130, 190):
            cv.circle(image, (x, 50), 26, (180, 180, 180, 255), 5)
        _, metal, count, brass = item_band.reference(image, None, 40)
        self.assertEqual((count, brass), (2, False))
        frame = items.crop(item_band.finish(image, metal, brass))[0]
        self.assertEqual(item_band.holes(frame), 2)

    def test_visible_sheet_only(self):
        src = np.zeros((100, 200, 4), np.uint8)
        src[5:95, 10:80] = src[5:95, 120:190] = (26, 58, 94, 255)
        altered = src.copy()
        altered[5:95, 80:120] = (26, 58, 94, 255)
        altered[:, :, 2] += 13
        data, issues = items.item_review.visible_match(src, altered)
        self.assertEqual(data["opening_filled"], 1.)
        self.assertEqual(len(issues), 2)
        hidden = np.zeros(src.shape[:2], np.uint8)
        hidden[:, 80:120] = 255
        altered[:, :, 2] -= 1
        self.assertFalse(items.item_review.visible_match(src, altered, hidden)[1])

    def test_one_ring_and_reflection_on_leather(self):
        import item_band
        image = np.zeros((100, 320, 4), np.uint8)
        image[30:70, 20:300] = (33, 51, 86, 255)
        cv.circle(image, (130, 50), 26, (221, 221, 221, 255), 5)
        image[32:39, 164:201] = (123, 136, 148, 255)
        self.assertEqual(item_band.reference(image, None, 40)[2], 1)

    def test_conflicting_word_masks_and_thin_outlines(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            seen = np.full((140, 200, 4), 128, np.uint8)
            seen[:, :, 3] = 0
            seen[10:40, 10:190, 3] = 255
            seen[70:95, 10:130, 3] = 255
            seen[40:125, 130:150, 3] = 255
            seen[16, :, :3] = 10
            for name in ("belt", "pouchbelt"):
                items.save(folder/f"{name}.png", seen[:, :, 3])
            cover = np.zeros(seen.shape[:2], np.uint8)
            cover[:, 25:40] = 255
            upper, lower = [items.item_review.exposed(
                seen,folder,name,cover,row={"form":"band","lies":lies,"_bands":["belt","pouchbelt"]})
                for name,lies in (("belt","round"),("pouchbelt","hangs"))]
            self.assertFalse((upper & lower).any())
            self.assertTrue(upper[20, 80] and lower[80, 80])
            self.assertFalse(upper[16, 80] or upper[11, 80] or upper[20, 35])

    def test_texture_repetition_within_one_piece(self):
        a = np.random.default_rng(42).integers(30, 160, (80, 96, 4), dtype=np.uint8)
        a[:, :, 3] = 255
        self.assertFalse(items.item_review.tiled(a))
        self.assertTrue(items.item_review.tiled(np.hstack((a, a))))
        self.assertTrue(items.item_review.tiled(np.hstack((a, a[:, ::-1]))))
        separate = np.hstack((a, np.zeros_like(a[:, :10]), a[:, ::-1]))
        self.assertFalse(items.item_review.tiled(separate))

    def test_beard_uses_three_views_and_keeps_mouth_free(self):
        self.row["kind"] = "hair"
        bare = np.full((800, 600, 4), (100, 150, 204, 0), np.uint8)
        bare[260:520, 160:440] = (120, 120, 120, 255)
        bare[343:400, 235:365] = (90, 100, 200, 255)
        for k in ("000", "090", "270"):
            items.save(self.folder / f"seen_{k}.png", bare)
        with patch.object(items, "edit", side_effect=self.picture) as job:
            report = self.run_form("beard")
            self.assertEqual(job.call_count, 3)
            self.assertEqual(len(report["files"]), 10)
            self.assertFalse(any("180" in f for f in report["files"]))
            self.assertFalse([w for w in report["open"] if "missing drawing" in w])
            face = cv.imread(str(self.folder / "object_000.png"), -1)
            self.assertEqual(face[365, 300, 3], 0)
            self.assertEqual(face[435, 300, 3], 255)

    def test_loose_bits_beside_hair_are_dropped(self):
        from item_beard import main_piece
        image = np.zeros((600, 400, 4), np.uint8)
        image[100:200, 100:200] = 200
        label = image[:, :, 3] > 0
        image[180:260, 199:201] = 200                                # a line that touches the beard, not in its label
        image[300:315, 300:310] = 200                                # a tip that hangs free, 1.5 percent of it
        label[300:315, 300:310] = True
        self.assertTrue((main_piece(image, label)[:, :, 3] > 0)[100:200, 100:200].all())
        self.assertFalse(main_piece(image, label)[210:, :, 3].any())
        self.assertFalse(main_piece(image, None)[300:, :, 3].any())
        self.assertTrue(main_piece(image, None)[210:250, 199:201, 3].all())      # without a label only what is free goes
        image[300:400, 250:350] = 200
        self.assertTrue(main_piece(image, None)[320:, 260:340, 3].any())         # a second large lock stays

    def loop(self):
        image = np.zeros((300, 300, 4), np.uint8)
        cv.circle(image, (150, 150), 90, (40, 45, 50, 255), -1)
        cv.circle(image, (150, 150), 25, (253, 254, 255, 255), -1)   # the ground in a loop, 8 percent of the thing
        return image

    def test_ground_inside_a_loop_goes_and_light_cloth_stays(self):
        import item_ground
        image = self.loop()
        image[90:96, 140:146, :3] = 150                              # shine is no ground
        out, n = item_ground.clear(image, (255, 255, 255))
        self.assertFalse(out[128:172, 145:155, 3].any())
        self.assertTrue(out[90:96, 140:146, 3].all() and out[150, 185, 3] and 1900 < n < 2500)
        self.assertEqual(item_ground.clear(image, (195, 193, 192))[1], 0)      # another ground
        pale = image.copy()
        pale[(image[:, :, 3] > 0) & (image[:, :, 0] < 60), :3] = (225, 228, 230)
        self.assertEqual(item_ground.clear(pale, (255, 255, 255))[1], 0)
        glow = np.zeros_like(image)
        y, x = np.mgrid[:300, :300]
        glow[..., :3] = np.clip(255-4*np.hypot(x-150, y-150), 40, 255)[..., None]
        glow[..., 3] = image[..., 3]
        self.assertEqual(item_ground.clear(glow, (255, 255, 255))[1], 0)

    def cleared(self, sheet_thing, alone, metal=False):
        """pixels that go from a drawing made alone on white, when the grey sheet shows the thing like this"""
        import item_ground
        view, label = np.full((400, 300, 3), 195, np.uint8), np.zeros((400, 300), bool)
        label[100:300, 80:220] = True
        view[100:300, 80:220] = sheet_thing
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"_straight/000.png"
            path.parent.mkdir()
            cv.imwrite(str(path), alone)
            item_ground.clear_files(Path(d), lambda a: view, lambda a: label, metal)
            return int((alone[..., 3] > 0).sum()-(cv.imread(str(path), -1)[..., 3] > 0).sum())

    def test_white_that_belongs_to_the_thing_stays(self):
        dark = np.full((200, 140, 3), 45, np.uint8)
        self.assertGreater(self.cleared(dark, self.loop()), 1900)    # nothing white on the sheet: it is the ground
        coat, big = dark.copy(), np.zeros((800, 600, 4), np.uint8)
        big[50:750, 60:540] = (45, 45, 45, 255)
        for y in (40, 80, 120, 160):                                 # a dark coat with four white buttons
            cv.circle(coat, (70, y), 2, (235, 236, 238), -1)
            cv.circle(big, (300, 60+4*y), 12, (253, 253, 253, 255), -1)
        self.assertEqual(self.cleared(coat, big), 0)
        self.assertGreater(self.cleared(dark, big), 1500)            # the same drawing without white on the sheet
        check, cloth = dark.copy(), big.copy()
        for y in range(0, 200, 20):                                  # black and white cloth
            check[y:y+10, (y//2) % 20::20] = 240
            for x in range(80, 520, 40):
                cloth[60+3*y:80+3*y, x:x+14, :3] = 254
        self.assertEqual(self.cleared(check, cloth), 0)

    def test_silver_on_a_grey_sheet_stays(self):
        import item_ground
        view, label = np.full((300, 300, 3), 195, np.uint8), np.zeros((300, 300), bool)
        image = self.loop()
        image[(image[..., 0] > 200), :3] = 195                       # a silver disc in dark enamel
        with tempfile.TemporaryDirectory() as d:
            for metal in (True, False):
                cv.imwrite(str(Path(d)/"object_000.png"), image)
                self.assertEqual(bool(item_ground.clear_files(Path(d), lambda a: view, lambda a: label, metal)), not metal)

    def test_a_pale_edge_goes_and_light_hair_stays(self):
        from item_beard import pale_edge
        image = np.zeros((80, 80, 4), np.uint8)
        image[20:60, 20:60] = (110, 112, 114, 255)
        image[20:60, 40:60, :3] = 190                                # a light half of the beard is no ground
        image[59, 20:36, :3] = 200
        out = pale_edge(image)
        self.assertFalse(out[59, 22:34, 3].any())
        self.assertTrue(out[21:59, 21:59, 3].all() and out[59, 48:60, 3].all() and out[20:59, 59, 3].all())

    def test_face_outside_beard_cannot_transfer_any_lines(self):
        from item_beard import texture
        guide = self.tile.copy()
        face = np.full_like(guide[:, :, :3], 190)
        cv.circle(face, (300, 310), 42, (40, 40, 40), 6)
        out, used = texture(guide, face)
        self.assertFalse(used)
        np.testing.assert_array_equal(out[310, 342], guide[310, 342])
        np.testing.assert_array_equal(out[:, :, 3], guide[:, :, 3])

class SourceModel(unittest.TestCase):
    """Hidden paint comes from the model that made the picture, and any other choice is said."""

    def ask(self, model, hole=True):
        from PIL import Image, PngImagePlugin

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"1-sheet").mkdir()
            info = PngImagePlugin.PngInfo()
            if model:
                info.add_text("parameters", "a red coat\nNegative prompt: glass\nSteps: 27, Sampler: DPM++ 2M, "
                              f"Schedule type: Karras, CFG scale: 6.5, Seed: 12, Size: 64x64, Model: {model}")
            Image.new("RGB", (64,64), (180,92,60)).save(root/"1-sheet/view_000.png", pnginfo=info)
            seen = np.full((64,64,4), 200, np.uint8)
            gap = np.zeros((64,64), bool)
            gap[20:40,20:40] = True
            jobs, character = [], {"seed":12}

            def run(cmd, **_):
                jobs.append(json.loads(Path(cmd[-1]).read_text())["steps"][0])
                return SimpleNamespace(returncode=1, stdout='{"ok": false}')

            row = {"name":"coat", **({"_missing":gap} if hole else {})}
            with patch.object(items, "ROOT", root), patch.object(items.subprocess, "run", side_effect=run):
                with self.assertRaises(ValueError):
                    items.edit(root/"2-layers/coat/_work", row, character, "000", seen, 0, "Continue it.")
            return jobs[0], character["_models"]

    def test_a_known_source_paints_its_own_hidden_parts(self):
        step, said = self.ask("animagine-xl-4.0")
        self.assertEqual({k: step[k] for k in ("kind","model","steps","sampler","scheduler","cfg","negative")},
                         dict(kind="inpaint", model="animagine", steps=27, sampler="dpmpp_2m", scheduler="karras", cfg=6.5, negative="glass"))
        self.assertTrue(step["prompt"].startswith("a red coat"))
        self.assertIn("the model that made the picture", said[0])

    def test_klein_stands_in_and_the_reason_is_said(self):
        for model, hole, why in (("no-such-mix", True, "not a model here"), (None, True, "carries no settings"),
                                 ("animagine-xl-4.0", False, "cannot draw a whole piece")):
            with self.subTest(model=model, hole=hole):
                step, said = self.ask(model, hole)
                self.assertEqual((step["kind"], step["engine"], step["steps"]), ("edit", "klein", 4))
                self.assertEqual(len(said), 1)
                self.assertIn("drawn by Klein", said[0])
                self.assertIn(why, said[0])


class Completion(unittest.TestCase):
    def test_empty_side_without_front_still_fails(self):
        side = np.zeros((80, 120, 4), np.uint8)
        with self.assertRaisesRegex(ValueError, "090.*no complete outline"):
            items.check_completion({"090": side}, {"id": "pouch"})

    def test_closed_panel_and_front_opening(self):
        front = np.full((90, 80, 4), 255, np.uint8)
        rear = front.copy()
        rear[20:50, 30:60, 3] = 0
        with self.assertRaisesRegex(ValueError, "180.*hole"):
            items.check_completion({"180":rear, "000":front}, {"id":"shirt"})
        items.check_completion({"000":rear, "180":rear}, {"id":"shirt"})

    def test_cut_leg_and_empty_reverse(self):
        front = np.full((180, 100, 4), 255, np.uint8)
        side = front.copy()
        side[55:112, :78, 3] = 0
        with self.assertRaisesRegex(ValueError, "090.*interrupted"):
            items.check_completion({"000":front, "090":side}, {"id":"panel","openings":["waist","ankle"]})
        side[90:, :88, 3] = 0
        with self.assertRaisesRegex(ValueError, "180.*inside"):
            items.check_completion({"000":front, "180":side}, {"id":"panel","_rear_lining":True})

    def test_a_wrong_width_is_said_and_stops_nothing(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"2-layers"/"sleeve"
            pic = np.zeros((240,180,4),np.uint8)
            pic[40:200,50:120] = 255
            directory = out.parent/"_work/00-dressed/labels/090"
            directory.mkdir(parents=True)
            for name in ("sleeve","figure"):
                cv.imwrite(str(directory/(name+".png")), pic[:, :, 3])
            wide = pic.copy()
            wide[40:200,120:145] = 255
            items.save(out/"object_090.png", pic)
            row = dict(id="sleeve",kind="cloth")
            notes = items.validate_candidate(out, {"000":pic,"090":wide}, row)
            self.assertRegex(notes[0],"Delivered with a fault. 090 width")
            self.assertEqual(len(row["_faults"]),1)
            self.assertTrue((out/"_work/candidate-review.json").is_file())
