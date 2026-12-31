"""Registered layer isolation preserves ownership and treats occlusions explicitly."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))

import item_draw
import item_stage_folder
import item_isolate
import item_materials

setUpModule = item_stage_folder.away


class Isolation(unittest.TestCase):
    def stage(self, figures):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        folder = root/"2-layers"/"belt"
        for angle,(drawing,labels) in figures.items():
            item_draw.save(root/"1-sheet"/f"view_{angle}.png",drawing)
            for key,mark in labels.items():
                item_draw.save(folder.parent/"_work/00-dressed/labels"/angle/f"{key}.png",
                               mark.astype("uint8")*255)
        return folder

    def test_foreground_is_missing_material_instead_of_rgb_evidence(self):
        own = np.zeros((48,64),bool)
        own[16:29,6:58] = True
        arm = np.zeros_like(own)
        arm[:,26:36] = True
        rgb = np.full((*own.shape,3),[58,80,102],np.uint8)
        rgb[arm] = [20,20,230]
        folder = self.stage({"090":(rgb,{"belt":own,"sleeve":arm})})
        row = {"id":"belt","kind":"cloth","form":"band","_before":"_work/00-dressed",
               "_near":["sleeve"],"_layers":["belt","sleeve"]}
        frames,report,evidence = item_isolate.analyse(folder,row,("090",))
        image = frames["090"]
        self.assertEqual(report["090"]["occluded_pixels"],130)
        self.assertFalse(np.any(evidence["090"]["visible"]&arm))
        self.assertGreater(report["090"]["hidden_pixels"],0)
        self.assertFalse(image[arm,3].any())
        self.assertFalse(evidence["090"]["hidden"][16,30])
        self.assertFalse(evidence["090"]["hidden"][28,30])
        asked = []
        def drawn(job,stage,log,name):
            """Every step gives its own input back, with the belt run on over the sleeve."""
            asked.extend(job["steps"])
            files = {}
            for step in job["steps"]:
                picture = cv.imread(step["input"])
                picture[np.abs(picture.astype(int)-[20,20,230]).max(2)<60] = [61,83,103]
                item_draw.save(log/f"{step['id']}.png",picture)
                files[step["id"]] = f"{step['id']}.png"
            (log/"result.json").write_text(json.dumps({"ok":True,"results":files}))
            home.append(log)
            return True
        home = []
        layers = [{"id":"sleeve","name":"the sleeve"},{"id":"belt","name":"belt"}]
        with patch.object(item_draw,"run_drawing",side_effect=drawn), patch.object(item_draw,"resolve_runtime_home",side_effect=lambda _: home[0]), \
                patch.object(item_draw,"drawing_step",side_effect=lambda *a: a[-1]):
            out,said = item_draw.complete_gap(folder/"_work",row|{"name":"belt"},{"seed":1,"layers":layers},"090",image,evidence["090"]["hidden"])
        self.assertEqual([step["id"].split("_",2)[2] for step in asked],["whole_1","tight_1"])
        self.assertTrue(all("sleeve" in step["prompt"] and "shadow" in step["prompt"] for step in asked),asked)
        self.assertEqual((list(said["taken"]),len(said["offered"]),said["goes_too"]),(["sleeve"],2,"its shadow"))
        original = image[...,3]>127
        np.testing.assert_array_equal(out[original],image[original])
        filled = evidence["090"]["hidden"]
        np.testing.assert_allclose(out[22,30,:3].astype(int),[61,83,103],atol=12)
        self.assertFalse(out[~(original|filled),3].any())


    def test_hidden_view_uses_an_observed_donor_with_no_fake_placement(self):
        front = np.zeros((48,64),bool)
        front[10:34,15:45] = True
        side = front.copy()
        mask = front.copy()
        mask[:,40:] = False
        over = side & ~mask
        side[:] = False
        side[10:34,37:45] = True
        over[10:34,37:45] = True
        rgb = np.full((*front.shape,3),[33,55,99],np.uint8)
        folder = self.stage({"000":(rgb,{"belt":front}),"090":(rgb,{"belt":side,"sleeve":over})})
        row = {"id":"belt","form":"object","_before":"_work/00-dressed",
               "_near":["sleeve"],"_layers":["belt","sleeve"]}
        row["name"] = "belt"
        isolated = item_draw.isolated_frames(folder,folder,row)
        frames,donors,report = isolated
        self.assertIn("000",frames)
        self.assertNotIn("090",frames)
        self.assertEqual(donors["090"],["000"])
        self.assertEqual(report["090"]["placement"],"unmeasured")
        self.assertIn("no owned pixels",report["090"]["reason"])
        with patch.object(item_draw,"edit",side_effect=ValueError("test failed drawing")):
            notes,finished,study = item_draw.save_isolated(folder,row,{"seed":1},isolated)
        self.assertEqual(set(study),{"000"})
        self.assertEqual(set(finished),{"000"})
        self.assertFalse((folder/"_large/090.png").exists())
        self.assertTrue(any("test failed drawing" in note for note in notes))


    def test_sparse_observation_is_kept(self):
        owned = np.zeros((70,100),bool)
        owned[10:60,10:90] = True
        sparse = np.zeros_like(owned)
        sparse[30:35,10:15] = True
        rgb = np.full((*owned.shape,3),[83,100,124],np.uint8)
        folder = self.stage({"000":(rgb,{"belt":owned}),"090":(rgb,{"belt":sparse})})
        row = {"id":"belt","form":"band","_before":"_work/00-dressed","_layers":["belt"]}
        frames,donors,report = item_draw.isolated_frames(folder,folder,row)
        np.testing.assert_array_equal(frames["090"][...,3]>=128,sparse)
        self.assertTrue(report["090"]["evidence_only"])
        with patch.object(item_draw,"edit") as edit:
            _,placed,study = item_draw.save_isolated(folder,row,{"seed":1},(frames,{},report))
        edit.assert_not_called()
        self.assertEqual(set(placed),{"000","090"})
        self.assertEqual(set(study),{"000"})
        self.assertEqual(report["090"]["drawing"],"evidence only")
        self.assertFalse((folder/"_large/090.png").exists())
        self.assertTrue((folder/"object_090.png").exists())

    def test_visible_crop_above_500_can_still_be_evidence_only(self):
        broad = np.ones((180,190),bool)
        sliver = np.zeros_like(broad)
        sliver[10:30,15:45] = True
        rgb = np.full((*broad.shape,3),91,np.uint8)
        folder = self.stage({"000":(rgb,{"belt":broad}),"270":(rgb,{"belt":sliver})})
        row = {"id":"belt","_before":"_work/00-dressed","_layers":["belt"]}
        frames,report,_ = item_isolate.analyse(folder,row,("000","270"))
        self.assertTrue(report["270"]["evidence_only"])
        self.assertEqual(int((frames["270"][...,3]>127).sum()),600)

    def test_hair_never_claims_marked_face_or_ear(self):
        hair = np.zeros((90,120),bool)
        hair[10:75,14:100] = True
        face = np.zeros_like(hair)
        face[23:45,65:81] = True
        ear = np.zeros_like(hair)
        ear[51:65,25:40] = True
        rgb = np.full((*hair.shape,3),[86,93,120],np.uint8)
        folder = self.stage({"090":(rgb,{"hair":hair,"face":face,"ear_l":ear})})
        row = {"id":"hair","kind":"hair","form":"hair","_before":"_work/00-dressed","_layers":["hair"]}
        frames,_,measured = item_isolate.analyse(folder,row,("090",))
        np.testing.assert_array_equal(frames["090"][...,3]>127,hair&~face&~ear)
        self.assertFalse(measured["090"]["hidden"][face|ear].any())

    def test_continuation_keeps_observed_views_for_failed_and_small_edits(self):
        for shape, width, should_call in (((160,160),7,True),((90,100),2,False),
                                           ((160,300),8,False)):
            with self.subTest(shape=shape,width=width):
                hh,ww = shape
                hidden = np.zeros(shape,bool)
                hidden[20:75 if should_call else 50,50:50+width] = True
                frame = np.zeros((*shape,4),np.uint8)
                frame[3:hh-3,4:ww-4] = [56,71,87,255]
                frame[hidden] = 0
                folder = self.stage({})
                item_draw.save(folder/"_work/hidden_270.png",hidden.astype("uint8")*255)
                item_draw.save(folder/"_work/style_270.png",frame)
                isolated = {"270":frame},{},{"270":{}}
                with patch.object(item_draw,"run_drawing",side_effect=ValueError("test edit failed")) as edit:
                    _,finished,study = item_draw.save_isolated(
                        folder,{"id":"belt","name":"leather belt"},{"seed":1},isolated)
                self.assertEqual(edit.call_count,2 if should_call else 0)
                self.assertIn("270",study)
                self.assertEqual(isolated[2]["270"]["drawing"],"continued")
                self.assertIn("test edit failed" if should_call else "Small gap",
                              isolated[2]["270"]["drawing_reason"])
                result = finished["270"]
                # The final alpha pass softens only the outer rim. The
                # observed cloth inside it stays exact.
                interior = frame[...,3]>127
                interior[3:9,:] = interior[hh-9:hh-3,:] = False
                interior[:,4:10] = interior[:,ww-10:ww-4] = False
                np.testing.assert_array_equal(result[interior],frame[interior])
                self.assertTrue((result[hidden]==[56,71,87,255]).all())

    def test_fill_style_compares_lining_nearby(self):
        hidden = np.zeros((100,130),bool)
        hidden[45:65,60:80] = True
        observed = np.zeros((*hidden.shape,4),np.uint8)
        observed[6:94,10:120] = [40,45,49,255]
        observed[8:21,12:118:4,:3] = 160
        observed[hidden] = 0
        accepted = observed.copy()
        accepted[hidden] = [40,45,49,255]
        result = item_draw.item_finish.fill_check(accepted,observed,hidden)
        self.assertEqual(result["fill_edge_ratios"],[1.])
        striped = accepted.copy()
        striped[45:65,61:80:3,:3] = 80
        with self.assertRaisesRegex(ValueError,"Filled linework"):
            item_draw.item_finish.fill_check(striped,observed,hidden)

    def test_band_connections_remove_off_course_scraps_and_refuse_a_triangle(self):
        seen = np.zeros((100,130),bool)
        seen[27:37,11:47] = seen[27:37,58:92] = True
        seen[56:66,12:42] = seen[56:66,64:96] = True
        seen[29:32,95:98] = True
        seen[43:47,101:104] = True
        cleaned = item_isolate.item_band_outline.without_scraps(seen)
        self.assertTrue(cleaned[30,96])
        self.assertFalse(cleaned[44,102])
        covered = np.zeros_like(seen)
        covered[21:70,40:66] = True
        gap = item_isolate.drawing_gap(
            {"visible":cleaned,"own":seen,"covered":covered,"foreign":covered},
            {"id":"straps","form":"band"})
        self.assertTrue(gap[32,47:58].all())
        self.assertTrue(gap[61,42:64].all())
        self.assertFalse(gap[38:54].any())

    def test_pouch_owns_the_joint_removal_mark_in_the_rear(self):
        pouch = np.zeros((70,100),bool)
        pouch[25:51,15:24] = True
        rgb = np.full((*pouch.shape,3),[68,87,114],np.uint8)
        folder = self.stage({"180":(rgb,{"belt":pouch,"pouch":pouch})})
        common = {"_before":"_work/00-dressed","_layers":["belt","pouch"]}
        rows = (common|{"id":"belt","form":"band","_attached":["pouch"],
                         "take_off":{"parts":{"pouch":{}}}},
                common|{"id":"pouch","with":"belt"})
        band,report,_ = item_isolate.analyse(folder,rows[0],("180",))
        child,_,_ = item_isolate.analyse(folder,rows[1],("180",))
        self.assertEqual(report["180"]["status"],"unseen")
        self.assertNotIn("180",band)
        np.testing.assert_array_equal(child["180"][...,3]>=128,pouch)

    def test_upper_band_keeps_duplicate_run_without_leaking_label_rims(self):
        band = np.zeros((70,100),bool)
        band[33:43,15:87] = True
        other = band.copy()
        other[43,54:59] = True
        rgb = np.full((*band.shape,3),[68,87,114],np.uint8)
        folder = self.stage({"180":(rgb,{"belt":other,"waist":band})})
        row = {"id":"belt","form":"band","_layers":["belt","waist"],"_bands":["belt","waist"],
               "_near":["waist"],"_before":"_work/00-dressed"}
        observed,report,_ = item_isolate.analyse(folder,row,("180",))
        self.assertFalse(observed)
        self.assertEqual(report["180"]["visible_pixels"],0)

    def test_same_colour_neighbour_without_connected_ownership_is_removed(self):
        own = np.zeros((48,64),bool)
        own[15:32,9:32] = True
        own[20:30,42:53] = True
        other = np.zeros_like(own)
        other[18:31,40:55] = True
        rgb = np.full((*own.shape,3),70,np.uint8)
        folder = self.stage({"000":(rgb,{"belt":own,"pouch":other})})
        row = {"id":"belt","form":"object","_before":"_work/00-dressed",
               "_near":[],"_layers":["belt","pouch"]}
        frames,report,_ = item_isolate.analyse(folder,row,("000",))
        self.assertEqual(report["000"]["foreign_removed_pixels"],110)
        self.assertFalse(frames["000"][other,3].any())
        self.assertTrue(frames["000"][25,23,3])

    def test_exposure_recovered_from_a_consistent_peeled_state(self):
        owned = np.zeros((48,64),bool)
        owned[15:31,12:52] = True
        old = np.full((*owned.shape,3),[15,15,210],np.uint8)
        fresh = np.full_like(old,[41,64,81])
        folder = self.stage({"000":(old,{"belt":owned,"sleeve":owned})})
        previous = folder.parent/"sleeve"
        item_draw.save(previous/"labels/000/belt.png",owned.astype("uint8")*255)
        item_draw.save(previous/"without_000.png",fresh)
        item_draw.save(folder/"seen_000.png",np.dstack((fresh,owned.astype("uint8")*255)))
        item_draw.save(folder/"removed_000.png",owned.astype("uint8")*255)
        item_draw.save(folder/"without_000.png",old)
        row = {"id":"belt","form":"band","kind":"cloth","_before":"sleeve",
               "_near":["sleeve"],"_layers":["belt","sleeve"]}
        frames,report,_ = item_isolate.analyse(folder,row,("000",))
        self.assertEqual(report["000"]["source_state"],"sleeve")
        np.testing.assert_array_equal(frames["000"][owned,:3],fresh[owned])

    def test_preceding_state_and_dressed_sheet_keep_independent_pixels(self):
        owned = np.zeros((48,64),bool)
        owned[15:31,12:52] = True
        strap = np.zeros_like(owned)
        strap[:,23:33] = True
        dressed = np.full((*owned.shape,3),[26,42,83],np.uint8)
        prior = np.full_like(dressed,[35,55,99])
        folder = self.stage({"000":(dressed,{"belt":owned,"strap":strap})})
        previous = folder.parent/"strap"
        item_draw.save(previous/"labels/000/belt.png",owned.astype("uint8")*255)
        item_draw.save(previous/"without_000.png",prior)
        row = {"id":"belt","form":"band","kind":"cloth","_before":"strap",
               "_near":["strap"],"_layers":["belt","strap"]}
        frames,report,measured = item_isolate.analyse(folder,row,("000",))
        self.assertEqual(report["000"]["source_state"],"strap")
        self.assertEqual(report["000"]["hidden_pixels"],0)
        np.testing.assert_array_equal(frames["000"][owned,:3],prior[owned])
        np.testing.assert_array_equal(measured["000"]["sheet_visible"],owned&~strap)
        np.testing.assert_array_equal(measured["000"]["sheet_rgb"],dressed)

    def test_stale_peeled_tag_does_not_override_the_sheet(self):
        owned = np.zeros((48,64),bool)
        owned[15:31,12:52] = True
        old = np.full((*owned.shape,3),[30,67,90],np.uint8)
        fresh = np.full_like(old,[145,76,41])
        folder = self.stage({"000":(old,{"belt":owned})})
        previous = folder.parent/"sleeve"
        item_draw.save(previous/"labels/000/belt.png",owned.astype("uint8")*255)
        item_draw.save(previous/"without_000.png",fresh)
        item_draw.save(folder/"seen_000.png",np.dstack((fresh,owned.astype("uint8")*255)))
        item_draw.save(folder/"removed_000.png",owned.astype("uint8")*255)
        item_draw.save(folder/"without_000.png",fresh)
        row = {"id":"belt","form":"band","kind":"cloth","_before":"sleeve",
               "_near":["sleeve"],"_layers":["belt","sleeve"]}
        frames,report,_ = item_isolate.analyse(folder,row,("000",))
        self.assertEqual(report["000"]["source_state"],"dressed sheet")
        np.testing.assert_array_equal(frames["000"][owned,:3],old[owned])

    def test_uncontested_contrasting_inset_remains_visible(self):
        owned = np.zeros((40,44),bool)
        owned[6:30,8:37] = True
        inset = owned.copy()
        inset[:10] = False
        inset[15:] = False
        rgb = np.full((*owned.shape,3),[210,217,226],np.uint8)
        rgb[inset] = [28,30,185]
        folder = self.stage({"000":(rgb,{"belt":owned})})
        row = {"id":"belt","name":"white plate","colour":"#e2d9d2","kind":"hard",
               "_before":"_work/00-dressed","_layers":["belt"]}
        frames,_,_ = item_isolate.analyse(folder,row,("000",))
        self.assertTrue(frames["000"][inset,3].all())
        result = item_isolate.drawing_gap({"visible":owned,"own":owned,"covered":~owned&False,
                                           "foreign":~owned&False},row)
        self.assertFalse(result.any())
        np.testing.assert_array_equal(frames["000"][inset,:3],rgb[inset])

    def test_hand_mark_is_under_a_close_glove(self):
        owned = np.zeros((32,48),bool)
        owned[9:24,7:27] = True
        rgb = np.full((*owned.shape,3),55,np.uint8)
        folder = self.stage({"000":(rgb,{"gloves":owned,"hand":owned})})
        row = {"id":"gloves","form":"close","kind":"cloth","_before":"_work/00-dressed",
               "_near":[],"_layers":["gloves"]}
        frames,report,_ = item_isolate.analyse(folder,row,("000",))
        self.assertEqual(report["000"]["visible_fraction"],1.)
        np.testing.assert_array_equal(frames["000"][...,3]>127,owned)

    def test_join_of_cloth_patches_is_only_under_marked_foreground(self):
        owned = np.zeros((65,65),bool)
        owned[8:26,7:59] = True
        owned[34:58,7:20] = True
        owned[34:58,46:59] = True
        foreign = np.zeros_like(owned)
        foreign[26:34,7:20] = True
        foreign[26:34,46:57] = True
        opening = np.zeros_like(owned)
        opening[26:34,53:56] = True
        row = {"id":"wrap","kind":"cloth","form":"object"}
        gap = item_isolate.drawing_gap({"visible":owned,"covered":np.zeros_like(owned),
                                         "foreign":foreign,"own":owned,"opening":opening},row)
        self.assertTrue(gap[26:34,7:20].all())
        self.assertFalse(gap[:,20:46].any())
        self.assertFalse(gap[opening].any())

    def test_confirmed_span_cannot_paint_a_declared_opening(self):
        visible = np.zeros((88, 120), bool)
        visible[25:48, 12:45] = visible[25:48, 77:110] = True
        span = np.zeros_like(visible)
        span[25:48, 45:77] = True
        opening = np.zeros_like(visible)
        opening[32:41, 55:67] = True
        item = dict(visible=visible, covered=span, foreign=span, own=visible | span,
                    spans=span, opening=opening)
        gap = item_isolate.drawing_gap(item, dict(id="panel", kind="cloth"))
        self.assertTrue(gap[29, 61])
        self.assertFalse((gap & opening).any())

    def test_waist_gap_tracks_occluder_but_leaves_leg_opening(self):
        seen = np.zeros((100,90),bool)
        seen[9:88,13:69] = True
        seen[12:30,42:53] = False
        seen[45:88,37:48] = False
        cover = np.zeros_like(seen)
        cover[12:30,42:53] = True
        cover[18:25,44:47] = False
        cover[46:60,37:48] = True
        gap = item_isolate.covered_waist(seen,cover)
        self.assertTrue(gap[12:30,42:53].all())
        self.assertFalse(gap[45:].any())

    def test_mask_fill_needs_a_border_of_the_same_piece(self):
        owned = np.zeros((80,100),bool)
        owned[10:30,20:78] = True
        gap = np.zeros_like(owned)
        gap[30:41,27:36] = True
        gap[50:55,12:39] = True
        gap[17:20,78:97] = True
        gap[20:23,92:97] = True
        result = item_isolate.anchored_gap(gap,owned)
        self.assertTrue(result[30:41,27:36].all())
        self.assertFalse(result[50:55,12:39].any())
        self.assertFalse(result[17:23,78:97].any())

    def test_open_bore_is_not_filled_even_with_a_limb_behind_it(self):
        visible = np.zeros((38,38),bool)
        visible[6:32,6:32] = True
        bore = visible.copy()
        bore[:10] = bore[28:] = False
        bore[:,:10] = bore[:,28:] = False
        visible[bore] = False
        fill = item_isolate.supported_gap(visible,bore,open_ends=True)
        self.assertFalse(fill.any())

    def test_pigment_can_settle_overlapping_foreground_marks(self):
        own = np.zeros((38,52),bool)
        own[7:33,5:39] = True
        other = np.zeros_like(own)
        other[20:30,5:39] = True
        rgb = np.full((*own.shape,3),[202,208,214],np.uint8)
        rgb[25:30,5:39] = [42,43,91]
        folder = self.stage({"000":(rgb,{"belt":own,"other":other})})
        row = {"id":"belt","kind":"hard","colour":"#d6d0ca","_near":["other"],
               "_before":"_work/00-dressed","_layers":["belt","other"],
               "_palette":{"belt":"#d6d0ca","other":"#5b2b2a"}}
        frames,_,_ = item_isolate.analyse(folder,row,("000",))
        self.assertTrue(frames["000"][20:25,5:39,3].all())
        self.assertFalse(frames["000"][25:30,5:39,3].any())

    def test_declared_inset_uses_unclaimed_sheet_pixels_between_panels(self):
        own = np.zeros((54,62),bool)
        own[10:45,8:19] = True
        own[10:45,31:47] = True
        stripe = np.zeros_like(own)
        stripe[10:45,19:31] = True
        rival = np.zeros_like(own)
        rival[20:28,19:21] = True
        for name,pigment in (("red band",(49,52,118)),("purple straps",(144,55,102)),
                             ("yellow panels",(32,204,225)),("black trim",(12,13,14))):
            with self.subTest(colour=name):
                rgb = np.full((*own.shape,3),[200,207,218],np.uint8)
                rgb[stripe] = pigment
                folder = self.stage({"000":(rgb,{"belt":own,"rival":rival})})
                row = {"id":"belt","name":f"plate with its {name}","kind":"hard",
                       "_before":"_work/00-dressed","_layers":["belt","rival"]}
                frames,_,_ = item_isolate.analyse(folder,row,("000",))
                self.assertTrue(frames["000"][stripe&~rival,3].all())
                self.assertFalse(frames["000"][rival,3].any())

    def test_declared_trim_cannot_fill_paper_or_skin_inside_a_ring(self):
        own = np.zeros((224,224),bool)
        own[12:212,12:212] = True
        own[62:162,62:162] = False
        empty = np.zeros_like(own)
        for shade in ((255,255,255),(214,216,217),(119,162,199)):
            rgb = np.full((*own.shape,3),[214,216,217],np.uint8)
            rgb[own] = [80,86,93]
            rgb[62:162,62:162] = shade
            row = {"id":"ring","kind":"hard","binding":"stiff","openings":["front","back"]}
            self.assertFalse(item_isolate.declared_trim(rgb,own,own,empty,row).any())

    def test_enclosed_inset_can_have_its_own_colour_inside_a_plate(self):
        own = np.zeros((224,224),bool)
        own[12:212,12:212] = True
        inset = np.zeros_like(own)
        inset[62:162,62:162] = True
        own[inset] = False
        scene = np.full((*own.shape,3),[214,216,217],np.uint8)
        scene[own] = [80,86,93]
        scene[inset] = [144,55,102]
        row = {"id":"plate","name":"chest plate with a purple inset","kind":"hard"}
        result = item_isolate.declared_trim(scene,own,own,np.zeros_like(own),row)
        np.testing.assert_array_equal(result,inset)
        skin = np.array([[[119,162,199]]],dtype=np.uint8)
        scene[inset] = skin[0,0]
        swatch = item_draw.cv.cvtColor(skin,item_draw.cv.COLOR_BGR2Lab)[0,0]*[100./255.,1.,1.]
        self.assertFalse(item_isolate.declared_trim(scene,own,own,np.zeros_like(own),row,[swatch]).any())

    def test_local_fill_rejects_a_small_skin_patch_which_the_whole_style_accepts(self):
        observed = np.zeros((120,140,4),np.uint8)
        observed[9:110,12:124] = [67,91,72,255]
        hidden = np.zeros(observed.shape[:2],bool)
        hidden[84:106,124:132] = True
        result = observed.copy()
        result[hidden] = [117,161,209,255]
        item_draw.item_finish.style_check(result,observed)
        skin = item_draw.cv.cvtColor(np.uint8([[[117,161,209]]]),item_draw.cv.COLOR_BGR2Lab)[0,0].astype(float)
        skin[0] *= 100./255.
        with self.assertRaisesRegex(ValueError,"Skin colour"):
            item_draw.item_finish.fill_check(result,observed,hidden,[skin])

    def test_unseen_drawing_has_its_own_artwork_and_no_placement(self):
        mark = np.zeros((54,62),bool)
        mark[10:45,8:36] = True
        rgb = np.full((*mark.shape,3),[80,94,110],np.uint8)
        folder = self.stage({"000":(rgb,{"belt":mark})})
        row = {"id":"belt","name":"belt","_before":"_work/00-dressed","_layers":["belt"]}
        seed = {"seed":1}
        isolated = item_draw.isolated_frames(folder,folder,row)
        result = np.full((1024,1024,3),255,np.uint8)
        result[350:650,250:750] = [80,94,110]
        result[425:575,350:650] = [84,98,114]
        with patch.object(item_draw,"edit",return_value=result) as draw, patch.object(
                item_draw.item_finish,"construction_check",return_value={"passes":True,"reason":""}):
            _,finished,study = item_draw.save_isolated(folder,row,seed,isolated)
        self.assertEqual(draw.call_count,3)
        self.assertEqual(set(finished),{"000"})
        self.assertEqual(set(study),{"000","090","180","270"})
        self.assertFalse((folder/"object_090.png").exists())
        _,(_,_,w,h) = item_draw.crop(item_draw.cv.imread(str(folder/"_large/090.png"),-1))
        self.assertGreaterEqual(max(w,h),600)

    def test_a_redraw_is_used_with_a_note_whether_or_not_a_model_looked(self):
        mark = np.zeros((54,62),bool)
        mark[10:45,8:36] = True
        rgb = np.full((*mark.shape,3),[80,94,110],np.uint8)
        folder = self.stage({"000":(rgb,{"belt":mark})})
        row = {"id":"belt","name":"belt","_before":"_work/00-dressed","_layers":["belt"]}
        seed = {"seed":1}
        isolated = item_draw.isolated_frames(folder,folder,row)
        candidate = np.full((1024,1024,3),255,np.uint8)
        candidate[350:650,250:750] = [80,94,110]
        candidate[425:575,350:650] = [84,98,114]
        for hint in ({"side_effect":item_draw.item_finish.ReviewUnavailable("No vision model is named")},
                     {"return_value":{"passes":False,"reason":"second hanging end"}}):
            with self.subTest(hint=hint), patch.object(item_draw,"edit",return_value=candidate) as draw, patch.object(
                    item_draw.item_finish,"construction_check",**hint):
                notes,finished,study = item_draw.save_isolated(folder,row,seed,isolated)
                self.assertEqual(draw.call_count,3)
                self.assertEqual(set(finished),{"000"})
                self.assertEqual(set(study),{"000","090","180","270"})
                self.assertTrue((folder/"_large/090.png").is_file())
                self.assertTrue(any("never seen" in note and ("No vision model" in note or "second hanging end" in note) for note in notes))

    def test_measured_faults_redraw_and_name_the_fault_in_the_next_request(self):
        subject = np.zeros((80,100,4),np.uint8)
        subject[10:70,20:80] = [52,73,96,255]
        subject[26:52,42:65,:3] = [61,82,105]
        drawn = np.full((1024,1024,3),255,np.uint8)
        drawn[192:832,192:832] = [52,73,96]
        drawn[362:640,427:672] = [61,82,105]
        folder = self.stage({})
        with patch.object(item_draw,"edit",return_value=drawn) as edit, patch.object(
                item_draw.item_finish,"style_check",side_effect=[
                    ValueError("second hanging end"),ValueError("new cutout"),ValueError("new flap")]):
            with self.assertRaisesRegex(ValueError,"second hanging end; new cutout"):
                item_draw.draw_hidden(folder,{"id":"belt","name":"belt"},{"seed":1},"090",
                                      ["000"],{"000":subject},{"000":subject})
        self.assertEqual(edit.call_count,3)
        self.assertTrue(np.array_equal(edit.call_args_list[0].args[1]["_style"],subject))
        self.assertIn("second hanging end",edit.call_args_list[1].args[-1])

    def test_style_rejects_a_new_dark_line_pattern(self):
        swatch = np.full((256,256,4),(49,70,99,255),np.uint8)
        striped = swatch.copy()
        striped[::6,:,:3] = 8
        with self.assertRaisesRegex(ValueError,"Edge density"):
            item_draw.item_finish.style_check(striped,swatch)

    def test_shared_band_mark_keeps_the_upper_run_separate(self):
        owned = np.zeros((44,62),bool)
        owned[7:15,5:55] = True
        owned[15:37,25:29] = True
        rgb = np.full((*owned.shape,3),[62,80,99],np.uint8)
        folder = self.stage({"000":(rgb,{"belt":owned,"lower":owned})})
        row = {"id":"belt","name":"waist belt","form":"band","_before":"_work/00-dressed",
               "_layers":["belt","lower"],"_bands":["belt","lower"]}
        frames,_,_ = item_isolate.analyse(folder,row,("000",))
        self.assertTrue(frames["000"][9,20,3])
        self.assertFalse(frames["000"][28,26,3])

    def test_shared_band_is_split_after_a_nearer_strap_is_excluded(self):
        shared = np.zeros((70,82),bool)
        shared[22:33,12:70] = True
        shared[41:52,12:70] = True
        shared[28:69,14:20] = True
        strap = np.zeros_like(shared)
        strap[3:25,12:65] = True
        rgb = np.full((*shared.shape,3),[62,80,99],np.uint8)
        folder = self.stage({"090":(rgb,{"belt":shared|strap,"lower":shared,"strap":strap})})
        row = {"id":"belt","name":"waist belt","form":"band","_before":"_work/00-dressed",
               "_layers":["belt","lower","strap"],"_bands":["belt","lower"],"_near":["strap"]}
        frames,_,_ = item_isolate.analyse(folder,row,("090",))
        self.assertTrue(frames["090"][31,51,3])
        self.assertFalse(frames["090"][46,51,3])
        self.assertFalse(frames["090"][63,16,3])

    def test_thin_unattached_label_streak_does_not_reach_the_drawing(self):
        owned = np.zeros((42,55),bool)
        owned[6:21,8:37] = True
        owned[32,9:34] = True
        rgb = np.full((*owned.shape,3),90,np.uint8)
        folder = self.stage({"000":(rgb,{"belt":owned})})
        row = {"id":"belt","name":"belt","_before":"_work/00-dressed","_layers":["belt"]}
        frames,_,_ = item_isolate.analyse(folder,row,("000",))
        self.assertTrue(frames["000"][12,:,3].any())
        self.assertFalse(frames["000"][32,:,3].any())

    def test_no_owned_view_names_the_cause(self):
        mark = np.zeros((32,40),bool)
        rgb = np.zeros((*mark.shape,3),np.uint8)
        folder = self.stage({"000":(rgb,{"belt":mark})})
        row = {"id":"belt","_before":"_work/00-dressed","_layers":["belt"]}
        with self.assertRaisesRegex(ValueError,"000 ownership mark is empty"):
            item_draw.isolated_frames(folder,folder,row)
        self.assertTrue((folder/"_work/isolation.json").is_file())

    def test_a_single_metal_material_has_no_host_to_relabel(self):
        mark = np.zeros((40,40),bool)
        mark[5:23,5:17] = True
        mark[30,30] = True
        peer = np.zeros_like(mark)
        peer[5:23,5:17] = True
        item_materials.confirm_islands({"000":{"metal":mark},"090":{"metal":peer}})
        self.assertTrue(mark[30,30])

    def _three_islands(self, shape=(120, 180)):
        c1 = np.zeros(shape, bool); c1[15:45, 10:40] = True   # 900 px
        c2 = np.zeros(shape, bool); c2[18:43, 72:100] = True  # 700 px
        c3 = np.zeros(shape, bool); c3[18:43, 132:156] = True # 600 px
        return c1, c2, c3, c1 | c2 | c3

    def test_exact_duplicate_multi_island_preserves_all_components_both_orders(self):
        c1, c2, c3, union = self._three_islands()
        rgb = np.zeros((*union.shape, 3), np.uint8)
        rgb[union] = [49, 176, 245]  # BGR for #F5B031
        folder = self.stage({"000": (rgb, {"acc_a": union, "acc_b": union})})
        palette = {"acc_a": "#F5B031", "acc_b": "#F5B031"}
        for order in (("acc_a", "acc_b"), ("acc_b", "acc_a")):
            with self.subTest(order=order):
                outer, inner = order
                row_out = {"id": outer, "kind": "hard", "form": "object", "colour": "#F5B031",
                           "_before": "_work/00-dressed", "_near": [], "_layers": list(order), "_palette": palette}
                row_in = {"id": inner, "kind": "hard", "form": "object", "colour": "#F5B031",
                          "_before": "_work/00-dressed", "_near": [outer], "_layers": list(order), "_palette": palette}
                f_out, r_out, _ = item_isolate.analyse(folder, row_out, ("000",))
                f_in, r_in, _ = item_isolate.analyse(folder, row_in, ("000",))
                vis_out = f_out["000"][..., 3] >= 128
                np.testing.assert_array_equal(vis_out, union)
                self.assertEqual(r_out["000"]["visible_pixels"], 2200)
                self.assertEqual(r_out["000"]["foreign_removed_pixels"], 0)
                self.assertEqual(r_out["000"]["unresolved_labels"], [inner])
                self.assertEqual(r_out["000"]["identity_status"], "unresolved")
                self.assertNotIn("000", f_in)
                self.assertEqual(r_in["000"]["visible_pixels"], 0)
                self.assertEqual(r_in["000"]["unresolved_labels"], [outer])
                self.assertEqual(r_in["000"]["identity_status"], "unresolved")
                self.assertIn("indistinguishable mask", r_in["000"]["reason"])

    def test_asymmetric_near_duplicate_keeps_all_islands_and_drops_duplicate_rim(self):
        c1_full = np.zeros((120, 180), bool); c1_full[15:45, 10:40] = True   # 900
        c1_trim = np.zeros((120, 180), bool); c1_trim[15:45, 10:39] = True   # 870
        c2_full = np.zeros((120, 180), bool); c2_full[15:45, 70:100] = True  # 900
        c2_trim = np.zeros((120, 180), bool); c2_trim[15:45, 70:98] = True   # 840
        c3 = np.zeros((120, 180), bool); c3[18:43, 132:156] = True           # 600
        ma = c1_trim | c2_full | c3
        mb = c1_full | c2_trim | c3
        rgb = np.zeros((120, 180, 3), np.uint8)
        rgb[ma | mb] = [49, 176, 245]
        folder = self.stage({"000": (rgb, {"acc_a": ma, "acc_b": mb})})
        palette = {"acc_a": "#F5B031", "acc_b": "#F5B031"}
        masks = {"acc_a": ma, "acc_b": mb}
        for order in (("acc_a", "acc_b"), ("acc_b", "acc_a")):
            with self.subTest(order=order):
                outer, inner = order
                row_out = {"id": outer, "kind": "hard", "form": "object", "colour": "#F5B031",
                           "_before": "_work/00-dressed", "_near": [], "_layers": list(order), "_palette": palette}
                row_in = {"id": inner, "kind": "hard", "form": "object", "colour": "#F5B031",
                          "_before": "_work/00-dressed", "_near": [outer], "_layers": list(order), "_palette": palette}
                f_out, r_out, _ = item_isolate.analyse(folder, row_out, ("000",))
                f_in, r_in, _ = item_isolate.analyse(folder, row_in, ("000",))
                vis_out = f_out["000"][..., 3] >= 128
                np.testing.assert_array_equal(vis_out, masks[outer])
                self.assertTrue(vis_out[c1_trim].all())
                self.assertTrue(vis_out[c2_trim].all())
                self.assertTrue(vis_out[c3].all())
                self.assertEqual(r_out["000"]["unresolved_labels"], [inner])
                self.assertNotIn("000", f_in)
                self.assertEqual(r_in["000"]["visible_pixels"], 0)
                self.assertEqual(r_in["000"]["unresolved_labels"], [outer])

    def test_superset_duplicate_retains_extra_distinct_island_without_double_painting(self):
        c1, c2, c3, union = self._three_islands()
        c4 = np.zeros_like(union); c4[70:95, 70:96] = True  # 650 px separate island
        rgb = np.zeros((*union.shape, 3), np.uint8)
        rgb[union | c4] = [49, 176, 245]
        folder = self.stage({"000": (rgb, {"acc_a": union, "acc_b": union | c4})})
        palette = {"acc_a": "#F5B031", "acc_b": "#F5B031"}
        row_a = {"id": "acc_a", "kind": "hard", "form": "object", "colour": "#F5B031",
                 "_before": "_work/00-dressed", "_near": [], "_layers": ["acc_a", "acc_b"], "_palette": palette}
        row_b = {"id": "acc_b", "kind": "hard", "form": "object", "colour": "#F5B031",
                 "_before": "_work/00-dressed", "_near": ["acc_a"], "_layers": ["acc_a", "acc_b"], "_palette": palette}
        fa, ra, _ = item_isolate.analyse(folder, row_a, ("000",))
        fb, rb, _ = item_isolate.analyse(folder, row_b, ("000",))
        va = fa["000"][..., 3] >= 128
        vb = fb["000"][..., 3] >= 128
        np.testing.assert_array_equal(va, union)
        np.testing.assert_array_equal(vb, c4)
        self.assertFalse((va & vb).any())
        self.assertEqual(ra["000"]["unresolved_labels"], ["acc_b"])
        self.assertEqual(rb["000"]["unresolved_labels"], ["acc_a"])

    def test_three_way_duplicate_permutations_elect_one_owner_and_flag_all(self):
        _, _, _, union = self._three_islands()
        rgb = np.zeros((*union.shape, 3), np.uint8)
        rgb[union] = [49, 176, 245]
        folder = self.stage({"000": (rgb, {"a": union, "b": union, "c": union})})
        palette = {"a": "#F5B031", "b": "#F5B031", "c": "#F5B031"}
        for order in (("a", "b", "c"), ("b", "c", "a"), ("c", "a", "b")):
            with self.subTest(order=order):
                vis = {}
                for i, lid in enumerate(order):
                    row = {"id": lid, "kind": "hard", "form": "object", "colour": "#F5B031",
                           "_before": "_work/00-dressed", "_near": list(order[:i]),
                           "_layers": list(order), "_palette": palette}
                    frames, rep, _ = item_isolate.analyse(folder, row, ("000",))
                    vis[lid] = frames["000"][..., 3] >= 128 if "000" in frames else np.zeros_like(union)
                    self.assertEqual(rep["000"]["unresolved_labels"], sorted(set(order) - {lid}))
                np.testing.assert_array_equal(vis[order[0]], union)
                self.assertFalse(vis[order[1]].any())
                self.assertFalse(vis[order[2]].any())

    def test_small_valid_islands_survive_duplicate_while_loose_speck_is_pruned(self):
        s1 = np.zeros((120, 180), bool); s1[15:45, 10:40] = True    # 900
        s2 = np.zeros((120, 180), bool); s2[20:28, 70:78] = True    # 64
        s3 = np.zeros((120, 180), bool); s3[20:27, 120:127] = True  # 49
        speck = np.zeros((120, 180), bool); speck[90:93, 90:93] = True  # 9 (<16)
        raw = s1 | s2 | s3 | speck
        rgb = np.zeros((120, 180, 3), np.uint8)
        rgb[raw] = [49, 176, 245]
        folder = self.stage({"000": (rgb, {"acc_a": raw, "acc_b": raw})})
        row = {"id": "acc_a", "kind": "hard", "form": "object", "colour": "#F5B031",
               "_before": "_work/00-dressed", "_near": [], "_layers": ["acc_a", "acc_b"],
               "_palette": {"acc_a": "#F5B031", "acc_b": "#F5B031"}}
        frames, rep, _ = item_isolate.analyse(folder, row, ("000",))
        vis = frames["000"][..., 3] >= 128
        np.testing.assert_array_equal(vis, s1 | s2 | s3)
        self.assertFalse(vis[speck].any())
        self.assertEqual(rep["000"]["unresolved_labels"], ["acc_b"])

    def test_disowned_foreign_bleed_does_not_occlude_true_owner(self):
        body = np.zeros((120, 180), bool); body[20:60, 15:50] = True     # 1400
        pouch = np.zeros((120, 180), bool); pouch[25:55, 95:125] = True  # 900
        bleed = np.zeros((120, 180), bool); bleed[27:53, 97:123] = True  # 676
        rgb = np.zeros((120, 180, 3), np.uint8)
        rgb[body | pouch] = [140, 140, 140]
        folder = self.stage({"000": (rgb, {"item_a": body | bleed, "pouch_b": pouch})})
        palette = {"item_a": "#8C8C8C", "pouch_b": "#8C8C8C"}
        row_a = {"id": "item_a", "kind": "hard", "form": "object", "colour": "#8C8C8C",
                 "_before": "_work/00-dressed", "_near": [], "_layers": ["item_a", "pouch_b"], "_palette": palette}
        row_b = {"id": "pouch_b", "kind": "hard", "form": "object", "colour": "#8C8C8C",
                 "_before": "_work/00-dressed", "_near": ["item_a"], "_layers": ["item_a", "pouch_b"], "_palette": palette}
        fa, ra, _ = item_isolate.analyse(folder, row_a, ("000",))
        fb, rb, _ = item_isolate.analyse(folder, row_b, ("000",))
        np.testing.assert_array_equal(fa["000"][..., 3] >= 128, body)
        np.testing.assert_array_equal(fb["000"][..., 3] >= 128, pouch)
        self.assertEqual(ra["000"]["foreign_removed_pixels"], int(bleed.sum()))
        self.assertEqual(rb["000"]["occluded_pixels"], 0)
        self.assertNotIn("unresolved_labels", ra["000"])
        self.assertNotIn("unresolved_labels", rb["000"])

    def test_true_occlusions_and_adjacent_same_colour_items_stay_resolved(self):
        coat = np.zeros((120, 180), bool); coat[10:110, 30:130] = True
        badge = np.zeros((120, 180), bool); badge[40:65, 60:85] = True
        rgb = np.zeros((120, 180, 3), np.uint8); rgb[coat] = [100, 90, 80]
        folder = self.stage({"000": (rgb, {"coat": coat, "badge": badge})})
        palette = {"coat": "#505A64", "badge": "#505A64"}
        _, r_coat, _ = item_isolate.analyse(folder, {
            "id": "coat", "kind": "cloth", "form": "object", "colour": "#505A64",
            "_before": "_work/00-dressed", "_near": [], "_layers": ["coat", "badge"], "_palette": palette}, ("000",))
        f_badge, r_badge, _ = item_isolate.analyse(folder, {
            "id": "badge", "kind": "cloth", "form": "object", "colour": "#505A64",
            "_before": "_work/00-dressed", "_near": ["coat"], "_layers": ["coat", "badge"], "_palette": palette}, ("000",))
        self.assertEqual(r_coat["000"]["visible_pixels"], int(coat.sum()))
        self.assertNotIn("000", f_badge)
        self.assertNotIn("unresolved_labels", r_coat["000"])
        self.assertNotIn("unresolved_labels", r_badge["000"])

        jacket = np.zeros((120, 180), bool); jacket[15:75, 40:100] = True
        vest = np.zeros((120, 180), bool); vest[15:95, 40:100] = True
        rgb2 = np.zeros((120, 180, 3), np.uint8); rgb2[vest] = [85, 75, 70]
        folder2 = self.stage({"000": (rgb2, {"jacket": jacket, "vest": vest})})
        pal2 = {"jacket": "#464B55", "vest": "#464B55"}
        fv, rv, _ = item_isolate.analyse(folder2, {
            "id": "vest", "kind": "cloth", "form": "object", "colour": "#464B55",
            "_before": "_work/00-dressed", "_near": ["jacket"], "_layers": ["jacket", "vest"], "_palette": pal2}, ("000",))
        np.testing.assert_array_equal(fv["000"][..., 3] >= 128, vest & ~jacket)
        self.assertNotIn("unresolved_labels", rv["000"])

        left = np.zeros((120, 180), bool); left[20:70, 20:52] = True
        right = np.zeros((120, 180), bool); right[20:70, 50:82] = True
        rgb3 = np.zeros((120, 180, 3), np.uint8); rgb3[left | right] = [49, 176, 245]
        folder3 = self.stage({"000": (rgb3, {"left": left, "right": right})})
        pal3 = {"left": "#F5B031", "right": "#F5B031"}
        fl, rl, _ = item_isolate.analyse(folder3, {
            "id": "left", "kind": "hard", "form": "object", "colour": "#F5B031",
            "_before": "_work/00-dressed", "_near": [], "_layers": ["left", "right"], "_palette": pal3}, ("000",))
        fr, rr, _ = item_isolate.analyse(folder3, {
            "id": "right", "kind": "hard", "form": "object", "colour": "#F5B031",
            "_before": "_work/00-dressed", "_near": ["left"], "_layers": ["left", "right"], "_palette": pal3}, ("000",))
        np.testing.assert_array_equal(fl["000"][..., 3] >= 128, left)
        np.testing.assert_array_equal(fr["000"][..., 3] >= 128, right & ~left)
        self.assertNotIn("unresolved_labels", rl["000"])
        self.assertNotIn("unresolved_labels", rr["000"])

    def test_colour_separated_duplicate_masks_resolve_without_double_painting(self):
        _, _, _, union = self._three_islands()
        rgb = np.zeros((*union.shape, 3), np.uint8)
        rgb[union] = [49, 176, 245]  # gold (#F5B031)
        folder = self.stage({"000": (rgb, {"gold_item": union, "blue_item": union})})
        palette = {"gold_item": "#F5B031", "blue_item": "#2244AA"}
        for order in (("gold_item", "blue_item"), ("blue_item", "gold_item")):
            with self.subTest(order=order):
                vis = {}
                for i, lid in enumerate(order):
                    row = {"id": lid, "kind": "hard", "form": "object", "colour": palette[lid],
                           "_before": "_work/00-dressed", "_near": list(order[:i]),
                           "_layers": list(order), "_palette": palette}
                    frames, rep, _ = item_isolate.analyse(folder, row, ("000",))
                    vis[lid] = frames["000"][..., 3] >= 128 if "000" in frames else np.zeros_like(union)
                    self.assertNotIn("unresolved_labels", rep["000"])
                np.testing.assert_array_equal(vis["gold_item"], union)
                self.assertFalse(vis["blue_item"].any())

    def test_multi_island_over_backing_and_cutouts_with_duplicates(self):
        _, _, _, union = self._three_islands()
        backing = np.zeros_like(union); backing[5:105, 5:165] = True
        rgb = np.zeros((*union.shape, 3), np.uint8)
        rgb[backing] = [35, 50, 75]
        rgb[union] = [49, 176, 245]
        folder = self.stage({"000": (rgb, {"clips": union, "backing": backing})})
        palette = {"clips": "#F5B031", "backing": "#4B3223"}
        fc, rc, _ = item_isolate.analyse(folder, {
            "id": "clips", "kind": "hard", "form": "object", "colour": "#F5B031",
            "_before": "_work/00-dressed", "_near": [], "_layers": ["clips", "backing"], "_palette": palette}, ("000",))
        np.testing.assert_array_equal(fc["000"][..., 3] >= 128, union)
        self.assertEqual(rc["000"]["foreign_removed_pixels"], 0)

        rings = np.zeros((120, 180), bool)
        holes = np.zeros((120, 180), bool)
        for x0 in (10, 70, 130):
            rings[20:56, x0:x0 + 36] = True
            holes[30:46, x0 + 10:x0 + 26] = True
        rings &= ~holes
        rgb2 = np.zeros((120, 180, 3), np.uint8); rgb2[rings] = [49, 176, 245]
        folder2 = self.stage({"000": (rgb2, {"ring_a": rings, "ring_b": rings})})
        pal2 = {"ring_a": "#F5B031", "ring_b": "#F5B031"}
        fr, rr, measured = item_isolate.analyse(folder2, {
            "id": "ring_a", "kind": "hard", "form": "object", "colour": "#F5B031",
            "openings": ["front", "back"], "_before": "_work/00-dressed", "_near": [],
            "_layers": ["ring_a", "ring_b"], "_palette": pal2}, ("000",))
        np.testing.assert_array_equal(fr["000"][..., 3] >= 128, rings)
        self.assertFalse(measured["000"]["hidden"][holes].any())
        self.assertEqual(rr["000"]["unresolved_labels"], ["ring_b"])

    def test_item_draw_duplicate_invocation_order_and_local_crossing_preserved(self):
        from types import SimpleNamespace

        c1, c2, c3, union = self._three_islands()
        sheet = np.zeros((*union.shape, 4), np.uint8)
        sheet[union] = [49, 176, 245, 255]  # BGRA
        for invoke in (("acc_a", "acc_b"), ("acc_b", "acc_a")):
            with self.subTest(invoke=invoke):
                tmp = tempfile.TemporaryDirectory()
                self.addCleanup(tmp.cleanup)
                root = Path(tmp.name)
                item_draw.save(root / "1-sheet/view_000.png", sheet)
                labels = root / "2-layers/_work/00-dressed/labels/000"
                for name, mask in (("figure", union), ("acc_a", union), ("acc_b", union)):
                    item_draw.save(labels / f"{name}.png", mask.astype(np.uint8) * 255)
                rows = [
                    dict(id="acc_a", name="item a", kind="hard", form="object", views="flat",
                         colour="#F5B031", under=["base"]),
                    dict(id="acc_b", name="item b", kind="hard", form="object", views="flat",
                         colour="#F5B031", under=["base"]),
                ]
                item_draw.write(root / "character.json", dict(layers=rows, seed=17))
                results = {}
                with patch.object(item_draw, "edit", side_effect=ValueError("offline")):
                    for lid in invoke:
                        try:
                            results[lid] = item_draw.draw(root, lid)
                        except ValueError as exc:
                            results[lid] = {"ok": False, "why": str(exc)}
                self.assertTrue(results["acc_a"]["ok"])
                self.assertEqual(results["acc_a"]["view_evidence"]["000"]["unresolved_labels"], ["acc_b"])
                self.assertEqual(results["acc_a"]["view_evidence"]["000"]["identity_status"], "unresolved")
                self.assertFalse(results["acc_b"]["ok"])
                self.assertIn("indistinguishable mask with acc_a", results["acc_b"]["why"])
                delivered = item_draw.cv.imread(str(root / "2-layers/acc_a/object_000.png"), -1)
                self.assertIsNotNone(delivered)
                alpha = delivered[..., 3] >= 128
                np.testing.assert_array_equal(alpha, union)
                self.assertFalse((root / "2-layers/acc_b/object_000.png").exists())

        # Local depth crossing survives when the crossed object also has a duplicate label.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        h, w = 80, 120
        y, x = np.indices((h, w))
        strip = (abs(y - h // 2) < 12) & (abs(x - w // 2) < 46)  # 23x91 = 2093
        cord = (abs(x - w // 2) < 4) & (abs(y - h // 2) < 28)    # 7x55 crossing
        gap = strip & cord
        vis_strip = strip & ~cord
        scene = np.zeros((h, w, 4), np.uint8)
        scene[strip] = [49, 176, 245, 255]
        scene[cord] = [180, 60, 50, 255]
        item_draw.save(root / "1-sheet/view_000.png", scene)
        labels = root / "2-layers/_work/00-dressed/labels/000"
        for name, mask in (("figure", strip | cord), ("trim", vis_strip),
                           ("trim_dup", vis_strip), ("cord", cord)):
            item_draw.save(labels / f"{name}.png", mask.astype(np.uint8) * 255)
        rows = [
            dict(id="trim", name="trim", kind="hard", form="object", views="flat",
                 colour="#F5B031", under=["base"]),
            dict(id="trim_dup", name="trim dup", kind="hard", form="object", views="flat",
                 colour="#F5B031", under=["base"]),
            dict(id="cord", name="cord", kind="hard", form="object", views="flat",
                 colour="#323CB4", under=["base"]),
        ]
        item_draw.write(root / "character.json", dict(layers=rows, seed=17))

        def fake_split(rgb, obj, cross):
            if np.array_equal(obj, vis_strip) and np.array_equal(cross, cord):
                return dict(status="confirmed", front=cord, behind=np.zeros_like(cord),
                            hidden=gap, evidence={"banks": 2})
            return dict(status="none", evidence={})

        def fake_fill(rgb, visible, hidden):
            rgba = np.zeros((h, w, 4), np.uint8)
            rgba[strip] = [245, 176, 49, 255]
            return dict(status="complete", generated=hidden.copy(), rgba=rgba, evidence={"ok": True})

        with patch.dict(sys.modules,
                        occlusion_split=SimpleNamespace(split_occlusion=fake_split),
                        occlusion_fill=SimpleNamespace(complete_occlusion=fake_fill)), \
                patch.object(item_draw, "edit", side_effect=ValueError("offline")):
            ans_trim = item_draw.draw(root, "trim")
            with self.assertRaises(ValueError):
                item_draw.draw(root, "trim_dup")
        self.assertTrue(ans_trim["ok"])
        # Nothing backs the trim, so its patch stays private to this drawing.
        self.assertEqual(ans_trim["occlusion"]["000"]["status"], "uncertain")
        self.assertTrue(ans_trim["view_evidence"]["000"]["ordinary_applied"])
        self.assertEqual(ans_trim["view_evidence"]["000"]["unresolved_labels"], ["trim_dup"])
        placed = item_draw.cv.imread(str(root / "2-layers/trim/object_000.png"), -1)
        self.assertEqual(int((placed[..., 3] >= 128).sum()), int(strip.sum()))


if __name__ == "__main__":
    unittest.main()
