"""Checks for single-source detail in registered layer drawings."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
import item_detail
import item_draw
import item_stage_folder
import item_albedo
import item_profile
import item_register
import item_stage
import item_wrap_marks

setUpModule = item_stage_folder.away


class DetailTests(unittest.TestCase):
    def test_equal_weight_reference_and_shared_edge_checks(self):
        shape = (92,210)
        views = {}
        styles = {}
        for angle,value in zip(("000","090","180","270"),(64,73,86,100)):
            apparent = np.full((*shape,3),value,np.uint8)
            mask = np.zeros(shape,bool)
            mask[10:82,20:190 if angle=="000" else 85] = True
            styles[angle] = item_detail.layer_image(apparent,mask)
            broad = np.zeros(shape,bool)
            broad[10:82,20:190] = True
            apparent[:,49:54] -= 8
            views[angle] = item_detail.layer_image(apparent,broad)
        ref,counts = item_register.material_reference(styles)
        self.assertGreater(counts["000"],2*counts["090"])
        self.assertGreater(ref[0],29.)
        self.assertLess(ref[0],38.)
        report = item_register.balance_material(views,styles)
        for angle,view in report.items():
            self.assertEqual(view["status"],"pass",view)
            self.assertEqual(len(view["neighbours"]),2)
            self.assertGreater(int(views[angle][50,65,0])-int(views[angle][50,51,0]),4)
        views["090"][12:79,28:48,:3] = 140
        audit = item_register.balance_material(views,styles,adjust=False)
        self.assertEqual(audit["090"]["neighbours"]["000"]["status"],"fail")

    def test_takes_fit_without_mirroring_an_asymmetric_mask(self):
        observed = np.zeros((130,165),bool)
        observed[12:98,44:90] = True
        observed[12:47,90:110] = True
        rgb = np.full((*observed.shape,3),105,np.uint8)
        image = item_detail.layer_image(rgb,observed)
        result,overlap = item_register.opposite_profile(image,observed,observed[:,::-1])
        self.assertEqual(overlap,1.)
        np.testing.assert_array_equal(result,image[:,::-1])
        with self.assertRaisesRegex(ValueError,"need 90%"):
            item_register.opposite_profile(image,observed,observed)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"piece"
            item_draw.save(folder/"_takes/000/good.png",image)
            wrong = np.pad(image[10:100,30:82],((10,30),(30,83),(0,0)))
            with patch.object(item_draw,"edit",side_effect=AssertionError("A new drawing is unnecessary")):
                _,check = item_draw.place_registered(folder/"_work",{"name":"test"},{},
                    "000",wrong,observed,np.zeros_like(observed),None,None)
            self.assertEqual(check["selection"]["source"],"_takes/000/good.png")

    def test_registered_draw_recovers_a_failed_side_and_records_why(self):
        domain = np.zeros((108,140),bool)
        domain[10:98,30:108] = True
        domain[10:23,30:42] = False
        rgb = np.full((*domain.shape,3),95,np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"2-layers/piece"
            report,frames = {},{}
            for angle,mask in (("090",domain),("270",domain[:,::-1])):
                frame = item_detail.layer_image(rgb,mask)
                frames[angle] = frame
                report[angle] = {"status":"observed","sheet_pixels":int(mask.sum())}
                item_draw.save(out/"_work"/f"style_{angle}.png",frame)
                item_draw.save(item_profile.labels(out,angle)/"piece.png",mask.astype(np.uint8)*255)
            row = {"id":"piece","name":"piece","form":"object","kind":"cloth","_isolate_marks":True,
                   "_before":"_work/00-dressed"}
            def fit_or_refuse(_,__,___,angle,image,*unused,**kept):
                return image,{"status":"fail"} if angle=="270" else {}
            with patch.object(item_draw,"place_registered",side_effect=fit_or_refuse):
                _,_,studies = item_draw.save_isolated(out,row,{},(frames,{},report))
            self.assertEqual(set(studies),{"090","270"})
            selected = report["270"]["placement_audit"]["selection"]
            self.assertEqual(selected["source"],"opposite profile")
            self.assertEqual(selected["mask_overlap"],1.)

    def test_mirror_refusal_leaves_other_finished_views_available(self):
        domain = np.zeros((108,140),bool)
        domain[10:98,30:108] = True
        other = np.zeros_like(domain)
        other[22:57,35:110] = True
        rgb = np.full((*domain.shape,3),95,np.uint8)
        frame = item_detail.layer_image(rgb,domain)
        row = {"id":"piece","name":"piece","form":"object","kind":"cloth","_isolate_marks":True,
               "_before":"_work/00-dressed"}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"2-layers/piece"
            report = {"090":{"status":"observed","sheet_pixels":int(domain.sum())},
                      "270":{"status":"unseen","drawing":"absent"}}
            item_draw.save(out/"_work/style_090.png",frame)
            for angle,mask in (("090",domain),("270",other)):
                item_draw.save(item_profile.labels(out,angle)/"piece.png",mask.astype(np.uint8)*255)
            _,_,studies = item_draw.save_isolated(out,row,{},({"090":frame},{},report))
            self.assertEqual(set(studies),{"090"})
            self.assertIn("need 90%",report["270"]["placement_audit"]["mirror_refused"])
            report["270"] = {"status":"observed","sheet_pixels":0}
            evidence = item_detail.layer_image(rgb,other)
            with patch.object(item_draw,"redraw_whole",side_effect=ValueError("Rejected side")):
                _,placed,studies = item_draw.save_isolated(out,row,{},({"090":frame,"270":evidence},{},report))
            # The rejected side is delivered as it is seen, never dropped.
            self.assertEqual(set(studies),{"090","270"})
            self.assertLess(int(((placed["270"][...,3]>=128)!=other).sum()),8)
            self.assertEqual(report["270"]["drawing"],"crop")

    def test_staging_never_imports_or_replaces_drawings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,release = Path(tmp)/"work",Path(tmp)/"released"
            part = release/"2-layers/piece"
            part.mkdir(parents=True)
            (release/"character.json").write_text(json.dumps({"layers":[{"id":"piece"}]}))
            (part/"without_000.png").write_bytes(b"state")
            (part/"object_000.png").write_bytes(b"foreign take")
            out = root/"2-layers/piece"
            out.mkdir(parents=True)
            (out/"object_000.png").write_bytes(b"accepted")
            staged = item_stage.stage(root,release)
            self.assertTrue(staged["staged"])
            self.assertEqual((out/"without_000.png").read_bytes(),b"state")
            self.assertEqual((out/"object_000.png").read_bytes(),b"accepted")
            (part/"without_000.png").unlink()
            item_stage.stage(root,release)
            self.assertFalse((out/"without_000.png").exists())
            (part/"without_000.png").write_bytes(b"new state")
            (out/"without_000.png").write_bytes(b"local state")
            with self.assertRaisesRegex(ValueError,"Unstaged input"):
                item_stage.stage(root,release)
            self.assertEqual((out/"without_000.png").read_bytes(),b"local state")

    def test_small_detached_mask_scrap_is_removed(self):
        mask = np.zeros((160,160),bool)
        mask[14:146,24:139] = True
        mask[50:54,7:11] = True
        mask[141:157,126:131] = True
        cleaned = item_register.smooth_mask(mask)
        self.assertTrue(cleaned[64,62])
        self.assertFalse(cleaned[52,9] or cleaned[152,128])

    def test_construction_uses_shapes_with_opaque_layer_ids(self):
        figure = np.zeros((160,130),np.uint8)
        figure[8:153,15:115] = 255
        panel = np.zeros_like(figure)
        panel[30:116,40:92] = 255
        reverse = np.zeros_like(figure)
        reverse[30:65,50:53] = 255
        feet = np.zeros_like(figure)
        feet[132:153,39:92] = 255
        band = np.zeros_like(figure)
        band[76:90,24:106] = 255
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"2-layers"/"opaque"
            for angle in ("000","090","180","270"):
                directory = item_profile.labels(folder,angle)
                item_draw.save(directory/"figure.png",figure)
                item_draw.save(directory/"piece_1.png",reverse if angle=="180" else panel)
                item_draw.save(directory/"piece_2.png",feet)
                item_draw.save(directory/"piece_3.png",band)
            self.assertTrue(item_profile.construction(folder,{"id":"piece_1","form":"object"})["_rear_lining"])
            self.assertTrue(item_profile.construction(folder,{"id":"piece_2","form":"limb"})["_encloses_foot"])
            self.assertTrue(item_profile.construction(folder,{"id":"piece_3","form":"band"})["_horizontal_band"])
    def test_outline_is_measured_against_full_shape_not_visible_area(self):
        filed = np.zeros((90,130),bool)
        filed[10:80,10:110] = True
        seen = filed.copy()
        seen[:,48:] = False
        self.assertLess(item_detail.outline_coverage(seen,filed),.60)
        self.assertEqual(item_detail.outline_coverage(filed,filed),1.)

    def test_visible_contour_cannot_hide_large_or_wide_occlusions(self):
        filed = np.zeros((120,160),bool)
        filed[12:108,12:138] = True
        covered = np.zeros_like(filed)
        covered[36:86,50:107] = True
        check = item_detail.sheet_coverage(filed,filed,covered)
        self.assertEqual(check["outline_seen_fraction"],1.)
        self.assertLess(check["area_seen_fraction"],.90)
        self.assertFalse(check["sheet_eligible"])
        covered[:] = False
        covered[44:47,46:63] = True
        check = item_detail.sheet_coverage(filed,filed,covered)
        self.assertGreater(check["area_seen_fraction"],.90)
        self.assertGreater(check["widest_covered_fraction"],.05)
        self.assertFalse(check["sheet_eligible"])
        covered[:] = False
        covered[44:84,49:54] = True
        self.assertTrue(item_detail.sheet_coverage(filed,filed,covered)["sheet_eligible"])

    def test_one_compact_occluder_has_a_twelve_pixel_model_margin(self):
        filed = np.zeros((180,220),bool)
        filed[15:165,20:200] = True
        hand = np.zeros_like(filed)
        cv.ellipse(hand.view(np.uint8),(101,91),(24,30),0,0,360,1,-1)
        seen = filed & ~hand
        measured = item_detail.sheet_coverage(seen,filed)
        self.assertFalse(measured["sheet_eligible"])
        kind,region = item_detail.compact_occlusion(seen,filed,{"hand":hand},measured)
        self.assertEqual(kind,"hand")
        np.testing.assert_array_equal(region,filed&(item_detail.distance(hand)<=12))
        self.assertTrue((region&seen).any())
        pouch = np.roll(hand,68,axis=1)
        seen &= ~pouch
        self.assertIsNone(item_detail.compact_occlusion(
            seen,filed,{"hand":hand,"pouch":pouch},item_detail.sheet_coverage(seen,filed)))

    def test_a_failed_model_fill_is_continued_and_said(self):
        mask = np.zeros((180,220),bool)
        mask[15:165,20:200] = True
        hand = np.zeros_like(mask)
        hand[72:116,78:124] = True
        rgb = np.full((*mask.shape,3),106,np.uint8)
        outline = item_detail.layer_image(rgb,mask)
        style = item_detail.layer_image(rgb,mask&~hand)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            item_draw.save(path/"_work/style_090.png",style)
            item_draw.save(path/"_work/compact_090_hand.png",hand.astype(np.uint8)*255)
            report = {"090":{"compact_marks":["hand"]}}
            with patch.object(item_draw,"complete_masked_view",side_effect=ValueError("Rejected")) as edit:
                notes,_,studies = item_draw.save_isolated(path,{"name":"shirt","kind":"cloth"},{},({"090":outline},{},report))
            edit.assert_called_once()
            self.assertEqual((set(studies),report["090"]["drawing"]),({"090"},"continued"))
            self.assertRegex(report["090"]["faults"][0],"only continued from the paint beside it, not drawn")
            self.assertTrue(any("delivered with a fault" in n for n in notes))

    def test_a_second_run_does_not_measure_against_its_own_first(self):
        clean = np.zeros((180,220),bool)
        clean[15:165,20:150] = True
        faulty = clean.copy()
        faulty[80:92,150:210] = True
        rgb = np.full((*clean.shape,3),106,np.uint8)
        def run(path,mask):
            item_draw.save(path/"_work/style_090.png",item_detail.layer_image(rgb,mask))
            with patch.object(item_draw,"redraw_whole",side_effect=ValueError("Rejected")), \
                    patch.object(item_draw,"run_drawing",return_value=None):       # a test asks no card
                return item_draw.save_isolated(path,{"id":"shirt","name":"shirt","kind":"cloth"},{"seed":1},(
                    {"090":item_detail.layer_image(rgb,mask)},{},{"090":{}}))[1]["090"][...,3]>=128
        with tempfile.TemporaryDirectory() as tmp:
            once,again = Path(tmp)/"once",Path(tmp)/"again"
            first = run(once,clean)
            self.assertTrue(run(again,faulty)[84:88,160:200].all())
            second = run(again,clean)               # no record: the first run broke off after its pictures
            np.testing.assert_array_equal(second,first)
            self.assertFalse((again/"_work/supplied_outline_090.png").exists())
            item_draw.save(again/"object_090.png",item_detail.layer_image(rgb,faulty))
            run(again,clean)                        # a drawing somebody put there is still measured
            self.assertTrue((again/"_work/supplied_outline_090.png").exists())

    def test_profile_rim_cuts_the_foreign_strip_near_the_edit(self):
        mask = np.zeros((160,160),bool)
        mask[10:150,25:135] = True
        good = np.full((*mask.shape,3),[94,105,98],np.uint8)
        good[57:110,25:32] = [44,48,70]
        good[12:22,25:32] = [44,48,70]
        foreign = np.zeros_like(mask)
        foreign[57:110,18:25] = foreign[12:22,18:25] = True
        edit = np.zeros_like(mask)
        edit[92:120,50:90] = True
        keep = np.zeros_like(mask)
        keep[95:103,25:32] = True
        cut = item_detail.foreign_side_rim(good,mask,foreign,keep,edit)
        self.assertTrue(cut[60,29])
        self.assertFalse(cut[15,29] or cut[99,29] or cut[59,36])

    def test_placement_fits_registered_rows_within_the_scale_limit(self):
        y,x = np.indices((170,155))
        own = (y>=19)&(y<140)&(x>=34)&(x<122)
        shift = np.rint(3*np.sin((y-19.)/22.))
        target = (y>=22)&(y<148)&(x>=31+shift)&(x<126+shift)
        rgb = np.full((*own.shape,3),[68,75,78],np.uint8)
        rgb[:,76:78] = 105
        drawing = item_detail.layer_image(rgb,own)
        fitted = item_register.fit(drawing,target,np.zeros_like(target))
        audit = item_register.audit(fitted,target,np.zeros_like(target),None)
        self.assertEqual(audit["edge"]["status"],"pass",audit)
        bigger = (y>=10)&(y<155)&(x>=13)&(x<140)
        with self.assertRaisesRegex(ValueError,"redraw required"):
            item_register.fit(drawing,bigger,np.zeros_like(target))

    def test_placement_checks_known_interior_even_when_outer_edges_match(self):
        target = np.zeros((90, 110), bool)
        target[10:80, 10:100] = True
        missing = np.zeros_like(target)
        missing[30:60, 40:65] = True
        drawing = item_detail.layer_image(np.full((*target.shape, 3), 110, np.uint8), target & ~missing)
        audit = item_register.audit(drawing, target, np.zeros_like(target), None)
        self.assertEqual(audit["edge"]["status"], "fail")
        self.assertEqual(audit["edge"]["missing_core_pixels"], 750)
        audit = item_register.audit(drawing, target, missing, None)
        self.assertEqual(audit["edge"]["status"], "pass")

    def test_placement_checks_dressed_tone_and_cleans_rim_without_changing_alpha(self):
        mask = np.zeros((100,110),bool)
        mask[15:85,20:95] = True
        rgb = np.broadcast_to(np.uint8([45,48,51]),(*mask.shape,3))
        image = item_detail.layer_image(rgb,mask)
        image[item_detail.edge(mask),:3] = 195
        sheet = item_detail.layer_image(np.broadcast_to(np.uint8([74,76,79]),rgb.shape),mask)
        check = item_register.audit(image,mask,np.zeros_like(mask),sheet)
        self.assertEqual(check["tone"]["status"],"fail")
        self.assertEqual(check["rim"]["status"],"fail")
        tuned,_ = item_register.sheet_tone(image,sheet,adjust=True)
        painted = item_register.clean_rim(tuned)
        np.testing.assert_array_equal(painted[...,3],image[...,3])
        checked = item_register.audit(painted,mask,np.zeros_like(mask),sheet)
        self.assertEqual(checked["tone"]["status"],"pass",checked)
        self.assertEqual(checked["rim"]["status"],"pass",checked)

    def test_visible_forearm_is_not_part_of_a_cloth_wrap_mask(self):
        mask = np.zeros((105,140),bool)
        mask[15:90,14:120] = True
        skin = np.zeros_like(mask)
        skin[32:70,95:135] = True
        rgba = item_detail.layer_image(np.full((*mask.shape,3),100,np.uint8),mask)
        before = item_register.audit(rgba,mask,np.zeros_like(mask),None,skin)
        self.assertEqual(before["skin"],{"status":"fail","visible_pixels":950})
        clean = item_wrap_marks.exclude_dressed_skin(mask,skin)
        self.assertFalse((clean&skin).any())
        self.assertTrue(clean[38,94])

    def test_curve_audit_follows_registered_contact_tone_step(self):
        y,x = np.indices((150,180))
        contour = np.rint(54+(y-75.)**2/100.).astype(int)
        edge = np.zeros(x.shape,np.uint8)
        cv.polylines(edge,[np.column_stack((contour[15:135,0],y[15:135,0])).astype(np.int32)],False,1)
        edge = edge>0
        affine = [[1.,0.,18.],[0.,1.,0.]]
        shifted = item_detail.registered_edge(edge,{"affine":affine})
        light = np.where(x>=contour+18,147,132).astype(np.uint8)
        # Alternating weak sections mimic the shadow running through folds.
        light[(y%27==8)|(y%27==9)] = 136
        image = item_detail.layer_image(np.repeat(light[...,None],3,axis=2),np.ones_like(edge))
        self.assertEqual(item_detail.contact_lines(image,edge),[])
        self.assertTrue(any(h>80 for _,_,_,h in item_detail.contact_lines(image,shifted)))

    def test_own_body_does_not_receive_sheet_button_pixels(self):
        domain = np.zeros((110,100),bool)
        domain[7:100,10:92] = True
        rgb = np.full((110,100,3),[65,77,88],np.uint8)
        own = item_detail.layer_image(rgb,domain)
        seen = domain.copy()
        seen[:26] = seen[75:] = False
        seen[:,:34] = seen[:,52:] = False
        sheet = item_detail.layer_image(rgb+8,seen)
        sheet[48:51,40:43,:3] = 230
        for from_peel in (False,True):
            with self.subTest(from_peel=from_peel),tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                item_draw.save(path/"_work/style_000.png",sheet)
                data = {"000":{}}
                if from_peel:
                    data["000"].update(source_state="preceding layer",visible_fraction=1.,
                                       hidden_pixels=0,occluded_pixels=0,prior_crop_only=True)
                    item_draw.save(path/"object_000.png",sheet)
                else:
                    item_draw.save(path/"own_000.png",own)
                with patch.object(item_draw,"redraw_whole",side_effect=AssertionError("Unexpected redraw")):
                    _,finished,_ = item_draw.save_isolated(path,{"name":"shirt"},{},({"000":own},{},data))
                output = finished["000"]
                self.assertEqual(data["000"]["detail_source"],"own drawing")
                if from_peel:
                    self.assertEqual(data["000"]["whole_take"],"preceding peel state")
                self.assertEqual(output[49,41,0],output[52,41,0])
                self.assertEqual(output[48,32,0],output[48,57,0])
                self.assertTrue(output[80,42,3]==255)

    def test_tiny_dressed_crop_is_not_sent_as_the_style_reference(self):
        shape = (100,100)
        colour = np.full((*shape,3),96,np.uint8)
        pixels = np.zeros(shape,bool)
        pixels[20:80,25:75] = True
        own = item_detail.layer_image(colour,pixels)
        speck = np.zeros(shape,bool)
        speck[35,35:37] = True
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            item_draw.save(out/"_work/style_180.png",item_detail.layer_image(colour,speck))
            evidence = {"180":{"status":"observed","sheet_pixels":2}}
            with patch.object(item_draw,"redraw_whole",return_value=(own,{})) as redraw:
                item_draw.save_isolated(out,{"name":"the piece"},{},({"180":own},{},evidence))
            np.testing.assert_array_equal(redraw.call_args.args[5],own)
            with patch.object(item_draw,"redraw_whole",side_effect=ValueError("Rejected")):
                item_draw.save_isolated(out,{"name":"the piece"},{},({"180":own},{},evidence))
            self.assertEqual(evidence["180"]["drawing"],"crop")
            kept = item_draw.read_layer_view(out/"object_180.png")
            np.testing.assert_array_equal(kept[22:78,27:73],own[22:78,27:73])

    def test_band_profile_ignores_side_scraps(self):
        shape = (100,180)
        mask = np.zeros(shape,bool)
        mask[45:61,13:166] = True
        blue = np.full((*shape,3),[42,57,79],np.uint8)
        front = item_detail.layer_image(blue,mask)
        rear = item_detail.layer_image(blue+12,mask)
        side_mask = np.zeros(shape,bool)
        side_mask[45:57,48:58] = side_mask[46:58,114:124] = True
        side = item_detail.layer_image(np.full_like(blue,180),side_mask)
        body = np.zeros_like(mask)
        body[30:75,44:129] = True
        result = item_detail.band_profile(front,rear,side,body,"090")
        self.assertTrue((result[52,44:129,3]>127).all())
        self.assertLess(result[52,90,0],65)
        np.testing.assert_array_equal(result[52,46,:3],blue[0,0])
        np.testing.assert_array_equal(result[52,126,:3],blue[0,0]+12)
        opposite = item_detail.band_profile(front,rear,side,body,"270")
        np.testing.assert_array_equal(opposite[52,46,:3],blue[0,0]+12)
        np.testing.assert_array_equal(opposite[52,126,:3],blue[0,0])
        self.assertGreater(np.count_nonzero(np.diff(result[52,48:126,0].astype(int))),4)

    def test_band_rear_pinspots_keep_alpha_and_other_marks(self):
        rgb = np.full((100,200,3),[42,58,86],np.uint8)
        mask = np.zeros((100,200),bool)
        mask[25:58,20:184] = True
        rgb[41:44,170:173] = 250
        rgb[41:44,94:97] = 250
        image = item_detail.layer_image(rgb,mask)
        repaired = item_detail.band_end_spots(image)
        np.testing.assert_array_equal(repaired[...,3],image[...,3])
        np.testing.assert_array_equal(repaired[42,171,:3],rgb[40,171])
        np.testing.assert_array_equal(repaired[42,95,:3],image[42,95,:3])

    def test_band_extension_never_reflects_grain_direction(self):
        keep = np.arange(40,dtype=np.uint8)[None,:,None]
        long = item_detail.repeat_grain(keep,220)[0,:,0].astype(int)
        falling = np.count_nonzero(np.diff(long)<0)
        self.assertLess(falling,len(long)//3)

    def test_band_profile_repeats_fine_grain_at_native_pitch(self):
        y,x = np.indices((100,240))
        mask = (y>=40)&(y<60)&(x>=20)&(x<70)
        grain = (12*(x%4<2)).astype(np.uint8)
        rgb = np.uint8([42,59,83])+grain[...,None]
        front = item_detail.layer_image(rgb,mask)
        side = item_detail.layer_image(rgb,(y>=40)&(y<60)&(x>=15)&(x<225))
        profile = item_detail.band_profile(front,front,side,None,"090")
        transitions = np.flatnonzero(np.abs(np.diff(profile[50,18:221,0].astype(int)))>7)
        self.assertGreater(len(transitions),85)
        self.assertGreater(np.mean(np.diff(transitions)==2),.90)

    def test_material_balance_keeps_the_light_course(self):
        y,x = np.indices((120,95))
        inside = (y>=9)&(y<110)&(x>=10)&(x<85)
        front = item_detail.layer_image(np.broadcast_to(np.uint8([90,95,101]),(*x.shape,3)),inside)
        side = item_detail.layer_image(np.broadcast_to(np.uint8(60)+(x//4)[...,None],(*x.shape,3)),inside)
        original = side.copy()
        report = item_register.balance_material({"090":side},{"000":front})
        self.assertEqual(report["090"]["status"],"pass",report)
        np.testing.assert_array_equal(side[...,3],original[...,3])
        self.assertGreater(int(side[60,79,0])-int(side[60,15,0]),10)

    def test_part_review_distinguishes_a_registered_crop_from_a_different_view(self):
        row = {"name":"the piece"}
        review = item_draw.item_finish.construction_prompt
        registered = review(row,"090",("090",))
        other_view = review(row,"090",("000","180"))
        self.assertIn("partial crop from this same camera",registered)
        self.assertIn("may continue its surface through those gaps",registered)
        self.assertIn("physical attachment",other_view)

    def test_whole_draw_reviews_the_jointly_observed_area_only(self):
        rgb = np.full((120,112,3),104,np.uint8)
        mask = np.zeros((120,112),bool)
        mask[15:106,22:89] = True
        known = mask.copy()
        known[43:68,33:62] = False
        yy,xx = np.indices(mask.shape)
        rgb += ((yy+xx)%12).astype(np.uint8)[...,None]
        guide = item_detail.layer_image(rgb,known)
        candidate = item_detail.layer_image(rgb[15:106,22:89],np.ones((91,67),bool))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(item_draw,"edit",return_value=candidate),
            patch.object(item_draw,"cutout",return_value=candidate),
            patch.object(item_draw.item_finish,"construction_check",return_value={"passes":True}) as review,
        ):
            whole,_ = item_draw.redraw_whole(Path(tmp),{"name":"piece"},{}, "090",guide,guide)
        visible_candidate,visible_reference = review.call_args.args[3:5]
        np.testing.assert_array_equal(visible_candidate[...,3],visible_reference[0][...,3])
        self.assertEqual(visible_candidate[53,43,3],0)
        self.assertGreater(whole[53,43,3],127)

    def test_lacquer_removes_uncorroborated_broad_light_with_alpha_and_chips_intact(self):
        y,x = np.indices((130,160))
        mask = (y>=8)&(y<122)&(x>=10)&(x<150)
        rgb = np.full((*mask.shape,3),128,np.uint8)
        light = 57*np.exp(-((y-42)**2+(x-52)**2)/190.)
        shadow = 43*np.exp(-((y-84)**2+(x-110)**2)/220.)
        painted = np.rint(rgb+(light-shadow)[...,None]).astype(np.uint8)
        painted[42,50] -= 34
        isolated = item_detail.layer_image(painted,mask)
        neutral = item_detail.layer_image(rgb,mask)
        finished,checks = item_albedo.take_light_out({"000":isolated,"090":neutral},["ceramic"])
        result = finished["000"]
        np.testing.assert_array_equal(result[...,3],isolated[...,3])
        self.assertLess(result[42,54,0],isolated[42,54,0]-20)
        self.assertGreater(result[84,110,0],isolated[84,110,0]+15)
        self.assertGreater(int(result[42,51,0])-int(result[42,50,0]),20)
        self.assertEqual(checks["000"]["ceramic"]["metallicFactor"],0.)
        repeated,_ = item_albedo.take_light_out({"000":isolated,"090":isolated},["ceramic"])
        self.assertLess(repeated["000"][42,54,0],isolated[42,54,0]-20)

    def test_collar_shadow_keeps_lower_paint_and_alpha(self):
        mask = np.zeros((140,120),bool)
        mask[8:130,19:102] = True
        rgb = np.full((140,120,3),180,np.uint8)
        rgb[11:34,37:84] = 48
        rgb[91:121,34:72] = 54
        image = item_detail.layer_image(rgb,mask)
        cleaned,_ = item_albedo.soften_collar_shadow(image,75.)
        self.assertGreater(cleaned[22,62,0],image[22,62,0])
        np.testing.assert_array_equal(cleaned[70:],image[70:])
        np.testing.assert_array_equal(cleaned[...,3],image[...,3])

    def test_sheet_gap_keeps_all_visible_pixels(self):
        shape = (105,120)
        whole = np.zeros(shape,bool)
        whole[10:96,10:110] = True
        observed = whole.copy()
        gap = np.zeros(shape,bool)
        gap[36:65,48:70] = True
        observed[gap] = False
        canvas = np.full((*shape,3),[70,81,88],np.uint8)
        canvas[65:95,48:70] = [34,48,101]
        original = item_detail.layer_image(canvas,observed)
        guide = item_detail.layer_image(np.full_like(canvas,[71,82,89]),whole)
        material = cv.cvtColor(np.float32([[[70,81,88]]])/255.,cv.COLOR_BGR2Lab)[0,0]
        filled = item_detail.sheet_gap_style(original,gap,guide,material)
        np.testing.assert_array_equal(filled[~gap],original[~gap])
        self.assertTrue((filled[gap,3]==255).all())
        self.assertLess(np.linalg.norm(filled[49,59,:3].astype(float)-[70,81,88]),6.)

    def test_underdraw_retries_at_most_three_new_seeds(self):
        guide = np.zeros((100,100,4),np.uint8)
        guide[10:90,20:80] = [42,55,64,255]
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(item_draw,"edit",side_effect=ValueError("Wrong garment")) as edit:
                with self.assertRaisesRegex(ValueError,"Three whole drawings failed"):
                    item_draw.redraw_whole(Path(tmp),{"name":"shirt"},{"seed":1},"000",guide,guide)
        self.assertEqual([call.args[5] for call in edit.call_args_list],[0,1,2])
