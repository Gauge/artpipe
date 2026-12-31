"""Drawing evidence for painted surfaces."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.skin_shell import leather_pixels
from capabilities.objectfit.tone import tune
from capabilities.objectfit.wrap_module.projection import repair_outlines
from capabilities.objectfit.wrap_module.wrap_texture import common_trim, registered_side_views, sleeve_bands


class ColourTests(unittest.TestCase):
    def test_unseen_slots_do_not_veto_visible_pair(self):
        from capabilities.objectfit.tone import rebuild_groups
        names = {1:"left", 2:"left", 3:"right", 4:"right"}
        job = {"tone":{n:dict(kind="forearm", layer="pair", views={}) for n in names.values()}}
        zones = {"metal":{}, "leather":{}}
        observed = {1:{}, 2:zones, 3:zones, 4:{}}
        def project(data, index, axis, views, atlas):
            self.assertIn(index,(2,3))
            return atlas, zones
        painted, audit = rebuild_groups({},job,names,observed,names,project)
        self.assertEqual(set(painted),{2,3})
        self.assertEqual(audit["pair"]["slots"]["4"]["status"],"not measured")
        observed[2] = dict(zones, trim={})
        painted, audit = rebuild_groups({},job,names,observed,names,project)
        self.assertFalse(painted)
        self.assertEqual(audit["pair"]["status"],"discarded")
        self.assertIn("missing targets for trim",audit["pair"]["reasons"][0])

    def test_leather_is_not_a_hue(self):
        rgba = np.full((40, 40, 4), [12, 14, 20, 255], np.uint8)
        rgba[6:10, 6:10, :3] = [144, 81, 50]
        self.assertEqual(leather_pixels(rgba).sum(), 36**2)
        with TemporaryDirectory() as work:
            path = Path(work)/"material_leather_000.png"
            Image.fromarray((rgba[:, :, 0] == 12).astype('uint8')*255).save(path)
            mask = leather_pixels(rgba, path)
            self.assertTrue(mask[25, 25])
            self.assertFalse(mask[7, 7])
            self.assertFalse(mask[0, 0])

    def test_front_leads_even_when_listed_last(self):
        labels = np.ones((160, 35), int)
        for colour in ([240,240,240], [10,20,190], [3,3,3]):
            front = np.full((160,35,4), [109,109,109,255], np.uint8)
            self.assertTrue((sleeve_bands(front,labels)<0).all())
            side = front.copy()
            front[108:120,:,:3] = colour
            side[93:105,:,:3] = colour
            views = [('090', {}, {}, side), ('000', {}, {}, front)]
            updated, _, shifts = registered_side_views(views, dict.fromkeys(('090','000'),labels), {})
            self.assertEqual(shifts['090']['1'], 15)
            np.testing.assert_array_equal(updated[0][3][114,15,:3], colour)
            np.testing.assert_array_equal(updated[1][3], front)

    def test_only_thin_boundary_ink_is_replaced(self):
        rgba = np.full((90,100,4), [222,222,222,255], np.uint8)
        rgba[:,:10,3] = 0
        rgba[:,10:12,:3] = 10
        rgba[:,25,:3] = 10
        rgba[:,44:50,:3] = 10
        rgba[:,80:82,:3] = 10
        parts = np.zeros(rgba.shape[:2],int)
        cover = np.indices(parts.shape)[1] >= 82
        output, count = repair_outlines(rgba,parts,(cover,cover))
        self.assertEqual(count, 4*90)
        np.testing.assert_array_equal(output[:,12:80],rgba[:,12:80])
        rgba[:,10:16,:3] = 10
        self.assertEqual(repair_outlines(rgba,parts)[1], 0)

    def test_renaming_marks_does_not_change_colour(self):
        image = np.full((48,48,3), [60,88,134], np.uint8)
        image[:,24:] = [86,24,32]
        image[10:15] = [164,163,158]
        y,x = np.indices(image.shape[:2])
        def painted(names):
            zones = {}
            for name, mask, colour in zip(names, (x<24,x>=24), ([42,45,54],[166,138,76])):
                row = dict(y=y[mask], x=x[mask], drawn=np.tile(colour,(mask.sum(),1)))
                zones[name] = {'000':row}
            return tune({0:image}, {0:zones}, {0:"sample"})[0][0]
        np.testing.assert_array_equal(painted(['metal','enamel']), painted(['cloth','leather']))

    def test_both_sleeves_have_trim_on_the_same_rows(self):
        labels = np.ones((140,72), int)
        labels[:,40:] = 2
        picture = np.full((140,72,4), [94,83,85,255], np.uint8)
        picture[40:50,:,:3] = 200
        bands = sleeve_bands(picture, labels)
        np.testing.assert_array_equal(bands[44], labels[44])

    def test_separate_material_finds_a_band_even_on_a_similar_ground(self):
        labels = np.ones((110,40),int)
        materials = np.ones_like(labels)
        materials[31:43] = 2
        picture = np.full((110,40,4), [80,80,81,255], np.uint8)
        picture[66:80,:,:3] = 5
        bands = sleeve_bands(picture, labels, materials)
        self.assertEqual(bands[37,20], 1)
        self.assertEqual(bands[70,20], -1)

    def test_unmatched_fold_cannot_move_sleeve(self):
        labels = np.ones((180,36),int)
        for height, colour in [(19,[0,40,220]), (10,[92,92,92]), (10,[210,0,0]), (0,[0,40,220])]:
            front = np.full((180,36,4), [206,206,206,255], np.uint8)
            side = front.copy()
            front[75:85,:,:3] = [0,40,220]
            side[62:62+height,:,:3] = colour
            views = [('090', {}, {}, side), ('000', {}, {}, front)]
            result, _, shifts = registered_side_views(views,dict.fromkeys(('000','090'),labels),{})
            self.assertEqual(shifts['090']['1'], 'no common trim')
            np.testing.assert_array_equal(result[0][-1],side)

    def test_common_trim_limits(self):
        base = (10,np.array([40.,0.,0.]),None,None)
        self.assertTrue(common_trim(base,(14,np.array([50.,-6.,6.]),None,None)))
        for value in ([51.,0.,0.], [40.,-7.,0.], [40.,0.,7.]):
            self.assertFalse(common_trim(base,(10,np.array(value),None,None)))


class NativeBootTone(unittest.TestCase):
    def test_one_material_keeps_contrast_and_matches_lit_reference(self):
        from capabilities.objectfit.tone import boot_tone, lab
        with TemporaryDirectory() as tmp:
            page = Path(tmp)/"view.png"
            mask = Path(tmp)/"zone.png"
            pixels = np.full((64,64,3), [82,63,51], np.uint8)
            pixels[:20] += 18
            Image.fromarray(pixels).save(page)
            Image.new("L",(64,64),255).save(mask)
            y,x = np.indices(pixels.shape[:2])
            views = {"000":{"picture":page, "zones":{"leather":mask}}}
            obs = {"leather":{"000":{"x":x.ravel(),"y":y.ravel()}}}
            out, goals = boot_tone(pixels-30, obs, views)
            np.testing.assert_allclose(np.median(lab(out),axis=(0,1)), goals["leather"], atol=.6)
            self.assertGreater(float(out[0,0,0])-out[-1,0,0], 12)
            self.assertIsNone(boot_tone(pixels, dict(obs, rubber={}), views))

    def test_background_majority_needs_registered_cut(self):
        from capabilities.objectfit.arm_paint import sheet_targets
        with TemporaryDirectory() as tmp:
            page = Path(tmp)/"sheet.png"
            mask = Path(tmp)/"leather.png"
            rgb = np.full((80,80,3),185,np.uint8)
            rgb[8:70,5:30] = [74,53,40]
            Image.fromarray(rgb).save(page)
            Image.new("L",(80,80),255).save(mask)
            views = {"270":{"picture":page, "mask":mask, "zones":{"leather":mask}}}
            self.assertEqual(sheet_targets(views), {})
            Image.fromarray(np.dstack((rgb,(rgb[:,:,0]<100).astype(np.uint8)*255))).save(Path(tmp)/"seen_270.png")
            self.assertLess(sheet_targets(views)["leather"][0], 30)
