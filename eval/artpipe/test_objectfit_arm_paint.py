"""Straight bracer views keep their own detail on the unchanged source UVs."""
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.arm_paint import profile, rebuild, sheet_targets


class ArmPaint(unittest.TestCase):
    def test_missing_drawing_keeps_native(self):
        self.assertIsNone(rebuild({},1,[0,1,0],{},None))

    def test_distinct_materials_and_dark_incision(self):
        image = np.full((120,100,4),255,np.uint8)
        image[:50,:,:3] = [160,165,170]
        image[50:,:,:3] = [82,54,40]
        image[:50,48:52,:3] = 25
        target = {"base":np.array([22,9,7]),"trim":np.array([52,0,0])}
        colors = profile(image,np.array([.2,.2,.6]),np.array([0,.45,0]),target)
        self.assertLess(colors[0,0],colors[1,0]-20)
        np.testing.assert_allclose(colors[1:],[[52,0,0],[22,9,7]],atol=.5)

    def test_halfway_to_lit_quarter(self):
        with TemporaryDirectory() as d:
            mark = Path(d)/"mask.png"
            Image.new("L",(24,24),255).save(mark)
            pic = Path(d)/"page.png"
            page = np.full((24,24),60,np.uint8)
            page[:,15:] = 180
            Image.fromarray(page).save(pic)
            goal = sheet_targets({"000":dict(picture=pic,zones={"base":mark})})
            self.assertAlmostEqual(goal["base"][0],49.2,delta=1)

    def test_every_view_counts_once(self):
        with TemporaryDirectory() as d:
            mark = Path(d)/"mask.png"
            Image.new('L',(18,18),255).save(mark)
            views = {}
            for a,t in (("000",120),("090",60)):
                image = Path(d)/(a+".png")
                Image.new("RGB",(18,18),(t,t,t)).save(image)
                views[a] = dict(picture=image,zones={"base":mark})
            goal = sheet_targets(views)["base"]
            rows = [sheet_targets({a:v})["base"] for a,v in views.items()]
            np.testing.assert_allclose(goal,(rows[0]+rows[1])/2)
            swapped = sheet_targets({"000":views["090"],"090":views["000"]})["base"]
            np.testing.assert_allclose(goal,swapped)

    def test_each_sheet_angle_contributes_equally(self):
        with TemporaryDirectory() as d:
            mark = Path(d)/"mask.png"
            Image.new("L",(18,18),255).save(mark)

            def swatch(tone):
                image = Path(d)/f"{tone}.png"
                Image.new("RGB",(18,18),(tone,)*3).save(image)
                return dict(picture=image,zones={"base":mark})

            black,white = swatch(0),swatch(255)
            cardinal = ("000","090","180","270")
            full = cardinal + ("045","135","225","315")
            # A single white view contributes its share of L* 100. Black contributes zero.
            for angles,share in ((cardinal[:2],50),(cardinal,25),(full,12.5)):
                for angle in angles:
                    with self.subTest(views=len(angles),angle=angle):
                        bright = {a:white if a==angle else black for a in angles}
                        dark = {a:black if a==angle else white for a in angles}
                        np.testing.assert_allclose(sheet_targets(bright)["base"],[share,0,0])
                        np.testing.assert_allclose(sheet_targets(dark)["base"],[100-share,0,0])

    def test_extra_engraving_uses_plain_registered_sheet(self):
        from capabilities.objectfit.arm_paint import registered_profile
        with TemporaryDirectory() as d:
            entry = dict(picture=str(Path(d)/"pic.png"),zones={})
            y,x = np.indices((120,80))
            target = {"trim":np.array([60,0,0]), "base":np.array([22,9,7])}
            for name,m in (("trim",y<48),("base",y>=48)):
                path = Path(d)/(name+".png")
                Image.fromarray((m*255).astype('uint8')).save(path)
                entry["zones"][name] = str(path)
            Image.fromarray(np.where(y<48,140,40).astype('uint8')).save(entry["picture"])
            draw = np.full((120,80,4),255,np.uint8)
            args = (48,list(target),target,np.array([.2,.7]),np.zeros(2))
            self.assertIsNone(registered_profile(entry,"180",1,draw,*args))
            draw[:48,:,:3] = ((x[:48]//4)%2*200)[:,:,None]
            actual = registered_profile(entry,"180",1,draw,*args)
            np.testing.assert_allclose(actual,list(target.values()),atol=.1)
