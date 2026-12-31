"""Only the finished, visibility-trimmed surface may be subdivided."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))

from capabilities.dress_stack.finish_skin import check_scene, finish  # noqa: E402
from capabilities.dress_stack.paint_check import grey_body  # noqa: E402


class Finish(unittest.TestCase):
    def test_undrawn_long_interior_cloth_edge(self):
        from capabilities.dress_stack.paint_check import cloth_borders

        source = np.zeros((120,100,3),np.float32)
        owner = np.ones(source.shape[:2],np.uint8)
        for channel in (0,2):
            sample = source.copy()
            sample[:,50:,channel] = 5
            args = owner,["background","fabric"],{},["fabric"]
            marks = cloth_borders(source,sample,*args)
            self.assertTrue(marks)
            self.assertGreater(marks[0]["length_px"],60)
            self.assertFalse(cloth_borders(sample,sample,*args))
            self.assertFalse(cloth_borders(source,sample*.8,*args))

    def test_low_shoes_keep_front_and_profile_widths(self):
        from capabilities.objectfit.wrap_module.low_hem import drawn_hems

        view = dict(axis_column=150,middle_row=0,tilt_down_degrees=0,focal_pixels=2000)
        camera = dict(height_m=.2,distance_m=2.,views={
            "000":dict(view,turn=0),"090":dict(view,turn=90)})
        joints = {"hips":np.zeros(3),"leftFoot":np.array([.1,.09,0.]),
                  "rightFoot":np.array([-.1,.09,0.])}
        front = np.zeros((180,300),bool)
        front[:140,10:90] = front[:140,210:290] = True
        side = np.zeros_like(front)
        side[:140,90:210] = True
        masks = {"000":front,"090":side}
        hems = drawn_hems(camera,masks,joints,.07)
        self.assertEqual(set(hems),{"left","right"})
        self.assertGreater(hems["left"][2],hems["left"][1])
        self.assertFalse(drawn_hems(camera,masks,joints,.24))

    def test_refuses_intermediate_and_uncut_scenes(self):
        doc = dict(scenes=[dict(name="Dressed",nodes=[0])],
                   nodes=[dict(children=[1]),dict(mesh=0),dict(mesh=1)],
                   meshes=[dict(name="skin",primitives=[dict(indices=0)]),
                           dict(name="Full skin",primitives=[dict(indices=1,material=0)])],
                   accessors=[dict(count=6),dict(count=9)],
                   materials=[dict(name="__artpipe_stack_covered__")])
        self.assertEqual(check_scene(doc,1),2)
        with self.assertRaisesRegex(ValueError,"count"):
            check_scene(doc,2)
        doc["nodes"][0]["children"].append(2)
        with self.assertRaisesRegex(ValueError,"Covered faces"):
            check_scene(doc,1)
        doc["scenes"][0]["name"] = "Scene"
        with self.assertRaisesRegex(ValueError,"finished"):
            check_scene(doc,1)
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,"completed"):
                finish(directory,"out.glb","model.npz")

    def test_neutral_skin_over_two_drawn_marks_is_counted_once(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)
            labels = p/"2-layers/_work/00-dressed/labels/000"
            labels.mkdir(parents=True)
            (p/"owners").mkdir()
            for key in ["coat","sleeve"]:
                Image.new("L",(3,1),255).save(labels/(key+".png"))
            Image.fromarray(np.uint8([[0,1,1]])).save(p/"owners/turn_000.png")
            (p/"owners/turn_000.json").write_text(json.dumps(["background","skin"]))
            Image.fromarray(np.uint8([[[140]*3,[140]*3,[255,150,130]]])).save(p/"turn_000.png")
            findings = grey_body(p,p,["coat","sleeve"])
            self.assertEqual(findings[0]["pixels"],1)
            self.assertEqual(findings[0]["marks"],["coat","sleeve"])
            self.assertEqual(findings[1]["status"],"not measured")

    def test_cutout_preserves_the_strand_atlas_and_shared_material(self):
        from capabilities.objectfit.run import alpha_hair
        original = {"pbrMetallicRoughness":{"baseColorTexture":{"index":7}}}
        primitive = {"material":0}
        doc = dict(nodes=[dict(name="cap",mesh=0)],meshes=[dict(primitives=[primitive])],materials=[original])
        alpha_hair(doc,{"cap"},{"cap"})
        assigned = doc["materials"][primitive["material"]]
        self.assertEqual(assigned["pbrMetallicRoughness"]["baseColorTexture"]["index"],7)
        self.assertEqual(assigned["alphaMode"],"MASK")
        self.assertIn("KHR_materials_unlit",assigned["extensions"])
        self.assertNotIn("alphaMode",original)

    def test_nearly_black_slit_in_light_pattern_only(self):
        from capabilities.objectfit.wrap_module.wrap_texture import repair_dark_slits
        rgb = np.full((120,120,3),90,np.uint8)
        rgb[50:53,52:72] = 3
        repaired, count = repair_dark_slits(rgb)
        self.assertEqual(count,1)
        self.assertTrue(np.all(repaired == 90))
        self.assertEqual(repair_dark_slits(rgb//2)[1],0)
