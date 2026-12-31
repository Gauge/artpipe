"""A declared shaft or cuff retains its outer wall and has a usable opening."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.tuck_openings import open_tuck, write_tuck_appearance
from glbcheck import _parse_glb_container


class TuckOpeningTests(unittest.TestCase):
    def test_short_shoe_requires_matching_hollow_top_measurement(self):
        import json
        from capabilities.objectfit.stiff import open_shoe

        with TemporaryDirectory() as folder:
            source = Path(folder)/"color.glb"
            report = source.with_name("openends.json")
            data = dict(schema="artpipe.openends/1",faces=100,ends=["top"],
                        changed=False,was_hollow=True,free={"top":.63})
            report.write_text(json.dumps(data))
            self.assertTrue(open_shoe(source,100,.12,.39))
            self.assertFalse(open_shoe(source,99,.12,.39))
            self.assertFalse(open_shoe(source,100,.36,.39))
            for change in (dict(free={"top":.01}),dict(was_hollow=False),dict(ends=["bottom"])):
                report.write_text(json.dumps({**data,**change}))
                self.assertFalse(open_shoe(source,100,.12,.39))

    def test_solid_cuff_opens_at_both_ends_and_keeps_the_original_texture(self):
        cuff = trimesh.creation.cylinder(radius=.05,height=.2,sections=32)
        skin = trimesh.creation.cylinder(radius=.04,height=.26,sections=32)
        material = trimesh.visual.material.PBRMaterial(
            name="Metal",baseColorTexture=Image.new("RGB",(4,4),(144,120,96)))
        cuff.visual = trimesh.visual.TextureVisuals(uv=np.full((len(cuff.vertices),2),.5),material=material)
        axis = np.array([0.,0.,1.])
        origin = np.zeros(3)
        fitted,lining,report = open_tuck(cuff,skin,[],axis,origin,"wrist")
        self.assertEqual(report["openings"],{"entry":"opened","exit":"opened"})
        self.assertTrue(fitted.is_volume)
        self.assertFalse(fitted.contains([[0,0,0]])[0])
        self.assertTrue(fitted.contains([[.047,0,0]])[0])
        self.assertTrue(lining.any())
        self.assertEqual(fitted.euler_number,0)
        np.testing.assert_allclose(fitted.bounds,cuff.bounds,atol=1e-6)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"cuff.glb"
            write_tuck_appearance(path,fitted,cuff,lining,cuff.vertices[cuff.vertices[:,2]>.09])
            doc,_,_ = _parse_glb_container(path)
            self.assertEqual({material['name'] for material in doc['materials']},{"Metal","Opening lining"})

    def test_open_shaft_returns_the_original_mesh(self):
        sleeve = trimesh.creation.annulus(r_min=.036,r_max=.043,height=.15,sections=32)
        fitted,lining,report = open_tuck(sleeve,sleeve,[],np.array([0.,0.,1.]),np.zeros(3),"shaft")
        self.assertEqual(report["openings"],{"entry":"open"})
        self.assertIs(fitted,sleeve)
        self.assertIsNone(lining)


    def test_below_ankle_shoe_preserves_every_distance(self):
        from capabilities.objectfit.stiff import seats
        shoes = trimesh.util.concatenate([
            trimesh.creation.box([.085,.060,.23]).apply_translation([x,.03,.06])
            for x in (-.12,.12)])
        body = trimesh.creation.box([.35,1.5,.25])
        joints = {side+bone:np.array([x,height,0.])
                  for side,x in (("left",.12),("right",-.12))
                  for bone,height in (("Foot",.085),("LowerLeg",.48))}
        fitted,_,_,original,profiles,_ = seats(shoes,body,joints,"foot",opening="shaft",tuck_cloth=True)
        self.assertFalse(profiles)
        for key,piece in fitted.items():
            np.testing.assert_array_equal(piece.vertices,original[key])


if __name__=="__main__":
    unittest.main()
