"""The front of an apron seats independently of its shoulder straps."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.bib import register


class BibTests(unittest.TestCase):
    def test_centre_leads_without_moving_the_waist(self):
        view = dict(turn=0,tilt_down_degrees=0,axis_column=50,focal_pixels=200)
        camera = dict(views={"000":view},distance_m=2.2,height_m=1,middle_row=100)
        front = np.zeros((150,100),bool)
        front[50:,20:80] = True
        front[40:,20:27] = True
        points = np.array([[0.,1.45,.2],[.25,1.55,.2],[0.,1.,.2],[0.,.7,.2]])
        raised,info = register(points,camera,front,1.)
        np.testing.assert_allclose(raised[:,1],[1.5,1.6,1.,.7])
        self.assertAlmostEqual(info["lift_mm"],50.)

    def test_front_outline_protects_shirt_at_armhole(self):
        from capabilities.objectfit.plate_cut import drawn_interior
        view = dict(turn=0,tilt_down_degrees=0,axis_column=50,focal_pixels=200)
        camera = dict(views={"000":view},distance_m=2.2,height_m=1,middle_row=50)
        front = np.zeros((100,100),bool)
        front[20:80,20:80] = True
        cloth = np.array([[0.,-.2,1.],[.29,-.2,1.],[0.,.2,1.],[.45,-.2,1.]])
        self.assertEqual(drawn_interior(cloth,camera,front).tolist(),[True,False,False,False])

    def test_mirrored_pocket_fails_but_matching_front_passes(self):
        from capabilities.objectfit.front_match import artwork
        ref = np.full((160,90,4),120,dtype=np.uint8)
        ref[:,:,3] = 255
        ref[24:48,53:75,:3] = 42
        self.assertEqual(artwork(ref,ref[:,::-1])["status"],"retry")
        self.assertEqual(artwork(ref,ref)["status"],"pass")

    def test_colour_tells_front_from_back_where_the_outline_cannot(self):
        import tempfile
        import trimesh
        from PIL import Image
        from capabilities.objectfit.front_match import choose, colour_distance, painted
        view = lambda turn: dict(turn=turn,tilt_down_degrees=0,axis_column=60,focal_pixels=200)
        camera = dict(views={"000":view(0),"180":view(180)},distance_m=2.2,height_m=0,middle_row=60,image_size=(120,120))
        box = trimesh.creation.box((.6,.8,.4))
        box.unmerge_vertices()
        skin = np.full((8,16,3),[230,225,215],np.uint8)
        skin[:,8:] = [90,50,120]
        front = box.vertices[:,2]>0
        uv = np.c_[np.where(front,.75,.25),np.full(len(front),.5)]
        side = np.abs(box.face_normals[:,2])<.5
        uv[box.faces[side].ravel()] = [.25,.5]
        box.visual = trimesh.visual.TextureVisuals(uv=uv,image=Image.fromarray(skin))
        turned = box.copy().apply_transform(trimesh.transformations.rotation_matrix(np.pi,[0,1,0]))
        with tempfile.TemporaryDirectory() as t:
            for angle in camera["views"]:
                Image.fromarray(painted(box,camera,angle)).save(Path(t)/f"object_{angle}.png")
            colour = [colour_distance(m,camera,Path(t)) for m in (turned,box)]
        self.assertLess(colour[1],1)
        self.assertGreater(colour[0],20)
        self.assertEqual(choose([.83,.82],colour.__getitem__,[False,False]),1)
        self.assertEqual(choose([.83,.60],colour.__getitem__,[False,False]),0)      # the outline goes first
        self.assertEqual(choose([.830,.831],[5.,5.1].__getitem__,[False,True]),0)   # no mirroring for nothing
        self.assertEqual(choose([.83,.82],[None,5.].__getitem__,[False,False]),1)
        self.assertEqual(choose([.83,.82],[None,None].__getitem__,[False,False]),0)

    def test_rim_excludes_the_old_strap_above_the_tab(self):
        from capabilities.objectfit.bib import plate_rim
        vertices = np.array([[-.1,1.,.2],[.1,1.,.2],[.1,1.3,.2],[-.1,1.3,.2],
                             [.1,1.45,.15],[-.1,1.45,.15]])
        rim = plate_rim(vertices,np.array([[0,1,2],[0,2,3],[3,2,4],[3,4,5]]),1.32)
        np.testing.assert_allclose(rim,vertices[:4])
