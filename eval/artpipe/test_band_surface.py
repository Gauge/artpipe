"""Check the closed solids produced by the torso band fitter."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from band_build import ribbon, keeper, under_panel
from band_surface import project, unit


class Cylinder:
    def snap(self, p):
        p = p.copy()
        p[..., [0, 2]] = unit(p[..., [0, 2]]) * 0.15
        return p

    def sample(self, p):
        n = p.copy()
        n[..., 1] = 0
        return 0, unit(n)

    def conform(self, p):
        return p


class Tests(unittest.TestCase):
    def test_front_panel(self):
        mask = np.zeros((100, 100), bool)
        mask[45:] = True
        path = [[20, y] for y in range(10, 90)]
        self.assertTrue(under_panel(path, mask, 60))
        mask[10:35, 20] = True
        self.assertFalse(under_panel(path, mask, 60))

    def setUp(self):
        angle = np.arange(256) * 2 * np.pi / 256
        self.p = np.stack(
            [0.15 * np.sin(angle), np.ones(256), 0.15 * np.cos(angle)], axis=1
        )
        self.cam = dict(
            distance_m=3,
            height_m=1,
            views={
                "0": dict(turn=0, axis_column=160, middle_row=200, focal_pixels=1200)
            },
        )

    def test_ring(self):
        strip, uv, _ = ribbon(Cylinder(), self.p, 0.035, True)
        self.assertTrue(strip.is_volume)
        self.assertEqual(len(uv), len(strip.vertices))
        self.assertAlmostEqual(strip.extents[1], 0.035)
        self.assertAlmostEqual(strip.extents[0], 0.3072)
        self.assertTrue(np.allclose(project(self.p[:1], self.cam, "0")[0], [160, 200]))

    def test_skirt_ease(self):
        a = np.arange(256) * 2 * np.pi / 256
        q = np.stack([0.15 * np.sin(a), np.ones_like(a), 0.15 * np.cos(a)], axis=1)
        strip, _, _ = ribbon(Cylinder(), q, 0.04, True, ease=0.002)
        self.assertAlmostEqual(strip.extents[0], 0.3112)

    def test_tucked(self):
        strip, uv, _ = ribbon(Cylinder(), self.p, 0.035, False)
        self.assertTrue(strip.is_volume)
        self.assertEqual(len(uv), len(strip.vertices))

    def test_keepers(self):
        strip, _, _ = ribbon(Cylinder(), self.p, 0.035, True)
        for frame in [True, False]:
            part, *_ = keeper(
                self.cam, strip, self.p, [160, 200], 0.03, 0.002, [90, 90, 90], frame
            )
            self.assertTrue(part.is_volume)


class MeasuredBands(unittest.TestCase):
    def setUp(self):
        self.camera = dict(distance_m=3, height_m=1, views={
            "0": dict(turn=0, axis_column=160, middle_row=200, focal_pixels=1200)})
        theta = np.arange(256)*np.pi/128
        self.loop = np.column_stack((.15*np.sin(theta), np.ones(256), .15*np.cos(theta)))
        self.mask = np.zeros((400,320),bool)
        self.mask[183:205,112:208] = True
        self.mask[221:245,112:208] = True

    def test_shared_label_and_concealed_sector(self):
        from band_marks import course, align
        surface = Cylinder()
        surface.camera = self.camera
        trace = course(self.mask,self.loop,self.camera,"000",.05)
        self.assertTrue(len(trace)>80)
        self.assertTrue(np.all(trace[:,1]==194))
        fitted = align(surface,self.loop,.05,{"000":self.mask},{})
        self.assertAlmostEqual(project(fitted,self.camera,"000")[0][0,1],194,delta=1)
        self.assertAlmostEqual(fitted[128,1],1,delta=.002)

    def test_loop_requires_two_continuous_edges(self):
        from band_marks import measure
        im = np.full((400,320,3),80,np.uint8)
        def loops():
            return list(measure(self.loop,self.camera,.05,{"000":self.mask},{"000":im},{}))
        im[183:205,140] = 15
        self.assertEqual(loops(),[])
        im[183:205,147] = 20
        self.assertEqual(len(loops()),1)

    def test_fringe_diagonal_contacts_are_closed(self):
        from band_marks import fringe
        strip,_,_ = ribbon(Cylinder(),self.loop,.05,True)
        mark = np.zeros_like(self.mask)
        mark[195:200,141:145] = mark[200:209,145:147] = True
        solid,uv,_,_ = fringe(strip,mark,np.zeros((*mark.shape,3),np.uint8),
                             self.camera,.05,np.empty((0,5)))
        self.assertTrue(solid.is_volume)
        self.assertEqual(len(solid.vertices),len(uv))

    def test_related_strips_share_chroma_only(self):
        from band_marks import match_chroma
        import cv2 as cv
        samples = [np.tile([90,60,48],(40,1))]
        detail = {}
        rgb = np.full((20,30,3),[84,62,52],float)
        toned = match_chroma(rgb, samples, detail)
        self.assertIn("chroma_target", detail)
        before,after = [cv.cvtColor(arr.astype("f")/255,cv.COLOR_RGB2Lab)[0,0] for arr in (rgb,toned)]
        self.assertLess(abs(before[0]-after[0]),1)
        self.assertGreater(after[1],before[1])
        cold = np.full_like(rgb,[50,67,90])
        np.testing.assert_array_equal(match_chroma(cold,samples,detail),cold)

    def test_merge_secondary_route_but_keep_crossing(self):
        from band_marks import merge_tail
        t = np.linspace(0,1,101)
        line = np.column_stack((t,t*0,t*0))
        tie = line.copy()
        tie[:,1] = np.maximum(0,.5-t)
        prior = [dict(points=line, closed=False)]
        self.assertLess(len(merge_tail(tie,prior,.05)),55)
        tie[:,1] = .5-t
        self.assertEqual(len(merge_tail(tie,prior,.05)),101)

    def test_oblique_contact_requires_rear_agreement(self):
        import tempfile
        from PIL import Image, ImageDraw
        from band_marks import landings
        view = self.camera["views"]
        for a in ("135","180"):
            view[a] = dict(view["0"],turn=int(a))
        with tempfile.TemporaryDirectory() as folder:
            page = Image.new("RGB",(320,400),(50,55,60))
            ImageDraw.Draw(page).line((148,168,116,200),(20,80,150),width=13)
            page.save(Path(folder)/"view_135.png")
            evidence = np.array([[20,80,150]])
            def contacts(rear):
                return landings(self.camera,Path(folder),self.loop,.033,evidence,{-1:(rear,200)}, {})
            self.assertFalse(contacts(210))
            known = contacts(100)
            self.assertIn(1,known)
            u = project(known[1][None],self.camera,"135")[0][0,0]
            self.assertAlmostEqual(u,116,delta=3)

    def test_steel_bar_and_hidden_return(self):
        from band_marks import beneath_waist
        strip, _, _ = ribbon(Cylinder(),self.loop,.034,True)
        bar, _, tex, metal = keeper(self.camera,strip,self.loop,[160,200],.034,.002,
                                  [100,90,80],True,steel_bar=True)
        self.assertTrue(metal and bar.is_volume)
        self.assertGreater(np.ptp(np.asarray(tex)),30)
        self.assertLess(bar.extents[0],.017)
        before = strip.vertices.copy()
        beneath_waist(strip,self.loop,.034)
        self.assertLess(np.linalg.norm(strip.vertices[:,[0,2]],axis=1).max(),
                        np.linalg.norm(before[:,[0,2]],axis=1).max())

    def test_only_hidden_stations_turn_to_belt(self):
        from band_marks import last_seen,turn_to_belt
        cam = self.camera
        cam["views"]["090"] = dict(cam["views"]["0"],turn=90)
        s = Cylinder()
        s.camera = cam
        theta = np.linspace(.4,1.8,81)
        path = np.column_stack((.15*np.sin(theta),np.linspace(1.25,1.06,len(theta)),.15*np.cos(theta)))
        xy = project(path,cam,"090")[0].round().astype(int)
        mask = self.mask*False
        mask[xy[:40,1],xy[:40,0]] = True
        seen = last_seen(s,path,{"090":mask},1)
        self.assertEqual(seen,39)
        self.assertIsNone(turn_to_belt(s,path,{},self.loop,.03,1,35))
        cut,arc = turn_to_belt(s,path,{"090":mask},self.loop,.03,1,35)
        self.assertGreaterEqual(cut,seen)
        self.assertGreaterEqual(np.linalg.norm(np.diff(arc,axis=0),axis=1).sum(),.08)
        self.assertLess(np.linalg.norm(arc[0]-path[cut]),.0001)
        self.assertGreater(unit(arc[1]-arc[0])@unit(path[cut]-path[cut-1]),.98)

    def test_closed_waist_follows_recurring_fold_at_both_edges(self):
        class Waist(Cylinder):
            def conform(self, p):
                radius = .15 + (p[:,:,1]-1.)*.21
                adjusted = p.copy()
                adjusted[:,:,[0,2]] = unit(p[:,:,[0,2]])*radius[:,:,None]
                return adjusted
        mesh,_,_ = ribbon(Waist(),self.loop,.04,True,ease=.002)
        inside = mesh.vertices.reshape(-1,28,3)[:,:14]
        gap = np.linalg.norm(inside[:,:,[0,2]],axis=-1)-.15-(inside[:,:,1]-1.)*.21
        self.assertLess(gap.max(),.0011)

    def test_second_course_rises_only_at_hidden_return(self):
        from band_marks import align,open_stations
        surface = Cylinder()
        surface.camera = self.camera
        upper = np.full(len(self.loop),1.)
        rail = align(surface,self.loop,.05,{"000":self.mask},dict(hidden_back=True),upper)
        index = open_stations(len(rail))
        self.assertLess(rail[index[20:-20],1].max(),.975)
        self.assertGreater(rail[index[-1],1],1.)

    def test_clearance_includes_half_hidden_edge(self):
        import trimesh
        from band_marks import clear_shoulder
        slab = trimesh.creation.box((.2,.10,.01))
        slab.apply_translation([0,.045,-.005])
        # One rail projects just past the edge, so a normal ray misses it.
        p = np.zeros((20,28,3))
        p[:,:,0] = np.linspace(-.03,.03,20)[:,None]
        p[:,:14,1] = np.linspace(-.008,.017,14)
        p[:,14:,1] = p[:,:14,1][:,::-1]
        p[:,:14,2] = .001
        p[:,14:,2] = .0046
        mesh = trimesh.Trimesh(p.reshape(-1,3),process=False)
        clear_shoulder(mesh,slab)
        self.assertGreaterEqual(mesh.vertices[:,2].min(),.004)
        np.testing.assert_allclose(np.ptp(mesh.vertices.reshape(-1,28,3)[:,:,2],axis=1),.0036)

    def test_hidden_front_keeps_its_original_position(self):
        import trimesh
        from band_marks import clear_shoulder
        slab = trimesh.creation.box((.2,.10,.01))
        slab.apply_translation([0,0,-.005])
        p = np.zeros((24,28,3))
        p[:,:,0] = np.linspace(-.04,.04,24)[:,None]
        p[:,:,1] = (.022*np.cos(np.arange(24)*np.pi/12))[:,None]
        p[:,:14,2] = .001
        p[:,14:,2] = .0046
        mesh = trimesh.Trimesh(p.copy().reshape(-1,3),process=False)
        clear_shoulder(mesh,slab,hidden_front=True)
        result = mesh.vertices.reshape(p.shape)
        np.testing.assert_allclose(result[:12],p[:12])
        self.assertGreaterEqual(result[12:,:,2].min(),.004)
