"""Tests for upper wrap walls and profile paint."""
import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.wrap_module.garment_shell import sleeve_wall
from capabilities.objectfit.wrap_module.panel_paint import finish_panels, sleeve_source


class PanelTests(unittest.TestCase):
    def test_only_conflicting_sleeve_changes_below_band(self):
        from capabilities.objectfit.wrap_module.panel_paint import continuous_sleeve
        y,z = np.meshgrid(np.arange(80)*.002, [-.05,.05])
        points = np.column_stack((np.zeros(y.size),y.ravel(),z.ravel()))
        rgba = np.full((120,40,4),255,np.uint8)
        rgba[:,10:30,:3] = [35,45,55]
        labels = np.zeros((120,40),int)
        labels[:,10:30] = 1
        band = -np.ones_like(labels)
        band[6:10] = 1
        front = ({"distance_m":1},{"focal_pixels":500},rgba)
        def project(p,cam,view):
            return np.column_stack((np.full(len(p),20.),p[:,1]*500+5)),None
        color = np.tile([35.,45.,55.],(len(points),1))
        def repair():
            return continuous_sleeve(points,color,front,labels,1,band,project)
        self.assertEqual(repair(),0)
        color[:80] = 30
        color[:80:4] = 150
        original = color.copy()
        self.assertGreater(repair(),0)
        np.testing.assert_array_equal(color[:4],original[:4])
        np.testing.assert_array_equal(color[80:],original[80:])
        np.testing.assert_allclose(color[40],[35,45,55])

    def test_only_isolated_sleeve_peak_changes(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        wall = np.where(mesh.vertices[:, 1] > .5, .01, .002)
        trunk = mesh.vertices[:, 0] < 0
        wall[mesh.vertices[:, 0]**2 > .999] = .012
        new = sleeve_wall(wall, mesh.faces, (~trunk).astype(int))
        np.testing.assert_array_equal(new[trunk], wall[trunk])
        self.assertEqual((new != wall).sum(), 1)
        self.assertAlmostEqual(new.min(), .002)

    def test_complete_mark_centres_band(self):
        mark = np.zeros((20, 50), dtype=int)
        mark[8:12, 5:24] = 2
        material = mark.copy()
        material[8:12, 24:44] = 2
        self.assertEqual(sleeve_source(mark, material, 2), (24, 9.5, 39))
        self.assertIsNone(sleeve_source(mark, material, 1))

    def test_profile_ownership_and_unseen_hip(self):
        front = np.full((100, 100, 4), [70, 80, 90, 255], np.uint8)
        side = front.copy()
        side[39:61, 35:65, :3] = [180, 110, 10]
        parts = np.zeros((100, 100), int)
        parts[10:90, 35:65] = 1
        trim = np.zeros_like(parts)
        trim[46:54, 35:65] = 1
        arms = np.array([[x, y, z] for y in (.1, .2, .3)
                         for x, z in ((.25, 0), (.2, .05), (.15, 0), (.2, -.05))])
        points = np.vstack(([[.15, 0, 0], [-.15, 0, 0], [0, 0, .1]], arms, arms*[-1, 1, 1]))
        labels = np.repeat([0, 1, 2], [3, len(arms), len(arms)])
        colors = np.zeros_like(points)
        cam, view = dict(distance_m=1.), dict(focal_pixels=100.)
        views = [('000', cam, view, front), ('090', cam, view, side), ('270', cam, view, side)]
        def project(samples, camera, view):
            return np.column_stack((50+samples[:, 2]*100, 70-samples[:, 1]*100)), None
        report = {}
        finish_panels(points, labels, np.sign(points[:, [0, 2]]), colors, views, project,
                      {'000': parts*0, '090': parts, '270': parts*2},
                      {'090': trim, '270': trim*2}, {}, report, {'090': (side, None, trim)})
        np.testing.assert_allclose(colors[0], [70, 80, 90], atol=1)
        np.testing.assert_allclose(colors[7], [180, 110, 10])
        self.assertEqual(report['sleeve_profiles'], ['090'])
        self.assertFalse(colors[labels == 2].any())

    def test_oblique_edge_crosses_occlusion(self):
        from capabilities.objectfit.wrap_module.panel_border import transitions
        row, angle = np.mgrid[:96, 45:146].reshape(2, -1)
        relief = np.where(angle >= 103, 8., 1.)
        relief[(row > 30) & (row < 60)] = 1
        seam = transitions(row, angle, relief, 4.)
        np.testing.assert_allclose(seam, 103, atol=1)
        self.assertIsNone(transitions(row, angle, np.ones_like(relief), 4.))

    def test_rear_mark_has_its_own_extent(self):
        from capabilities.objectfit.wrap_module.panel_border import back_panel
        rgba = np.full((100, 100, 4), 255, np.uint8)
        material = np.ones((100,100), int)
        material[:,20:80] = 2
        points = np.array([[50,30],[50,60]])
        def project(points, camera, view):
            return points, None
        weights, valid, _ = back_panel(points, np.array([110,160]), {'180': ({}, {}, rgba)},
                                       {'180': material}, {'180': material*0}, 1, [0.],
                                       project, {}, 1, {})
        np.testing.assert_array_equal(weights, [0,1])
        self.assertTrue(valid.all())

    def test_conflicting_one_material_bounds(self):
        from capabilities.objectfit.wrap_module.panel_border import reconcile
        self.assertEqual(reconcile(101, {"045": 90, "090": 135}), (118, "contradiction"))
        self.assertEqual(reconcile(101, {"045": 90}), (101, "consistent"))

    def test_broad_light_removed_but_stitches_kept(self):
        from capabilities.objectfit.wrap_module.panel_border import level_panel
        row, angle = np.mgrid[:100,60:120].reshape(2,-1)
        points = np.column_stack((angle*0.,row/1000))
        color = np.repeat((angle*1.+12*(row%2))[:,None],3,axis=1)
        level_panel(points,angle,color,80.,.15)
        self.assertLess(np.ptp(color[:,0].reshape(100,-1).mean(axis=0)), .15*np.ptp(angle))
        self.assertGreater(color[row%2==1].mean()-color[row%2==0].mean(),10.)
