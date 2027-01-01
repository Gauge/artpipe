"""Regression coverage for straight paint jumps and independent photo witnesses."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools/artpipe"))
from workbench import finish_jumps


class PlaneCamera:
    def __init__(self, angle):
        radians = np.deg2rad(angle)
        self.back = np.array([np.sin(radians),0.,np.cos(radians)])
        self.scale = 1.

    def project(self, points):
        # A camera turning about the vertical axis views a flat wall
        # with the corresponding horizontal foreshortening.
        xy = points[:,:2].copy()
        centre = 80.
        xy[:,0] = centre+(xy[:,0]-centre)*self.back[2]
        return xy, np.zeros(len(points))


def shot(name,angle,real_edge):
    h=w=160
    y,x=np.indices((h,w))
    camera = PlaneCamera(angle)
    point = np.stack((80+(x-80)/camera.back[2],y,np.zeros_like(x)),axis=-1)
    jump = (point[...,0] >= 70 + .24*(point[...,1]-80)) * 18.
    image = np.stack((40+jump,np.full_like(jump,9),np.full_like(jump,4)),axis=-1)
    target = image if real_edge else np.broadcast_to([47.,9.,4.],image.shape)
    return {"name":name,"cam":camera,"index":np.arange(h*w).reshape(h,w),"x":x.ravel(),"y":y.ravel(),
            "base":image.reshape(-1,3),"target":target.reshape(-1,3),"points":point.reshape(-1,3),
            "material":np.zeros(h*w,int),"depth":np.zeros((h,w)),"source_scale":1.}


class FinishJumpsTests(unittest.TestCase):
    def test_two_views_with_no_comparable_interior_stay_unchecked(self):
        views = [{"name": name, "cam": PlaneCamera(yaw), "index": np.zeros((8, 8), dtype=int)}
                 for name, yaw in (("front", 0), ("side", 30))]
        result = finish_jumps.find(views)
        self.assertEqual(result["status"], "not checked")
        self.assertEqual(result["surfaces_scanned"], 0)

    def test_reports_a_jump_absent_in_both_registered_cameras(self):
        result = finish_jumps.find([shot("front",0,False),shot("oblique",30,False)])
        self.assertEqual(result["status"],"fail")
        self.assertGreater(result["issues"][0]["colour_jump_lab"],10)
        self.assertEqual({w["view"] for w in result["issues"][0]["witnesses"]},{"front","oblique"})

    def test_preserves_a_printed_edge_observed_in_another_camera(self):
        result = finish_jumps.find([shot("front",0,False),shot("oblique",30,True)])
        self.assertEqual(result["status"],"pass")

    def test_another_light_at_the_same_camera_is_not_a_second_direction(self):
        result = finish_jumps.find([shot("front",0,False),shot("side light",0,False)])
        self.assertEqual(result["status"],"not checked")

    def test_a_candidate_with_no_second_witness_stays_unchecked(self):
        views = [{"name": "edge", "cam": PlaneCamera(0)}, {"name": "hidden from here", "cam": PlaneCamera(30)}]
        with patch.object(finish_jumps, "lines", side_effect=[[{}], []]), patch.object(
                finish_jumps, "witness", side_effect=[{"matching_share": 0.0}, None]):
            result = finish_jumps.find(views)
        self.assertEqual(result["status"], "not checked")
        self.assertEqual(result["unsupported_lines_unchecked"], 1)

    def test_known_light_can_reduce_a_real_edge_contrast(self):
        first,other = shot("front",0,True),shot("oblique",30,True)
        for view in (first,other):
            view["lit"] = view["base"]*.30
            view["rendered"] = np.ones(len(view["lit"]),bool)
            view["target"] = view["lit"].copy()
        self.assertEqual(finish_jumps.find([first,other])["status"],"pass")
        for view in (first,other):
            view["target"][:] = [15.,2.7,1.2]
        self.assertEqual(finish_jumps.find([first,other])["status"],"fail")
