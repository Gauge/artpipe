"""Rigid sheet registration, occlusion exclusion and shoulder binding."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from capabilities.garmentextract.projection import project
from capabilities.objectfit.plate_cut import rigid_rim_faces
from capabilities.objectfit.regions import shoulder_bones
from capabilities.objectfit.rigid_registration import clear_rigid, place_rigid
from capabilities.retexture.raster import fill

VIEWS = {f"{angle:03}":{"turn":angle,"tilt_down_degrees":0.,"focal_pixels":800.,
                        "axis_column":160.,"middle_row":160.}
         for angle in (0,90,180,270)}
CAMERA = {"image_size":(320,320),"distance_m":2.4,"height_m":.6,"views":VIEWS}


class RigidRegistration(unittest.TestCase):
    def test_similarity_reduces_error_with_the_occluded_edge_excluded(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.vertices *= [.20,.13,.16]
        mesh.apply_translation([.10,.65,.045])
        known = mesh.copy()
        known.vertices = Rotation.from_rotvec([.13,.08,-.07]).apply(
            (mesh.vertices-mesh.centroid)*1.09)+mesh.centroid+[.019,-.026,.023]
        mark = {"masks":{},"unknown":{}}
        for name,view in VIEWS.items():
            uv,_ = project(known.vertices,CAMERA,view)
            target = fill(uv[known.faces],CAMERA["image_size"])[0]>=0
            invisible = np.zeros_like(target)
            if name=="090":
                invisible[:,:149] = True
            mark["masks"][name] = target&~invisible
            mark["unknown"][name] = invisible
        new,transform,report = place_rigid(mesh,CAMERA,mark)
        self.assertTrue(np.array_equal(mesh.faces,new.faces))
        self.assertEqual(report["drawings_disagree"], [])
        self.assertGreater(report["scale"],1.03)
        np.testing.assert_allclose(np.linalg.svd(transform[:3,:3])[1],report["scale"],atol=1.e-6)
        for name in VIEWS:
            self.assertLess(report["after"][name]["mean_mm"],report["before"][name]["mean_mm"])
            self.assertGreater(report["after"][name]["coverage"],.92)

    def test_fixed_scale_retains_metric_donor_height(self):
        mesh = trimesh.creation.box((.18,.24,.20))
        mesh.apply_translation([0.,.6,0.])
        target = mesh.copy()
        target.vertices = (target.vertices-mesh.centroid)*1.14+mesh.centroid+[.018,.012,.005]
        masks = {}
        for name,view in VIEWS.items():
            uv,_ = project(target.vertices,CAMERA,view)
            masks[name] = fill(uv[target.faces],CAMERA["image_size"])[0]>=0
        fitted,matrix,report = place_rigid(mesh,CAMERA,{"masks":masks},fixed_scale=True)
        self.assertEqual(report["scale"],1.)
        np.testing.assert_allclose(np.linalg.svd(matrix[:3,:3])[1],[1.,1.,1.],atol=1.e-7)
        self.assertGreater(fitted.centroid[0],mesh.centroid[0]+.008)

    def test_equal_views_report_a_conflict_and_fit_between_the_two_drawings(self):
        mesh = trimesh.creation.box((.18,.24,.20))
        mesh.apply_translation([0.,.6,0.])
        raised = mesh.copy().apply_translation([0.,.04,0.])
        masks = {}
        for name, target in (("000", mesh), ("180", raised)):
            uv, _ = project(target.vertices, CAMERA, VIEWS[name])
            masks[name] = fill(uv[target.faces], CAMERA["image_size"])[0] >= 0
        selected = {a: VIEWS[a] for a in masks}
        camera = dict(CAMERA, views=selected)
        fitted, _, report = place_rigid(mesh, camera, {"masks": masks}, fixed_scale=True)
        np.testing.assert_allclose(fitted.centroid[1] - mesh.centroid[1], .02, atol=.005)
        self.assertEqual(report["drawings_disagree"][0]["views"], ["000", "180"])
        self.assertGreater(report["drawings_disagree"][0]["difference"], 8)
        renamed = dict(camera, views={"000": selected["180"], "180": selected["000"]})
        swapped, _, _ = place_rigid(mesh, renamed, {"masks": {"000": masks["180"], "180": masks["000"]}},
                                    fixed_scale=True)
        np.testing.assert_allclose(fitted.vertices, swapped.vertices, atol=1e-6)

    def test_clearance_caps_the_shift_and_reports_the_remaining_crossing(self):
        inside = trimesh.creation.box((.05,.05,.01))
        inside.apply_translation([0.,0.,.005])
        support = trimesh.creation.box((.25,.25,.05))
        shift, report = clear_rigid(inside,[("support",support)],[0.,0.,1.],.003)
        np.testing.assert_allclose(shift,[0.,0.,.008])
        self.assertAlmostEqual(report["largest_crossing_mm"],17.,places=2)

    def test_rigid_rim_keeps_faces_exposed_when_the_armor_moves(self):
        high = trimesh.creation.box((.24,.22,.02))
        high.apply_translation([0.,.60,.04])
        lower = np.array([[-.02,0.,.59],[0.,0.,.59],[0.,0.,.61],
                          [.105,0.,.59],[.118,0.,.59],[.113,0.,.61]])
        faces = np.array([[0,2,1],[3,5,4]])
        vertices = high.vertices[:,[0,2,1]]*[1,-1,1]
        possible = np.ones(len(faces),dtype=bool)
        for slide in (0.,.18):
            upper = vertices+[slide,0.,0.]
            mask = rigid_rim_faces((lower,faces,None),(upper,high.faces,None),CAMERA,possible)
            np.testing.assert_array_equal(mask,[not slide,False])
            possible &= mask

    def test_shoulder_binding_chooses_chest_and_actual_upper_arm(self):
        heights = {"Spine":.9,"Chest":1.1,"LeftArm":1.3,"LeftArmTwist":1.25,
                   "LeftForeArm":1.1,"RightArm":1.3}
        self.assertEqual(shoulder_bones(heights,{},"left"),("Chest","LeftArm"))
        self.assertEqual(shoulder_bones(heights,{},"right"),("Chest","RightArm"))


if __name__=="__main__":
    unittest.main()
