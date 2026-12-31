"""Checks for the shared skin shell's wrapped garment geometry."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.wrap_module import garment_shell
from capabilities.garmentextract.marks import project, rendered
from capabilities.objectfit.wrap_module import fit_layer
from capabilities.objectfit.wrap_module.projection import calibrated_texture
from capabilities.objectfit.wrap_module.ruled_skirt import ruled_rings
from capabilities.objectfit.wrap_module.leg_sections import normal_spans
from capabilities.objectfit.wrap_module.band_surface import chart_uv, regular_faces
from capabilities.objectfit.wrap_module.rim_checks import neck_opening
from capabilities.objectfit.skin_shell import close_rim
from capabilities.objectfit.wrap_module.stiff_collar import inherited_skin_anchors, seat_yoke
from garment_cut import _boundary


class Wrap(unittest.TestCase):
    def test_covered_recess_fades_below_the_hem_without_reaching_adjacent_cloth(self):
        from capabilities.objectfit.wrap_module.recess import covered_weight

        mask = np.zeros((100,100),bool)
        mask[20:41,20:80] = True
        locations = np.array([[25,30],[25,55],[25,65],[25,88],[15,30],[45,18]])
        result = covered_weight(locations,.002,mask,.050)
        np.testing.assert_allclose(result[[0,2,3,4,5]],[1.,0.,0.,0.,0.])
        self.assertGreater(result[1],0.)
        self.assertLess(result[1],1.)

    def test_stiff_plate_seats_the_retained_rim_from_either_side(self):
        from capabilities.objectfit.wrap_module.recess import seat_under_plate

        corners = np.array([[-.1,-.1,0.],[-.1,.1,0.],[.1,.1,0.],[.1,-.1,0.]])
        lining = trimesh.Trimesh(corners,[[0,1,2],[0,2,3]],process=False)
        rim = np.vstack([np.linspace(a,b,101) for a,b in zip(corners,np.roll(corners,-1,axis=0))])
        points = np.array([[.095,0.,.018],[.095,.01,-.001],[.125,0.,.018],
                           [.155,0.,.018],[0.,0.,.018]])
        cloth = trimesh.Trimesh(points,[[0,1,2],[2,3,4]],process=False)
        fitted,report = seat_under_plate(cloth,lining,rim)
        np.testing.assert_allclose(fitted.vertices[:2,2],[-.004,-.004],atol=1.e-6)
        self.assertGreater(fitted.vertices[2,2],-.004)
        self.assertLess(fitted.vertices[2,2],.018)
        np.testing.assert_allclose(fitted.vertices[3],points[3])
        self.assertAlmostEqual(fitted.vertices[4,2],-.004)
        self.assertEqual(report["rim_vertices_under_4mm"],0)

        skin = trimesh.Trimesh(corners+[0.,0.,.008],[[2,1,0],[3,2,0]],process=False)
        limited,report = seat_under_plate(cloth,lining,rim,body=skin)
        np.testing.assert_allclose(limited.vertices[:2,2],[.012,-.001],atol=1.e-6)
        self.assertGreater(report["rim_vertices_limited_by_skin"],0)

    def test_plate_ownership_keeps_faces_that_reach_the_physical_edge(self):
        from capabilities.objectfit.plate_cut import owned_plate_faces

        triangles = np.array([
            [[.08,0.,.020],[.08,.005,.020],[.02,0.,.004]],
            [[.06,0.,.020],[.06,.005,.020],[.02,0.,.004]],
            [[.10,0.,.020],[.08,.005,.020],[.02,0.,.004]],
            [[.02,0.,-.025],[.02,.005,-.025],[.01,0.,-.025]],
            [[.02,0.,.048],[.02,.005,.048],[.01,0.,.048]],
        ])
        points = triangles.reshape(-1,3)
        faces = np.arange(len(points)).reshape(-1,3)

        def measure(samples):
            return np.c_[abs(samples[:,2]),.10-abs(samples[:,:2]).max(axis=1)]

        np.testing.assert_array_equal(
            owned_plate_faces(points,faces,np.arange(len(faces)),measure),
            [False,True,False,True,False])

    def test_side_panel_registers_both_seams_and_keeps_the_front_field(self):
        from capabilities.objectfit.wrap_module.side_panel import panel_coordinates

        angle = np.deg2rad([0.,30.,65.,100.,160.])
        points = np.c_[.2*np.sin(angle),np.zeros(len(angle)),.2*np.cos(angle)]
        camera = {"distance_m":3.,"height_m":0.,"views":{"090":{
            "turn":90.,"tilt_down_degrees":0.,"focal_pixels":128.,"axis_column":100.,"middle_row":100.,
        }}}
        marks = {"height":[70,150],"target_arc_degrees":[30,100],
                 "front":[[70,20],[150,25]],"rear":[[70,120],[150,125]]}
        coordinates,weight,_ = panel_coordinates(points,camera,"090",marks,[0.,0.])
        self.assertAlmostEqual(weight[2],1.)
        np.testing.assert_allclose(weight[[0,1,3,4]],0.,atol=1.e-10)
        self.assertAlmostEqual(coordinates[2,0],71.875)

    def test_plate_triangulation_keeps_a_drawn_notch(self):
        from capabilities.objectfit.wrap_module.plate_panels import polygon_triangles

        outline = np.array([[0.,0.],[4.,0.],[4.,4.],[2.,2.],[0.,4.]])
        points = outline[polygon_triangles(outline)]
        a,b = points[:,1]-points[:,0],points[:,2]-points[:,0]
        self.assertEqual(len(points),3)
        self.assertAlmostEqual(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2.,12.)

    def test_plate_corner_matches_both_calibrated_views(self):
        from capabilities.objectfit.wrap_module.plate_panels import side_pinned

        camera = {"distance_m":3.,"height_m":1.4,"image_size":(100,120)}
        front = {"turn":0,"tilt_down_degrees":3.,"focal_pixels":160.,
                 "axis_column":50.,"middle_row":60.}
        side = dict(front,turn=90)
        pixels = np.array([[72.,49.],[77.,67.]])
        columns = np.array([47.,44.])
        points = side_pinned(pixels,columns,camera,front,side)
        np.testing.assert_allclose(project(points,camera,front)[0],pixels)
        np.testing.assert_allclose(project(points,camera,side)[0][:,0],columns)

    def test_native_panel_art_uses_registration_crop(self):
        from capabilities.objectfit.wrap_module.plate_paint import PanelDrawing

        registered = np.zeros((20,30),bool)
        registered[9:15,11:23] = True
        rgba = np.zeros((80,80,4),dtype=np.uint8)
        rgba[21:45,8:56] = [113,126,128,255]
        art = PanelDrawing(Image.fromarray(rgba),registered)
        np.testing.assert_allclose(art.native([[11.,9.],[23.,15.]]),[[8.,21.],[56.,45.]])

    def test_panel_edges_follow_arc_length_between_matching_corners(self):
        from capabilities.objectfit.wrap_module.plate_paint import correspondence

        corners = np.array([[0.,0.],[4.,0.],[4.,4.],[0.,4.]])
        target = np.insert(corners,1,[1.,0.],axis=0)
        source = np.array([[0.,0.],[1.,-2.],[4.,0.],[4.,4.],[0.,4.]])
        mapped = correspondence(target,source,corners)
        np.testing.assert_allclose(mapped[[0,2,3,4]],corners)
        np.testing.assert_allclose(mapped[1],source[1]*np.linalg.norm(np.diff(source[:3],axis=0),axis=1).sum()
                                   /(4.*np.linalg.norm(source[1])))

    def test_joined_panels_do_not_add_a_wall_along_the_seam(self):
        from capabilities.objectfit.wrap_module.plate_panels import close_assembled_plates

        class FlatHull:
            centre = np.zeros(3)

            @staticmethod
            def gradient(points):
                return np.tile([0.,0.,1.],(len(points),1))

        faces = np.array([[0,1,2]])
        panels = {
            "Front": (np.array([[0.,0.,0.],[.05,0.,0.],[.05,.05,0.]]),faces),
            "Rear": (np.array([[0.,0.,0.],[.05,.05,0.],[0.,.05,0.]]),faces),
        }
        shell = close_assembled_plates(panels,FlatHull(),.005)
        self.assertTrue(shell.is_watertight)
        self.assertEqual(len(shell.metadata["plate_inner"]),4)
        self.assertEqual(len(shell.faces),20)

    def test_partial_sleeve_uses_own_mark_and_ignores_a_stray_pixel(self):
        from capabilities.objectfit.wrap_module.shirt import sleeve_stop
        view = dict(turn=0, tilt_down_degrees=0, axis_column=50, focal_pixels=1000)
        camera = dict(views={"000": view}, distance_m=2, height_m=1, middle_row=100)
        wrist, elbow = np.array([[0., .8, 0.], [0., 1., 0.]])
        mask = np.zeros((230, 100), bool)
        mask[10:130, 30:70] = True
        mask[201, 50] = True
        self.assertAlmostEqual(sleeve_stop(wrist, elbow, camera, {"000": mask}), -.14, delta=.004)
        mask[130:201, 30:70] = True
        self.assertIsNone(sleeve_stop(wrist, elbow, camera, {"000": mask}))
        self.assertIsNone(sleeve_stop(wrist, elbow, camera, {}))

    def test_rolled_cuff_flattens_the_rim_and_leaves_the_upper_arm(self):
        from capabilities.objectfit.wrap_module.shirt import folded_edges
        a = np.arange(24)*np.pi/12
        ring = np.c_[.05*np.cos(a), 1+.002*np.sin(4*a), .05*np.sin(a)]
        fine = np.vstack((ring, ring+[0,.14,0]))
        joints = dict(leftHand=np.array([0.,.82,0.]), leftLowerArm=np.array([0.,1.07,0.]),
                      rightHand=np.array([1.,.82,0.]))
        inner, wall = fine.copy(), np.full(len(fine),.005)
        folded_edges([np.arange(24)], None, fine, np.ones(len(fine)), wall,
                     joints, {}, inner, np.zeros_like(fine))
        self.assertLess(np.ptp(inner[:24,1]), 1e-8)
        self.assertTrue(np.all(wall[:24]>.01))
        np.testing.assert_allclose(inner[24:], fine[24:])
    def test_drawing_camera_rejects_a_panel_pairing_turned_by_one_corner(self):
        from capabilities.objectfit.wrap_module.plate_paint import PanelDrawing, compare_pairings

        rgba = np.zeros((96,96,4),dtype=np.uint8)
        rgba[12:84,12:84] = [63,79,115,255]
        rgba[12:16,12:84] = [181,176,156,255]
        rgba[80:84,12:84] = [181,176,156,255]
        rgba[12:84,72:84] = [189,154,107,255]
        mask = rgba[:,:,3]>0
        art = PanelDrawing(Image.fromarray(rgba),mask)
        corners = np.array([[12.5,12.5],[83.5,12.5],[83.5,83.5],[12.5,83.5]])
        projected = np.vstack((corners,corners.mean(axis=0)))
        faces = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        relief = np.zeros(mask.shape)
        relief[12:16,12:84] = .003
        relief[80:84,12:84] = .003
        relief[12:84,72:84] = .0015
        _,audit,_ = compare_pairings(faces,projected,projected,art,corners,np.arange(4),relief)
        self.assertEqual(audit["selected_turn"],0)
        self.assertTrue(audit["selected_passes"])
        self.assertTrue(audit["one_step_rejected"])
        self.assertFalse(audit["turns"][1]["passes"])

    def test_panel_image_coordinates_extend_smoothly_inside(self):
        from capabilities.objectfit.wrap_module.plate_paint import extend_dirichlet

        points = np.array([[0.,0.,0.],[2.,0.,0.],[2.,2.,0.],[0.,2.,0.],[1.,1.,0.]])
        faces = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        corners = np.array([[3.,5.],[11.,5.],[11.,9.],[3.,9.]])
        mapped = extend_dirichlet(points,faces,np.arange(4),corners)
        np.testing.assert_allclose(mapped[:4],corners)
        np.testing.assert_allclose(mapped[4],[7.,7.])

    def test_shoulder_chords_read_each_drawn_outer_edge(self):
        mask = Image.new("1",(160,100))
        from PIL import ImageDraw
        from capabilities.objectfit.wrap_module.plate_panels import panel_contour
        draw = ImageDraw.Draw(mask)
        draw.polygon([(14,33),(52,15),(77,38),(55,48),(28,72)],fill=1)
        draw.polygon([(146,33),(108,15),(83,38),(105,48),(132,72)],fill=1)
        result = {}
        for sign in (-1,1):
            path,lower = panel_contour(np.asarray(mask),80,sign)
            result[sign] = path[[1,lower]]
        self.assertEqual(set(result),{-1,1})
        np.testing.assert_allclose(result[-1],[[14.5,33.5],[28.5,72.5]],atol=1.)
        np.testing.assert_allclose(result[1],[[146.5,33.5],[132.5,72.5]],atol=1.)

    def test_trunk_anchor_cannot_pick_a_hanging_hand(self):
        from capabilities.objectfit.wrap_module.wrap_parts import Parts

        torso = trimesh.creation.icosphere(subdivisions=1,radius=.10)
        hand = trimesh.creation.icosphere(subdivisions=1,radius=.035)
        hand.apply_translation([.13,0.,0.])
        parts = Parts.__new__(Parts)
        parts.mesh = trimesh.util.concatenate((torso,hand))
        parts.joints = {"leftUpperArm":np.array([.15,.18,0.]),"rightUpperArm":np.array([-.15,.18,0.])}
        parts.arm_weight = np.r_[np.zeros(len(torso.vertices)),np.ones(len(hand.vertices))]
        parts.skirt_anatomy = np.tile([1.,0.,0.,0.,0.],(len(parts.mesh.vertices),1))
        garment = np.array([[.15,.02,0.],[.17,.02,0.]])
        mistaken = np.tile(hand.vertices[0],(2,1))
        fixed,count = parts.protect_trunk_anchors(garment,mistaken,np.array([0,1]))
        self.assertEqual(count,1)
        target,_,_ = trimesh.proximity.closest_point(torso,mistaken[:1])
        np.testing.assert_allclose(fixed[0],target[0])
        np.testing.assert_array_equal(fixed[1],mistaken[1])

    def test_outline_counts_skin_clearance_separately_from_excess_cloth(self):
        from capabilities.objectfit.wrap_module.wrap_parts import outline_error

        target = np.zeros((20,20),dtype=bool)
        target[2:18,3:13] = True
        seen = target.copy()
        seen[4:16,13] = True
        seen[4:6,14] = True
        clearance = np.full(target.shape,np.inf)
        clearance[4:16,13] = -.5
        result = outline_error(seen,target,np.ones_like(target),2.,clearance,200.)
        self.assertTrue(result["passes"])
        self.assertEqual(result["raw_covered_background_percent"],8.75)
        self.assertEqual(result["covered_background_percent"],1.25)
        self.assertEqual(result["body_clearance_excess"]["pixels"],12)
        self.assertEqual(result["body_clearance_excess"]["regions"][0]["maximum_width_mm"],10.)

    def test_wrap_from_drawings_has_no_shape_dependency(self):
        body = trimesh.creation.icosphere(subdivisions=2,radius=.07)
        camera = {"distance_m":.45,"height_m":0.,"image_size":(64,64),"views":{}}
        mask = np.zeros((64,64),bool)
        mask[22:42,10:54] = True
        with TemporaryDirectory() as temp:
            sample = Path(temp)/"cloth.png"
            Image.new("RGB",(64,64),(82,67,56)).save(sample)
            masks,pictures = {},{}
            for a in (0,90,180,270):
                key = f"{a:03d}"
                camera["views"][key] = {"turn":a,"focal_pixels":135.,"axis_column":32.,
                                       "middle_row":32.,"tilt_down_degrees":0.}
                masks[key],pictures[key] = mask,sample
            mesh,anchors,report = garment_shell.fit_wrap(body,None,None,camera,{"masks":masks},{},pictures=pictures)
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(len(anchors),len(mesh.vertices))
        self.assertEqual(report["raw_ray_hits"],0)
        np.testing.assert_allclose(report["paint_mean_after_rgb"],[82.,67.,56.],atol=.2)

    def test_covered_neck_does_not_rise_more_than_fifteen_mm_above_clavicle(self):
        joints = {"neck":np.array([0.,.60,0.]),"leftShoulder":np.array([.02,.50,0.]),
                  "rightShoulder":np.array([-.02,.50,0.]),"leftUpperArm":np.array([.24,.49,0.]),
                  "rightUpperArm":np.array([-.24,.49,0.])}
        points = np.array([[0.,.513,.04],[0.,.518,.04],[.20,.530,.01]])
        mark = neck_opening(points,joints,{}, {}, {})
        self.assertGreater(mark[0],0.)
        self.assertLess(mark[1],0.)
        self.assertGreater(mark[2],0.)

    def test_profile_depth_is_measured_perpendicular_to_each_drawn_leg(self):
        y,x = np.mgrid[:220,:220]
        diagonal = abs(x-(45+.45*y))<=16
        vertical = abs(x-100)<=16/np.hypot(1,.45)
        samples = np.array([65.,100.,145.])
        np.testing.assert_allclose(normal_spans(diagonal,samples),normal_spans(vertical,samples),atol=1.25)
        self.assertLess(normal_spans(diagonal,samples).max(),31.)

    def test_regular_shoulder_band_has_one_rolled_rim_and_one_exterior_chart(self):
        cols,rows = 12,4
        x,y = np.meshgrid(np.linspace(0.,.13,cols),np.linspace(0.,.05,rows),indexing="ij")
        points = np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        faces = regular_faces(rows,cols)[:,::-1]
        rim = _boundary(faces)
        shell,_ = close_rim(points,np.tile([0.,0.,1.],(len(points),1)),faces,rim,
                            np.full(len(points),.004),np.tile([40,40,40,255],(len(points),1)),
                            gap=0.,rolled=np.ones(len(points)))
        uv = chart_uv(shell.faces,len(faces),cols,rows,rim)
        self.assertTrue(shell.is_watertight)
        self.assertEqual(len(shell.split()),1)
        self.assertEqual(uv.shape,(len(shell.faces),3,2))
        self.assertTrue(np.all(np.abs(np.linalg.det(uv[:,1:]-uv[:,:1]))>1e-6))

    def test_prefit_uses_native_mesh(self):
        original = trimesh.creation.box()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"native.glb"
            original.export(path)
            result = fit_layer("shoulders",{"name":"yoke","prefit":path},body=None,
                               mark=None,camera=None,joints=None,skin=None)
            self.assertEqual(result.report["source"],"bound_wrap_object")
            np.testing.assert_array_equal(result.mesh.vertices,original.vertices)
            self.assertIsNone(result.anchors)
            samples = np.c_[original.vertices, original.vertices * .9]
            binding = path.with_name("skin-anchors.npz")
            np.savez(binding, yoke=samples)
            kwargs = dict(body=None,mark=None,camera=None,joints=None,skin=None)
            item = {"name":"yoke","prefit":path}
            bound = fit_layer("shoulders", item, **kwargs)
            np.testing.assert_array_equal(bound.anchors, samples[:, 3:])
            samples[:,3:] = original.vertices * .99
            np.savez(binding, yoke=samples)
            kwargs["body"] = original
            rebound = fit_layer("shoulders",item,**kwargs)
            self.assertAlmostEqual(rebound.report["anchor_transfer_max_mm"],5.)
            np.testing.assert_allclose(np.abs(rebound.anchors).max(axis=1),.5)
            np.savez(binding, yoke=samples[::-1])
            with self.assertRaisesRegex(ValueError, "anchors do not match"):
                fit_layer("shoulders", item, **kwargs)
            np.testing.assert_array_equal(result.mesh.faces,original.faces)

    def test_lower_trunk_profile_removes_single_fly_spike(self):
        x,y = np.meshgrid(np.linspace(-.12,.12,25),np.linspace(-.15,.15,31))
        points = np.c_[x.ravel(),y.ravel(),np.full(x.size,.1)]
        spike = np.argmin(np.linalg.norm(points[:,:2],axis=1))
        offset = np.full(len(points),.008)
        offset[spike] = .045
        normal = np.tile([0.,0.,1.],(len(points),1))
        joints = {"hips":np.zeros(3),"leftUpperLeg":np.array([.10,0,0])}
        fitted = garment_shell.fly_cap(points,normal,offset,joints)
        self.assertLess(fitted[spike],.011)
        np.testing.assert_allclose(fitted[offset==.008],.008)

    def test_ruled_skirt_uses_straight_generators_to_the_hem(self):
        angle = np.linspace(0.,2*np.pi,48,endpoint=False)
        belt = np.c_[.14*np.cos(angle),np.full(len(angle),.36),.1*np.sin(angle)]
        lining = belt.copy()
        lining[:,[0,2]] *= .96
        outer,inner,_,report,_ = ruled_rings(belt,lining,{},None,.13)
        generators = np.diff(np.concatenate((belt[None],outer)),axis=0)
        np.testing.assert_allclose(generators,np.broadcast_to(generators[0],generators.shape),atol=1e-9)
        self.assertAlmostEqual(report["hem_width_mm"],280.,places=1)
        self.assertTrue(np.all(np.linalg.norm(outer[-1]-inner[-1],axis=1)>.003))

    def test_ruled_hem_uses_one_plane_even_when_profile_heights_differ(self):
        theta = np.linspace(0.,2.*np.pi,48,endpoint=False)
        belt = np.c_[.15*np.cos(theta),np.full(len(theta),.36),.12*np.sin(theta)]
        camera = {"distance_m":1.5,"height_m":.35,"image_size":(100,100),"views":{}}
        marks = {}
        for angle,last in (("000",80),("090",77),("270",85)):
            camera["views"][angle] = {"turn":int(angle),"tilt_down_degrees":0.,"focal_pixels":180.,
                                      "axis_column":50.,"middle_row":50.}
            mask = np.zeros((100,100),bool)
            mask[45:last,25:75] = True
            marks[angle] = mask
        outer,inner,_,_,_ = ruled_rings(belt,belt*.99,marks,camera,.13)
        self.assertAlmostEqual(float(np.ptp(outer[-1,:,1])),0.)
        np.testing.assert_allclose(inner[-1,:,1],outer[-1,:,1])

    def test_stiff_collar_shares_support_anchors_at_clearance(self):
        support = trimesh.creation.box((.20,.04,.20))
        points = np.array([[-.04,.026,-.03],[.04,.026,-.03],[.04,.026,.03],[-.04,.026,.03]])
        faces = np.array([[0,2,1],[0,3,2]])
        rim = _boundary(faces)
        shell,report = seat_yoke(points,faces,rim,support,.0055,np.tile([90,85,80,255],(4,1)))
        anchors = inherited_skin_anchors(shell,support,support.vertices)
        self.assertTrue(shell.is_watertight)
        self.assertGreaterEqual(report["inner_gap_min_mm"],4.)
        self.assertEqual(len(anchors),len(shell.vertices))
        np.testing.assert_allclose(anchors[:,3::4].sum(axis=1),1.)

    def test_stiff_collar_uses_trimmed_vertex_count_to_close_lining(self):
        support = trimesh.creation.box((.20,.04,.20))
        points = np.array([[-.05,.026,-.04],[.05,.026,-.04],[.05,.026,.04],
                           [-.05,.026,.04],[0.,.026,0.]])
        faces = np.array([[0,4,1],[1,4,2],[2,4,3],[3,4,0]])
        shell,report = seat_yoke(points,faces,_boundary(faces),support,.0055,
                                 np.tile([90,85,80,255],(len(points),1)),
                                 neckline=lambda lining: lining[:,0]-.02)
        self.assertEqual(report["neckline_vertices_cut"],3)
        self.assertTrue(shell.is_watertight)
        np.testing.assert_allclose(shell.metadata["mantle_lining"][:,0].min(),.02)

    def test_calibrated_wrap_paint_preserves_detail_between_vertices(self):
        points = np.array([[-.1,-.1,0.],[.1,-.1,0.],[.1,.1,0.],[-.1,.1,0.]])
        triangles = np.array([[0,1,2],[0,2,3]])
        uv = np.array([[.05,.05],[.95,.05],[.95,.95],[.05,.95]])[triangles]
        normals = np.broadcast_to([0.,0.,1.],points.shape)
        camera = {"image_size":(64,64),"distance_m":1.,"height_m":0.}
        view = {"turn":0.,"focal_pixels":100.,"axis_column":32.,"middle_row":32.,"tilt_down_degrees":0.}
        rgba = np.zeros((64,64,4),dtype=np.uint8)
        rgba[16:48,16:48] = [30,40,50,255]
        rgba[16:48,30:34,:3] = [180,60,10]
        image, painted = calibrated_texture(points,normals,triangles,uv,
                                            [("000",camera,view,rgba)],project,64)
        self.assertGreater(painted,.90)
        np.testing.assert_array_equal(image[32,32],[180,60,10])
        np.testing.assert_array_equal(image[32,14],[30,40,50])
        sleeve=np.ones(len(points),dtype=int)
        trunk=np.zeros((64,64),dtype=int)
        _, wrong_part = calibrated_texture(points,normals,triangles,uv,
                                           [("000",camera,view,rgba)],project,64,
                                           part_labels=sleeve,part_images={"000":trunk})
        self.assertEqual(wrong_part,0.)

    def test_skirt_cross_section_ignores_the_hands(self):
        pieces = []
        for x in (-.36,-.12,.12,.36):
            cylinder = trimesh.creation.cylinder(radius=.042,height=.25)
            cylinder.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1.,0.,0.]))
            cylinder.apply_translation([x,0.,0.])
            pieces.append(cylinder)
        joints = {
            "leftUpperLeg":np.array([.12,.12,0.]), "leftLowerLeg":np.array([.12,-.12,0.]),
            "rightUpperLeg":np.array([-.12,.12,0.]), "rightLowerLeg":np.array([-.12,-.12,0.]),
        }
        selected = garment_shell.torso_leg_section(trimesh.util.concatenate(pieces),0.,joints)
        self.assertLess(abs(selected[:,0]).max(),.17)
        self.assertTrue((selected[:,0]<0).any() and (selected[:,0]>0).any())

    def test_pixel_proof_counts_a_hole_even_without_triangle_crossings(self):
        from capabilities.objectfit.wrap_module.proof import coverage_proof

        skin = np.array([[-.15,-.15,0.],[.15,-.15,0.],[0.,.15,0.]])
        cloth = skin*.55+[0.,0.,.03]
        camera = {"image_size":(64,64),"distance_m":1.,"height_m":0.,"views":{"000":{
            "turn":0.,"focal_pixels":110.,"axis_column":32.,"middle_row":32.,"tilt_down_degrees":0.,
        }}}
        marks = {"pieces":{"shell":{"masks":{"000":np.ones((64,64),bool)},"unknown":{}}}}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/"pose-graphics.json").write_text(json.dumps({"rest":"rest"}))
            np.savez(folder/"rest.npz",points=np.vstack((skin,cloth)), faces=[[0,1,2],[3,4,5]],
                     body_faces=[[0,1,2]],face_owner=[0,1],wrap_names=["shell"])
            with patch("capabilities.objectfit.wrap_module.proof.complete_wrap",
                       return_value=(np.full(3,.02),np.zeros(3,bool))):
                score = coverage_proof(folder,camera,marks,{},{"shell":"upper"})
            self.assertTrue((folder/"coverage-defects/1-000.png").is_file())
            cap = skin*1.1+[0.,0.,.015]
            np.savez(folder/"rest.npz",points=np.vstack((skin,cloth,cap)), faces=[[0,1,2],[3,4,5]],
                     body_faces=[[0,1,2]],face_owner=[0,1],wrap_names=["shell"],
                     opening_faces=[[6,7,8]],opening_owners=[1])
            with patch("capabilities.objectfit.wrap_module.proof.complete_wrap",
                       return_value=(np.full(3,.02),np.zeros(3,bool))):
                with_opening = coverage_proof(folder,camera,marks,{},{"shell":"upper"})
        self.assertEqual(with_opening["rest"]["shell"]["000"]["exposed_skin"],0)
        self.assertGreater(score["rest"]["shell"]["000"]["exposed_skin"],0)
        self.assertEqual(score["rest"]["shell"]["000"]["cloth_on_hands"],0)

    def test_study_limit_uses_the_minimum_pose_clearance(self):
        vertices = np.array([[0.,0.,0.],[.02,0.,0.],[0.,.02,0.]])
        body = trimesh.Trimesh(vertices,[[0,1,2]],process=False)
        field = {"points":vertices,"distances":np.array([[.06,.07,.08],[.015,.005,.09]])}
        limits = garment_shell.opposing_skin_limits(body,vertices,field)
        np.testing.assert_allclose(limits,[.006,.002,.032])

    def test_sewn_waist_edge_keeps_its_directed_chain(self):
        vertices = np.array([[0.,.1,0.],[.1,.1,0.],[.2,.1,0.],[0.,.2,0.],[.2,.2,0.]])
        faces = np.array([[0,1,3],[1,4,3],[1,2,4]])
        np.testing.assert_array_equal(garment_shell.waist_chain(vertices,faces,.1),[0,1,2])

    def test_subdivision_keeps_shared_edges_and_interpolates_fields(self):
        values = np.array([[0,0,0,0],[.017,0,0,.017],[0,.013,0,.026],[.017,.013,0,.043]])
        faces = np.array([[0,1,2],[1,3,2]])
        points, refined = garment_shell.refine_wrap(values,faces,.005)
        mesh = trimesh.Trimesh(points[:,:3],refined,process=False)
        self.assertTrue(mesh.is_winding_consistent)
        self.assertLessEqual(mesh.edges_unique_length.max(),.0050001)
        np.testing.assert_allclose(points[:,3],points[:,0]+2*points[:,1])
        rim = _boundary(refined)
        rim_points = points[rim[:,0],:3]
        self.assertTrue(np.all((rim_points[:,0]==0)|(rim_points[:,0]==.017)|
                               (rim_points[:,1]==0)|(rim_points[:,1]==.013)))

    def test_contour_allowance_stops_at_the_first_drawn_gap(self):
        camera = {"image_size":(64,64),"distance_m":1.,"height_m":0.,"views":{"000":{
            "turn":0.,"focal_pixels":200.,"axis_column":32.,"middle_row":32.,"tilt_down_degrees":0.,
        }}}
        mask = np.zeros((64,64),bool)
        mask[20:45,16:28] = True
        mask[20:45,31:60] = True
        gap = garment_shell.first_outline_exit(np.array([[-.04,0.,0.]]),np.array([[1.,0.,0.]]),
                                            camera,{"000":mask},np.array([.052]))
        self.assertLess(gap[0],.035)
        self.assertGreater(gap[0],.013)

    def test_ray_ignores_a_nearer_surface_from_another_body_part(self):
        from types import SimpleNamespace

        locations = np.array([[.01,0.,0.],[.02,0.,0.],[.035,0.,0.]])
        raw = SimpleNamespace(
            face_normals=np.tile([1.,0.,0.],(3,1)),
            ray=SimpleNamespace(intersects_location=lambda *_args,**_kwargs:
                                (locations,np.zeros(3,int),np.arange(3))),
        )
        part_field = SimpleNamespace(coverage="upper",at=lambda points,exact,with_hands: (np.eye(5)[[0,1][:len(points)]],np.zeros(len(points),dtype=bool)))
        report = {"same_part_rejected_hits":0}
        hit = garment_shell.outward_hits(raw,np.zeros((1,3)),np.array([[1.,0.,0.]]),[.025],
                                      part_field,np.eye(5)[[1]],report)
        self.assertAlmostEqual(hit[0],.02)
        self.assertEqual(report["same_part_rejected_hits"],1)

    def test_ray_offsets_select_the_outward_wall(self):
        outer = trimesh.creation.box((.2,.2,.2))
        inner = trimesh.creation.box((.12,.12,.12))
        inner.invert()
        raw = trimesh.util.concatenate((outer,inner))
        points = np.array([[0.,0.,0.],[.13,.0,.0]])
        normals = np.array([[1.,0.,0.],[1.,0.,0.]])
        sampled = garment_shell.outward_hits(raw,points,normals,.3)
        self.assertAlmostEqual(sampled[0],.1)
        self.assertTrue(np.isnan(sampled[1]))

    def test_dense_opaque_wrap_proof_keeps_visible_colour(self):
        points = np.array([[-.04,-.03,0.],[.04,-.03,0.],[0.,.04,.01]])
        colours = np.tile([98,142,219,255],(3,1))
        shape = trimesh.Trimesh(points,[[0,1,2]],vertex_colors=colours,process=False)
        dense = trimesh.Trimesh(points,np.tile([[0,1,2]],(80000,1)),
                                 vertex_colors=colours,process=False)
        camera = {"distance_m":1., "height_m":0.,"image_size":(32,32)}
        view = {"turn":0.,"tilt_down_degrees":0.,"focal_pixels":70.,"axis_column":16.,"middle_row":16.}
        ordinary = np.asarray(rendered(shape,camera,view,(32,32),smooth=True))
        rapid = np.asarray(rendered(dense,camera,view,(32,32),smooth=True))
        np.testing.assert_array_equal(ordinary,rapid)
