"""Calibrated long-hair rails, measured scalp and tuft deformation."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.garmentextract.marks import project
from capabilities.objectfit.long_hair import (bone_weights, drape_clearance, fit_long_hair, median_tail_tip, page_hair_colour, rail_from_views,
                                              read_stations)
from capabilities.objectfit.hair_forms import braid_lanes, front_drape, match_width, outer_hits, ray_back, screen_width, side_sheet
from capabilities.objectfit.hair_input import infer_topknot
from capabilities.objectfit.hair_knot import rounded_knot
from capabilities.objectfit.hair_colour import lab
from capabilities.objectfit.hairline import pigment_field, pigment_opacity
from capabilities.objectfit.hair_texture import bake
from capabilities.objectfit.hair_surface import behind_ear_candidates
from mannequin import _raster


class NapeRootTest(unittest.TestCase):
    def test_mirror_uses_a_real_opposite_rim_and_rejects_a_point_in_front_of_the_ear(self):
        ear = np.array([[.087,.050,.025],[.092,.071,.030],[.094,.092,.036]])
        ears = np.vstack((ear,ear*[-1.,1.,1.]))
        rim = np.array([[-.067,.044,.005],[.065,.043,.012],[.068,.041,.027]])
        cap = SimpleNamespace(vertices=rim,vertex_normals=np.tile([0.,0.,-1.],(3,1)))
        indices = np.arange(len(rim))
        root = behind_ear_candidates(cap,indices,ears,"right")
        self.assertIsNotNone(root)
        self.assertIsNone(behind_ear_candidates(cap,indices,ears,"left"))
        fallback = behind_ear_candidates(cap,indices,ears,"left",mirror_from=root[0])
        self.assertIsNotNone(fallback)
        np.testing.assert_array_equal(fallback[0],rim[1])
        self.assertIsNone(behind_ear_candidates(cap,[0,2],ears,"left",mirror_from=root[0]))


class HairTextureTest(unittest.TestCase):
    def test_uv_charts_preserve_geometry_at_their_seams(self):
        cap = trimesh.creation.icosphere(subdivisions=1)
        color = np.broadcast_to([84,104,124,255],(len(cap.vertices),4)).copy()
        cap.visual.vertex_colors = color
        divided,source = bake(cap,{},[],resolution=48)
        self.assertEqual(divided.visual.kind,"texture")
        self.assertGreater(len(source),len(cap.vertices))
        np.testing.assert_array_equal(source[divided.faces],cap.faces)
        np.testing.assert_allclose(divided.vertices,cap.vertices[source])
        self.assertTrue(np.all((divided.visual.uv>=0)&(divided.visual.uv<=1)))
        art = divided.visual.material.baseColorTexture
        self.assertEqual(art.size,(144,96))
        np.testing.assert_array_equal(np.asarray(art)[24,24],color[0])


def camera():
    return {"image_size":(256,256),"distance_m":3.2,"height_m":.18,"views":{
        f"{angle:03d}":{"turn":float(angle),"tilt_down_degrees":4.,"focal_pixels":830.,
                       "axis_column":127.,"middle_row":123.} for angle in (0,90,180,270)}}


class LongHair(unittest.TestCase):
    def test_closed_tail_uses_arc_length_on_irregular_stations(self):
        from capabilities.objectfit.long_hair import liner_stations

        s = np.linspace(0.,1.,21)
        rail = np.c_[s*0,-.4*s**2,s*0]
        grid,fade = liner_stations(rail,s)
        self.assertAlmostEqual(np.interp(grid[-1],s,-rail[:,1]),.38)
        self.assertTrue(np.all(np.diff(grid)>0))
        self.assertTrue(0<fade[-1]<fade[0])

    def test_rounded_knot_uses_profile_and_rear_not_front_height(self):
        from capabilities.retexture.raster import fill

        cam = camera()
        target = trimesh.creation.icosphere(subdivisions=3)
        center = np.array([.016,.22,-.075])
        target.vertices = target.vertices*[.052,.047,.059]+center

        def silhouette(mesh,angle):
            uv,near = project(mesh.vertices,cam,cam["views"][angle])
            return fill(uv[mesh.faces],cam["image_size"],-near[mesh.faces])[0]>=0

        views = {angle:silhouette(target,angle) for angle in ("090","180","270")}
        views["000"] = np.roll(silhouette(target,"000"),-20,axis=0)
        guides = center+np.array([[0.,-.04,.02],[0.,.00,0.],[.01,.04,-.03]])
        result,*_,report = rounded_knot(guides,np.full((3,2),.05),views,cam)
        self.assertEqual(report["fit_views"],["090","180","270"])
        for angle in ("090","180","270"):
            fitted = silhouette(result,angle)
            self.assertGreater((fitted&views[angle]).sum()/(fitted|views[angle]).sum(),.89)
        self.assertLess(abs(np.where(silhouette(result,"000"))[0].min()-
                            np.where(silhouette(target,"000"))[0].min()),3)

    def test_hanging_tip_counts_obliques_and_skips_inferred_endpoints(self):
        cam = camera()
        cam["views"]["135"] = dict(cam["views"]["090"],turn=135.)
        cam["views"]["225"] = dict(cam["views"]["180"],turn=225.)
        rail = np.array([[0.,.21,-.08],[0.,.11,-.12],[0.,-.03,-.13]])
        initial = rail.copy()
        marks = {"090":np.array([[127.,110.,14.],[115.,155.,1.]]),
                 "180":np.array([[127.,110.,14.],[115.,119.,1.]]),
                 "270":np.array([[127.,110.,14.],[115.,220.,1.]])}
        audit = median_tail_tip(rail,marks,{"135":125.,"225":138.},cam,("270",))
        self.assertEqual(set(audit["source_rows"]),{"090","135","180","225"})
        self.assertEqual(audit["median_row"],131.5)
        np.testing.assert_allclose(rail[0],initial[0])
        self.assertNotEqual(rail[-1,1],initial[-1,1])

    def test_support_rays_can_miss_an_entire_layer(self):
        sphere = trimesh.creation.icosphere(radius=.1)
        points = np.array([[.099,.099,0.]])
        self.assertEqual(ray_back(points,[sphere])[0],np.inf)
        self.assertEqual(outer_hits(points,np.array([[0.,0.,1.]]),[sphere],.04)[0],-np.inf)

    def test_loose_hair_keeps_the_drawn_front_path_on_its_support(self):
        cam = camera()
        phase = np.linspace(0.,1.,21)
        rail = np.c_[np.full(len(phase),.025),np.linspace(.045,-.045,len(phase)),np.zeros(len(phase))]
        guide = {"rail":rail.copy(),"width":np.full(len(phase),.014),
                 "normal":np.tile([0.,0.,1.],(len(phase),1))}
        view = cam["views"]["000"]
        drawn = project(rail,cam,view)[0]
        marks = np.c_[drawn,np.full(len(phase),13.)]
        sphere = trimesh.creation.icosphere(radius=.10)
        self.assertEqual(front_drape(guide,rail,phase,cam,[sphere],marks),1.)
        self.assertGreater(guide["rail"][0,2],.07)
        self.assertGreater(guide["rail"][-1,2],.075)
        np.testing.assert_allclose(project(guide["rail"],cam,view)[0],guide["trace"][:,:2],atol=.001)

        coat = trimesh.creation.box(extents=(.19,.13,.15))
        coat.apply_translation([0.,-.129,0.])
        front_drape(guide,rail,phase,cam,[sphere],marks,[coat])
        self.assertGreater(guide["hem_offset_px"],2.)
        self.assertGreater(guide["clothing_share"],0.)
        self.assertAlmostEqual(guide["trace"][-1,0],drawn[-1,0])

    def test_scalp_pigment_fades_across_eight_millimetres(self):
        signed = np.array([-.018,-.008,-.004,0.,.004,.008])
        points = np.c_[signed,np.zeros((len(signed),2))]
        paint = pigment_field(points,signed)
        np.testing.assert_allclose(paint["alpha"],[0.,0.,.5,1.,1.])
        self.assertEqual(pigment_opacity(np.array([[0,.02,0.]]),paint)[0],0.)

    def test_page_highlight_and_pure_white_are_distinct_lightness_targets(self):
        white,shoulder = lab([[255,255,255],[244,244,244]])
        self.assertAlmostEqual(white[0],100.,places=4)
        self.assertGreater(white[0]-shoulder[0],3.)
        self.assertLess(np.max(np.abs(shoulder[1:])),.001)

    def test_braid_alternates_the_outside_strand_over_the_middle(self):
        strands = braid_lanes(np.array([0.,.125,.25,.375,.50,.625,.75,.875,1.]),4)
        np.testing.assert_allclose(strands[:,0,0],[-1.,0.,1.])
        pairs = ((0,1),(2,0),(1,2),(0,1))
        for stage,(over,under) in enumerate(pairs):
            where = stage*2+1
            self.assertAlmostEqual(strands[over,where,0],strands[under,where,0])
            self.assertGreater(strands[over,where,1],.95)
            self.assertLess(strands[under,where,1],-.95)

    def test_matching_a_rear_envelope_measures_ten_registered_heights(self):
        cam = camera()
        view = cam["views"]["180"]
        mesh = trimesh.creation.box(extents=[.10,.45,.035])
        mesh.apply_translation([0,.25,-.12])
        mesh.visual.vertex_colors = [210,210,210,255]
        rail = np.array([[0,.47,-.12],[0,.25,-.12],[0,.03,-.12]])
        marks,_=project(rail,cam,view)
        rows = np.linspace(marks[0,1],marks[-1,1],6)
        target = np.interp(rows,marks[:,1],marks[:,0])
        result = match_width(mesh,np.where(mesh.vertices[:,1]>.25,1.,.5),rail,np.linspace(0,1,3),
                             cam,view,np.c_[target,rows,np.full(6,33.)])
        self.assertEqual(len(result["rows"]),10)
        actual = screen_width(mesh,cam,view,np.asarray(result["rows"]))
        self.assertLess(np.median(np.abs(actual-33.)),3.)

    def test_drape_is_closed_against_its_support_and_omitted_in_free_air(self):
        support = trimesh.creation.box(extents=[.3,.7,.10])
        progress = np.linspace(0.,1.,24)
        rail = np.column_stack((.018*progress,.24-.35*progress,np.full(len(progress),.057)))
        width = np.full((len(progress),2),.012)
        color = [np.array([70.,60.,50.]),np.array([135.,120.,105.]),np.full((32,32),.5)]
        rim = np.c_[np.linspace(-.025,.025,25),np.full(25,.24),np.full(25,.0504)]
        result,report = side_sheet(rail,width,rim,[support],*color)
        mesh,weights = result
        self.assertEqual(report["status"],"seated")
        self.assertTrue(mesh.is_volume)
        self.assertLess(mesh.extents[2],.004)
        self.assertEqual(len(mesh.vertices),len(weights))
        omitted,report = side_sheet(rail+[0,0,.18],width,rim,[support],*color)
        self.assertIsNone(omitted)
        self.assertEqual(report["status"],"omitted")

    def test_white_cap_keeps_strand_contrast_with_figure_page_headroom(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        channels = np.linspace(146,254,len(mesh.vertices)).astype(np.uint8)
        mesh.visual.vertex_colors = np.c_[channels,channels,channels,np.full(len(channels),255)]
        tone = page_hair_colour({"cap":mesh})
        values = mesh.visual.vertex_colors[:,0]
        self.assertLess(tone["figure_page_max_bound"],245.)
        self.assertGreater(np.ptp(values),52)

    def test_topknot_is_inferred_from_registered_necks(self):
        yy,xx = np.ogrid[:256,:256]
        crown = ((yy-138)/59)**2+((xx-126)/70)**2<1.
        knot = ((yy-47)/32)**2+((xx-133)/36)**2<1.
        joining = (yy>=70)&(yy<93)&(np.abs(xx-131)<=12)
        outline = crown|knot|joining
        cap,line = infer_topknot({angle:outline for angle in ("000","090","180","270")})
        self.assertEqual(line["locks"]["topknot"]["style"],"ball")
        self.assertTrue(cap["000"][130,126])
        self.assertFalse(cap["000"][50,132])


    def test_measured_rail_uses_side_depth_and_preserves_named_height(self):
        cam = camera()
        points = np.array([[.004,.26,-.12],[.011,.20,-.15],[.021,.10,-.20],[.012,.02,-.24]])
        lines = {}
        for key, view in cam["views"].items():
            xy,_ = project(points,cam,view)
            if key in ("090","270"):
                xy[:,1] += 18.
            line = np.c_[xy,[8.,11.,8.,1.]].tolist()
            lines[key] = line
        measured,known = rail_from_views(cam,read_stations(lines,cam,3),"180")
        np.testing.assert_allclose(measured,points,atol=.0008)
        self.assertTrue(known.all())
        hidden = {key:list(path) for key,path in lines.items()}
        hidden["090"][-1] = hidden["270"][-1] = None
        interpolated, known = rail_from_views(cam,read_stations(hidden,cam,3),"180")
        self.assertFalse(known[-1])
        self.assertTrue(np.isfinite(interpolated[-1]).all())
        with self.assertRaisesRegex(ValueError,"separated in yaw"):
            rail_from_views(cam,read_stations({k:lines[k] for k in ("000","180")},cam,3))

    def test_hanging_rail_keeps_the_priority_profiles_lateral_trace(self):
        cam = camera()
        points = np.array([[.004,.26,-.12],[.011,.20,-.15],[.021,.10,-.20],[.012,.02,-.24]])
        lines = {}
        for angle,view in cam["views"].items():
            xy,_ = project(points,cam,view)
            if angle == "270":
                xy[:,0] += 32.
            lines[angle] = np.c_[xy,[4.,10.,7.,1.]].tolist()
        measured,_ = rail_from_views(cam,read_stations(lines,cam,3),"090",profile_view="090")
        actual,_ = project(measured,cam,cam["views"]["090"])
        np.testing.assert_allclose(actual,np.array(lines["090"])[:,:2],atol=.15)

    def test_a_distant_open_patch_does_not_push_hair_off_the_back(self):
        patch = trimesh.Trimesh([[0,.29,.1],[.14,.29,.1],[.07,.0,.1]],[[0,2,1]],process=False)
        points = np.array([[.07,.26,-.08],[.07,.20,-.09],[.07,.10,-.13],[.07,.02,-.14]])
        rail, adjustment = drape_clearance([patch],points,np.full((4,2),.009),
                                           np.linspace(0.,1.,4),[0.,0.,-1.])
        np.testing.assert_array_equal(rail,points)
        self.assertEqual(adjustment,0.)

    def test_cap_and_tapered_lock_have_separate_closed_surfaces(self):
        cam = camera()
        base=trimesh.creation.icosphere(subdivisions=3,radius=.09)
        base.apply_translation([0,.25,0])
        masks = {}
        stations=np.array([[0,.276,-.090],[0,.24,-.105],[.007,.18,-.125],[.009,.12,-.14]])
        lines={}
        accepted=base.triangles_center[:,1]>.215
        for angle,view in cam["views"].items():
            uv,z=project(base.vertices,cam,view)
            _,indices=_raster(uv,z,base.faces,*cam["image_size"])
            masks[angle]=(indices>=0)&accepted[indices]
            at,_=project(stations,cam,view)
            lines[angle]=np.c_[at,[4,10,7,1]].tolist()
        with tempfile.TemporaryDirectory() as tmp:
            swatch=Path(tmp)/"hair.png"
            Image.fromarray(np.tile(np.arange(20,160,dtype=np.uint8),(80,1))).save(swatch)
            paint = {}
            for angle, mask in masks.items():
                rgba = np.zeros((*mask.shape,4),np.uint8)
                rgba[:,:,:3] = np.tile(np.arange(256,dtype=np.uint8), (256,1))[:,:,None]
                rgba[:,:,3] = 255*mask
                paint[angle] = Path(tmp)/f"cap_{angle}.png"
                Image.fromarray(rgba).save(paint[angle])
            parts, binding, report=fit_long_hair(base,[],cam,masks,{"combing":"tie","locks":{"fall":{"views":lines}}},
                                                swatch,swatch,[[0,.23,0],[0,.16,0],[0,.07,0]],cap_pictures=paint)
        self.assertEqual(set(parts),{"cap","fall","fall gather","fall tie"})
        self.assertTrue(all(mesh.is_volume for mesh in parts.values()))
        np.testing.assert_allclose(binding["cap"][:,0],1.)
        np.testing.assert_allclose(binding["fall"].sum(1),1.)
        self.assertGreater(binding["fall"][:,2].max(),.1)
        self.assertGreater(report["locks"]["fall"]["length_mm"],120.)
        self.assertEqual(report["locks"]["fall"]["strands"],63)
        self.assertEqual(report["locks"]["fall"]["strand_layers"],3)
        self.assertGreater(report["cap"]["projected_cap_colour_share"],.2)
        self.assertEqual(report["cap"]["rim_taper_mm"],12.)
        self.assertLess(report["cap"]["rim_outer_offset_max_mm"],1.)
        sections = report["cap"]["crown_complete_sections"]
        self.assertGreater(sections["tested"],10)
        self.assertEqual(sections["nonconvex"],0)
        self.assertEqual(report["cap"]["crown_thickness_outside_limits_share"],0.)

    def test_parted_cap_does_not_need_a_lock_or_lock_swatch(self):
        cam = camera()
        body = trimesh.creation.icosphere(subdivisions=2,radius=.095)
        body.apply_translation([0,.25,0])
        masks = {}
        for angle,view in cam["views"].items():
            uv,z=project(body.vertices,cam,view)
            _,indices=_raster(uv,z,body.faces,*cam["image_size"])
            selected=body.triangles_center[:,1]>.235
            masks[angle]=(indices>=0)&selected[indices]
        targets = np.array([[0,.278,.085],[0,.301,.073],[0,.333,.044]])
        path,_ = project(targets,cam,cam["views"]["000"])
        options = {"combing":"part","part":{"000":path.tolist()},"locks":{}}
        with tempfile.TemporaryDirectory() as tmp:
            swatch=Path(tmp)/"cap.png"
            Image.new("RGB",(32,46),(64,47,30)).save(swatch)
            parts, binding, report=fit_long_hair(body,[],cam,masks,options,swatch,None,[[0,.23,0],[0,.16,0],[0,.07,0]])
        self.assertEqual(set(parts),{"cap"})
        self.assertFalse(report["locks"])
        self.assertTrue(parts["cap"].is_volume)

    def test_compact_lock_stays_on_the_head(self):
        p=np.array([[0,.28,-.12],[0,.13,-.18]])
        joints=[[0,.29,0],[0,.18,0],[0,.08,0]]
        np.testing.assert_equal(bone_weights(p,[0.,1.],joints,True),[[1,0,0],[1,0,0]])
        np.testing.assert_allclose(bone_weights(p,np.array([0.,1.]),joints,False,True),[[1,0,0],[0,0,1]])
