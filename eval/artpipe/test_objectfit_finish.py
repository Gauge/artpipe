"""Regression checks for surface contact and one atlas gain across views."""
import json
from pathlib import Path
import tempfile
import sys
import unittest

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.character import staged
from capabilities.objectfit.mount import GAP, seat
from rigging import write_glb
from capabilities.objectfit.tone import tune


class FinishRulesTest(unittest.TestCase):
    def test_shell_audit_welds_texture_charts_but_keeps_the_export(self):
        from capabilities.objectfit.run import shell_check
        box = trimesh.creation.box()
        points = box.triangles.reshape(-1,3)
        uv = np.arange(len(points)*2).reshape(-1,2)/float(len(points)*2)
        mesh = trimesh.Trimesh(points,np.arange(len(points)).reshape(-1,3),process=False,
                               visual=trimesh.visual.TextureVisuals(uv=uv))
        self.assertFalse(mesh.is_watertight)
        report = shell_check(mesh)
        self.assertTrue(report["passes"])
        self.assertEqual(report["welded_vertices"],8)
        self.assertEqual(len(mesh.vertices),len(points))
        np.testing.assert_array_equal(mesh.visual.uv,uv)
        mesh.update_faces(np.arange(len(mesh.faces)-1))
        self.assertFalse(shell_check(mesh)["passes"])
        self.assertTrue(shell_check(mesh,needs_closed=False)["passes"])

    def test_hip_correction_uses_drawn_slope_with_a_ten_degree_limit(self):
        from capabilities.objectfit.mount import observed_roll
        view = dict(turn=0,tilt_down_degrees=0,focal_pixels=400,axis_column=64,middle_row=64)
        camera = dict(height_m=0.,distance_m=2.,views={"000":view})
        for slope,expect in [(1,-10),(-1,10),(0,0),(.1,-5.7106)]:
            q = [[0,0],[10,10*slope],[10,10+10*slope],[0,10]]
            ref = dict(views=[0],corners={"0":q})
            roll = observed_roll(ref,camera,np.zeros(3),np.array([1.,0.,0.]))
            self.assertAlmostEqual(np.degrees(roll),expect,places=3)

    def test_plate_keeps_enamel_and_raises_only_the_face(self):
        from capabilities.objectfit.mount import relief_plate
        with tempfile.TemporaryDirectory() as folder:
            sheet = Path(folder)/"view.png"
            mask = Path(folder)/"material.png"
            Image.new("RGB",(32,32),(186,181,180)).save(sheet)
            Image.new("L",(32,32),255).save(mask)
            item = dict(sheet_pictures={"000":sheet},material_marks={"metal_000":mask})
            plate = trimesh.creation.box((.07,.05,.006))
            before = plate.vertices.copy()
            rgba = np.tile([120,130,138,255],(len(before),1))
            rgba[0] = [120,46,45,255]
            plate.visual.vertex_colors = rgba
            info = relief_plate(plate,item)
            self.assertAlmostEqual(info["peak_mm"],2.5)
            self.assertEqual(np.ptp(plate.visual.vertex_colors[1,:3]),0)
            self.assertGreater(int(plate.visual.vertex_colors[0,0])-int(plate.visual.vertex_colors[0,1]),45)
            self.assertAlmostEqual(plate.bounds[0,2],-.003)
            self.assertAlmostEqual(plate.bounds[1,2],.0055)

    def test_mount_uses_outer_visible_surface_and_keeps_gap(self):
        slab = trimesh.creation.box((.6,.6,.1))
        front = slab.copy()
        front.apply_translation([0,0,.2])
        pendant = trimesh.creation.box((.06,.06,.02))
        pendant.apply_translation([0,0,.45])
        view = {"turn":0,"tilt_down_degrees":0,"focal_pixels":400,"axis_column":64,"middle_row":64}
        camera = {"height_m":0.,"distance_m":2.,"views":{"000":view}}
        pixels=np.zeros((128,128),bool)
        pixels[60:68,60:68] = True
        fitted, diagnosis = seat(pendant,{"body":slab,"outer":front},camera,{"masks":{"000":pixels}})
        self.assertEqual(diagnosis["support"],"outer")
        self.assertAlmostEqual(fitted.bounds[0,2], front.bounds[1,2]+GAP,delta=2.e-6)
        np.testing.assert_allclose(np.sort(fitted.edges_unique_length),np.sort(pendant.edges_unique_length))

    def test_band_mount_rolls_rigidly_with_its_carrier(self):
        support = trimesh.creation.box((.6,.6,.1))
        item = trimesh.creation.box((.08,.055,.02))
        view = dict(turn=0,tilt_down_degrees=0,focal_pixels=400,axis_column=64,middle_row=64)
        camera = dict(height_m=0.,distance_m=2.,views={"000":view})
        x = np.linspace(-.1,.1,41)
        path = np.column_stack((x,-.25*x,x*0+.05))
        pixels = np.zeros((128,128),bool)
        pixels[58:70,56:72] = True
        for rail in (path,path[::-1]):
            fitted, report = seat(item,{"band":support},camera,{"masks":{"000":pixels}},rails=[rail])
            self.assertAlmostEqual(report["roll_degrees"],-14.04,delta=.02)
            np.testing.assert_allclose(np.sort(fitted.edges_unique_length),np.sort(item.edges_unique_length))

    def test_thin_belt_attachment_respects_both_visible_widths(self):
        support = trimesh.creation.box((.6,.6,.1))
        item = trimesh.creation.box((.08,.055,.01))
        view = dict(turn=0, tilt_down_degrees=0, focal_pixels=400, axis_column=64, middle_row=64)
        camera = dict(height_m=0., distance_m=2., views={"000":view, "270":dict(view,turn=270)})
        x = np.linspace(-.1,.1,41)
        path = np.column_stack((x,-.25*x,x*0+.05))
        pixels = np.zeros((128,128),bool)
        pixels[58:70,58:70] = True
        side = np.roll(pixels,10,axis=1)
        _, report = seat(item,{"band":support},camera,{"masks":{"000":pixels,"270":side}},rails=[path])
        self.assertAlmostEqual(abs(report["normal"][0]),report["normal"][2])
        side[:65] = False
        _, report = seat(item,{"band":support},camera,{"masks":{"000":pixels,"270":side}},rails=[path])
        self.assertEqual(report["size_gain"],1.)
        self.assertLess(abs(report["normal"][0]),.01)

    def test_off_centre_mount_turns_to_cylinder_without_scaling(self):
        support=trimesh.creation.cylinder(radius=.30,height=.6,sections=96)
        support.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
        fitting=trimesh.creation.box((.06,.08,.018))
        fitting.apply_translation([.12,0,.45])
        view={"turn":0,"tilt_down_degrees":0,"focal_pixels":380,"axis_column":64,"middle_row":64}
        camera={"height_m":0.,"distance_m":1.8,"views":{"000":view}}
        pixels=np.zeros((128,128),bool)
        pixels[57:71,95:108]=True
        result, report=seat(fitting,{"cylinder":support},camera,{"masks":{"000":pixels}})
        normal=np.asarray(report["normal"])
        self.assertGreater(normal[0],.30)
        self.assertGreater(report["normal_samples"],4)
        self.assertAlmostEqual(np.ptp(result.vertices@normal),.018)
        np.testing.assert_allclose(np.sort(result.edges_unique_length),np.sort(fitting.edges_unique_length))

    def test_each_view_contributes_once_to_tone(self):
        image=np.full((8,8,3),100,np.uint8)
        samples=np.arange(8).repeat(4)
        def row(level):
            return {"x":samples,"y":samples,"drawn":np.full((len(samples),3),level,np.uint8)}
        views={"000":row(34),"090":row(150),"180":row(151),"270":row(149)}
        corrected, report = tune({1:image},{1:{"cloth":views}},{1:"cloth"})
        result = report["cloth"]["cloth"]
        self.assertEqual(result["drawing_agreement"],list(views))
        self.assertEqual(result["reference_priority"],"equal views")
        self.assertGreater(float(corrected[1][0,0,0]), 100.)
        self.assertLess(float(corrected[1][0,0,0]), 150.)
        self.assertEqual(result["views"]["000"]["after_rgb"],result["views"]["090"]["after_rgb"])

    def test_scoring_keeps_pixels_removed_from_calibration(self):
        image=np.full((64,2,3),145,np.uint8)
        image[:,1]=(146,84,40)
        def row(x,y,color):
            return {"x":x,"y":y,"drawn":np.tile(color,(len(x),1))}
        yy=np.arange(64)
        # Half of the registered silver zone overlaps the coloured zone.
        zones={"silver":{"000":row(np.r_[np.zeros(32,int),np.ones(32,int)],yy,[90,90,90])},
               "brown":{"000":row(np.ones(64,int),yy,[94,52,30])}}
        _,report=tune({1:image},{1:zones},{1:"fitting"})
        score=report["fitting"]["silver"]["views"]["000"]
        self.assertEqual(score["pixels"],64)
        self.assertEqual(score["calibration_pixels"],32)
        self.assertEqual(score["dropped_share"],.5)
        self.assertGreater(abs(score["after_error_L"]),abs(score["calibration_after_error_L"]))

    def test_older_close_hair_falls_back_and_explicit_fit_rejects_it(self):
        def skinned(path,delta):
            matrix=np.eye(4,dtype="<f4")
            matrix[0,3]=delta
            doc={"asset":{"version":"2.0"},"nodes":[{"name":"head"},{"name":"mesh","mesh":0,"skin":0}],
                 "skins":[{"joints":[0],"inverseBindMatrices":0}],
                 "accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"MAT4"}],
                 "buffers":[{"byteLength":64}],"bufferViews":[{"buffer":0,"byteLength":64}]}
            write_glb(path,doc,matrix.tobytes())
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for p in ("1-sheet","2-layers/hair","5-rig","6-objects/hair","out"):
                (root/p).mkdir(parents=True)
            camera={"picture_size":[16,16],"views":{f"{a:03}":{"turn":a} for a in (0,90,180,270)}}
            (root/"1-sheet/camera.json").write_text(json.dumps(camera))
            for angle in camera["views"]:
                Image.new("L",(16,16),255).save(root/f"2-layers/hair/outline_{angle}.png")
            rig=root/"5-rig/rig.glb"
            hair=root/"6-objects/hair/object.glb"
            skinned(rig,0.)
            skinned(hair,.01)
            row={"kind":"hair","form":"close","id":"hair"}
            inventory=root/"2-layers/step.json"
            inventory.write_text(json.dumps({"layers":[row]}))
            _,_,items,_=staged(inventory,root/"out")
            self.assertNotIn("prefit",items[0])
            self.assertIn("inverse bind matrices",items[0]["prefit_rejected"])
            row["fitted"]=True
            inventory.write_text(json.dumps({"layers":[row]}))
            with self.assertRaisesRegex(ValueError,"inverse bind matrices"):
                staged(inventory,root/"out")
            skinned(hair,0.)
            _,_,items,_=staged(inventory,root/"out")
            self.assertEqual(items[0]["prefit"],hair)
