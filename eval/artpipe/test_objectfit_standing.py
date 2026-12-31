"""The standing clip turns the leg chain without rotating the bind pose."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.standing import add_standing
from finer_skin import File


class StanceTests(unittest.TestCase):
    def test_pressed_band_is_not_seated_twice(self):
        from capabilities.objectfit.waist_seat import waist_bands
        job = dict(trunk_bands=["belt","tail"],bands={"belt":True,"tail":False})
        self.assertEqual(waist_bands(job),["belt"])
        job["reseated"] = ["belt"]
        self.assertEqual(waist_bands(job),[])

    def test_waist_flares_below_band_without_moving_front(self):
        from capabilities.objectfit.waist_seat import seat

        def rings(heights, radius):
            y,a = np.meshgrid(heights,np.arange(72)*np.pi/36)
            r = radius(y)
            return np.column_stack(((r*np.sin(a)).ravel(),y.ravel(),(r*np.cos(a)).ravel()))

        def flare(y):
            return .15+.034*np.clip((.03-y)/.05,0,1)

        cloth = rings(np.arange(-.18,.11,.003),flare)
        belt = rings(np.linspace(-.025,.025,17),lambda y:flare(y)+.004)
        result,strip,_,report = seat(cloth,belt)
        np.testing.assert_allclose(strip[belt[:,2]>0],belt[belt[:,2]>0])
        self.assertGreater(result[:,2].min(),-.19)
        self.assertGreater(strip[:,2].min(),-.16)
        self.assertEqual(len(report["after_mm"]),72)
        self.assertLessEqual(max(report["after_mm"]),6)
        self.assertLess(report["final_below_mm"][36],report["below_mm"][36])

    def test_finished_stack_needs_checkpoint_and_last_preview(self):
        from tempfile import TemporaryDirectory
        from capabilities.dress_stack.run import resumable

        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache/"stack/proof").mkdir(parents=True)
            for path in ("assembly.json","stack/fitted.glb","stack/fit.json","stack/done"):
                (cache/path).touch()
            self.assertFalse(resumable(cache))
            (cache/"stack/proof/turn_315.png").touch()
            self.assertTrue(resumable(cache))

    def test_straight_drawing_keeps_zero_rotation(self):
        from capabilities.objectfit.standing import toe_out
        from capabilities.garmentextract.projection import project
        from capabilities.retexture.raster import fill

        views = {str(n).zfill(3):dict(turn=n,tilt_down_degrees=0,axis_column=60,focal_pixels=300)
                 for n in (0,180)}
        camera = dict(height_m=.1,distance_m=2.,middle_row=40,views=views)
        boots, joints = {}, {}
        for name,x in (("left",.15),("right",-.15)):
            joints[name+"Foot"] = np.array([x,.08,0.])
            joints[name+"LowerLeg"] = np.array([x,.5,0.])
            joints[name+"UpperLeg"] = np.array([x,.9,0.])
            points = np.array([[x-.05,0,.2],[x+.05,0,.2],[x,.15,0]])
            boots[name] = points,np.array([[0,1,2]])
        masks = {}
        for name,view in views.items():
            mask = np.zeros((90,120),bool)
            for points,faces in boots.values():
                uv,z = project(points,camera,view)
                mask |= fill(uv[faces],(120,90),-z[faces])[0]>=0
            masks[name] = mask
        self.assertEqual(toe_out(boots,joints,camera,masks)["degrees"],0)

    def test_hip_rotation_in_world_space(self):
        parent = Rotation.from_euler("x",90,degrees=True)
        nodes = [dict(children=[1,2],rotation=parent.as_quat().tolist()),
                 dict(name="leftUpperLeg"),dict(name="rightUpperLeg")]
        rig = File.__new__(File)
        rig.doc = dict(nodes=deepcopy(nodes),animations=[dict(name="check")],accessors=[],bufferViews=[])
        rig.parts = []
        add_standing(rig,21)
        self.assertEqual(rig.doc["nodes"],nodes)
        self.assertEqual(rig.doc["animations"][0],dict(name="check"))
        clip = rig.doc["animations"][1]
        self.assertEqual(clip["name"],"standing")
        for n,angle in enumerate((21,-21)):
            q = rig.read(clip["samplers"][n]["output"])
            np.testing.assert_array_equal(q[0],q[1])
            actual = parent*Rotation.from_quat(q[0])*parent.inv()
            np.testing.assert_allclose(actual.as_rotvec(degrees=True),[0,angle,0],atol=1e-5)
        with self.assertRaisesRegex(ValueError,"already"):
            add_standing(rig,21)

    def test_hanging_surface_has_standing_weights_only(self):
        from capabilities.objectfit.standing_cloth import KEY
        rig = File.__new__(File)
        rig.parts = []
        nodes = [dict(name="leftUpperLeg"),dict(name="rightUpperLeg"),dict(name="skirt",mesh=0)]
        mesh = dict(weights=[.25,0.],extras=dict(targetNames=["tuck",KEY]))
        rig.doc = dict(nodes=nodes,meshes=[mesh],accessors=[],bufferViews=[])
        add_standing(rig,18)
        clip = rig.doc["animations"][0]
        self.assertEqual(clip["channels"][-1]["target"],{"node":2,"path":"weights"})
        np.testing.assert_array_equal(rig.read(clip["samplers"][-1]["output"]).ravel(),[.25,1.,.25,1.])
        self.assertEqual(mesh["weights"],[.25,0.])

    def test_only_owner_grey_counts_and_band_slots_share_a_limit(self):
        from tempfile import TemporaryDirectory
        import json
        from PIL import Image
        from capabilities.objectfit.visible_change import compare

        with TemporaryDirectory() as tmp:
            old, new = Path(tmp)/"old",Path(tmp)/"new"
            for folder,loss in ((old,0),(new,4)):
                (folder/"owners").mkdir(parents=True)
                image = Image.new("RGB",(10,10),(144,145,147))
                image.save(folder/"turn_000.png")
                labels = np.ones(100,dtype=np.uint8)
                labels[:loss] = 3
                labels[50:] = 2
                Image.fromarray(labels.reshape(10,10)).save(folder/"owners/turn_000.png")
                names = ["background","band.leather.0","band.metal.1","skin"]
                (folder/"owners/turn_000.json").write_text(json.dumps(names))
            mask = old/"_work/00-dressed/labels/000/band.png"
            mask.parent.mkdir(parents=True)
            Image.new("L",(10,10),0).save(mask)
            self.assertEqual(len(compare(new,old,old)["faults"]),1)
            Image.new("L",(10,10),255).save(mask)
            faults = compare(new,old,old)["faults"]
            path = old/"owners/turn_000.png"
            with Image.open(path) as original:
                tiny = original.copy()
            tiny.putpixel((0,0),0)
            tiny.save(path)
            self.assertEqual(len(compare(new,old,old)["faults"]),1)
            self.assertEqual([f["piece"] for f in faults],["skin","band"])
            self.assertEqual(faults[0]["grey"],4)
            self.assertEqual(faults[1]["loss_percent"],4.)

    def test_hem_uses_the_panel_width_above_a_curved_bottom(self):
        from capabilities.objectfit.visible_change import hem_width

        panel = np.zeros((120,150),bool)
        panel[5:110,25:125] = True
        panel[105:110,:50] = False
        panel[40:60,5:145] = True
        self.assertEqual(hem_width(panel),100)
        self.assertIsNone(hem_width(np.zeros_like(panel)))

    def test_trousers_follow_the_hips_until_clear_of_the_hem(self):
        from capabilities.objectfit.standing_cloth import hip_share
        np.testing.assert_allclose(hip_share(np.array([.60,.715,.80,.85]),.80),[0.,.5,1.,1.])
