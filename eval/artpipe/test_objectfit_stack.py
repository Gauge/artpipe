"""Keep pose-stable cuts reversible within the exported scene."""
import unittest
from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.stack import (COVERED_MATERIAL, Surfaces, full_scenes,
                                          audit_colour, hand_boundary, lightness)
from capabilities.objectfit.regions import JointRegion, anatomical_joints, joint_region
from capabilities.objectfit.tuck import SHAFT_TUCK, shaft_hem, shaft_tuck


from capabilities.objectfit.stack_visibility import in_tuck_span, lower_layer_exposure, tuck_span

class StackTests(unittest.TestCase):
    def test_plate_inset_reserves_thirty_millimetres_at_one_pixel_per_mm(self):
        from capabilities.objectfit.plate_cut import PLATE_MARGIN, inset_outline

        shape = np.zeros((100,100),bool)
        shape[5:95,5:95] = True
        inner = inset_outline(shape,1000.*PLATE_MARGIN)
        self.assertTrue(inner[35,35])
        self.assertFalse(inner[34,35])
        self.assertFalse(inner[35,65])
        self.assertEqual(int(inner.sum()),900)

    def test_sewn_armhole_blends_a_jump_but_leaves_waist_untouched(self):
        from capabilities.objectfit.armhole import blend
        x = np.arange(-.15,.151,.003)
        points = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
        weights = np.stack((x<0, x>=0),axis=1).astype(float)
        result = weights.copy()
        for i,row in blend(points,weights,[1],4):
            result[i] = row
        np.testing.assert_allclose(result.sum(axis=1), 1)
        np.testing.assert_array_equal(result[[0,-1]], weights[[0,-1]])
        self.assertLess(abs(np.diff(result[:,1])).max(),.12)
        self.assertGreater(np.count_nonzero((result[:,1]>.02)&(result[:,1]<.98)),20)
        self.assertFalse(list(blend(points,weights,[],4)))

    def test_open_neck_does_not_count_the_mouth_against_the_back_wall(self):
        data = dict(piece_names=np.array(["skin","collar"]), piece_ids=np.array([1,1]),
                    faces=np.arange(6).reshape(2,3))
        xy = np.array([[2,2],[9,2],[2,9],[12,2],[19,2],[12,9]],float)
        depth = np.array([.6]*3+[.5]*3)
        owners = np.ones((22,22),int)
        owners[4,14] = 0
        report = {}
        for pose in ("rest","raised"):
            lower_layer_exposure(report,pose,"000",data,xy,owners,{"collar":{"body":"neck"}},depth=depth)
            owners[4,4] = 0
        self.assertEqual(report["poses"]["rest"]["body / collar"]["000"]["pixels"],0)
        self.assertEqual(report["poses"]["raised"]["body / collar"]["000"]["pixels"],1)

    def test_rig_joint_regions_use_whole_words_and_parentage(self):
        cases = {
            "leftLowerArm": JointRegion("arm",1,"forearm"),
            "rightLowerArmTwist": JointRegion("arm",2,"forearm"),
            "leftEar": JointRegion("head",1),
            "leftShoulder": JointRegion("trunk",1,"collar"),
            "rightUpperLegTwist": JointRegion("leg",2,"thigh"),
            "leftToes": JointRegion("foot",1,"toe"),
            "leftIndexProximal": JointRegion("hand",1,"index_proximal"),
            "mixamorig:LeftForeArm": JointRegion("arm",1,"forearm"),
            "mixamorig2:RightHandIndex1": JointRegion("hand",2,"index"),
            "mixamorig:RightUpLeg": JointRegion("leg",2,"thigh"),
            "J_Bip_L_LowerArm": JointRegion("arm",1,"forearm"),
            "J_Bip_R_Foot": JointRegion("foot",2,"ankle"),
            "forearm_l": JointRegion("arm",1,"forearm"),
            "upperarm_r": JointRegion("arm",2,"upper_arm"),
        }
        for name,expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(joint_region(name),expected)
        parents = {"helper":"twist_02","twist_02":"J_Bip_L_LowerArm","J_Bip_L_LowerArm":"chest"}
        self.assertEqual(joint_region("helper",parents),JointRegion("arm",1,"forearm"))
        self.assertEqual(anatomical_joints({"J_Bip_R_Foot":1,"mixamorig:LeftForeArm":2,
                                            "mixamorig:Hips":3})["leftLowerArm"],2)

    def test_tuck_span_uses_distinct_entry_and_exit_margins(self):
        points = np.array([[.2,0.,.2],[.3,-.1,.2],[.3,.1,.2],[.3,0.,.04]])
        cuff = tuck_span(points,np.arange(3),[0.,1.,0.],"wrist")
        np.testing.assert_array_equal(cuff[0],[0.,0.,1.])
        self.assertEqual(cuff[3],(1,6))
        height = np.array([.02,.047,.049,.174,.176,.22])
        np.testing.assert_array_equal(in_tuck_span(height,cuff),[0,0,1,1,0,0])
        shaft = tuck_span(points,np.arange(3),[0.,1.,0.],"shaft")
        np.testing.assert_array_equal(in_tuck_span(height,shaft),[1,1,1,1,0,0])

    def test_cuff_exposure_uses_the_rest_point_even_when_pose_crosses_the_outline(self):
        cuff = np.array([[.12,0.,.04],[.36,0.,.04],[.36,0.,.30],[.12,0.,.30]])
        cuff_faces = np.array([[0,1,2],[0,2,3]])
        sleeve = np.array([[.20,.1,.31],[.28,.1,.31],[.24,.1,.36],
                          [.20,.1,.12],[.28,.1,.12],[.24,.1,.17]])
        sleeve_faces = np.array([[0,1,2],[3,4,5]])
        polygons = np.arange(2)
        rest = {"cuff":(cuff,cuff_faces,polygons),"sleeve":(sleeve,sleeve_faces,polygons)}
        # The upper sleeve overlaps the cuff in pose but was outside its
        # reserve at rest. Only the second triangle actually came untucked.
        moved = sleeve.copy()
        moved[:3] += [0.,-.2,-.20]
        moved[3:] += [0.,-.2,0.]
        pose = {**rest,"sleeve":(moved,sleeve_faces,polygons)}
        camera = {"image_size":[128,128],"distance_m":2.,"height_m":.18,"views":{
            "000":{"turn":0.,"tilt_down_degrees":0.,"axis_column":48.,"middle_row":64.,"focal_pixels":300.}}}
        rules = {"cuff":{"sleeve":"wrist"}}
        from capabilities.garmentextract.projection import project
        from capabilities.retexture.raster import fill
        def proof(count):
            axis,lo,hi,parts = tuck_span(cuff,np.array([2,3,3]),(0.,1.,0.),"wrist")
            faces = np.vstack([cuff_faces, sleeve_faces[:count]+4])
            data = dict(rest_points=np.vstack([cuff,sleeve]),rest_labels=np.ones(10),
                        span_cuff=np.r_[axis,lo,hi,parts],rim_cuff=np.zeros(2,bool),
                        piece_names=np.array(["background","cuff","sleeve"]),
                        faces=faces,piece_ids=np.array([1,1]+[2]*count))
            report = {}
            for name,meshes in (("rest",rest),("squat",pose)):
                vertices = np.vstack([cuff,meshes["sleeve"][0]])[:,[0,2,1]]*[1,1,-1]
                xy,z = project(vertices,camera,camera["views"]["000"])
                ids,bary,_,_ = fill(xy[faces],camera["image_size"],-z[faces])
                owners = np.where(ids>=0,data["piece_ids"][ids],0)
                lower_layer_exposure(report,name,"000",data,xy,owners,rules,ids,bary,z)
            return report
        clean = proof(1)
        self.assertTrue(clean["passes"])
        self.assertEqual(clean["poses"]["squat"]["sleeve / cuff"]["000"]["pixels"],0)
        exposed = proof(2)
        self.assertFalse(exposed["passes"])
        self.assertEqual(exposed["poses"]["rest"]["sleeve / cuff"]["000"]["pixels"],0)
        self.assertGreater(exposed["poses"]["squat"]["sleeve / cuff"]["000"]["pixels"],0)

    def test_rest_exposure_uses_visible_pixels_of_each_declared_lower_layer(self):
        faces = np.array([[0,1,2]])
        xy = np.array([[2,2],[23,2],[12,23]])
        data = dict(piece_names=np.array(["background","coat","shirt"]), faces=faces,
                    piece_ids=np.array([1]), hem_faces=np.array([True]))
        rules = {"coat":{"shirt":"hem"}}
        result = {}
        for pose, owner in (("rest",2), ("walk",1)):
            lower_layer_exposure(result,pose,"000",data,xy,np.full((24,24),owner),rules)
        lower_layer_exposure(result,"rest","090",data,xy+30,np.zeros((24,24)),rules)
        self.assertIsNone(result["poses"]["rest"]["shirt / coat"]["090"]["passes"])
        self.assertFalse(result["passes"])
        self.assertGreater(result["poses"]["rest"]["shirt / coat"]["000"]["percent"],.3)
        self.assertEqual(result["poses"]["walk"]["shirt / coat"]["000"]["pixels"],0)

    def test_closed_belt_can_reject_arm_facets(self):
        trunk = trimesh.creation.box((.3,.6,.2))
        arm = trimesh.creation.box((.08,.4,.08))
        arm.apply_translation([.27,0,0])
        base = trimesh.util.concatenate((trunk,arm))
        weights = np.repeat(np.eye(2),[len(trunk.vertices),len(arm.vertices)],axis=0)
        supports = Surfaces((base, weights, ["hips","leftUpperArm"]))
        cropped = supports.selected(base,{0})
        np.testing.assert_allclose(cropped.bounds,trunk.bounds)
        self.assertEqual(len(cropped.faces),len(trunk.faces))
        self.assertTrue(supports.supports_region(trunk,0))
        self.assertFalse(supports.supports_region(arm,0))
        self.assertEqual(lightness([0,0,0]),0.)
        self.assertAlmostEqual(lightness([255,255,255]),100.)

    def test_hand_shell_ends_at_its_wrist(self):
        points = np.array([[.4,0,0],[.33,0,0],[-.4,0,0],[0,0,0]])
        class Labelled:
            labels = np.array([6,1,7,0])
            class near:
                @staticmethod
                def query(points):
                    return None,np.arange(len(points))
        joints = {"leftHand":np.array([.35,0,0]),"leftLowerArm":np.array([.2,0,0]),
                  "rightHand":np.array([-.35,0,0]),"rightLowerArm":np.array([-.2,0,0])}
        np.testing.assert_array_equal(hand_boundary(points,joints,Labelled())>0,[1,0,1,0])

    def test_lightness_check_preserves_a_dark_colour_and_corrects_a_light_one(self):
        piece = trimesh.creation.box()
        piece.visual.vertex_colors = [230,210,200,255]
        audit = audit_colour(piece,18,correct=True)
        self.assertEqual(audit["status"],"pass")
        self.assertGreater(audit["before_L"],70)
        self.assertAlmostEqual(audit["fitted_L"],18,delta=1.)
        self.assertTrue(np.all(piece.visual.vertex_colors[:,3]==255))

    def test_dressed_mesh_drops_covered_faces_and_full_scene_keeps_weights(self):
        doc = {
            "scene":0, "scenes":[{"nodes":[0]}],
            "nodes":[{"name":"root","children":[1]},
                     {"name":"trousers","mesh":0,"skin":0}],
            "skins":[{"joints":[0],"inverseBindMatrices":4}],
            "materials":[{"name":"Cloth"},{"name":COVERED_MATERIAL+"Cloth"}],
            "meshes":[{"name":"trousers","primitives":[{"indices":1,"material":0},{"indices":2,"material":1}]}],
            "animations":[{"channels":[{"sampler":0,"target":{"node":1,"path":"weights"}}]}],
        }
        full_scenes(doc)
        self.assertEqual(doc["scene"],0)
        self.assertEqual(len(doc["meshes"][0]["primitives"]),1)
        self.assertEqual(doc["scenes"][1]["nodes"],[2])
        self.assertEqual(doc["nodes"][2]["children"],[3])
        self.assertEqual(doc["nodes"][3]["name"],"Full trousers")
        self.assertEqual(doc["meshes"][0]["name"],"trousers")
        self.assertEqual(doc["meshes"][doc["nodes"][3]["mesh"]]["name"],"Full trousers")
        self.assertEqual(len(doc["meshes"][doc["nodes"][3]["mesh"]]["primitives"]),2)
        self.assertEqual(doc["skins"][1]["joints"],[2])
        self.assertEqual(doc["skins"][1]["inverseBindMatrices"],4)
        self.assertEqual(doc["animations"][0]["channels"][1]["target"]["node"],3)

    def test_shaft_tuck_insets_only_the_worn_seam(self):
        points = np.array([[.23,.38,0.], [.23,.54,0.], [-.23,.38,0.]])
        profile = {"side":"left","centre":[.17,0.],"rim":.4,"levels":[.35,.398],
                   "radius":np.full((2,8),.04)}
        dressed = shaft_tuck(points,[profile])
        np.testing.assert_allclose(dressed[0],[.207,.38,0.])
        np.testing.assert_array_equal(dressed[1:],points[1:])

    def test_cuff_seat_follows_its_axis_and_blends_above_the_rim(self):
        points = np.array([[.23,0.,.88],[.23,0.,.90],[.23,0.,.915],[-.23,0.,.88]])
        profile = {"side":"left","centre":[.17,0.],"axis":[0.,0.,1.],
                   "frame":[[1.,0.],[0.,1.],[0.,0.]],"rim":.9,
                   "levels":[.85,.896],"radius":np.full((2,8),.04)}
        dressed = shaft_tuck(points,[profile])
        np.testing.assert_allclose(dressed[:2,0],[.207,.207])
        np.testing.assert_allclose(dressed[:,1:],points[:,1:])
        np.testing.assert_allclose(dressed[2:],points[2:])

    def test_cuff_fills_the_opening_without_pulling_in_the_exposed_sleeve(self):
        points = np.array([[.22,.40,0.],[.27,.4075,0.],[.27,.416,0.]])
        profile = {"side":"left","centre":[.20,0.],"rim":.4,"levels":[.35,.399],
                   "radius":np.full((2,8),.04),"mode":"wrist"}
        adjusted = shaft_tuck(points,[profile],labels=np.ones(3,int))
        self.assertAlmostEqual(adjusted[0,0],.237)
        self.assertGreater(adjusted[1,0],.241)
        self.assertLess(adjusted[1,0],.270)
        np.testing.assert_array_equal(adjusted[2],points[2])

    def test_trouser_hem_is_level_and_forty_millimetres_inside_the_lowest_lip(self):
        ring = np.array([[.21,.37,0.],[.25,.36,.04],[.29,.38,0.],[.25,.365,-.04]])
        above = ring+[0.,.1,0.]
        opposite = ring*[-1,1,1]
        points = np.vstack((ring,above,opposite))
        labels = np.repeat([3,4],[len(ring)*2,len(ring)])
        profile = {"side":"left","rim":.4,"rim_low":.396}
        fitted = shaft_hem(points,labels,np.r_[0:4,8:12],profile)
        np.testing.assert_allclose(fitted[:4,1],.356)
        np.testing.assert_array_equal(fitted[4:],points[4:])

    def test_full_scene_suppresses_the_tuck_even_in_animated_weights(self):
        doc = {"scenes":[{"nodes":[0]}],"nodes":[{"name":"lower","mesh":0}],
               "meshes":[{"name":"lower","extras":{"targetNames":["Knee",SHAFT_TUCK]},
                          "primitives":[{"targets":[{"POSITION":0},{"POSITION":1}]}]}],
               "accessors":[{"type":"VEC3","count":3,"componentType":5126}]*2,
               "animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"weights"}}]}]}
        full_scenes(doc)
        dressed,complete = [m["primitives"][0]["targets"] for m in doc["meshes"]]
        self.assertEqual(dressed[1]["POSITION"],1)
        self.assertEqual(complete[0],dressed[0])
        zero = doc["accessors"][complete[1]["POSITION"]]
        self.assertEqual(zero["max"],[0.,0.,0.])
        self.assertNotIn("bufferView",zero)
        self.assertEqual(doc["animations"][0]["channels"][1]["target"]["node"],1)


if __name__=="__main__":
    unittest.main()
