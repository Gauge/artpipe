"""CPU checks for accessory cavities and the neutral dressing review."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.fracture.plan import needs as solid_needs
from capabilities.objectfit.accessories import fit_accessory
from capabilities.objectfit.character import clip_poses, staged
from capabilities.objectfit.states import ANGLES, BACKGROUND, _coloured, _orbit, render_states


def ball(center, radius):
    shape = trimesh.creation.icosphere(subdivisions=2,radius=radius)
    shape.apply_translation(center)
    return shape


def box(center, extents):
    shape = trimesh.creation.box(extents)
    shape.apply_translation(center)
    return shape


class StagedAccessoryTests(unittest.TestCase):
    def test_selected_donor_uses_model_cameras_and_authored_clip_times(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("1-sheet", "2-layers/boots", "4-model", "5-rig",
                           "6-objects/boots/_straight", "out"):
                (root/folder).mkdir(parents=True)
            (root/"1-sheet/camera.json").write_text(json.dumps({"image_size":[8,8],"views":{}}))
            angles = ("000","090","180","270")
            model = {"picture_size":[16,16],"views":{a:{"turn":int(a)} for a in angles}}
            (root/"4-model/camera.json").write_text(json.dumps(model))
            for a in angles:
                Image.new("RGBA", (16,16), (85,65,50,255)).save(root/f"2-layers/boots/object_{a}.png")
            source = root/"6-objects/boots/_straight/painted.glb"
            source.touch()
            (root/"5-rig/rig.glb").touch()
            timeline = {"clip":{"name":"check","at":{"walk":.62,"arms up":6.08}}}
            rig_report = root/"5-rig/rig.json"
            rig_report.write_text(json.dumps(timeline))
            inventory = root/"2-layers/step.json"
            inventory.write_text(json.dumps({"layers":[{"id":"boots","kind":"boots",
                "object_source":"_straight/painted.glb","mirror_side":"left","turn_degrees":24}]}))

            _, marks, objects, poses = staged(inventory,root/"out")

            self.assertEqual(json.loads(marks.read_text())["camera"]["image_size"],[16,16])
            self.assertEqual(objects[0]["shape"],source)
            self.assertEqual(objects[0]["mirror_side"],"left")
            self.assertEqual(objects[0]["turn_degrees"],24)
            self.assertFalse(poses.is_file())
            self.assertEqual(clip_poses(rig_report,["rest","walk","arms_up"]),
                             {"walk":{"clip":"check","frame":15},"arms_up":{"clip":"check","frame":146}})


@unittest.skipUnless(Path(solid_needs({})["commands"][0]).is_file(),"the pinned solid kernel is optional on CPU-only checkout hosts")
class AccessoryFit(unittest.TestCase):
    def test_stiff_shaft_clearance_uses_the_inner_wall(self):
        from capabilities.objectfit.stiff import clearance_factor

        ring = trimesh.creation.annulus(r_min=.05,r_max=.058,height=.2,sections=64)
        limb = trimesh.creation.cylinder(radius=.060,height=.3,sections=64)
        origins = np.c_[np.zeros((5,2)),np.linspace(-.08,.08,5)]
        scale,requested = clearance_factor(ring,limb,np.array([0.,0.,1.]),origins)
        self.assertAlmostEqual(scale,(.06+.003)/.05,places=2)
        self.assertEqual(scale,requested)

    def test_closed_cap_and_beard_clear_the_base(self):
        face = ball([0,1.63,0],.103)
        before = face.vertices.copy()
        for kind,source in (("hair",ball([0,1.707,-.021],.112)),
                            ("beard",ball([0,1.59,.112],.064))):
            with self.subTest(kind=kind):
                fitted, report = fit_accessory(source,face,kind=kind)
                self.assertEqual(report["status"],"pass")
                self.assertGreater(report["source_intersection_cm3"],0)
                self.assertEqual(report["intersection_cm3"],0)
                self.assertTrue(fitted[kind].is_volume)
                self.assertFalse(fitted[kind].contains([face.centroid])[0])
        np.testing.assert_array_equal(face.vertices,before)

    def test_open_hair_patch_can_get_a_closed_lining(self):
        cap = ball([0,.170,0],.085)
        cap.update_faces(np.all(cap.vertices[cap.faces][:,:,1]>.15,axis=1))
        cap.remove_unreferenced_vertices()
        base = ball([0,.144,0],.089)
        fitted, report = fit_accessory(cap,base,kind="hair")
        self.assertEqual(report["status"],"pass")
        self.assertFalse(report["source_closed"])
        self.assertTrue(fitted["hair"].is_volume)

    def test_both_feet_and_hands_get_separate_cavities(self):
        base = trimesh.util.concatenate([box([x,.17,.02],[.087,.355,.170]) for x in (-.14,.14)])
        pair = trimesh.util.concatenate([box([x,.17,.035],[.13,.34,.225]) for x in (-.14,.14)])
        for kind in ("foot","hand"):
            with self.subTest(kind=kind):
                fitted, report = fit_accessory(pair,base,kind=kind)
                self.assertEqual(report["status"],"pass")
                self.assertEqual(set(fitted),{"left "+kind,"right "+kind})
                self.assertTrue(all(p.is_volume for p in fitted.values()))
                self.assertEqual(report["intersection_cm3"],0)

    def test_buckle_is_separate_when_the_donor_is_separate(self):
        ring=trimesh.creation.annulus(.121,.132,height=.045,sections=80)
        ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
        buckle=box([0,0,.142],[.061,.041,.015])
        donor=trimesh.util.concatenate([ring,buckle])
        base=trimesh.creation.cylinder(radius=.124,height=.21,sections=80)
        base.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
        fitted, report = fit_accessory(donor,base,kind="ring")
        self.assertEqual(report["status"],"pass")
        self.assertEqual(set(fitted),{"band","buckle"})
        self.assertTrue(all(piece.is_volume for piece in fitted.values()))
        np.testing.assert_allclose(fitted["buckle"].bounds,buckle.bounds)

    def test_distant_open_layer_does_not_block_accessory(self):
        base = box([0, 1.5, 0.], [.2, .2, .2])
        accessory = box([0, 1.5, .102], [.08, .08, .04])
        distant = box([0, .1, 0.], [.2, .2, .2])
        distant.update_faces(np.arange(len(distant.faces)) > 0)
        self.assertFalse(distant.is_volume)

        fitted, proof = fit_accessory(accessory, base, kind="rigid", supports=[distant])

        self.assertEqual(proof["status"], "pass")
        self.assertTrue(fitted["rigid"].is_volume)

    def test_contact_with_a_prior_layer_and_retry_on_a_floating_piece(self):
        body=ball([0,1.5,0],.11)
        under=box([.14,1.5,0],[.058,.108,.111])
        item=box([.181,1.5,0],[.034,.055,.05])
        _, result=fit_accessory(item,body,kind="rigid")
        self.assertEqual(result["status"],"retry")
        fitted,result=fit_accessory(item,body,kind="rigid",supports=[under])
        self.assertEqual(result["status"],"pass")
        self.assertTrue(fitted["rigid"].is_volume)


class DressingRows(unittest.TestCase):
    def test_solid_gltf_material_uses_its_base_colour(self):
        mesh = trimesh.creation.box()
        material = trimesh.visual.material.PBRMaterial(baseColorFactor=[20, 65, 90, 255])
        mesh.visual = trimesh.visual.TextureVisuals(material=material)
        coloured = _coloured(mesh)

        np.testing.assert_array_equal(coloured.visual.vertex_colors[0], [20, 65, 90, 255])

    def test_base_then_each_layer_through_eight_shared_views(self):
        camera={"picture_size":[96,112],"distance_m":3,"height_m":.85,"views":{
            str(a):{"turn":a,"tilt_down_degrees":0,"axis_column":48,
                    "middle_row":54+i,"focal_pixels":158}
            for i,a in enumerate(range(0,360,90))}}
        _, views = _orbit(camera)
        self.assertEqual(set(views),set(ANGLES))
        self.assertEqual(views[45]["middle_row"],54.5)
        body = box([0,.85,0],[.33,1.5,.24])
        layers={"boots":{"Boot":box([0,.12,.01],[.35,.23,.33])},
                "belt":{"Belt":box([0,.82,0],[.36,.08,.28])}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"states.png"
            render_states(path,layers,body,camera,order=["boots","belt"])
            pixels = np.asarray(Image.open(path))
            self.assertEqual(pixels.shape,(53+3*231,145+8*164,3))
            for i in range(8):
                col = slice(145+i*164,145+(i+1)*164)
                self.assertTrue(np.any(pixels[53:284,col] != BACKGROUND))
                self.assertTrue(np.any(pixels[53:284,col] != pixels[284:515,col]))
                self.assertTrue(np.any(pixels[284:515,col] != pixels[515:746,col]))


class BootBindingTest(unittest.TestCase):
    def test_wide_cuff_follows_shin_and_sole_stays_rigid(self):
        from capabilities.objectfit.stiff import boot_binding

        points = np.array([[0,0,0],[0,.05,.2],[.10,.1,.02],[-.10,.1,.02],[0,.32,0]])
        for joints in ({"foot_l":[0,.10,0],"calf_l":[0,.45,0]},
                       {"leftFoot":[0,.10,0],"leftLowerLeg":[0,.45,0]}):
            solved = boot_binding(points, "left", joints)
            self.assertEqual(solved["names"], list(joints))
            weights = solved["weights"]
            np.testing.assert_allclose(weights.sum(1), 1.)
            np.testing.assert_allclose(weights[:2], [[1,0],[1,0]])
            np.testing.assert_allclose(weights[2],weights[3])
            np.testing.assert_allclose(weights[-1], [0,1])
            shoe = boot_binding(points[:-1], "left", joints)
            np.testing.assert_allclose(shoe["weights"][:,0], 1.)
