"""CPU tests for object placement, layer clearance, and fit fallback."""
import json
import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.objectfit import character, core, inpaint, run


class ObjectFit(unittest.TestCase):
    def test_inpainting_keeps_boundary_values_on_a_welded_seam(self):
        points=np.array([[0,0,0],[1,0,0],[2,0,0],[1,1,0],[1,0,0],[1,1,0]],dtype=float)
        faces=np.array([[0,1,3],[4,2,5]])
        welded,facets,_,inverse=inpaint.weld(points,faces)
        fixed=(welded[:,0]!=1)
        values=np.zeros((len(welded),2))
        values[fixed,0]=welded[fixed,0]==0
        values[fixed,1]=welded[fixed,0]==2
        result,components=inpaint.dirichlet(welded,facets,fixed,values)
        np.testing.assert_array_equal(result[fixed],values[fixed])
        np.testing.assert_allclose(result[inverse[[1,3,4,5]]],np.full((4,2),.5))
        self.assertEqual(components,1)

    def test_inpainting_refuses_components_without_a_trusted_seed(self):
        points=np.array([[0,0,0],[1,0,0],[0,1,0],[2,0,0],[3,0,0],[2,1,0]],dtype=float)
        faces=np.array([[0,1,2],[3,4,5]])
        with self.assertRaisesRegex(ValueError,"No close normal-aligned skin seed"):
            inpaint.dirichlet(points,faces,np.arange(6)==0,np.ones((6,1)))

    def test_inpainting_tests_face_distance_and_normal_agreement(self):
        source=trimesh.creation.icosphere(subdivisions=2,radius=.25)
        inward=source.copy()
        inward.faces=inward.faces[:,::-1]
        weights=np.ones((len(source.vertices),1))
        with self.assertRaisesRegex(ValueError,"No close normal-aligned skin seed"):
            inpaint.solve(inward,source,weights,["hips"])
        result,proof=inpaint.solve(source,source,weights,["hips"])
        np.testing.assert_allclose(result,1)
        self.assertEqual(proof["seeds"],len(source.vertices))

    def test_pose_accepts_embedded_clip_frame(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "poses.json"
            path.write_text(json.dumps({"arms_up": {"clip": "study", "frame": 42}}))
            self.assertEqual(run.read_poses(path)["arms_up"], {"clip": "study", "frame": 42})

    def test_staged_pair_keeps_source_yaw(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("1-sheet", "2-layers/boots", "5-rig", "6-objects/boots/_shape"):
                (root/folder).mkdir(parents=True)
            (root/"1-sheet/camera.json").write_text(json.dumps({
                "image_size": [8, 8], "views": {angle: {} for angle in character.ANGLES},
            }))
            inventory = root/"2-layers/step.json"
            inventory.write_text(json.dumps({"layers": [{"id": "boots", "fit_kind": "boots"}]}))
            for angle in character.ANGLES:
                Image.new("RGBA", (8, 8)).save(root/"2-layers/boots"/f"object_{angle}.png")
            shape = root/"6-objects/boots/_shape"
            (shape/"surface.glb").touch()
            (shape/"shape.json").write_text(json.dumps({"mirror_side": "left", "turn_degrees": 40}))
            (root/"5-rig/rig.glb").touch()

            _, _, layers, _ = character.staged(inventory, root)

            self.assertEqual(layers[0]["mirror_side"], "left")
            self.assertEqual(layers[0]["turn_degrees"], 40)
            self.assertEqual(layers[0]["kind"], "foot")              # a list with the older word for it

    def test_older_words_of_a_list_are_read_as_how_it_sits(self):
        from capabilities.objectfit.sits import sits, trims
        from capabilities.wardrobe.old_lists import KINDS
        self.assertEqual({sits(sits(k)) for k in KINDS}, {"foot", "hand", "forearm", "shoulders", "ring", "wrist"})
        self.assertEqual(sits("wrap"), "wrap")
        self.assertEqual(trims({"a": "cuff", "b": "hem", "body": "shaft"}), {"a": "wrist", "b": "hem", "body": "shaft"})
        self.assertIsNone(trims(None))

    def test_staged_wrap_carries_colour_and_independent_marks(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("1-sheet", "2-layers/coat", "5-rig", "6-objects/coat/_shape"):
                (root/folder).mkdir(parents=True)
            (root/"1-sheet/camera.json").write_text(json.dumps({
                "image_size": [8, 8], "views": {angle: {} for angle in character.ANGLES},
            }))
            layer = root/"2-layers/coat"
            inventory = layer.parent/"step.json"
            inventory.write_text(json.dumps({"layers": [{"id": "coat", "form": "wrap", "coverage": "upper"}]}))
            for angle in character.ANGLES:
                Image.new("RGBA", (8, 8)).save(layer/f"object_{angle}.png")
            Image.new("L", (8, 8), 128).save(layer/"mask_000.png")
            Image.new("L", (8, 8), 255).save(layer/"unknown_090.png")
            Image.new("L", (8, 8), 255).save(layer/"mask_270.png")
            partial = Image.new("L", (8, 8))
            partial.putpixel((4, 4), 255)
            partial.save(layer/"unknown_270.png")
            (root/"6-objects/coat/_shape/surface.glb").touch()
            (root/"5-rig/rig.glb").touch()

            _, marks, layers, _ = character.staged(inventory, root)

            self.assertEqual(layers[0]["coverage"], "upper")
            self.assertEqual(layers[0]["pictures"]["000"], layer/"object_000.png")
            spec = json.loads(marks.read_text())["pieces"]["coat"]
            with Image.open(marks.parent/spec["masks"]["000"]) as outline:
                self.assertEqual(outline.getpixel((4, 4)), 128)
            self.assertNotIn("090", spec["unknown"])
            self.assertNotIn("090", spec["masks"])
            self.assertEqual(layers[0]["pictures"]["090"], layer/"object_090.png")
            with Image.open(marks.parent/spec["unknown"]["270"]) as unknown:
                self.assertEqual(unknown.getpixel((4, 4)), 255)

    def test_pair_records_inverse_yaw_and_reflection(self):
        boot=trimesh.creation.box((.2,.5,.4))
        camera={"views":{"000":{"axis_column":32}}}
        mark={"masks":{"000":np.ones((48,64),bool)}}
        with patch.object(core,"placed_from_marks",side_effect=lambda m,*_,uniform=False: (m.copy(),np.eye(4))):
            _, matrices=core.place_pair(boot,camera,mark,"left",40)
        axis=np.array([0.,0.,1.])
        left=np.array(matrices["left"])[:3,:3]
        right=np.array(matrices["right"])[:3,:3]
        self.assertGreater((left@axis)[0],0)
        self.assertLess((right@axis)[0],0)
        self.assertLess(np.linalg.det(right),0)

    def test_pose_accepts_large_world_rotation_and_metres(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"poses.json"
            path.write_text('{"arms_up":{"world_joints":{"upperarm_l":[0,0,105]},"shift_m":{"pelvis":[0,-0.02,0]}}}')
            loaded=run.read_poses(path)["arms_up"]
            self.assertEqual(loaded["world_joints"]["upperarm_l"],[0,0,105])
            self.assertEqual(loaded["shift_m"]["pelvis"],[0,-.02,0])

    def test_cloth_source_closes_across_texture_seams(self):
        box = trimesh.creation.box()
        vertices = box.vertices[box.faces.ravel()]
        faces = np.arange(len(vertices)).reshape(-1, 3)
        material = trimesh.visual.material.SimpleMaterial(image=Image.new("RGB", (4, 4), (80, 20, 60)))
        visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(vertices), 2)), material=material)
        textured = trimesh.Trimesh(vertices, faces, visual=visual, process=False)

        cloth = core.cloth_shape(textured)

        self.assertTrue(cloth.is_volume)
        np.testing.assert_array_equal(cloth.visual.vertex_colors[0], [80, 20, 60, 255])

    def test_places_normalized_object_without_changing_its_order(self):
        reference = trimesh.creation.icosphere(subdivisions=1)
        reference.apply_scale([.2,.5,.15])
        reference.apply_translation([0,.85,.02])
        source = trimesh.creation.icosphere(subdivisions=1)
        before = source.vertices.copy()
        result, matrix = core.placed(source, reference)
        np.testing.assert_allclose(result.vertices, reference.vertices, atol=1e-12)
        np.testing.assert_allclose(source.vertices, before)
        np.testing.assert_allclose(matrix[:3,3], [0,.85,.02], atol=1e-12)
        self.assertTrue(result.is_watertight)

    def test_closed_layers_fit_with_bounded_clearance(self):
        base = trimesh.creation.icosphere(subdivisions=2, radius=.2)
        garment = trimesh.creation.icosphere(subdivisions=2, radius=.199)
        result, report = core.clearance(garment, [base], .003)
        self.assertTrue(result.is_watertight)
        self.assertLessEqual(report["max_adjustment_mm"],35)
        self.assertEqual(report["sampled"][0]["inside_samples"],0)

    def test_missing_own_shape_is_refused(self):
        shape = trimesh.creation.icosphere(subdivisions=1, radius=.4)
        shape.apply_translation([0,.45,0])
        camera = {"image_size":[80,100], "distance_m":4, "height_m":.45, "middle_row":50,
                  "views":{"000":{"turn":0, "tilt_down_degrees":0,"axis_column":40,"focal_pixels":260}}}
        mark = {"masks":{"000":np.ones((100,80),bool)}, "unknown":{}}
        with TemporaryDirectory() as temp:
            missing = Path(temp) / "unmade.glb"
            with self.assertRaisesRegex(ValueError,"has not arrived"):
                run.choose({"shape":missing}, shape, camera, mark, .72)
