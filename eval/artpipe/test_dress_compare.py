import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.strain import edge_stretch


class DressReview(unittest.TestCase):
    def test_colourless_foreground_is_measured_by_face_id(self):
        from PIL import Image
        from capabilities.dress_stack.review import outline_overlap
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"1-sheet").mkdir()
            (root/"owners").mkdir()
            alpha = np.array([[0,255],[0,255]],dtype=np.uint8)
            cut = Image.new("RGBA",(2,2))
            cut.putalpha(Image.fromarray(alpha))
            cut.save(root/"1-sheet/cut_090.png")
            Image.new("RGB",(2,2)).save(root/"turn_090.png")
            Image.fromarray(alpha // 255).save(root/"owners/turn_090.png")
            self.assertEqual(outline_overlap(root,root),{"090":1.})

    def test_rigid_ring_excludes_leg_and_arm_donors(self):
        from band_build import ring_joint
        self.assertEqual(ring_joint(np.array([[.1,.2,.5,.2],[.2,.2,.3,.3]]),
                                    ["hips","spine","upperLeg","hand"]),1)

    def test_rear_envelope_hangs_below_the_widest_point(self):
        from capabilities.objectfit.wrap_module.ruled_skirt import seat_clearance
        belt = np.array([[0.,1.,-.1],[0.,1.,.1]])
        inner = np.repeat(belt[None],10,axis=0)
        inner[:,:,1] -= np.arange(1,11)[:,None]*.01
        outer = inner.copy()
        sections = inner.reshape(-1,3).copy()
        seat_clearance(belt,outer,inner,sections,
                       np.array([[0.,.95,-.12],[0.,.91,-.09]]))
        self.assertLessEqual(inner[-1,0,2],-.124)
        np.testing.assert_allclose(inner[:,1,2],.1)

    def test_rear_gap_reports_visible_surface(self):
        from capabilities.objectfit.wrap_module.proof import hem_clearance
        data = dict(piece_names=np.array(["background","top","legs"]),
                    piece_ids=np.array([1,2]),faces=np.arange(6).reshape(2,3))
        xy = np.tile([[0.,0.],[16.,0.],[0.,16.]],(2,1))
        depths = np.array([1.]*3+[1.01]*3)
        owners = np.full((16,16),2)
        row, = hem_clearance(data,xy,depths,(16,16),owners,[("top","legs")])
        self.assertLess(row["minimum_mm"],0)
        self.assertEqual(row["visible"],{"legs":row["checked_px"]})

    def test_stretch_requires_visible_growth_and_relative_change(self):
        def sample(size):
            return (np.eye(3)*size, np.array([[0, 1, 2]]), None)

        rest = {"skirt": sample(.1), "tiny": sample(.001), "body": sample(.1)}
        moved = {"skirt": sample(.2), "tiny": sample(.002), "body": sample(.3)}
        result = edge_stretch({"rest": rest, "walk": moved}, "body")
        self.assertEqual(list(result["failures"]), ["skirt"])
        self.assertEqual(result["failures"]["skirt"]["walk"]["edges"], 3)
        json.dumps(result)
        visible = {"walk": {key: np.array([0]) for key in moved}}
        hidden = edge_stretch({"rest": rest, "walk": moved}, "body", visibility=visible)
        self.assertFalse(hidden["failures"])
        self.assertEqual(hidden["hidden_edges"]["skirt"]["walk"], 3)
        visible["walk"]["skirt"][0] = 8
        seen = edge_stretch({"rest": rest, "walk": moved}, "body", visibility=visible)
        self.assertEqual(seen["failures"], result["failures"])

    def test_rest_surface_reuse_by_content_and_lower_geometry(self):
        from PIL import Image
        import trimesh
        from capabilities.objectfit.surface_cache import surface
        from capabilities.objectfit.wrap_module import LayerFit

        points = np.eye(3)
        faces = np.array([[0, 1, 2]])
        uv = points[:, :2]
        texture = Image.new("RGB", (4, 4), "#556677")
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=texture)
        visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        mesh = trimesh.Trimesh(points, faces, visual=visual, process=False)
        lower = trimesh.Trimesh(points.copy(), faces, process=False)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            first = root / "first.png"
            second = root / "second.png"
            for path in (first, second):
                texture.save(path)
            options = dict(cache=root / "cache", rig=first, poses=["rest"], camera={"lens": 5},
                           mark={"000": np.ones((2, 2))}, supports=[(lower, points)],
                           destination=root, lower_wrap=None, seat=None)
            def build(*args, **kwargs):
                return LayerFit(mesh, points, points, None, (lower, points), {}, points)
            def obtain(source):
                item = {"name": "coat", "pictures": {"000": source}}
                return surface(build, "wrap", item, **options)

            self.assertFalse(obtain(first).report["surface_cache"]["reused"])
            restored = obtain(second)
            self.assertTrue(restored.report["surface_cache"]["reused"])
            np.testing.assert_array_equal(restored.mesh.visual.uv, uv)
            np.testing.assert_array_equal(restored.anchors, points)
            np.testing.assert_array_equal(restored.support[0].vertices, lower.vertices)
            np.testing.assert_array_equal(restored.skirt_sections, points)
            lower.vertices[0, 0] += .01
            self.assertFalse(obtain(second).report["surface_cache"]["reused"])
            self.assertTrue(obtain(second).report["surface_cache"]["reused"])
            pouch = trimesh.Trimesh(points + .1, faces, process=False)
            options["seating"] = [pouch]
            self.assertFalse(obtain(second).report["surface_cache"]["reused"])
            pouch.vertices[0, 0] += .01
            self.assertFalse(obtain(second).report["surface_cache"]["reused"])
            with patch("capabilities.objectfit.surface_cache.code_key", return_value="another build"):
                self.assertFalse(obtain(second).report["surface_cache"]["reused"])
            options["camera"]["lens"] += 1
            self.assertFalse(obtain(second).report["surface_cache"]["reused"])
            Image.new("RGB", (4, 4), "black").save(second)
            self.assertFalse(obtain(second).report["surface_cache"]["reused"])

    def test_abrupt_thigh_step_fails_and_gradual_radius_passes(self):
        from capabilities.objectfit.wrap_module.ring_check import check
        levels = np.arange(.5, .9, .01)
        radius = np.full((len(levels), 12), .095)
        radius[14:] = .12
        self.assertEqual(check(radius, levels)["over_limit"], 12)
        self.assertEqual(check(np.tile(levels[:, None] * .005, (1, 12)), levels)["over_limit"], 0)
