"""The garment extraction contract on small CPU-only shells."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.garmentextract import finish, marks, run
from garment_cut import cut_surface


class GarmentExtraction(unittest.TestCase):
    def test_round_seam_and_extend_without_moving_folds(self):
        mesh = trimesh.creation.cylinder(radius=.2, height=.5, sections=48)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        mesh.apply_translation([0, .9, 0])
        result = cut_surface(mesh.vertices, mesh.faces, mesh.vertices[:, 1] - .82)
        trained, fit = finish.finish(result, [dict(center=[0, .82, 0], outward=[0, -1, 0], overlap_mm=60)])
        self.assertTrue(trained.is_watertight)
        self.assertTrue(trained.is_winding_consistent)
        self.assertEqual(fit["fitted_seams"], 1)
        self.assertLessEqual(fit["terrace_mm"], 1.5)
        self.assertLess(trained.bounds[0, 1], .762)
        self.assertGreater(trained.bounds[0, 1], .750)

    def test_unknown_pixels_are_not_negative_evidence(self):
        sphere = trimesh.creation.icosphere(subdivisions=1)
        ids = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
        image = np.array([[True]*4, [False]*4])
        hidden = ~image
        vote, weight = marks.votes(sphere, {"000": ids},
                                   {"masks": {"000": image}, "unknown": {"000": hidden}})
        self.assertGreater(vote[0], 0)
        self.assertEqual(vote[1], 0)
        self.assertEqual(weight[1], 0)

    def test_job_outputs_names_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name, scale in [("dressed", 1.), ("under", .95), ("body", .85)]:
                shape = trimesh.creation.icosphere(subdivisions=1, radius=.5*scale)
                shape.apply_scale([.60, 1.6, .65])
                shape.apply_translation([0, .85, 0])
                shape.export(p / f"{name}.glb")
            camera = {"image_size": [96, 112], "distance_m": 3, "height_m": .85,
                      "views": {a: {"turn": int(a), "tilt_down_degrees": 0,
                                   "axis_column": 48, "focal_pixels": 158, "middle_row": 56}
                                for a in ("000", "090", "180", "270")}}
            mask = np.zeros((112,96),np.uint8)
            mask[19:58] = 255
            Image.fromarray(mask).save(p / "mask.png")
            data = {"camera": camera, "pieces": {"Coat": {"masks": {a: "mask.png" for a in camera["views"]}}},
                    "align": np.eye(4).tolist(), "under_is_dummy": True}
            file = p / "marks.json"
            file.write_text(json.dumps(data))
            dest = p / "out"
            dest.mkdir()
            result = run.run({"dressed": "dressed.glb", "under": "under.glb", "body": "body.glb",
                              "marks": "marks.json"}, dest, lambda x: p / x, None)
            scene = trimesh.load(result, force="scene", process=False)
            self.assertIn("Coat", scene.graph.nodes_geometry)
            self.assertTrue(scene.geometry["Coat"].is_watertight)
            fit = json.loads((dest / "fit.json").read_text())
            self.assertEqual(fit["pieces"]["Coat"]["status"], "closed")
            self.assertEqual(fit["under_to_dressed"], np.eye(4).tolist())
            self.assertTrue(fit["under_is_dummy"])
            self.assertTrue((dest / "review.png").is_file())
            data["pieces"]["Coat"]["masks"]["000"] = "../mask.png"
            file.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "marks folder"):
                marks.file_marks(file)
