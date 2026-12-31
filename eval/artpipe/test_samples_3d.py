"""Check that the 3D sample makers write sound files the 3D blocks can read."""
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/dev"), str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe/samples")]
import glbcheck
import makers_3d as make
import samples_models
import spatial
import trimesh


def ball():
    """A stand-in for a model of the pool: a closed ball with a picture on it, brought into the form."""
    shape = trimesh.creation.icosphere(3)
    picture = Image.effect_noise((256, 256), 90).convert("RGB")
    material = trimesh.visual.material.PBRMaterial(name="Shirt", baseColorTexture=picture, metallicFactor=0)
    shape.visual = trimesh.visual.TextureVisuals(uv=shape.vertices[:, :2] / 2.2 + .5, material=material)
    raw = io.BytesIO(trimesh.Scene([shape]).export(file_type="glb"))
    return samples_models.form(raw.getvalue(), {"height": 1.8})


class Makers3DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        model = Path(folder.name) / "ball.glb"
        model.write_bytes(ball())
        patcher = patch.object(samples_models, "one", return_value=model)  # no pool, no network
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    def make(self, name, seed=3, **options):
        if hasattr(getattr(make, name), "models"):
            options = dict(id="ball", **options)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return getattr(make, name)(options, random.Random(seed), Path(folder.name))

    def facts(self, path):
        report, errors = glbcheck._inspect(path, allow_open=True, check_quality=False)
        self.assertEqual(errors, [])
        return report

    def test_figure_has_its_height_and_a_named_body(self):
        path = self.make("figure", height=1.5)
        report = self.facts(path)
        self.assertEqual(report["geometry"]["topology"]["open_edges"], 0)
        self.assertAlmostEqual(report["bounds"]["size"][1], 1.5, places=3)
        self.assertEqual([m["name"] for m in spatial.glb_info(path)["materials"]], ["Body"])

    def test_hair_leaves_the_face_free(self):
        size = np.array([.86, 1.18, .96])
        for seed in range(5):
            lines = np.array(json.loads(self.make("locks", seed=seed, size=size.tolist()).read_text()))
            low = lines[lines[:, :, 1] < .3 * size[1] * .11]  # from the forehead down
            turn = np.degrees(np.arctan2(low[:, 0], low[:, 2]))
            self.assertGreater(np.abs(turn).min(), 48)

    def test_damaged_model_has_holes_and_crumbs(self):
        topology = self.facts(self.make("damaged", holes=2))["geometry"]["topology"]
        self.assertGreater(topology["open_edges"], 0)
        self.assertGreater(topology["components"], 1)

    def test_head_names_its_shapes(self):
        doc = spatial.glb_info(self.make("head"))
        self.assertEqual(doc["meshes"][0]["extras"]["targetNames"], ["Jaw", "Blink", "Smile"])
        self.assertEqual(len(doc["meshes"][0]["primitives"][0]["targets"]), 3)

    def test_the_head_is_bald_and_its_face_stays_on_the_front(self):
        import trimesh
        parts = {m.visual.material.name: m for m in trimesh.load(self.make("head")).geometry.values()}
        face, skin = parts["Face"], parts["Skin"]
        picture = np.asarray(face.visual.material.baseColorTexture)
        self.assertEqual(len(np.unique(picture[:60].reshape(-1, 3), axis=0)), 1)  # no painted hair on the crown
        self.assertGreater(face.triangles[:, :, 2].min(), 0)
        self.assertGreater(len(skin.faces), len(face.faces))
        linear = np.asarray(skin.visual.material.main_color[:3]) / 255
        np.testing.assert_allclose((picture[10, 256] / 255) ** 2.2, linear, atol=.03)

    def test_views_of_one_board_are_shifted_copies(self):
        a, b = (np.asarray(Image.open(self.make("view", seed=s, of="red gate", shift=k))) for s, k in ((1, 0), (2, 8)))
        np.testing.assert_array_equal(a[:, 8:], b[:, :-8])
        other = np.asarray(Image.open(self.make("view", of="blue gate")))
        self.assertFalse(np.array_equal(a, other))

    def test_pictures_files_and_seeds(self):
        self.assertEqual(Image.open(self.make("wall")).size, (480, 340))
        self.assertEqual(Image.open(self.make("room")).size, (640, 480))
        self.assertEqual(Image.open(self.make("tiles")).size, (64, 16))
        self.assertEqual(self.make("scan", count=100).stat().st_size, 100 * 32)
        self.assertEqual({self.make("foreign", format=f).suffix for f in ("obj", "stl", "ply")}, {".obj", ".stl", ".ply"})
        self.assertNotEqual(self.make("wall", seed=1).read_bytes(), self.make("wall", seed=2).read_bytes())


if __name__ == "__main__":
    unittest.main()
