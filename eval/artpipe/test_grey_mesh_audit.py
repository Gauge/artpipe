"""Exercise 16-bit grey sources at the colour and mask boundaries of 3D blocks."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import diorama
import glb_maps
import glbcheck
import mvadapter_worker
import registry
import shadowproxy
from capabilities.branching import run as tree
from capabilities.camfit import run as camera
from capabilities.cardrig import run as cards
from capabilities.charlook import palette, run as look
from capabilities.foliage import run as foliage
from capabilities.litscene import run as lighting
from capabilities.meshdetail import infer
from capabilities.modular import run as modular
from capabilities.photoscan import run as scan
from capabilities.retexture import run as retexture
from capabilities.stereorelief import run as stereo


class MeshGreyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.grey = self.root / "gris 16.png"
        Image.new("I;16", (16, 16), 128 * 257).save(self.grey)

    def assert_grey_textures(self, path):
        doc, data, _ = glbcheck._parse_glb_container(path)
        self.assertTrue(doc["images"])
        for item in doc["images"]:
            view = doc["bufferViews"][item["bufferView"]]
            start = view.get("byteOffset", 0)
            with Image.open(io.BytesIO(data[start:start + view["byteLength"]])) as im:
                self.assertEqual(im.getpixel((0, 0))[0], 128)

    def test_tree(self):
        step = registry.normalize(dict(kind="branching", seed=17, count=2, distance_px=24,
                                       bark=str(self.grey), foliage=str(self.grey)))
        self.assert_grey_textures(tree.run(step, self.root, Path, None))

    def test_modular(self):
        step = registry.normalize(dict(kind="modular", seed=17, part="wall", width=2, height=2, depth=.2,
                                       maps=[str(self.grey)], materials={"surface": {"albedo": 0}}))
        self.assert_grey_textures(modular.run(step, self.root, Path, None))

    def test_shadow_card(self):
        shadowproxy.shadowproxy({"input": str(self.grey)}, self.root, Path, None)
        self.assert_grey_textures(self.root / "card.glb")

    def test_foliage(self):
        step = registry.normalize(dict(kind="foliage", input=str(self.grey), seed=17))
        with patch.object(foliage, "distant"):
            self.assert_grey_textures(foliage.run(step, self.root, Path, None))

    def test_cardrig(self):
        step = dict(cards=[{"image": 0}], images=[str(self.grey)])
        with patch.object(cards.spatial, "run_blender", side_effect=StopIteration), self.assertRaises(StopIteration):
            cards.run(step, self.root, Path, None)
        with Image.open(self.root / "card-0.png") as im:
            self.assertEqual(im.getpixel((0, 0))[0], 128)

    def test_lit_scene(self):
        self.assertEqual(lighting._image(self.grey).getpixel((0, 0))[0], 128)

    def test_camera(self):
        with (patch.object(camera, "fit", return_value=(np.eye(3), np.eye(3), np.ones(3), {})),
              patch.object(camera, "project", side_effect=StopIteration) as project, self.assertRaises(StopIteration)):
            camera.run(dict(input=self.grey, anchors=[[0, 0, 0]], proxies=[np.eye(3)]), self.root, Path, None)
        self.assertEqual(project.call_args.args[0][0, 0, 0], 128)

    def test_stereo_pair(self):
        with patch.object(stereo, "rectify", side_effect=StopIteration) as rectify, self.assertRaises(StopIteration):
            stereo.run(dict(left=self.grey, right=self.grey, calibration={}), self.root, Path, None)
        self.assertEqual(rectify.call_args.args[0][0][0, 0, 0], 128)

    def test_photoscan(self):
        self.assertEqual(scan.read(self.grey)[0, 0, 0], 128)

    def test_glbmaps(self):
        with Image.open(io.BytesIO(glb_maps.png(self.grey)[0])) as im:
            self.assertEqual(im.getpixel((0, 0))[0], 128)

    def test_charlook(self):
        asset = SimpleNamespace(images=[self.grey])
        self.assertEqual(look.Asset.image(asset, 0).getpixel((0, 0))[0], 128)

    def test_palette(self):
        self.assertEqual(palette.extract(self.grey)[0]["color"], "#808080")

    def test_multiview_reference(self):
        self.assertEqual(mvadapter_worker.reference_image(self.grey, 32).getpixel((16, 16))[0], 128)

    def test_detail(self):
        with patch.dict(sys.modules, torch=SimpleNamespace(from_numpy=np.asarray),
                        comfy=SimpleNamespace(bg_removal_model=None)):
            rgb, _ = infer.picture(dict(picture=self.grey, cut=True))
        self.assertAlmostEqual(float(rgb[0, 0, 0, 0]), 128 / 255)

    def test_retexture_mask(self):
        surface = SimpleNamespace(sizes=[(16, 16)], parts=[SimpleNamespace(moved=False)], x=0, y=0)
        Image.new("I;16", (16, 16), 64 * 257).save(self.grey)
        selected, _ = retexture.selection(dict(mask=self.grey), surface, [], self.root, Path, {})
        self.assertFalse(selected)

    def test_diorama_layers(self):
        mask = self.root / "mask.png"
        pixels = np.full((16, 16), 64 * 257, np.uint16)
        pixels[4:12, 4:12] = 65535
        Image.fromarray(pixels).save(mask)
        diorama.diorama(dict(input=str(self.grey), masks=[str(mask)], preview=False), self.root, Path, None)
        with Image.open(self.root / "layers/01.png") as im:
            self.assertEqual(im.getbbox(), (4, 4, 12, 12))
            self.assertEqual(im.getpixel((6, 6))[0], 128)

    def test_mocap_input(self):
        from capabilities.mocap import tracking

        def predict(_, feeds):
            self.assertAlmostEqual(float(feeds["input_1"].mean()), 128 / 255, places=5)
            return np.ones((33, 5)), np.ones(1), None, None, np.ones((33, 3))

        ort = SimpleNamespace(SessionOptions=SimpleNamespace,
                              InferenceSession=lambda *a, **kw: SimpleNamespace(run=predict))
        Image.new("I;16", (16, 16), 128 * 257).save(self.root / "second.png")
        with (patch.dict(sys.modules, onnxruntime=ort),
              patch.object(tracking.model_registry, "resolve", return_value={"components": [{"path": "model"}]})):
            self.assertEqual(len(tracking.estimate({"fps": 12}, self.root, self.root)), 2)
