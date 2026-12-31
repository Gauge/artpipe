"""Small offline round trips. Real codec and model outputs live in the showcase."""
from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import contract
import registry
import sprites
from capabilities.colordeliver import precision, press
from capabilities.webimage import run as web
from refine import refine


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        img = Image.new("RGBA", (125, 96), (30, 60, 90, 160))
        img.save(root / "original.png")
        self.image = img
        mask = Image.new("L", img.size, 0)
        mask.paste(255, (0, 0, 20, 96))
        mask.save(root / "mask.png")

    def test_refinement_odd_ratio_overlap_and_protection(self):
        job = dict(kind="upscale", method="esrgan", anchor=False, seed=12, input="original.png", tile_size=64, overlap=12,
                   context=5, target=[263, 183], protect="mask.png")
        contract.settings(job)
        def render(graph):
            path = next(n["inputs"]["image"] for n in graph.values() if n["class_type"] == "LoadImage")
            with Image.open(path) as im:
                Image.new("RGB", (im.width*4, im.height*4), "red").save(self.root / "fake.png")
            return self.root / "fake.png"
        out = refine(job, self.root, self.root.joinpath, render)
        with Image.open(out) as im:
            self.assertEqual(im.size, (263, 183))
            self.assertEqual(im.getpixel((2, 2)), self.image.resize(im.size, Image.Resampling.LANCZOS).getpixel((2, 2)))
            self.assertEqual(im.getpixel((120, 110)), (255, 0, 0, 160))
        with Image.open(self.root / "coverage.png") as coverage:
            self.assertEqual(coverage.getextrema(), (1, 4))
        with Image.open(self.root / "seams.png") as seams:
            self.assertIsNone(seams.getbbox())
        with self.assertRaises(ValueError):
            contract.settings(dict(job, overlap=40))

    def test_small_repair_is_not_split_on_a_grid_line(self):
        job = dict(kind="inpaint", seed=72, input="original.png", tile_size=64, overlap=12,
                   context=5, prompt="red", mask="patch.png", engine="sdxl")
        mask = Image.new("L", self.image.size, 0)
        mask.paste(255, (50, 50, 69, 69))
        mask.save(self.root / "patch.png")
        def render(graph):
            raw = self.root / "raw.png"
            Image.new("RGB", (80, 80), "red").save(raw)
            return raw
        out = refine(job, self.root, self.root.joinpath, render)
        self.assertEqual(len(json.loads((self.root / "tiles.json").read_text())["tiles"]), 1)
        with Image.open(out) as im:
            self.assertEqual(im.getpixel((53,53)), (255,0,0,160))
            self.assertEqual(im.getpixel((49,53)), (30,60,90,160))

    def test_mask_group_roundtrip(self):
        job = dict(kind="layers", layers=["original.png",
                   dict(input="original.png", at=[-2, 3], mask="mask.png",
                        blend="multiply", groups=["one", "two"], opacity=.5)])
        contract.settings(job)
        source = sprites._layers(job, self.root, self.root.joinpath)
        folder = self.root / "split"
        folder.mkdir()
        sprites._layers(dict(input=source), folder, Path)
        row = json.loads((folder / "layout.json").read_text())["layers"][1]
        self.assertEqual(row["groups"], ["one", "two"])
        self.assertEqual(row["at"], [-2, 3])
        with Image.open(folder / row["mask"]) as mask:
            self.assertEqual(mask.getpixel((1, 1)), 255)
        self.assertEqual((folder / "composite.png").read_bytes(), (self.root / "composite.png").read_bytes())

    def test_indexed_layers_keep_source_pixels_under_editable_masks(self):
        for i, blend in enumerate(("normal", "screen", "multiply")):
            dest = self.root / blend
            split = dest / "split"
            split.mkdir(parents=True)
            image = self.image.crop((0, 0, 4+i, 3))
            image.save(dest / "ink.png")
            Image.new("L", image.size, 64*i).save(dest / "mask.png")
            layer = dict(input="ink.png", at=[i, -i], mask="mask.png", blend=blend, groups=["ink"])
            job = dict(kind="layers", layers=[layer], indexed={"transparent": 7})
            self.assertEqual([o[k] for o, k in contract.paths(job)], ["ink.png", "mask.png"])
            source = sprites._layers(job, dest, dest.joinpath)
            unpack = dict(kind="layers", input=source.name, indexed=job["indexed"])
            sprites._layers(unpack, split, dest.joinpath)
            self.assertTrue({"roundtrip.json", "cels/timeline.json"} <= contract.outputs(unpack, {}).keys())
            for folder in (dest, split):
                timeline = json.loads((folder / "cels/timeline.json").read_text())
                self.assertEqual(timeline["frames"][0]["offset"], layer["at"])
                with Image.open(folder / "cels/0000.png") as cel:
                    self.assertEqual(cel.convert("RGBA").tobytes(), image.tobytes())

    def test_impossible_crop_and_budget(self):
        step = registry.normalize(dict(kind="webimage", input="original.png", derivatives=[
            dict(name="square", size=[30, 30], format="jpeg", matte="#ffffff", max_bytes=1,
                 protect=[[0,0,10,10], [115,0,10,10]]),
            dict(name="full", size=[20, 10], fit="pad")]))
        registry.validate(step)
        path = web.run(step, self.root, self.root.joinpath, None)
        self.assertTrue(web.measure(step, path)["decoded_ok"])
        info = json.loads(path.read_text())["encoded"]
        self.assertFalse(info["square"]["within_budget"])
        self.assertEqual(info["square"]["clipped"], [0,1])
        self.assertEqual(info["full"]["size"], [20,10])
        step["derivatives"][0]["name"] = "../unsafe"
        with self.assertRaises(ValueError):
            registry.validate(step)

    def test_animation_alpha_timing(self):
        folder = self.root / "frames"
        folder.mkdir()
        self.image.save(folder / "2.png")
        Image.new("RGBA", self.image.size, "red").save(folder / "10.png")
        step = registry.normalize(dict(kind="webimage", input="frames", animation=dict(
            format="apng", durations_ms=[37, 66], alpha="straight", color="srgb")))
        registry.validate(step)
        path = web.run(step, self.root, self.root.joinpath, None)
        report = json.loads(path.read_text())["animation"]
        self.assertEqual(report["decoded_ms"], [37, 66])
        self.assertEqual(report["alpha_max_error"], 0)

    def test_print_and_precision(self):
        spec = dict(trim_mm=[25.4, 12.7], dpi=100, bleed_mm=2.54, safe_mm=1.27, matte="#ffffff")
        press.deliver(spec, self.root / "original.png", self.root, None)
        report = json.loads((self.root / "print.json").read_text())
        self.assertEqual(report["pixels"], [120,70])
        self.assertEqual(report["safe_xyxy"], [15,15,105,55])
        self.assertEqual(report["soft_proof_max_rgb"], [0,0,0])
        import tifffile
        src = self.root / "high.tif"
        tifffile.imwrite(src, np.full((9, 7, 3), 32769, np.uint16), photometric="rgb")
        rgb, _, dtype = precision.read(src, "straight")
        import cv2
        png = self.root / "high.png"
        cv2.imwrite(str(png), np.full((9,7,3), (7, 3456, 50000), np.uint16))
        sample, _, _ = precision.read(png, "straight")
        np.testing.assert_allclose(sample[0,0]*65535, [50000,3456,7], atol=.002)
        self.assertEqual(dtype, "uint16")
        self.assertAlmostEqual(float(rgb[0,0,1]), 32769/65535)

    def test_unassociate_transparency(self):
        src = self.root / "rgba.png"
        image = Image.new("RGBA", (2,1), (0,0,0,0))
        image.putpixel((1,0), (10,25,50,100))
        image.save(src)
        rgb, alpha, _ = precision.read(src, "premultiplied")
        np.testing.assert_allclose(rgb, [[[0,0,0],[.1,.25,.5]]])
        self.assertAlmostEqual(float(alpha[0,1,0]), 100/255)
