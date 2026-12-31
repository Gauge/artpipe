"""Offline spatial and temporal grain checks on synthetic plates."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import contract
import grain
import registry
import visual
from capabilities.guidedvideo.run import run


def plate():
    pixels = np.random.default_rng(75).normal(137, 11, (96, 144))
    return Image.fromarray(pixels.round().astype("uint8")).convert("RGBA")


def job(**kw):
    return {**dict(kind="inpaint", seed=43, prompt="smooth", grain_patches=[[0, 0, 48, 96]]), **kw}


class GrainTests(unittest.TestCase):
    def test_validation_and_declarations(self):
        for patches in ([], [[0, 0, 15, 20]], [[-1, 0, 16, 20]], [[False, 0, 20, 20]], "a"):
            with self.assertRaises(ValueError):
                contract.settings(job(grain_patches=patches))
        step = job(kind="guidedvideo", first="a", width=160, height=96)
        registry.validate(step)
        self.assertIn("grain.json", contract.outputs(step, {}))
        self.assertIn("batch/0002/grain.json", contract.outputs(job(batch_size=2), {}))
        self.assertIn("grain.json", contract.outputs(job(tile_size=64), {}))
        del step["grain_patches"]
        self.assertNotIn("grain.json", contract.outputs(step, {}))
        for extra in (dict(grain_correlation=1), dict(grain_patches=[[0, 0, 162, 20]]),
                      dict(grain_patches=[[0, 0, 32, 32]], grain_correlation=1.1)):
            with self.assertRaises(ValueError):
                registry.validate({**step, **extra})
        source = plate()
        source.putpixel((3, 1), (1, 1, 1, 0))
        with self.assertRaisesRegex(ValueError, "opaque"):
            grain.Matcher(job(), source)

    def test_edit_preserves_alpha_and_reduces_join_error(self):
        source = plate()
        mask = Image.new("L", source.size)
        mask.paste(255, (64, 0, 144, 96))
        mask.paste(100, (56, 0, 64, 96))
        edited = Image.composite(Image.new("RGBA", source.size, (137, 137, 137, 220)), source, mask)
        matcher = grain.Matcher(job(), source)
        result = np.asarray(matcher.apply(edited, mask))
        np.testing.assert_array_equal(result[:, :56], np.asarray(source)[:, :56])
        np.testing.assert_array_equal(result[..., 3], np.asarray(edited)[..., 3])
        delta = result[..., 0].astype(float) - np.asarray(edited)[..., 0]
        self.assertLess(delta[:, 56:64].std(), delta[:, 64:].std() * .55)
        join = matcher.report["frames"][0]["join"]
        self.assertLess(sum(join["after"]["absolute_difference"]), sum(join["before"]["absolute_difference"]) / 2)
        self.assertEqual(grain.Matcher(job(), source).apply(edited, mask).tobytes(), result.tobytes())

    def test_frequency_response_clean_and_full_mask(self):
        smooth = Image.new("RGB", (144, 96), "gray")
        mask = Image.new("L", smooth.size, 255)
        gradient = Image.linear_gradient("L").resize(smooth.size).convert("RGB")
        clean = grain.Matcher(job(), gradient)
        self.assertEqual(clean.apply(smooth, mask).tobytes(), smooth.tobytes())
        self.assertIsNone(clean.report["frames"][0]["join"]["after"]["absolute_difference"])
        blur = grain.Matcher(job(), plate().filter(ImageFilter.GaussianBlur(.9)))
        self.assertGreater(blur.target[0], blur.target[-1] * 4)
        self.assertGreater(np.asarray(blur.apply(smooth, mask)).std(), 1)
        already = grain.Matcher(job(grain_patches=[[0, 0, 144, 96]]), plate())
        self.assertEqual(already.apply(plate(), mask).tobytes(), plate().tobytes())

    def test_batch_and_tiled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, edit = root / "base.png", root / "edit.png"
            source = plate()
            source.save(image)
            mask = Image.new("L", source.size)
            mask.paste(255, (64, 0, 144, 96))
            mask.save(edit)
            for options in [dict(batch_size=2), dict(tile_size=64, overlap=16, context=8)]:
                dest = root / next(iter(options))
                raw = dest / "pass-01.png"
                step = job(input=str(image), mask=str(edit), **options)
                for path in contract.batch_dirs(dest, step.get("batch_size", 1)):
                    path.mkdir(parents=True)
                    Image.new("RGB", (144, 96), "gray").save(path / raw.name)
                visual.visual(step, dest, Path, lambda _: raw)
                samples = []
                for path in contract.batch_dirs(dest, step.get("batch_size", 1)):
                    report = json.loads((path / "grain.json").read_text())
                    self.assertGreater(report["frames"][0]["added_rms"], 5)
                    with Image.open(path / "retouched.png") as im:
                        samples.append(np.asarray(im)[:, 64:, 1].tobytes())
                self.assertEqual(len(set(samples)), len(samples))

    def test_temporal_control_and_locked_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = plate().crop((0, 0, 128, 96))
            src.save(root / "key.png")
            frames = [Image.new("RGB", src.size, (120 + i, 126, 126)) for i in range(9)]
            raw = root / "shot.png"
            frames[0].save(raw, save_all=True, append_images=frames[1:], duration=41)
            for engine, rho in (("ti2v", 0), ("vace", .65), ("vace14", 1), ("a14b", .4)):
                dest = root / engine
                dest.mkdir()
                step = registry.normalize(job(kind="guidedvideo", first=str(root / "key.png"), width=128,
                                              height=96, frames=9, loop=True, engine=engine, grain_correlation=rho))
                registry.validate(step)
                self.assertTrue({"numpy", "cv2"} <= set(registry.needs(step)["packages"]))
                self.assertIn("grain.json", registry.outputs(step))
                run(step, dest, Path, lambda _: raw)
                report = json.loads((dest / "grain.json").read_text())
                self.assertEqual(len(report["frames"]), 8)
                self.assertIn("skipped", report["frames"][0])
                with Image.open(dest / "frames/0000.png") as key:
                    self.assertEqual(src.tobytes(), key.tobytes())
                samples = []
                for i in (1, 2):
                    with Image.open(dest / f"frames/{i:04d}.png") as frame:
                        samples.append(np.asarray(frame)[..., 1].flatten())
                self.assertAlmostEqual(np.corrcoef(samples)[0, 1], rho, delta=.05)
