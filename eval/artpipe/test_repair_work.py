"""Repair keeps source context and samples small canvases near the model's training area."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contract
import visual


class RepairWorkAreaTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        rng = np.random.default_rng(5)
        self.pixels = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
        Image.fromarray(self.pixels).save(self.dest / "original.png")
        mask = Image.new("L", (96, 64))
        mask.paste(255, (40, 20, 60, 40))
        mask.save(self.dest / "mask.png")

    def run_repair(self, **job):
        sizes = []

        def render(graph):
            with Image.open(self.dest / "source.png") as source:
                sizes.append(source.size)
            raw = self.dest / "raw.png"
            Image.new("RGB", sizes[-1], "red").save(raw)
            return raw

        step = dict(kind="inpaint", input="original.png", mask="mask.png", prompt="red", seed=3, **job)
        contract.settings(step)
        path = visual.repair(step, self.dest, self.dest.joinpath, render)
        with Image.open(path) as image:
            return sizes[0], np.asarray(image.convert("RGB"))

    def test_small_inpaint_is_sampled_larger_and_only_the_mask_changes(self):
        size, out = self.run_repair(work_pixels=96 * 64 * 4)
        self.assertEqual(size, (192, 128))
        self.assertEqual(out.shape, self.pixels.shape)
        inside = np.zeros((64, 96), bool)
        inside[20:40, 40:60] = True
        np.testing.assert_array_equal(out[~inside], self.pixels[~inside])
        np.testing.assert_array_equal(out[25:35, 45:55], [[[255, 0, 0]] * 10] * 10)

    def test_source_size_when_disabled_or_already_large(self):
        self.assertEqual(self.run_repair(work_pixels=0)[0], (96, 64))
        self.assertEqual(visual.work_size({"work_pixels": 100}, "img2img", (96, 64)), (96, 64))
        self.assertEqual(visual.work_size({"work_pixels": 0}, "outpaint", (96, 64)), (96, 64))
        self.assertEqual(visual.work_size({}, "img2img", (384, 384)), (1024, 1024))
        with self.assertRaises(ValueError):
            contract.settings(dict(kind="img2img", input="a.png", prompt="x", work_pixels=-1))

    def test_default_inpaint_keeps_source_context_and_explicit_grow(self):
        job = dict(kind="repair", input="original.png", mask="mask.png", prompt="repair", seed=3,
                   work_pixels=0)
        source = self.dest / "original.png"
        mask = self.dest / "mask.png"
        Image.fromarray(self.pixels[:, :-1]).save(source)
        with Image.open(mask) as selected:
            cropped = selected.crop((0, 0, 95, 64))
        cropped.save(mask)

        def render(graph):
            nodes = {node["class_type"] for node in graph.values()}
            self.assertIn("SetLatentNoiseMask", nodes)
            self.assertNotIn("VAEEncodeForInpaint", nodes)
            with Image.open(self.dest / "source.png") as encoded:
                pixels = np.asarray(encoded)
                np.testing.assert_array_equal(pixels[:, :-1], self.pixels[:, :-1])
                np.testing.assert_array_equal(pixels[:, -1], self.pixels[:, -2])
            return self.dest / "source.png"

        preview = visual.repair_graph(job, self.dest)
        self.assertIn("SetLatentNoiseMask", {node["class_type"] for node in preview.values()})
        target = visual.repair(job, self.dest, self.dest.joinpath, render)
        with Image.open(target) as image:
            np.testing.assert_array_equal(np.asarray(image.convert("RGB")), self.pixels[:, :-1])
        for options in ({"grow": 3}, {"inpaint_latent": "vae_inpaint"}):
            graph = visual.repair_graph(dict(job, **options), self.dest)
            node = next(node for node in graph.values() if node["class_type"] == "VAEEncodeForInpaint")
            self.assertEqual(node["inputs"]["grow_mask_by"], options.get("grow", 8))

    def test_joint_fill_starts_blank(self):
        """The ring lies on transparent pixels. Keeping them as context would guide the fill to black."""
        import repaint
        frame, ring = Image.new("RGBA", (64, 64)), Image.new("L", (64, 64), 255)
        for options, node in (({}, "VAEEncodeForInpaint"), ({"denoise": 0.6}, "SetLatentNoiseMask")):
            seen = set()

            def render(graph):
                seen.update(n["class_type"] for n in graph.values())
                return self.dest / "joint/source.png"

            repaint.fill_joint_ring(dict(seed=1, engine="sdxl", **options), "cloth", frame, ring, self.dest / "joint", render)
            self.assertIn(node, seen)

    def test_default_outpaint_reflects_before_scaling_and_keeps_source_exact(self):
        job = dict(kind="repair", mode="outpaint", input="original.png", prompt="extend", seed=3,
                   pad=[16, 0, 32, 0], work_pixels=144 * 64 * 4)
        contract.settings(job)

        def render(graph):
            nodes = {node["class_type"]: node["inputs"] for node in graph.values()}
            self.assertIn("SetLatentNoiseMask", nodes)
            self.assertEqual(nodes["KSampler"]["denoise"], 0.88)
            padded = np.pad(self.pixels, ((0, 0), (16, 32), (0, 0)), mode="reflect")
            expected = Image.fromarray(padded).resize((288, 128), Image.Resampling.LANCZOS)
            with Image.open(self.dest / "source.png") as encoded:
                np.testing.assert_array_equal(np.asarray(encoded), np.asarray(expected))
            raw = self.dest / "raw.png"
            Image.new("RGB", expected.size, "white").save(raw)
            return raw

        target = visual.repair(job, self.dest, self.dest.joinpath, render)
        with Image.open(target) as image:
            out = np.asarray(image.convert("RGB"))
            self.assertEqual(image.size, (144, 64))
        np.testing.assert_array_equal(out[:, 16:112], self.pixels)
        self.assertTrue((out[:, :16] == 255).all())
        self.assertTrue((out[:, 112:] == 255).all())
        self.assertGreater(np.prod(visual.work_size({}, "outpaint", (144, 64))), 1_000_000)

        graph = visual.repair_graph(dict(job, prefill="gray"), self.dest)
        nodes = {node["class_type"]: node["inputs"] for node in graph.values()}
        self.assertIn("VAEEncodeForInpaint", nodes)
        self.assertEqual(nodes["KSampler"]["denoise"], 1.0)

    def test_masked_repair_uses_the_matching_repaint_recipe(self):
        job = dict(kind="repair", input="original.png", mask="mask.png", prompt="repair", seed=3,
                   denoise=0.72, grow=3, work_pixels=0, crop_context=0.25, feather=0)
        test_mask = self.dest / "repair-mask.png"
        (self.dest / "mask.png").rename(test_mask)
        job["mask"] = test_mask.name
        graphs = []
        for kind in ("repair", "repaint"):
            dest = self.dest / kind
            dest.mkdir()

            def render(graph):
                graphs.append([node["class_type"] for node in graph.values()])
                raw = dest / "pass-01.png"
                with Image.open(dest / "crop" / "source.png") as source:
                    Image.new("RGB", source.size, "red").save(raw)
                return raw

            settings = dict(job, kind=kind, engine="sdxl")
            if kind == "repair":
                result = visual.visual(settings, dest, self.dest.joinpath, render)
                with Image.open(dest / "source.png") as source, Image.open(dest / "mask.png") as mask:
                    self.assertEqual(source.size, mask.size)
                    self.assertEqual(source.size, (96, 64))
            else:
                result = visual.repaint.run_repaint(settings, dest, self.dest.joinpath, render)
            self.assertEqual(result.name, "retouched.png")
        self.assertEqual(graphs[0], graphs[1])
        with Image.open(self.dest / "repair/retouched.png") as repaired, \
                Image.open(self.dest / "repaint/retouched.png") as repainted:
            np.testing.assert_array_equal(np.asarray(repaired), np.asarray(repainted))
            outside = np.asarray(Image.open(test_mask)) == 0
            np.testing.assert_array_equal(np.asarray(repaired.convert("RGB"))[outside], self.pixels[outside])

    def test_batch_and_whole_picture_repair_keep_their_paths(self):
        job = dict(kind="repair", input="original.png", mask="mask.png", prompt="repair", seed=3)
        for settings in (dict(job, batch_size=2), dict(job, mode="img2img"), dict(job, tile_size=64)):
            self.assertIsNone(visual.repaint.repair_recipe(settings))

    def test_batched_repairs_publish_the_shared_canvas_and_separate_model_inputs(self):
        original = Image.new("RGBA", (49, 63), (31, 77, 109, 180))
        original.save(self.dest / "odd.png")
        selected = Image.new("L", original.size)
        selected.paste(255, (6, 6, 26, 30))
        selected.save(self.dest / "given.png")
        for mode in ("inpaint", "outpaint", "img2img"):
            with self.subTest(mode=mode):
                dest = self.dest / mode
                batch = dest / "batch/0002"
                batch.mkdir(parents=True)
                job = dict(kind=mode, engine="sdxl", input="odd.png", prompt="Keep the surface.", seed=3,
                           batch_size=2, work_pixels=0)
                if mode == "inpaint":
                    job["mask"] = "given.png"
                if mode == "outpaint":
                    job.update(pad=[5, 0, 0, 0], overlap=1, feather=1)

                def render(graph):
                    source = next(node["inputs"]["image"] for node in graph.values()
                                  if node["class_type"] == "LoadImage" and node["inputs"]["image"].endswith("/source.png"))
                    with Image.open(source) as worked:
                        self.assertEqual(worked.size, (64, 64))
                        for folder, colour in ((dest, "red"), (batch, "white")):
                            Image.new("RGB", worked.size, colour).save(folder / "raw.png")
                    return dest / "raw.png"

                contract.settings(job)
                path = visual.visual(job, dest, self.dest.joinpath, render)
                size = (54, 63) if mode == "outpaint" else original.size
                with (Image.open(path) as first, Image.open(batch / path.name) as second,
                      Image.open(dest / "source.png") as source, Image.open(dest / "mask.png") as mask):
                    self.assertEqual((first.size, second.size, source.size, mask.size), (size,) * 4)
                    offset = 5 if mode == "outpaint" else 0
                    self.assertEqual(source.crop((offset, 0, size[0], size[1])).tobytes(), original.tobytes())
                    self.assertNotEqual(first.tobytes(), second.tobytes())
                    self.assertEqual(mask.getpixel((5, 9)), {"outpaint": 128, "inpaint": 0, "img2img": 255}[mode])
                with Image.open(dest / "model/source.png") as worked:
                    self.assertEqual(worked.size, (64, 64))
                if mode != "img2img":
                    with Image.open(dest / "model/mask.png") as worked_mask:
                        self.assertEqual(worked_mask.size, (64, 64))
                self.assertIn("mask.png", contract.declaration(job, {})["outputs"])

    def test_old_batch_output_inventory_does_not_require_new_artifacts(self):
        from runs import Run

        step = dict(id="fix", kind="img2img", input="odd.png", prompt="Keep the surface.", batch_size=2)
        run = Run.__new__(Run)
        run.steps = [step]
        run.done = {"fix": {"result": {"path": "output/artpipe/old-run/fix/retouched.png"},
                            "files": {"source.png": "saved", "retouched.png": "saved", "batch/0002/retouched.png": "saved"}}}
        paths = {entry["path"] for entry in run.outputs("fix").values()}
        self.assertEqual(paths, {"source.png", "retouched.png", "batch/0002/retouched.png"})

    def test_outpaint_uses_extend_without_losing_explicit_options(self):
        job = dict(kind="outpaint", input="original.png", prompt="extend", seed=3, prefill="gray",
                   denoise=0.9, pad=[0, 32, 0, 0], overlap=4, feather=7, work_pixels=0)
        recipe = visual.repaint.repair_recipe(job)
        self.assertEqual(recipe, {**job, "kind": "repaint", "engine": "sdxl", "prefill": "grey"})
        default_pad = visual.repaint.repair_recipe(dict(kind="outpaint", input="original.png"))
        self.assertEqual(default_pad["pad"], [128, 0, 128, 0])

        def render(graph):
            raw = self.dest / "raw.png"
            with Image.open(self.dest / "source.png") as source:
                Image.new("RGB", source.size, "white").save(raw)
            return raw

        result = visual.visual(job, self.dest, self.dest.joinpath, render)
        self.assertEqual(result.name, "retouched.png")
        with Image.open(self.dest / "source.png") as source, Image.open(self.dest / "mask.png") as mask:
            self.assertEqual(source.size, mask.size)


if __name__ == "__main__":
    unittest.main()
