"""Offline checks for local element fixes: crop_context and feather, transform, recolor match,
the Z-Image repair graph, and the localfix benchmark measures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import comfy_graphs
import element_crop
import main
import model_profiles as profiles
import repaint
import steer
import visual


def _load(name, path):
    # eval/artpipe/quality2d also has a metrics module; load this one under its own name.
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = _load("localfix_metrics", ROOT / "eval/artpipe/localfix/metrics.py")


def nodes(graph, kind):
    return [n["inputs"] for n in graph.values() if n["class_type"] == kind]


class LocalFixTests(unittest.TestCase):
    def setUp(self):
        root = ROOT / "data/artpipe/tmp"
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "out"
        self.dest.mkdir()
        rng = np.random.default_rng(3)
        self.src = self.root / "src.png"
        Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)).save(self.src)
        self.mask = self.root / "mask.png"
        m = Image.new("L", (128, 96))
        m.paste(255, (40, 30, 60, 50))
        m.save(self.mask)

    def tearDown(self):
        self.tmp.cleanup()

    def test_box_adds_context_and_stays_inside(self):
        with Image.open(self.mask) as m:
            self.assertEqual(element_crop.box(m, 0.5, minimum=8), (30, 20, 70, 60))
            self.assertEqual(element_crop.box(m, 4, minimum=8), (0, 0, 128, 96))
            x0, y0, x1, y1 = element_crop.box(m, 0, minimum=64)
            self.assertEqual((x1 - x0, y1 - y0), (64, 64))
            soft = element_crop.soften(m.convert("L"), 4)
            self.assertFalse((np.asarray(soft) > np.asarray(m)).any())
            self.assertTrue(((np.asarray(soft) > 0) & (np.asarray(soft) < 255)).any())

    def test_crop_redraws_only_the_mask_at_a_larger_size(self):
        seen = {}

        def render(graph):
            load, = [n for n in nodes(graph, "LoadImage")][:1]
            for latent in nodes(graph, "EmptyFlux2LatentImage"):
                seen["size"] = (latent["width"], latent["height"])
            out = self.dest / "pass-01.png"
            Image.new("RGB", seen["size"], "red").save(out)
            return out

        job = dict(kind="edit", input=str(self.src), mask=str(self.mask), prompt="fix", seed=1, crop_context=0.5)
        out = visual.visual(job, self.dest, Path, render)
        self.assertGreater(seen["size"][0], 500)  # the 64 px crop was sampled near the working area
        with Image.open(out) as im, Image.open(self.src) as src:
            a, s = np.asarray(im.convert("RGB")), np.asarray(src.convert("RGB"))
        inside = np.zeros(a.shape[:2], bool)
        inside[30:50, 40:60] = True
        self.assertTrue((a[~inside] == s[~inside]).all())
        self.assertTrue((a[inside] == [255, 0, 0]).all())
        info = json.loads((self.dest / "crop.json").read_text())
        self.assertEqual(info["box"], [18, 8, 82, 72])
        self.assertEqual(json.loads((self.dest / "changes.json").read_text())["outside_changed"], 0)

    def test_crop_and_zimage_validation(self):
        base = dict(goal="edit", input=str(self.src), prompt="fix", seed=1)
        with self.assertRaises(ValueError):
            main.validate(dict(base, crop_context=0.5))  # needs a mask
        with self.assertRaises(ValueError):
            main.validate(dict(base, mask=str(self.mask), crop_context=0.5, size=[512, 512]))
        main.validate(dict(base, mask=str(self.mask), crop_context=0.5, feather=3))
        rep = dict(goal="repair", mode="inpaint", input=str(self.src), mask=str(self.mask), prompt="fix", seed=1)
        with self.assertRaises(ValueError):
            main.validate(dict(rep, control_type="canny"))  # control needs zimage
        with self.assertRaises(ValueError):
            main.validate(dict(rep, engine="zimage", control_type="pose"))
        step = main.validate(dict(rep, engine="zimage", control_type="canny", denoise=1.0, crop_context=0.5))["steps"][0]
        self.assertEqual(profiles.model_id(step), "zimage")
        deps = steer.dependencies([step], json.loads((ROOT / "workflows/artpipe/weights.lock.json").read_text()))
        self.assertTrue(any(f["path"].endswith("Union-2.1-2602-8steps.safetensors") for f in deps["files"]))

    def test_zimage_repair_graph_has_inpaint_and_structure(self):
        dest = self.dest
        Image.open(self.src).save(dest / "source.png")
        Image.open(self.mask).save(dest / "mask.png")
        job = dict(kind="repair", mode="inpaint", engine="zimage", input="x", mask="m", prompt="bow", seed=4,
                   denoise=1.0, control_type="canny", control_strength=0.7)
        graph = visual.repair_graph(job, dest)
        cn, = nodes(graph, "ZImageFunControlnet")
        self.assertEqual(cn["strength"], 0.7)
        self.assertTrue({"image", "inpaint_image", "mask"} <= cn.keys())
        self.assertEqual(len(nodes(graph, "Canny")), 1)
        sampler, = nodes(graph, "KSampler")
        self.assertEqual((sampler["steps"], sampler["cfg"], sampler["denoise"]), (8, 1.0, 1.0))
        self.assertEqual(len(nodes(graph, "SetLatentNoiseMask")), 1)
        job.pop("control_type")
        plain = visual.repair_graph(job, dest)
        self.assertFalse(nodes(plain, "Canny"))
        self.assertNotIn("image", nodes(plain, "ZImageFunControlnet")[0])

    def test_transform_moves_scales_and_mirrors_without_touching_the_rest(self):
        img = np.full((80, 80, 3), 255, np.uint8)
        img[10:30, 10:20] = (200, 30, 30)
        Image.fromarray(img).save(self.src)
        m = Image.new("L", (80, 80))
        m.paste(255, (10, 10, 20, 30))
        m.save(self.mask)
        job = dict(goal="edit", input=str(self.src), seed=1,
                   transform=[dict(name="tail", mask=str(self.mask), scale=[1, 1.5], anchor=[15, 10])])
        step = main.validate(job)["steps"][0]
        self.assertIsNone(comfy_graphs.build(step))
        self.assertEqual(steer.resources([step]), ["cpu"])
        out = visual.visual(step, self.dest, Path, self.no_render)
        a = np.asarray(Image.open(out).convert("RGB"))
        red = (a[..., 0] > 150) & (a[..., 1] < 100)
        rows = np.nonzero(red.any(axis=1))[0]
        self.assertEqual(rows.min(), 10)
        self.assertIn(rows.max(), (38, 39))  # 20 px stretched to 30
        seam = np.asarray(Image.open(self.dest / "seam.png")) > 0
        self.assertTrue(seam.any())
        info = json.loads((self.dest / "changes.json").read_text())
        self.assertEqual(info["outside_changed"], 0)
        self.assertTrue((a[60:, :] == 255).all())
        moved = dict(job, transform=[dict(name="tail", mask=str(self.mask), offset=[40, 0])])
        out = visual.visual(main.validate(moved)["steps"][0], self.dest, Path, self.no_render)
        a = np.asarray(Image.open(out).convert("RGB"))
        self.assertTrue((a[12:28, 52:58, 0] > 150).all() and (a[12:28, 52:58, 1] < 100).all())
        self.assertTrue((a[12:28, 12:18] > 200).all())  # vacated pixels were filled from the white surround
        mirrored = dict(job, transform=[dict(name="tail", mask=str(self.mask), box=[50, 10, 70, 30], mirror=True)])
        visual.visual(main.validate(mirrored)["steps"][0], self.dest, Path, self.no_render)
        for bad in (dict(name="t"), dict(name="t", mask="m", box=[0, 0, 4, 4], scale=2), dict(name="t", from_="x")):
            with self.assertRaises(ValueError):
                main.validate(dict(job, transform=[bad]))
        with self.assertRaises(ValueError):
            main.validate(dict(job, prompt="blend"))

    def test_recolor_match_copies_the_reference_colours(self):
        img = np.full((40, 40, 3), 255, np.uint8)
        img[5:15, 5:15] = (130, 150, 200)
        Image.fromarray(img).save(self.src)
        ref = self.root / "ref.png"
        r = np.full((40, 40, 3), 255, np.uint8)
        r[20:30, 20:30] = (60, 90, 210)
        Image.fromarray(r).save(ref)
        sel, rsel = self.root / "sel.png", self.root / "rsel.png"
        m = Image.new("L", (40, 40))
        m.paste(255, (5, 5, 15, 15))
        m.save(sel)
        m = Image.new("L", (40, 40))
        m.paste(255, (20, 20, 30, 30))
        m.save(rsel)
        job = dict(goal="edit", input=str(self.src), seed=1,
                   recolor=[dict(name="shoe", mask=str(sel), match=dict(image=str(ref), mask=str(rsel)))])
        out = visual.visual(main.validate(job)["steps"][0], self.dest, Path, self.no_render)
        a = np.asarray(Image.open(out).convert("RGB")).astype(int)
        self.assertLessEqual(np.abs(a[10, 10] - [60, 90, 210]).max(), 2)
        self.assertTrue((a[20:, 20:] == 255).all())
        with self.assertRaises(ValueError):
            main.validate(dict(job, recolor=[dict(name="s", mask=str(sel), color="#ffffff", match=dict(image=str(ref), mask=str(rsel)))]))

    def test_measures_fail_on_known_bad_outputs(self):
        yy, xx = np.mgrid[:60, :60]
        truth = np.stack([xx * 3, yy * 3, 255 - xx * 2], axis=2).astype(np.int16)
        mask = np.zeros((60, 60), bool)
        mask[20:40, 20:40] = True
        grey = truth.copy()
        grey[mask] = 0  # a flat dark patch
        self.assertGreater(metrics.seam(grey, truth, mask), 5)
        self.assertAlmostEqual(metrics.seam(truth, truth, mask), 0)
        self.assertEqual(metrics.outside(truth, truth + 1, mask)["outside_changed"], 60 * 60 - 400)
        self.assertEqual(metrics.outside(truth, grey, mask)["outside_changed"], 0)
        img = np.zeros((20, 20, 3), np.int16)
        img[2:5, 2:5] = (0, 200, 200)
        img[10:14, 10:14] = (0, 200, 200)
        sel = metrics.select(img, (170, 200))
        self.assertEqual((metrics.blobs(sel, 4), metrics.lowest_row(sel, 1)), (2, 13))

    def test_paste_check_catches_seams_backdrop_holes_and_miniature_content(self):
        yy, xx = np.mgrid[:120, :120]
        before = np.full((120, 120, 3), 200, np.uint8)
        fg = (xx >= 20) & (xx < 100) & (yy >= 16) & (yy < 108)
        before[fg] = np.stack([145 + (xx[fg] - 20) // 4, 175 + (yy[fg] - 16) // 6, np.full(fg.sum(), 225)], axis=1)
        mask = np.zeros((120, 120), np.uint8)
        mask[36:88, 36:84] = 255
        soft = np.asarray(element_crop.soften(Image.fromarray(mask), 6), np.float32) / 255.0

        clean_fill = np.clip(before.astype(np.float32) + [3.0, 2.0, -2.0], 0, 255)
        clean = np.rint(before * (1.0 - soft[..., None]) + clean_fill * soft[..., None]).astype(np.uint8)
        ok_res = element_crop.paste_check(clean, before, mask, feather=6)
        self.assertTrue(ok_res["ok"], ok_res)

        # 1. Hard/feathered colour-step seam across the paste boundary.
        seamed = before.copy()
        seamed[mask > 0] = (55, 70, 110)
        r_seam = element_crop.paste_check(seamed, before, mask, feather=6)
        self.assertFalse(r_seam["ok"])
        self.assertGreater(r_seam["seam_band"], element_crop.PASTE_LIMITS["seam_band"])

        # 2. Flat backdrop patch punched inside deep interior foreground.
        bg_hole = clean.copy()
        bg_hole[50:74, 48:72] = 200
        r_bg = element_crop.paste_check(bg_hole, before, mask, feather=6)
        self.assertFalse(r_bg["ok"])
        self.assertGreater(r_bg["backdrop_patch_share"], element_crop.PASTE_LIMITS["backdrop_patch_share"])

        # 3. Miniature high-frequency foreign figure packed inside the crop mask.
        mini = clean.copy()
        checker = ((xx[44:80, 44:76] // 2 + yy[44:80, 44:76] // 2) % 2 == 0)
        sub = mini[44:80, 44:76]
        sub[checker] = (230, 80, 40)
        sub[~checker] = (25, 35, 30)
        r_mini = element_crop.paste_check(mini, before, mask, feather=6)
        self.assertFalse(r_mini["ok"])
        self.assertGreater(r_mini["foreign_share"], element_crop.PASTE_LIMITS["foreign_share"])
        self.assertGreater(r_mini["detail_surge"], element_crop.PASTE_LIMITS["detail_surge"])

    def test_a_reference_is_cut_by_a_named_element_as_by_its_mask(self):
        ref, found = self.root / "ref.png", self.root / "found.png"
        pixels = np.full((192, 256, 3), 200, np.uint8)
        pixels[60:140, 120:200] = (135, 170, 215)
        Image.fromarray(pixels).save(ref)
        mask = Image.new("L", (256, 192), 0)
        mask.paste(255, (130, 70, 170, 110))
        mask.save(found)

        def cut(name, **spec):
            path, record = repaint.cut_reference(
                str(ref), {"scale": "element", "mirror": True, **spec}, (128, 96), (40, 30, 60, 50),
                (30, 20, 70, 60), (256, 256), self.root / name, Path)
            with Image.open(path) as image:
                return record, image.convert("RGB").tobytes()

        with patch("segment.segment_element_mask", return_value=found) as segment:
            named = cut("named.png", element="block")
        self.assertEqual(segment.call_args.args[1], "block")
        self.assertEqual(named, cut("masked.png", mask=str(found)))

    def test_reference_crops_cut_and_match_scale_with_single_feather(self):
        base_arr = np.full((96, 128, 3), 200, np.uint8)
        base_arr[20:76, 30:98] = (140, 175, 220)
        Image.fromarray(base_arr).save(self.src)

        ref1 = self.root / "ref1.png"
        Image.fromarray(base_arr).save(ref1)
        ref2 = self.root / "ref2.png"
        r2 = np.full((192, 256, 3), 200, np.uint8)
        r2[60:140, 120:200] = (135, 170, 215)
        Image.fromarray(r2).save(ref2)
        ref2_mask = self.root / "ref2_mask.png"
        rm = Image.new("L", (256, 192), 0)
        rm.paste(255, (130, 70, 170, 110))
        rm.save(ref2_mask)

        loaded_images = []

        def render(graph):
            loaded_images.extend(n["image"] for n in nodes(graph, "LoadImage"))
            latent, = nodes(graph, "EmptyFlux2LatentImage")
            sz = (latent["width"], latent["height"])
            out = self.dest / "pass-01.png"
            Image.new("RGB", sz, (100, 200, 100)).save(out)
            return out

        job = dict(
            goal="edit",
            input=str(self.src),
            mask=str(self.mask),
            references=[str(ref1), str(ref2)],
            reference_crops=["same", {"mask": str(ref2_mask), "scale": "element", "mirror": True}],
            crop_context=0.5,
            feather=4,
            prompt="match element",
            seed=7,
        )
        step = main.validate(job)["steps"][0]
        self.assertIn("scipy", steer.runtime_packages([step]))
        out = visual.visual(step, self.dest, Path, render)
        # All 3 LoadImage inputs (input crop + 2 cut references) were cut into dest/crop at matched model size.
        self.assertEqual(len(loaded_images), 3)
        info = json.loads((self.dest / "crop.json").read_text())
        for p in loaded_images[1:]:
            self.assertTrue(Path(p).name.startswith("ref-"), p)
            with Image.open(p) as cut_im:
                self.assertEqual(list(cut_im.size), info["model_size"])
        self.assertEqual([r["mode"] for r in info["reference_crops"]], ["same", "element"])
        self.assertTrue(info["reference_crops"][1]["mirror"])
        # Verify single-pass smoothstep feather (1 px inside mask edge is blended once, not squared to ~0).
        with Image.open(out) as out_im:
            arr = np.asarray(out_im.convert("RGB"))
        edge_g = int(arr[30, 50, 1])  # d=1 inside mask (y=30..50, x=40..60): source G=175, redraw G=200
        self.assertGreater(edge_g, 175)
        self.assertEqual(int(arr[40, 50, 1]), 200)

        with self.assertRaises(ValueError):
            main.validate(dict(job, reference_crops=["same"]))  # length mismatch

    def test_max_leak_and_check_paste_optional_rejection(self):
        base_arr = np.full((96, 128, 3), 200, np.uint8)
        base_arr[16:80, 20:108] = (150, 180, 220)
        Image.fromarray(base_arr).save(self.src)

        def leaking_render(graph):
            latent, = nodes(graph, "EmptyFlux2LatentImage")
            sz = (latent["width"], latent["height"])
            arr = np.full((sz[1], sz[0], 3), 150, np.uint8)
            arr[:, :, 1] = 180
            arr[:, :, 2] = 220
            # Paint a large dark foreign block across the whole crop (spilling outside mask and creating a hard seam).
            arr[20 : sz[1] - 20, 20 : sz[0] - 20] = (20, 25, 30)
            out = self.dest / "pass-01.png"
            Image.fromarray(arr).save(out)
            return out

        neutral = dict(kind="edit", input=str(self.src), mask=str(self.mask), crop_context=0.5, prompt="fix", seed=1)
        visual.visual(neutral, self.dest, Path, leaking_render)
        info = json.loads((self.dest / "crop.json").read_text())
        self.assertGreater(info["leak"]["leak_share"], 0.1)
        self.assertFalse(info["paste_check"]["ok"])

        with self.assertRaisesRegex(ValueError, "left the mask"):
            visual.visual(dict(neutral, max_leak=0.05), self.dest, Path, leaking_render)
        with self.assertRaisesRegex(ValueError, "paste check failed"):
            visual.visual(dict(neutral, check_paste=True), self.dest, Path, leaking_render)

    def no_render(self, graph):
        raise AssertionError("CPU edits must not render")


if __name__ == "__main__":
    unittest.main()
