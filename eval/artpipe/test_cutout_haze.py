"""Unit tests for picture-measured cutout alpha haze cleanup across all cutout entry points."""

from __future__ import annotations

import builtins
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import cutout
import registry
import visual


class CutoutHazeTests(unittest.TestCase):
    def _circle(self, size: int = 160, radius: float = 36.0, aa: float = 3.0) -> np.ndarray:
        yy, xx = np.mgrid[:size, :size]
        d = np.hypot(xx - size / 2.0, yy - size / 2.0)
        return np.clip(np.rint((radius - d) / aa * 255.0), 0, 255).astype(np.uint8)

    def test_clean_cutouts_stay_pixel_identical(self):
        h, w = 160, 160
        yy, xx = np.mgrid[:h, :w]

        # 1. Crisp AA subject
        aa = self._circle(h)
        # 2. Translucent glass vessel with opaque rim
        glass = np.zeros((h, w), np.uint8)
        glass[30:130, 50:110] = 70
        glass[26:32, 50:110] = 255
        glass[128:134, 50:110] = 255
        # 3. Purely translucent smoke plume (no opaque core at all)
        r_smoke = np.hypot((xx - 80) / 34.0, (yy - 80) / 48.0)
        smoke = np.clip(np.rint(95.0 * np.exp(-2.2 * r_smoke**2)), 0, 255).astype(np.uint8)
        # 4. Subject + wide detached Gaussian soft shadow (low mean due to long 1..5 tail)
        shadow = np.zeros((h, w), np.uint8)
        shadow[(xx - 80) ** 2 + (yy - 52) ** 2 <= 24**2] = 255
        r_sh = np.hypot((xx - 80) / 38.0, (yy - 118) / 16.0)
        shadow = np.maximum(shadow, np.clip(np.rint(52.0 * np.exp(-2.4 * r_sh**2)), 0, 255).astype(np.uint8))
        # 5. Attached soft glow
        r_gl = np.hypot(xx - 80, yy - 80)
        glow = np.clip(np.rint(255.0 * np.exp(-(np.maximum(0.0, r_gl - 20.0) / 16.0) ** 2)), 0, 255).astype(np.uint8)
        # 6. Fully opaque and fully empty
        opaque = np.full((32, 32), 255, np.uint8)
        empty = np.zeros((32, 32), np.uint8)

        for name, alpha in (
            ("aa_circle", aa),
            ("glass", glass),
            ("smoke_only", smoke),
            ("detached_shadow", shadow),
            ("attached_glow", glow),
            ("opaque", opaque),
            ("empty", empty),
        ):
            with self.subTest(case=name):
                out = cutout.clean_alpha_haze(alpha)
                np.testing.assert_array_equal(out, alpha)

    def test_detached_specks_go_to_zero_without_touching_subject(self):
        clean = self._circle(160)
        hazy = clean.copy()
        # Plant a handful of isolated specks away from the subject
        hazy[10:13, 12:15] = 2
        hazy[140:142, 130:133] = 6
        hazy[20, 140] = 8
        out = cutout.clean_alpha_haze(hazy)
        np.testing.assert_array_equal(out, clean)

    def test_detached_soft_details_above_the_haze_range_survive(self):
        for n in (16, 32, 64, 200):
            with self.subTest(size=n):
                alpha = np.zeros((n, n), np.uint8)
                alpha[2:6, 2:6] = 255
                alpha[-4:-2, 2:6] = 23  # Detached veil or soft shadow.
                alpha[-3, 1] = 4       # Its faint edge.
                alpha[2:6, -3] = 12   # Thin translucent rigging.
                alpha[-4, -4] = 15    # A detached spark.
                np.testing.assert_array_equal(cutout.clean_alpha_haze(alpha), alpha)

    def test_entirely_faint_matte_does_not_infer_a_subject(self):
        alpha = np.zeros((64, 64), np.uint8)
        alpha[4:8, 4:8] = 8
        alpha[30:40, 30:40] = 3
        np.testing.assert_array_equal(cutout.clean_alpha_haze(alpha), alpha)

    def test_connected_weak_line_above_the_measured_floor_is_preserved(self):
        clean = np.zeros((128, 128), np.uint8)
        clean[56:72, 56:72] = 255
        clean[63, 72] = 2  # Weak joint to the rest of the line.
        clean[63, 73:105] = 7
        alpha = clean.copy()
        alpha[::4, ::4] = np.maximum(alpha[::4, ::4], 2)
        result = cutout.clean_alpha_haze(alpha)
        np.testing.assert_array_equal(result[clean > 0], clean[clean > 0])
        self.assertEqual(result[0, 0], 0)

    def test_authored_alpha_preserves_intentional_faint_pixels(self):
        rgba = np.zeros((16, 16, 4), np.uint8)
        rgba[5:11, 5:11] = (110, 50, 140, 255)
        rgba[1:3, 10:14] = (110, 50, 140, 5)
        np.testing.assert_array_equal(
            cutout.finalize_rgba(rgba, rgba[..., 3] / 255, engine="alpha"), rgba
        )

    def test_neural_soft_cutout_cleans_once_and_keeps_faint_correction(self):
        runner = registry.run_module("cutout")
        rgba = np.zeros((32, 32, 4), np.uint8)
        rgba[9:19, 9:19] = (110, 50, 140, 255)
        rgba[2, 2] = (110, 50, 140, 4)
        correction = np.zeros_like(rgba)
        correction[2, 27] = (255, 255, 255, 4)

        def fake_extract(items, **options):
            item = items[0]
            settings = {"clean_haze": item["clean_haze"]} if "clean_haze" in item else {}
            out = cutout.finalize_rgba(rgba, rgba[..., 3] / 255, engine=options["engine"], **settings)
            Image.fromarray(out).save(item["out_cutout"])

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            Image.fromarray(rgba).save(base / "src.png")
            Image.fromarray(correction).save(base / "correction.png")
            with mock.patch.object(cutout, "extract_batch", side_effect=fake_extract), mock.patch.object(
                cutout, "clean_alpha_haze", wraps=cutout.clean_alpha_haze
            ) as clean:
                path = runner.run(
                    {"kind": "cutout", "engine": "feynobg", "input": "src.png", "correction": "correction.png"},
                    base, lambda v: base / v, None,
                )
                with Image.open(path) as image:
                    alpha = np.asarray(image.getchannel("A"))
                self.assertEqual((clean.call_count, int(alpha[2, 2]), int(alpha[2, 27])), (1, 0, 4))

    def test_layer_assembly_receives_raw_model_coverage(self):
        import layer_steps
        from layerset import LayerSet

        rgba = np.full((32, 32, 4), (110, 50, 140, 0), np.uint8)
        rgba[10:20, 10:20, 3] = 255
        rgba[6, 25, 3] = 5
        raw_matte = rgba[..., 3]
        guide = np.zeros(raw_matte.shape, np.uint8)
        guide[raw_matte == 255] = 255
        guide[6, 25] = 128
        rows = [{"name": "veil", "role": "element", "mask": raw_matte / 255, "trimap": guide}]

        def fake_extract(items, **_kwargs):
            for item in items:
                with Image.open(item["input"]) as picture:
                    self.assertEqual(picture.size, (32, 32))
                alpha = cutout.clean_alpha_haze(raw_matte) if item.get("clean_haze", True) else raw_matte
                Image.fromarray(alpha).save(item["out_mask"])

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cutout, "extract_batch", side_effect=fake_extract):
            layer_steps.edge(rgba, rows, tmp, engine="feynobg")
        part = rgba.copy()
        part[..., 3] = np.rint(rows[0]["alpha"] * 255).astype(np.uint8)
        stack = LayerSet(32, 32)
        stack.add("veil", part)
        self.assertEqual(stack.composite()[6, 25].tolist(), [110, 50, 140, 5])

    def test_measured_veil_breaks_percolation_haze_and_adapts_to_picture_floor(self):
        rng = np.random.default_rng(7)
        clean = self._circle(200, radius=42.0)

        # Two different noise levels: a 1..2 floor vs a 1..6 floor (measured per picture, not fixed)
        for lo, hi in ((1, 3), (1, 7)):
            with self.subTest(noise_range=(lo, hi)):
                haze = np.where(rng.random(clean.shape) < 0.25, rng.integers(lo, hi, size=clean.shape), 0).astype(np.uint8)
                # Connect a sprawling bridge of haze directly onto the subject edge
                haze[98:104, 140:195] = hi - 1
                hazy = np.maximum(clean, haze)
                out = cutout.clean_alpha_haze(hazy)
                # Far background (> 4 px from clean subject) must be completely zero
                yy, xx = np.mgrid[:200, :200]
                far_bg = np.hypot(xx - 100.0, yy - 100.0) > 48.0
                self.assertEqual(int((out[far_bg] > 0).sum()), 0)
                # Entire subject core (alpha > hi) must stay intact
                self.assertEqual(int(((clean > hi) & (out != clean)).sum()), 0)

    def test_contiguous_full_canvas_low_alpha_floor_is_cleared(self):
        rng = np.random.default_rng(11)
        clean = self._circle(200, radius=40.0)
        # Zero exact-0 pixels anywhere: 1..2 carpet covers the entire canvas (single component)
        carpet = rng.integers(1, 3, size=clean.shape, dtype=np.uint8)
        hazy = np.maximum(clean, carpet)
        self.assertGreater(int(hazy.min()), 0)
        out = cutout.clean_alpha_haze(hazy)
        yy, xx = np.mgrid[:200, :200]
        far_bg = np.hypot(xx - 100.0, yy - 100.0) > 48.0
        self.assertEqual(int((out[far_bg] > 0).sum()), 0)
        self.assertEqual(int(((clean > 4) & (out != clean)).sum()), 0)

    def test_hair_fur_glass_smoke_glow_and_soft_shadow_stay_under_haze(self):
        rng = np.random.default_rng(19)
        h, w = 256, 256
        yy, xx = np.mgrid[:h, :w]
        haze = np.where(rng.random((h, w)) < 0.14, rng.integers(1, 4, size=(h, w)), 0).astype(np.uint8)

        # Hair & fur strands extending 55 px out from core
        hair = np.zeros((h, w), np.uint8)
        hair[(xx - 128) ** 2 + (yy - 128) ** 2 <= 36**2] = 255
        for ang in np.linspace(-0.7, 0.7, 11):
            for t in range(36, 92):
                x = int(round(128 + t * np.cos(ang)))
                y = int(round(128 + t * np.sin(ang) + 4 * np.sin(t / 10.0)))
                hair[y, x] = max(hair[y, x], int(max(12, 180 * (1 - (t - 36) / 60.0))))
        out_hair = cutout.clean_alpha_haze(np.maximum(hair, haze))
        self.assertEqual(int(((hair > 5) & (out_hair == 0)).sum()), 0)
        self.assertEqual(int(((hair == 0) & (out_hair > 0) & (np.hypot(xx - 128, yy - 128) > 100)).sum()), 0)

        # Detached soft shadow + haze
        sh = np.zeros((h, w), np.uint8)
        sh[(xx - 128) ** 2 + (yy - 82) ** 2 <= 30**2] = 255
        rs = np.hypot((xx - 128) / 50.0, (yy - 184) / 20.0)
        sh = np.maximum(sh, np.clip(np.rint(55.0 * np.exp(-2.4 * rs**2)), 0, 255).astype(np.uint8))
        out_sh = cutout.clean_alpha_haze(np.maximum(sh, haze))
        self.assertEqual(int(((sh > 5) & (out_sh == 0)).sum()), 0)
        self.assertEqual(int((out_sh[:30, :30] > 0).sum()), 0)

        # Attached translucent glass + smoke + glow under haze
        r_gl = np.hypot(xx - 128, yy - 128)
        glow = np.clip(np.rint(255.0 * np.exp(-(np.maximum(0.0, r_gl - 28.0) / 22.0) ** 2)), 0, 255).astype(np.uint8)
        out_glow = cutout.clean_alpha_haze(np.maximum(glow, haze))
        self.assertEqual(int(((glow > 5) & (out_glow == 0)).sum()), 0)
        self.assertEqual(int((out_glow[:25, :25] > 0).sum()), 0)

    def test_scipy_fallback_matches_cv2_exactly(self):
        rng = np.random.default_rng(23)
        clean = self._circle(128, radius=28.0)
        haze = np.where(rng.random(clean.shape) < 0.2, rng.integers(1, 4, size=clean.shape), 0).astype(np.uint8)
        hazy = np.maximum(clean, haze)
        via_cv2 = cutout.clean_alpha_haze(hazy)

        real_import = builtins.__import__

        def no_cv2(name, *args, **kwargs):
            if name == "cv2":
                raise ImportError("simulated missing cv2")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=no_cv2):
            via_scipy = cutout.clean_alpha_haze(hazy)
        np.testing.assert_array_equal(via_scipy, via_cv2)

    def test_floor_distance_boundary_matches_euclidean_threshold(self):
        from scipy import ndimage

        core = np.zeros((61, 61), bool)
        core[30, 30] = True
        np.testing.assert_array_equal(
            cutout._distance_to_true(core) > 20, ndimage.distance_transform_edt(~core) > 20
        )

    def _smoky(self):
        """A subject, a faint plume tied to it, and sparks and noise too faint to tell from haze."""
        rgba = np.full((160, 160, 4), 200, np.uint8)
        rgba[..., 3] = self._circle()
        rgba[4:7, 4:150:3, 3] = 5
        return rgba

    def test_one_job_can_switch_the_cleaning_off_and_the_result_counts_it(self):
        rgba = self._smoky()
        faint = int(((rgba[..., 3] > 0) & (rgba[..., 3] <= 8)).sum())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.fromarray(rgba).save(root / "in.png")
            import capabilities.cutout.run as runner
            for engine, extra in (("birefnet", {}), ("birefnet", {"despill": True}), ("flat", {})):
                kept = {}
                for clean in (True, False):
                    dest = root / f"{engine}-{len(extra)}-{clean}"
                    dest.mkdir()

                    def render(_graph):
                        Image.fromarray(rgba).save(dest / "pass-01.png")
                        return dest / "pass-01.png"

                    step = {"kind": "cutout", "engine": engine, "input": str(root / "in.png"), "seed": 1,
                            "clean_haze": clean, **extra}
                    with self.subTest(engine=engine, extra=extra, clean=clean), \
                            mock.patch.object(cutout, "cpu_raw_alpha", return_value=(rgba[..., 3] / 255.0, None)):
                        path = runner.run(step, dest, Path, render)
                        with Image.open(path) as image:
                            kept[clean] = np.asarray(image)[..., 3]
                        said = cutout.warnings(dest)
                        if clean:
                            cleared = int(((rgba[..., 3] > 0) & (kept[True] == 0)).sum())
                            self.assertGreater(cleared, 100)
                            self.assertLessEqual(cleared, faint)
                            self.assertIn(f"{cleared} pixels", said[0])
                            self.assertIn("clean_haze=false", said[0])
                        else:
                            np.testing.assert_array_equal(kept[False], rgba[..., 3])
                            self.assertEqual(said, [])

    def test_a_drawn_cutout_can_keep_its_haze_and_counts_what_went(self):
        rgba = self._smoky()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pass-01.png"
            Image.fromarray(rgba).save(path)
            before = path.read_bytes()
            with mock.patch.object(cutout, "restore_drawn", return_value=None):
                self.assertEqual(visual._keep_drawn_parts(path, haze=False), 0)
                self.assertEqual(path.read_bytes(), before)
                self.assertGreater(visual._keep_drawn_parts(path), 100)

    def test_a_cut_out_pose_is_cleaned_with_its_tries_and_its_batch(self):
        import contract

        rgba = self._smoky()
        for batch in (1, 2):
            for clean in (True, False):
                with self.subTest(batch=batch, clean=clean), tempfile.TemporaryDirectory() as folder:
                    dest = Path(folder)

                    def render(_graph):
                        for place in contract.batch_dirs(dest, batch):
                            place.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(rgba).save(place / "pass-01.png")
                        Image.fromarray(rgba).save(dest / "try-01.png")
                        return dest / "pass-01.png"

                    step = {"kind": "pose", "prompt": "an adult baker", "seed": 1, "cutout": True, "batch_size": batch, "clean_haze": clean}
                    with mock.patch("pose_check.draw", side_effect=lambda _j, _p, _d, render, graph: render(graph)):
                        visual.visual(step, dest, str, render)
                    for path in (dest / "try-01.png", *(place / "pass-01.png" for place in contract.batch_dirs(dest, batch))):
                        with Image.open(path) as image:
                            self.assertEqual(bool(np.asarray(image)[5, :, 3].any()), not clean, path)
                    self.assertEqual(bool(cutout.warnings(dest)), clean)

    def test_layer_edges_count_the_haze_and_can_keep_it(self):
        import layer_matte

        source = np.full((160, 160, 4), 255, np.uint8)
        mask = (self._circle() >= 128).astype(np.float32)
        raw = self._smoky()[..., 3]

        def matte(items, **_):
            for item in items:
                self.assertIs(item["clean_haze"], False)
                Image.fromarray(raw).save(item["out_mask"])

        for clean in (True, False):
            with self.subTest(clean=clean), tempfile.TemporaryDirectory() as folder, \
                    mock.patch.object(cutout, "extract_batch", side_effect=matte):
                row = {"name": "a", "role": "element", "mask": mask, "trimap": np.full(mask.shape, 128, np.uint8)}
                note = layer_matte.refine([(source, [row])], engine="birefnet_dynamic", workdir=Path(folder),
                                          clean_haze=clean)[0]["refined"][0]
                self.assertEqual(bool(row["alpha"][5].any()), not clean)
                self.assertEqual(note.get("haze_cleared_px", 0) > 100, clean)

    def test_the_switch_is_checked_and_finishing_is_explicit(self):
        import contract
        import steer

        picture = {"kind": "image", "engine": "klein", "prompt": "a spark", "seed": 1}
        contract.settings({**picture, "cutout": True, "clean_haze": False})
        for bad in ({"clean_haze": False}, {"cutout": True, "clean_haze": 0}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "clean_haze"):
                contract.settings({**picture, **bad})
        brief = {"goal": "prop", "cutout": True, "prompt": "a spark", "seed": 1, "engine": "klein"}
        for finish, kinds in ((False, ["prop"]), (True, ["prop", "qacheck", "edit"])):
            job = steer.expand({**brief, "finish": finish, "clean_haze": False})
            self.assertEqual([step["kind"] for step in job["steps"]], kinds)
            self.assertIs(job["steps"][0]["clean_haze"], False)

    def test_direct_visual_cutout_cleans_model_alpha(self):
        rgba = np.zeros((64, 64, 4), np.uint8)
        rgba[25:40, 25:40] = (190, 40, 75, 255)
        rgba[4, 4] = (190, 40, 75, 3)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            path = dest / "result.png"
            Image.fromarray(rgba).save(path)
            with mock.patch.object(visual, "matte", side_effect=lambda g, node, j: node):
                got = visual.visual(
                    {"kind": "cutout", "engine": "birefnet", "input": "result.png"},
                    dest, lambda p: dest / p, lambda _graph: path,
                )
            with Image.open(got) as out:
                self.assertEqual(out.getpixel((4, 4)), (0, 0, 0, 0))

    def test_finalize_rgba_and_comfy_passthrough_and_visual_cutout_all_clean_haze(self):
        # 1. finalize_rgba zeroes haze alpha AND cleared pixel RGB even with despill=False
        src = np.full((64, 64, 4), (40, 120, 200, 255), np.uint8)
        raw_a = np.zeros((64, 64), np.float32)
        raw_a[20:44, 20:44] = 1.0
        raw_a[4:7, 4:7] = 2.0 / 255.0  # detached haze speck
        out = cutout.finalize_rgba(src, raw_a, engine="birefnet", despill=False)
        self.assertEqual(int(out[5, 5, 3]), 0)
        self.assertEqual(out[5, 5, :3].tolist(), [0, 0, 0])
        self.assertEqual(int(out[30, 30, 3]), 255)

        # 2. ComfyUI birefnet no-postproc runner preserves exact PNG bytes on clean render, cleans hazy render
        runner = registry.run_module("cutout")
        stamp = PngImagePlugin.PngInfo()
        stamp.add_text("comment", "comfy-original")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            Image.new("RGB", (64, 64), (10, 20, 30)).save(base / "src.png")

            clean_rgba = np.zeros((64, 64, 4), np.uint8)
            clean_rgba[20:44, 20:44] = (200, 100, 50, 255)
            hazy_rgba = clean_rgba.copy()
            hazy_rgba[3:6, 3:6] = (90, 90, 90, 2)

            for name, arr, expect_exact_bytes in (("clean", clean_rgba, True), ("hazy", hazy_rgba, False)):
                dest = base / name
                dest.mkdir()
                ref = base / f"{name}_ref.png"
                Image.fromarray(arr, "RGBA").save(ref, pnginfo=stamp)

                def fake_comfy(job, dest_dir, resolve, render_call, _arr=arr):
                    out_p = dest_dir / "pass-01.png"
                    Image.fromarray(_arr, "RGBA").save(out_p, pnginfo=stamp)
                    return out_p

                with mock.patch.object(visual, "visual", fake_comfy):
                    runner.run(
                        {"kind": "cutout", "engine": "birefnet", "input": "src.png"},
                        dest,
                        lambda v: base / str(v),
                        mock.Mock(),
                    )
                if expect_exact_bytes:
                    self.assertEqual((dest / "pass-01.png").read_bytes(), ref.read_bytes())
                else:
                    with Image.open(dest / "pass-01.png") as im:
                        got = np.asarray(im)
                    self.assertEqual(int(got[4, 4, 3]), 0)
                    self.assertEqual(got[4, 4, :3].tolist(), [0, 0, 0])
                    self.assertEqual(int(got[30, 30, 3]), 255)

            # 3. visual._keep_drawn_parts preserves clean PNG bytes and cleans hazy PNG
            clean_v = base / "vis_clean.png"
            hazy_v = base / "vis_hazy.png"
            Image.fromarray(clean_rgba, "RGBA").save(clean_v, pnginfo=stamp)
            clean_bytes = clean_v.read_bytes()
            Image.fromarray(hazy_rgba, "RGBA").save(hazy_v, pnginfo=stamp)

            visual._keep_drawn_parts(clean_v)
            self.assertEqual(clean_v.read_bytes(), clean_bytes)
            visual._keep_drawn_parts(hazy_v)
            with Image.open(hazy_v) as im:
                got_v = np.asarray(im)
            self.assertEqual(int(got_v[4, 4, 3]), 0)
            self.assertEqual(got_v[4, 4, :3].tolist(), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
