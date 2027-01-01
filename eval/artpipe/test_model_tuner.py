"""Fast offline unit tests for `./art tune`, `tune_metrics`, ComfyUI sampling nodes, and host-relative hardware rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from unittest.mock import MagicMock, Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import host_info
import model_profiles as profiles
import model_tuner
import tune_metrics
import visual


class TestSubjectSetConsistency(unittest.TestCase):
    def test_flags_the_foreign_member_and_passes_a_consistent_batch(self):
        rng = np.random.default_rng(3)
        base = rng.normal(size=1024)
        same = [{"cls": base + 0.4 * rng.normal(size=1024)} for _ in range(4)]
        self.assertTrue(tune_metrics.subject_set_consistency(same)["pass"])
        odd = [*same[:3], {"cls": rng.normal(size=1024)}]
        res = tune_metrics.subject_set_consistency(odd)
        self.assertFalse(res["pass"])
        self.assertEqual(res["outlier"], 3)
        with self.assertRaises(ValueError):
            tune_metrics.subject_set_consistency(same[:2])


class TestSiglipMatch(unittest.TestCase):
    def _near(self, base, rng, noise=0.25):
        return base + noise * np.linalg.norm(base) / np.sqrt(len(base)) * rng.normal(size=len(base))

    def test_reference_match_and_set_consistency_use_the_fixed_centre(self):
        rng = np.random.default_rng(5)
        centre = np.asarray(tune_metrics.siglip_constants()["centre"])
        self.assertEqual(centre.shape, (1152,))
        base = centre + rng.normal(size=1152)
        other = centre + rng.normal(size=1152)
        self.assertTrue(tune_metrics.siglip_reference_match(self._near(base, rng), base)["pass"])
        self.assertFalse(tune_metrics.siglip_reference_match(other, base)["pass"])
        batch = np.stack([self._near(base, rng) for _ in range(3)])
        self.assertTrue(tune_metrics.siglip_set_consistency(batch)["pass"])
        odd = np.concatenate([batch[:2], other[None]])
        res = tune_metrics.siglip_set_consistency(odd)
        self.assertFalse(res["pass"])
        self.assertEqual(res["outlier"], 2)
        with self.assertRaises(ValueError):
            tune_metrics.siglip_set_consistency(batch[:2])

    def test_constants_name_their_provenance(self):
        c = tune_metrics.siglip_constants()
        self.assertEqual(c["schema"], "artpipe.siglip_match/1")
        self.assertGreater(c["match_min_cosine"], c["set_min_member_cosine"] - 1e-9)


class TestRefsTuning(unittest.TestCase):
    def test_cases_condition_on_the_reference_and_edit_uses_the_caller_prompt(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.png", Path(d) / "b.png"
            Image.new("RGB", (300, 400), (200, 10, 10)).save(a)
            Image.new("RGB", (400, 300), (10, 10, 200)).save(b)
            cases = model_tuner.cases_from_refs([a, b], "same subject, new pose")
            self.assertEqual(len(cases), 2)
            self.assertTrue(all(c["conditioning"] == "references" and c["width"] % 16 == 0 for c in cases))
            img = model_tuner._build_step_for_cell({"kind": "image", "engine": "klein", "model": "klein", "settings": {}}, cases[0], 1, "s")
            self.assertEqual(img["references"], ["a.png"])
            self.assertEqual(img["prompt"], "same subject, new pose")
            edit = model_tuner._build_step_for_cell({"kind": "edit", "engine": "klein", "model": "qwenedit", "settings": {}}, cases[0], 1, "s")
            self.assertEqual(edit["prompt"], "same subject, new pose")
            with self.assertRaises(ValueError):
                model_tuner.cases_from_refs([a, a])
            with self.assertRaises(ValueError):
                model_tuner.cases_from_refs([Path(d) / "missing.png"])


class TestRefsLikenessNeverGates(unittest.TestCase):
    def test_refs_likeness_is_advisory_and_outside_the_quality_score(self):
        health = {"checks": [{"name": "clipping", "pass": True}], "health_score": 0.9}
        far = dict(d_cos=0.1, d_lp=0.9, ok_d=0.9, is_edit=False)
        checks, passed, q = model_tuner._cell_score(health, **far, refs_case=True)
        self.assertTrue(passed)
        self.assertEqual(q, 0.9)
        self.assertTrue(all(c.get("advisory") for c in checks if c["name"] != "clipping"))
        self.assertEqual(q, model_tuner._cell_score(health, d_cos=0.99, d_lp=0.0, ok_d=0.0, is_edit=False, refs_case=True)[2])
        _, passed_8, _ = model_tuner._cell_score(health, **far, refs_case=False)
        self.assertFalse(passed_8)
        boundary, passed, score = model_tuner._cell_score(
            health, d_cos=0.42, d_lp=0.4, ok_d=0.34, is_edit=False, refs_case=False,
        )
        self.assertEqual(boundary[-2], {
            "name": "dinov3_ref_cosine", "value": 0.42, "op": ">=", "limit": 0.42,
            "unit": "cosine", "pass": True,
        })
        self.assertEqual(boundary[-1], {
            "name": "ms_oklab_dist", "value": 0.34, "op": "<=", "limit": 0.34,
            "unit": "oklab", "pass": True,
        })
        self.assertTrue(passed)
        self.assertEqual(score, 0.672)

    def test_describe_reports_advisory_likeness_and_set_consistency(self):
        doc = model_tuner.describe()
        self.assertEqual(doc["refs"]["decides_by"], "render health only")
        self.assertIn("likeness", doc["refs"]["advisory_measures"])
        self.assertIn("subject_set_consistency", doc["advisory_measures"])
        self.assertIn("none adopted", doc["advisory_measures"]["style_encoders"])


class TestTuneMetricsAndPairedStats(unittest.TestCase):
    def test_oklab_distinguishes_saturated_primaries_at_all_scales(self):
        from PIL import Image

        red = Image.new("RGB", (19, 23), (255, 0, 0))
        blue = Image.new("RGB", (23, 19), (0, 0, 255))
        black = Image.new("RGB", (19, 23), (0, 0, 0))
        white = Image.new("RGB", (19, 23), (255, 255, 255))
        self.assertEqual(tune_metrics.ms_oklab_distance(red, red), 0.0)
        self.assertEqual(tune_metrics.ms_oklab_distance(black, white), .33333)
        self.assertEqual(tune_metrics.ms_oklab_distance(red, blue), .29021)

    def test_health_reports_limits_and_detects_alternating_columns(self):
        stripe = np.repeat(np.tile([96, 160], (32, 16))[..., None], 3, axis=2).astype(np.uint8)
        with patch("refbrief_image.sharpness", return_value={"ratio": .45}):
            health = tune_metrics.measure_render_health(stripe)
        self.assertFalse(health["ok"])
        self.assertEqual(health["fails"], ["checkerboard_artifact"])
        self.assertEqual(health["metrics"], {
            "mean_luma": 128.0, "dynamic_range": 64.0, "p98_chroma": 0.0, "hf_chroma": 0.0,
            "vae_grid8_ratio": 1.0, "checkerboard_flip_rate": 1.0, "clipped_rgb_share": 0.0,
            "laplacian_var": 16384.0, "sharpness": .45,
        })
        checks = {row["name"]: row for row in health["checks"]}
        for name, value, op, limit, unit, passed in (
            ("dynamic_range_min", 64.0, ">=", 45.0, "levels", True),
            ("mean_luma_min", 128.0, ">=", 10.0, "levels", True),
            ("hf_chroma_max", 0.0, "<=", 6.5, "lab", True),
            ("p98_chroma_max", 0.0, "<=", 98.0, "lab", True),
            ("noise_sharpness_max", .45, "<=", .45, "ratio", True),
            ("laplacian_var_min", 16384.0, ">=", 25.0, "var", True),
            ("checkerboard_max", 1.0, "<=", .54, "rate", False),
        ):
            with self.subTest(check=name):
                self.assertEqual(checks[name], {
                    "name": name, "value": value, "op": op, "limit": limit, "unit": unit, "pass": passed,
                })
        self.assertEqual(health["health_score"], .55)

    def test_health_boundaries_and_vae_grid_contrast(self):
        stripe = np.repeat(np.repeat(np.array([100, 145, 100, 145], np.uint8), 8)[None, :, None], 32, axis=0)
        stripe = np.repeat(stripe, 3, axis=2)
        health = tune_metrics.measure_render_health(stripe)
        self.assertEqual(health["metrics"]["dynamic_range"], 45.0)
        self.assertEqual(health["metrics"]["vae_grid8_ratio"], 180.0)
        self.assertEqual(health["fails"], ["vae_grid8_max"])

    def test_health_separates_sparse_clipping_from_high_chroma_percentile(self):
        frame = np.full((64, 64, 3), 128, dtype=np.uint8)
        frame[26:34, 27:37] = (255, 0, 0)
        report = tune_metrics.measure_render_health(frame)
        self.assertEqual(report["fails"], ["clipped_rgb_max"])
        self.assertEqual(report["metrics"]["p98_chroma"], 0.0)
        self.assertEqual(report["metrics"]["hf_chroma"], .467)
        self.assertEqual(report["metrics"]["clipped_rgb_share"], .0195)
        self.assertEqual(report["metrics"]["mean_luma"], 126.56)
        self.assertEqual(next(row["value"] for row in report["checks"] if row["name"] == "mean_luma_min"), 126.56)
        self.assertEqual(report["health_score"], .3962)

    def test_tuning_calibration_metadata_includes_units_and_targets(self):
        for name, limit, unit, target in (
            ("dynamic_range_min", 45.0, "luma_levels", "blank_or_cfg_collapse"),
            ("mean_luma_min", 10.0, "luma_levels", "black_nan_collapse"),
            ("mean_luma_max", 246.0, "luma_levels", "white_burn_collapse"),
            ("vae_grid8_max", 1.6, "ratio", "wrong_vae_grid"),
            ("dinov3_ref_cosine_min", .42, "cosine", "semantic_or_style_collapse"),
            ("dinov3_edit_cosine_min", .62, "cosine", "edit_identity_loss"),
        ):
            with self.subTest(name=name):
                self.assertEqual(tune_metrics.VALIDATED_LIMITS[name], {
                    "limit": limit, "op": ">=" if name.endswith("_min") else "<=", "unit": unit, "targets": target,
                })

    def test_embedding_scores_match_known_orthogonal_vectors_and_patch_distances(self):
        a = {"cls": np.array([1., 0.]), "patches": np.array([[[1., 0.], [0., 1.]]])}
        b = {"cls": np.array([0., 1.]), "patches": np.array([[[0., 1.], [0., 1.]]])}
        self.assertEqual(tune_metrics.dinov3_cosine(a, b), 0.0)
        self.assertEqual(tune_metrics.dinov3_lpips(a, b), .5)
        self.assertEqual(tune_metrics.subject_set_consistency([a, a, b]), {
            "pass": False, "weakest_member_cosine": 0.0, "limit": .569,
            "member_cosine": [.5, .5, 0.0], "outlier": 2, "mean_pair_cosine": .3333,
        })
        constants = {"centre": [10, 20], "match_min_cosine": .6, "set_min_member_cosine": .5}
        with patch.object(tune_metrics, "siglip_constants", return_value=constants):
            batch = [[15, 20], [12, 20], [10, 23]]
            np.testing.assert_array_equal(tune_metrics.siglip_unit(batch), [[1, 0], [1, 0], [0, 1]])
            self.assertEqual(tune_metrics.siglip_reference_match([15, 20], [13, 24]), {
                "pass": True, "cosine": .6, "limit": .6, "measure": "siglip_so400m",
            })
            self.assertEqual(tune_metrics.siglip_set_consistency(batch), {
                "pass": False, "weakest_member_cosine": 0.0, "limit": .5,
                "member_cosine": [.5, .5, 0.0], "outlier": 2, "measure": "siglip_so400m",
            })

    def test_dinov3_extracts_rgb_in_order_and_returns_spatial_features(self):
        from PIL import Image

        def extract(batch):
            cls, patches = Mock(), Mock()
            cls.cpu.return_value.numpy.return_value = batch[:, :, 0, 0]
            patches.cpu.return_value.numpy.return_value = batch[:, None, None, :, 0, 0]
            return cls, patches

        torch = MagicMock()
        torch.from_numpy.side_effect = lambda values: values
        torch.stack.side_effect = lambda values, dim: Mock(**{"to.return_value": np.stack(values, axis=dim)})
        model = Mock(side_effect=extract)
        with (tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"torch": torch}),
              patch.object(tune_metrics, "_load_dinov3_model", return_value=(model, ("cpu", "float")))):
            weight = Path(folder) / "fixture.safetensors"
            red = np.full((10, 16, 4), (255, 0, 0, 64), dtype=np.uint8)
            green = Image.new("RGB", (12, 18), (0, 255, 0))
            blue = Path(folder) / "blue.png"
            Image.new("RGB", (8, 8), (0, 0, 255)).save(blue)
            with self.assertRaisesRegex(FileNotFoundError, "DINOv3 weights missing"):
                tune_metrics.extract_dinov3_features([red], weights_path=weight)
            weight.touch()
            result = tune_metrics.extract_dinov3_features([red, green, blue], weights_path=weight, batch_size=2)
        expected = (np.eye(3) - [.485, .456, .406]) / [.229, .224, .225]
        np.testing.assert_allclose(np.stack([item["cls"] for item in result]), expected, atol=1e-6)
        for item, row in zip(result, expected):
            self.assertEqual(item["patches"].dtype, np.float16)
            np.testing.assert_allclose(item["patches"], row[None, None, :], atol=.001)
        self.assertEqual([call.args[0].shape for call in model.call_args_list], [(2, 3, 224, 224), (1, 3, 224, 224)])

    def test_siglip_embeddings_load_only_local_weights_and_batch_rgb_inputs(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            model_path = home / tune_metrics.siglip_constants()["model_dir"]
            model_path.mkdir(parents=True)
            self.assertIsNone(tune_metrics.siglip_model_dir(home))
            (model_path / "model.safetensors").touch()
            self.assertEqual(tune_metrics.siglip_model_dir(home), model_path)
            transformers, torch = Mock(), MagicMock()
            factory = transformers.SiglipModel.from_pretrained
            model = factory.return_value.eval.return_value.to.return_value
            processor = transformers.AutoProcessor.from_pretrained.return_value
            processor.return_value = {"pixel_values": Mock()}
            outputs = [Mock(), Mock()]
            outputs[0].pooler_output.float.return_value.cpu.return_value.numpy.return_value = np.ones((8, 2))
            outputs[1].pooler_output.float.return_value.cpu.return_value.numpy.return_value = np.zeros((1, 2))
            model.get_image_features.side_effect = outputs
            image = Image.new("RGBA", (3, 3))
            with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
                self.assertEqual(tune_metrics.extract_siglip_embeddings([], home=home).shape, (0, 1152))
                embeddings = tune_metrics.extract_siglip_embeddings([image] * 9, home=home, device_pref="cpu")
            factory.assert_called_once_with(str(model_path), use_safetensors=True, local_files_only=True)
            transformers.AutoProcessor.from_pretrained.assert_called_once_with(str(model_path), local_files_only=True)
        self.assertEqual(embeddings.dtype, np.float32)
        np.testing.assert_array_equal(embeddings, [[1., 1.]] * 8 + [[0., 0.]])
        self.assertEqual([len(call.kwargs["images"]) for call in processor.call_args_list], [8, 1])
        self.assertTrue(all(im.mode == "RGB" for call in processor.call_args_list for im in call.kwargs["images"]))

    def test_paired_comparison_matches_seed_and_bootstraps_case_clusters(self):
        rows = [
            {"case": "a", "seed": seed, "pass": True, "quality_score": .75}
            for seed in (1, 2, 3)
        ] + [{"case": "b", "seed": 1, "pass": False, "quality_score": .5}]
        incumbent = [{**r, "pass": not r["pass"], "quality_score": .625} for r in rows]
        unmatched = {"case": "a", "seed": 99, "pass": True, "quality_score": 1.0}
        result = tune_metrics.paired_compare(rows + [unmatched], incumbent, cand_gpu_s=8, inc_gpu_s=10)
        self.assertEqual(result["paired_cases"], 2)
        self.assertEqual(result["paired_cells"], 4)
        self.assertEqual(result["pass_rate_delta"], .5)
        self.assertEqual(result["pass_rate_ci95"], [-1.0, 1.0])
        self.assertEqual(result["quality_delta"], .0625)
        self.assertEqual(result["quality_ci95"], [-.125, .125])
        self.assertEqual(result["sign_test_pass"], {"wins": 3, "ties": 0, "losses": 1, "p_value": .625})
        self.assertEqual(result["sign_test_quality"], {"wins": 3, "losses": 1, "p_value": .625})
        self.assertFalse(result["promote"])
        single = tune_metrics.paired_compare(rows[:1], incumbent[:1])
        self.assertEqual(single["pass_rate_ci95"], [1.0, 1.0])
        self.assertEqual(tune_metrics.paired_compare([unmatched], incumbent), {
            "paired_cells": 0, "promote": False, "mode": "no_overlap",
            "reason": "no overlapping (case, seed) cells",
        })

    def test_paired_promotion_boundaries_and_neutral_quality_ties(self):
        rows = [{"case": "a", "pass": True, "quality_score": 1.0},
                {"case": "b", "pass": False, "quality_score": 0.0}]
        speed_win = tune_metrics.paired_compare(rows, rows, cand_gpu_s=3, inc_gpu_s=4)
        self.assertEqual((speed_win["mode"], speed_win["speed_ratio"]), ("pareto_speed_win", .75))
        self.assertIn("25.0% faster", speed_win["reason"])
        self.assertEqual(speed_win["sign_test_pass"], {"wins": 0, "ties": 2, "losses": 0, "p_value": 1.0})
        self.assertEqual(speed_win["sign_test_quality"], {"wins": 0, "losses": 0, "p_value": 1.0})
        self.assertFalse(tune_metrics.paired_compare(rows, rows)["promote"])
        quality_base = [{"case": index, "pass": True, "quality_score": .75} for index in range(6)]
        quality_win = tune_metrics.paired_compare(
            [{**row, "quality_score": .875} for row in quality_base], quality_base,
        )
        self.assertEqual(quality_win["mode"], "quality_score_win")
        self.assertEqual(quality_win["quality_ci95"], [.125, .125])
        self.assertEqual(quality_win["sign_test_quality"], {"wins": 6, "losses": 0, "p_value": .03125})
        one_case = [{"case": "run", "seed": seed, "pass": True, "quality_score": .75} for seed in range(50)]
        faster = [{**row, "quality_score": .74} for row in one_case]
        faster[0]["pass"] = False
        edge = tune_metrics.paired_compare(
            faster, one_case, cand_gpu_s=2, inc_gpu_s=4,
        )
        self.assertEqual((edge["pass_rate_ci95"], edge["quality_ci95"], edge["mode"]),
                         ([-.02, -.02], [-.01, -.01], "pareto_speed_win"))

    def test_bootstrap_handles_empty_single_and_two_value_samples(self):
        self.assertEqual(tune_metrics.bootstrap_mean_ci95([]), [0.0, 0.0])
        self.assertEqual(tune_metrics.bootstrap_mean_ci95([.123456]), [.1235, .1235])
        self.assertEqual(tune_metrics.bootstrap_mean_ci95([.25, .75], seed=11), [.25, .75])

    def test_health_audit_reads_scene_manifest_and_counts_planted_defects(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "scenes"
            scene.mkdir()
            path = scene / "clean.png"
            yy, xx = np.mgrid[:64, :64]
            rgb = np.repeat((80 + (xx + yy) // 2).astype(np.uint8)[..., None], 3, axis=2)
            Image.fromarray(rgb).save(path)
            (scene / "manifest.json").write_text(json.dumps({
                "cases": [{"id": "fixture", "style": "flat_vector", "clean_image": "clean.png"}],
            }), encoding="utf-8")
            with patch.object(tune_metrics, "extract_dinov3_features", side_effect=[
                [{"cls": np.array([1., 0.])}], [{"cls": np.array([.42, 0.])}], [{"cls": np.array([.42, 0.])}],
            ]) as extract:
                with patch.object(tune_metrics, "measure_render_health", wraps=tune_metrics.measure_render_health) as health:
                    result = tune_metrics.audit_checks_on_validation_set(root)
        self.assertEqual(extract.call_args_list[0].args[0], [path])
        self.assertEqual(len(extract.call_args_list[1].args[0]), 1)
        self.assertEqual(len(extract.call_args_list[2].args[0]), 1)
        self.assertEqual(health.call_args_list[1].args[0][0, 0].tolist(), [131, 131, 131])
        np.testing.assert_array_equal(
            np.asarray(extract.call_args_list[2].args[0][0]),
            np.asarray(Image.fromarray(rgb).rotate(2, resample=Image.Resampling.BILINEAR)),
        )
        self.assertEqual((result["clean_n"], result["dinov3_clean_false_fails"]), (1, 0))
        self.assertEqual(result["render_health_clean_false_fail_rate"], 1.0)
        self.assertEqual(result["per_check_clean_false_fails"], {"laplacian_var_min": 1})
        self.assertEqual(result["planted_defects"], {
            **{name: {"planted": 1, "caught": 1, "catch_rate": 1.0} for name in (
                "blank_or_cfg_collapse", "wrong_vae_artifact", "broken_scheduler_noise",
                "understepped_blur",
            )},
            "overdrive_burn": {"planted": 1, "caught": 0, "catch_rate": 0.0},
            "semantic_collapse_dinov3": {"planted": 1, "caught": 0, "catch_rate": 0.0},
        })

    def test_style_validation_scores_separable_styles_and_keeps_tied_encoders_advisory(self):
        styles = ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "pixel_art", "toon_3d")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "exemplars.json"
            objects = root / "objects"
            scenes = root / "scenes"
            objects.mkdir()
            scenes.mkdir()
            exemplars = []
            cases = []
            for index, style in enumerate(styles):
                example = f"exemplar-{index}.png"
                test_image = f"heldout-{index}.png"
                for path in (root / example, objects / test_image, scenes / test_image):
                    path.touch()
                exemplars.append({"id": example, "image": example, "style": style, "subject": "object",
                                  "rights": {"allow_as_generation_reference": False}})
                cases.append({"id": str(index), "image": test_image, "style": style})
            missing = {"id": "missing", "image": "missing.png", "style": styles[0]}
            for folder in (objects, scenes):
                (folder / "manifest.json").write_text(json.dumps({"cases": cases + [missing]}), encoding="utf-8")
            manifest.write_text(json.dumps({"schema": "artpipe.civitai_style_exemplars/1", "exemplars": exemplars}),
                                encoding="utf-8")

            def extract(paths, *, distinct, **kwargs):
                basis = np.eye(len(styles), dtype=np.float32)
                vectors = [basis[int(path.stem.rsplit("-", 1)[1])] if distinct else basis[0] for path in paths]
                return [{"cls": vector, "patches": vector[None, None, :]} for vector in vectors]

            for distinct in (True, False):
                with self.subTest(distinct=distinct):
                    with patch.object(tune_metrics, "extract_dinov3_features",
                                      side_effect=lambda paths, **opts: extract(paths, distinct=distinct, **opts)):
                        result = tune_metrics.validate_style_exemplars(manifest, root, k_values=(1,))
                    self.assertEqual(result["exemplar_subjects"], {"object": 8})
                    self.assertEqual(result["held_out_n"], 16)
                    raw = result["results"]["dinov3_cls_raw"]["k=1"]
                    loo = result["clean_validation_loo_upper_bound"]["dinov3_cls_raw"]
                    self.assertEqual(raw["clean_false_fail_rate"], 0.0)
                    self.assertEqual(loo["clean_false_fail_rate"], 0.0)
                    self.assertEqual((raw["top1_accuracy"], raw["top2_accuracy"]), (1.0, 1.0) if distinct else (.125, .25))
                    self.assertEqual(raw["mean_same_style_cosine"], 1.0)
                    self.assertEqual(raw["mean_other_style_cosine"], 0.0 if distinct else 1.0)
                    self.assertEqual(raw["wrong_style_catch_rate"], 1.0 if distinct else 0.0)
                    self.assertEqual(raw["per_subject_top1"]["scene"]["n"], 8)
                    self.assertEqual(raw["per_style_top1"][styles[0]], {"hit": 2, "n": 2, "rate": 1.0})
                    centered = result["results"]["dinov3_cls_domain_centered"]["k=1"]
                    self.assertEqual(centered["mean_same_style_cosine"], 1.0 if distinct else 0.0)
                    self.assertEqual(centered["mean_other_style_cosine"], -.1429 if distinct else 0.0)
                    self.assertEqual(loo["top1_accuracy"], 1.0 if distinct else .125)
                    self.assertEqual(result["status"], "validated" if distinct else "advisory")
                    self.assertEqual(result["decides_promotions"], distinct)

    def test_translate_civitai_prompt_strips_loras_and_converts_brackets(self):
        raw = "masterpiece, <lora:detail_xl:0.8>, [[soft background]], {sharp eyes}, (hands:1.3)"
        cleaned = tune_metrics.translate_civitai_prompt(raw)
        self.assertNotIn("<lora:", cleaned)
        self.assertIn("(soft background:0.83)", cleaned)
        self.assertIn("(sharp eyes:1.05)", cleaned)
        self.assertIn("(hands:1.3)", cleaned)

    def test_measure_render_health_passes_clean_and_catches_defects(self):
        rng = np.random.default_rng(7)
        # Clean synthetic shaded gradient + smooth circle object
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        bg = 110.0 + 35.0 * (yy / 255.0)
        mask = ((xx - 128.0) ** 2 + (yy - 128.0) ** 2) < (64.0 ** 2)
        r = np.where(mask, 205.0 - 0.4 * (xx - 64.0), bg)
        g = np.where(mask, 145.0 + 0.3 * (yy - 64.0), bg)
        b = np.where(mask, 95.0, bg + 10.0)
        clean = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

        h_clean = tune_metrics.measure_render_health(clean)
        self.assertTrue(h_clean["ok"], f"Unexpected fails on clean synthetic render: {h_clean['fails']}")

        # 1. Flat / CFG-collapse defect
        flat = np.full((256, 256, 3), 127, dtype=np.uint8)
        self.assertIn("dynamic_range_min", tune_metrics.measure_render_health(flat)["fails"])

        # 2. High-frequency Gaussian scheduler noise
        noisy = np.clip(rng.normal(128.0, 70.0, size=(256, 256, 3)), 0, 255).astype(np.uint8)
        nfails = set(tune_metrics.measure_render_health(noisy)["fails"])
        self.assertTrue(nfails & {"noise_sharpness_max", "hf_chroma_max"})

        # 3. Over-driven saturation / RGB rail clipping burn
        burned = clean.copy()
        burned[mask, 0] = 255
        burned[mask, 1] = 0
        burned[mask, 2] = 255
        bfails = set(tune_metrics.measure_render_health(burned)["fails"])
        self.assertTrue(bfails & {"clipped_rgb_max", "p98_chroma_max"})

    def test_paired_compare_rejects_5pp_noise_and_promotes_true_ci_gain_or_pareto_speed(self):
        # 32 paired cells (8 cases x 4 seeds): +6.25 pp (2 wins, 0 losses) is statistical noise -> must NOT promote
        inc = []
        noisy_plus = []
        strong_win = []
        for c_i in range(8):
            for s_i, sd in enumerate((17, 29, 42, 73)):
                base_pass = not (c_i in (0, 1, 2) and s_i in (0, 1))
                inc.append({"case": f"c{c_i}", "seed": sd, "pass": base_pass, "quality_score": 0.72 if base_pass else 0.35})
                flip2 = base_pass or (c_i == 0 and s_i in (0, 1))
                noisy_plus.append({"case": f"c{c_i}", "seed": sd, "pass": flip2, "quality_score": (0.722 if flip2 else 0.35)})
                strong_win.append({"case": f"c{c_i}", "seed": sd, "pass": True, "quality_score": 0.84})

        res_noise = tune_metrics.paired_compare(noisy_plus, inc, cand_gpu_s=4.0, inc_gpu_s=4.0)
        self.assertFalse(res_noise["promote"])
        self.assertEqual(res_noise["mode"], "retain_incumbent")

        res_win = tune_metrics.paired_compare(strong_win, inc, cand_gpu_s=4.2, inc_gpu_s=4.0)
        self.assertTrue(res_win["promote"])
        self.assertGreater(res_win["quality_ci95"][0], 0.0)

        # Pareto speed win: identical quality & pass rate at 35% lower GPU seconds/image
        res_fast = tune_metrics.paired_compare(inc, inc, cand_gpu_s=2.5, inc_gpu_s=4.0)
        self.assertTrue(res_fast["promote"])
        self.assertEqual(res_fast["mode"], "pareto_speed_win")

        # Broken 0% pass-rate candidates must NEVER promote via pareto_speed_win even if they fail faster
        zero_rows = [{"case": f"c{i}", "seed": 42, "pass": False, "quality_score": 0.0} for i in range(8)]
        res_zero = tune_metrics.paired_compare(zero_rows, zero_rows, cand_gpu_s=0.1, inc_gpu_s=1.0)
        self.assertFalse(res_zero["promote"])


class TestComfyGraphNodesAndProfilePickup(unittest.TestCase):
    def test_sdxl_graph_wires_clip_skip_v_prediction_and_te_lora(self):
        step = {
            "id": "t_sdxl",
            "kind": "image",
            "engine": "sdxl",
            "model": "animagine",
            "prompt": "masterpiece, 1girl, solo",
            "negative": "lowres",
            "width": 832,
            "height": 1216,
            "seed": 17,
            "steps": 28,
            "cfg": 5.0,
            "sampler": "euler_ancestral",
            "scheduler": "normal",
            "clip_skip": 2,
            "prediction": "v_prediction",
            "zsnr": True,
            "lora": "hands/hands_xl.safetensors",
            "lora_weight": 0.7,
            "lora_clip_weight": 0.5,
        }
        contract.step(step, {}, set())
        graph = visual.visual(step, None, lambda p: Path(p), lambda g: g)
        class_types = {node["class_type"]: node["inputs"] for node in graph.values()}
        self.assertIn("CLIPSetLastLayer", class_types)
        self.assertEqual(class_types["CLIPSetLastLayer"]["stop_at_clip_layer"], -2)
        self.assertIn("ModelSamplingDiscrete", class_types)
        self.assertEqual(class_types["ModelSamplingDiscrete"]["sampling"], "v_prediction")
        self.assertTrue(class_types["ModelSamplingDiscrete"]["zsnr"])
        self.assertIn("LoraLoader", class_types)
        self.assertAlmostEqual(class_types["LoraLoader"]["strength_clip"], 0.5)

    def test_klein_scheduler_override_and_zimage_shift(self):
        k_step = {
            "id": "t_klein",
            "kind": "image",
            "engine": "klein",
            "model": "klein",
            "prompt": "A brass compass on parchment.",
            "width": 1024,
            "height": 1024,
            "seed": 17,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "normal",
        }
        contract.step(k_step, {}, set())
        k_graph = visual.visual(k_step, None, lambda p: Path(p), lambda g: g)
        k_types = {node["class_type"]: node["inputs"] for node in k_graph.values()}
        self.assertIn("BasicScheduler", k_types)
        self.assertEqual(k_types["BasicScheduler"]["scheduler"], "normal")

        z_step = {
            "id": "t_zimg",
            "kind": "image",
            "engine": "zimage",
            "model": "zimage",
            "prompt": "A mossy stone lantern.",
            "width": 1024,
            "height": 1024,
            "seed": 17,
            "steps": 6,
            "shift": 4.5,
        }
        contract.step(z_step, {}, set())
        z_graph = visual.visual(z_step, None, lambda p: Path(p), lambda g: g)
        z_types = {node["class_type"]: node["inputs"] for node in z_graph.values()}
        self.assertAlmostEqual(z_types["ModelSamplingAuraFlow"]["shift"], 4.5)

    def test_plan_only_and_host_relative_device_tagging(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            res = model_tuner.tune("zimage", plan_only=True, offline=True, home=tpath)
            self.assertTrue(res["ok"])
            ce = res["cost_estimate"]
            self.assertIn("device", ce)
            self.assertIn("name", ce["device"])
            self.assertIn("type", ce["device"])
            self.assertGreater(ce["predicted_gpu_seconds"], 0.0)
            self.assertGreaterEqual(len(res["candidates"]), 3)

            cres = model_tuner.compare_models(["klein", "zimage"], plan_only=True, offline=True, home=tpath)
            self.assertTrue(cres["ok"])
            self.assertIn("device", cres)
            self.assertIn("vram_fit", cres)

            # Project rule: ./art tune never auto-switches model variants/precisions inside a single-target tune
            kres = model_tuner.tune("klein", plan_only=True, offline=True, home=tpath)
            for cand in kres["candidates"]:
                self.assertEqual(cand["model"], "klein")
            self.assertIn("variant_options", kres)

            # Fit rule: stop only when the need is certainly impossible (more than VRAM plus available RAM)
            # or a measured OOM exists; an estimate above VRAM alone is a warning (test_fit_rule.py).
            orig_probe = model_tuner._probe_host
            try:
                model_tuner._probe_host = lambda _h: {
                    "os": "linux",
                    "arch": "x86_64",
                    "cpu_threads": 8,
                    "ram_mib": 2048,
                    "ram_available_mib": 1024,
                    "devices": [{"name": "small-gpu", "type": "cuda", "vram_mib": 4096, "free_mib": 4096, "shared_memory": False}],
                }
                stop_res = model_tuner.tune("klein", plan_only=False, offline=True, home=tpath)
                self.assertFalse(stop_res["ok"])
                self.assertEqual(stop_res["error"], "configuration_does_not_fit_device")
                self.assertEqual(stop_res["configured_placement"], "default")
                self.assertTrue(isinstance(stop_res["placement_options"], list))
            finally:
                model_tuner._probe_host = orig_probe

    def test_promoted_validated_tuned_profile_auto_picked_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "data/artpipe/models/tuned"
            tdir.mkdir(parents=True)
            import probe

            card = {"name": "NVIDIA Fixture", "type": "cuda", "vram_mib": 16303, "compute_capability": "12.0", "driver": "1"}
            self.enterContext(mock.patch.object(probe, "nvidia", return_value=[card]))
            self.enterContext(mock.patch.dict(profiles._HOST_SUMMARY_CACHE, clear=True))
            (tdir / "animagine.json").write_text(
                json.dumps({
                    "schema": "artpipe.tuned_profile/1",
                    "target": "animagine",
                    "family": "sdxl",
                    "confidence": "validated",
                    "promoted": True,
                    "recommended_model": "animagine",
                    "recommended_settings": {
                        "steps": 26,
                        "cfg": 5.0,
                        "sampler": "euler_ancestral",
                        "scheduler": "normal",
                        "clip_skip": 2,
                    },
                }),
                encoding="utf-8",
            )
            old_home = profiles.runtime_home
            try:
                profiles.runtime_home = Path(tmp)
                # Default (no use_tuned_profile) does NOT silently apply tuned overlay.
                samp_default = profiles.profile_sampling({"kind": "image", "engine": "sdxl", "model": "animagine"})
                self.assertNotIn("clip_skip", samp_default)
                # Explicit opt-in via use_tuned_profile: True applies the validated tuned profile.
                samp = profiles.profile_sampling({"kind": "image", "engine": "sdxl", "model": "animagine", "use_tuned_profile": True})
                self.assertEqual(samp["steps"], 26)
                self.assertEqual(samp["cfg"], 5.0)
                self.assertEqual(samp["sampler"], "euler_ancestral")
                self.assertEqual(samp["clip_skip"], 2)

                # Opt-out via step-level use_tuned_profile: False
                samp_off = profiles.profile_sampling({
                    "kind": "image",
                    "engine": "sdxl",
                    "model": "animagine",
                    "use_tuned_profile": False,
                })
                self.assertNotIn("clip_skip", samp_off)

                # ./art plan reports tuned_overlays (profile_id, confidence, fields) when opted in and respects no_tuned=True
                import main as art_main

                planned = art_main.plan({
                    "steps": [{
                        "id": "hero",
                        "kind": "image",
                        "engine": "sdxl",
                        "model": "animagine",
                        "prompt": "masterpiece, 1girl, solo",
                        "steps": 30,  # explicit caller field must NOT be overwritten
                        "size": [1024, 1024],
                        "use_tuned_profile": True,
                    }]
                })
                self.assertIn("tuned_overlays", planned)
                ov = planned["tuned_overlays"]["hero"]
                self.assertEqual(ov["profile_id"], "animagine")
                self.assertEqual(ov["confidence"], "validated")
                self.assertNotIn("steps", ov["fields"])
                self.assertEqual(ov["fields"]["clip_skip"], 2)
                self.assertEqual(planned["steps"][0]["steps"], 30)
                self.assertEqual(planned["steps"][0]["clip_skip"], 2)

                planned_off = art_main.plan({
                    "steps": [{
                        "id": "hero",
                        "kind": "image",
                        "engine": "sdxl",
                        "model": "animagine",
                        "prompt": "masterpiece, 1girl, solo",
                        "steps": 28, "cfg": 6, "sampler": "dpmpp_2m", "scheduler": "karras", "size": [1024, 1024],
                        "use_tuned_profile": True,
                    }]
                }, no_tuned=True)
                self.assertNotIn("tuned_overlays", planned_off)
                self.assertFalse(planned_off["steps"][0]["use_tuned_profile"])
                self.assertNotIn("clip_skip", planned_off["steps"][0])

                # Stale host_fingerprint marks profile stale_host and skips auto-pickup
                (tdir / "animagine.json").write_text(
                    json.dumps({
                        "schema": "artpipe.tuned_profile/1",
                        "target": "animagine",
                        "family": "sdxl",
                        "confidence": "validated",
                        "promoted": True,
                        "recommended_model": "animagine",
                        "recommended_settings": {"steps": 26, "clip_skip": 2},
                        "conditions": {"host_fingerprint": {"id": "sha256:00000000deadbeef"}},
                    }),
                    encoding="utf-8",
                )
                cat_anim = profiles.catalog("animagine")
                self.assertTrue(cat_anim["tuned_profile"]["stale_host"])
                planned_stale = art_main.plan({
                    "steps": [{
                        "id": "hero",
                        "kind": "image",
                        "engine": "sdxl",
                        "model": "animagine",
                        "prompt": "masterpiece, 1girl, solo",
                        "steps": 28, "cfg": 6, "sampler": "dpmpp_2m", "scheduler": "karras", "size": [1024, 1024],
                        "use_tuned_profile": True,
                    }]
                })
                self.assertNotIn("tuned_overlays", planned_stale)
            finally:
                profiles.runtime_home = old_home

    def test_host_that_cannot_be_told_keeps_the_tuned_profile_and_warns(self):
        import subprocess

        import main as art_main
        import probe

        def smi(name="Fixture 16G", driver="610.1"):
            return mock.Mock(return_value=f"0, GPU-test, NVIDIA {name}, 16303, 15000, 12.0, {driver}\n")

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        home = Path(folder.name)
        self.enterContext(mock.patch.object(profiles, "runtime_home", home))
        which = self.enterContext(mock.patch.object(probe.shutil, "which", return_value="nvidia-smi"))
        sysfs = self.enterContext(mock.patch.object(probe, "pci_gpus", return_value=[{"vendor": "NVIDIA", "type": "cuda"}]))
        self.enterContext(mock.patch.dict(profiles._HOST_SUMMARY_CACHE, clear=True))
        path = home / "data/artpipe/models/tuned/animagine.json"
        path.parent.mkdir(parents=True)

        def look(answer):
            """(the plan, the profile in the model list, the hand-off of a comparison) with this nvidia-smi."""
            profiles._HOST_SUMMARY_CACHE.clear()
            spent = mock.patch("diagnostics.remaining", side_effect=TimeoutError("Diagnostic probe timed out"))
            with mock.patch.object(probe.subprocess, "check_output", answer) if answer else spent:
                return (art_main.plan({"steps": [{"id": "hero", "kind": "image", "engine": "sdxl", "model": "animagine",
                                                  "cfg": 6, "sampler": "dpmpp_2m", "scheduler": "karras", "size": [1024, 1024],
                                                  "use_tuned_profile": True, "prompt": "a lantern on a table"}]}),
                        profiles.catalog("animagine")["tuned_profile"], model_tuner._plan_pickup("animagine", home))

        def record(answer):
            profiles._HOST_SUMMARY_CACHE.clear()
            with mock.patch.object(probe.subprocess, "check_output", answer):
                stamp = model_tuner._plan_host_fingerprint(home)
            path.write_text(json.dumps({
                "schema": "artpipe.tuned_profile/1", "target": "animagine", "family": "sdxl", "confidence": "validated",
                "promoted": True, "recommended_model": "animagine", "recommended_settings": {"steps": 26},
                "conditions": {"host_fingerprint": stamp}}))
            return stamp

        failing = mock.Mock(side_effect=subprocess.CalledProcessError(9, "nvidia-smi"))
        slow = mock.Mock(side_effect=subprocess.TimeoutExpired("nvidia-smi", 2))
        self.assertNotIn("unidentified", record(smi()))
        for answer, found, reason in ((failing, "nvidia-smi", "failed with exit code 9"), (slow, "nvidia-smi", "did not answer in time"),
                                      (None, "nvidia-smi", "ran out of time"), (failing, None, "is missing")):
            with self.subTest(reason=reason):
                which.return_value = found
                planned, listed, pickup = look(answer)
                self.assertEqual(planned["tuned_overlays"]["hero"]["fields"], {"steps": 26})
                said = [text for text in planned["warnings"] if "could not be identified this time" in text]
                self.assertEqual(len(said), 1)
                self.assertIn(reason, said[0])
                self.assertIsNone(listed["stale_host"])
                self.assertIn(reason, listed["host_unidentified"])
                self.assertNotIn("retune_command", listed)
                self.assertEqual((pickup["overlay"], pickup["stale"]), (True, None))
        which.return_value = "nvidia-smi"

        planned, listed, _ = look(smi())
        self.assertIn("tuned_overlays", planned)
        self.assertFalse([text for text in planned.get("warnings", ()) if "could not be identified" in text])
        self.assertIs(listed["stale_host"], False)

        # After a ComfyUI update the profile is left out as before, but the text names ComfyUI.
        for commit, driver, named in (("b" * 40, "610.1", True), ("b" * 40, "620.2", False), (None, "610.1", False)):
            with mock.patch.object(profiles, "_read_comfy_commit", return_value=commit):
                planned, listed, _ = look(smi(driver=driver))
            self.assertNotIn("tuned_overlays", planned)
            self.assertIs(listed["stale_host"], True)
            self.assertIn("retune_command", listed)
            self.assertEqual("stale_reason" in listed, named)
            if named:
                self.assertRegex(listed["stale_reason"], "^ComfyUI changed from [0-9a-f]{12} to b{12} .* The host is the same")

        # Another card is another host: the profile is left out. So is it where the card is gone and no NVIDIA card is there.
        planned, listed, pickup = look(smi("Other 24G"))
        self.assertNotIn("tuned_overlays", planned)
        self.assertIs(listed["stale_host"], True)
        self.assertIn("retune_command", listed)
        self.assertNotIn("stale_reason", listed)
        self.assertEqual((pickup["overlay"], pickup["stale"]), (False, True))
        which.return_value, sysfs.return_value = None, [{"vendor": "AMD", "type": "rocm"}]
        self.assertIs(look(smi())[1]["stale_host"], True)

        # A profile that was recorded without the card's facts says nothing about another host either.
        which.return_value = "nvidia-smi"
        self.assertIn("unidentified", record(failing))
        planned, listed, _ = look(smi())
        self.assertIn("tuned_overlays", planned)
        self.assertIn("when the profile was recorded", listed["host_unidentified"])

    def test_profile_stamped_by_tune_is_picked_up_by_plan_and_no_tuned_turns_it_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            tdir = home / "data/artpipe/models/tuned"
            tdir.mkdir(parents=True)
            (tdir / "animagine.json").write_text(json.dumps({
                "schema": "artpipe.tuned_profile/1", "target": "animagine", "family": "sdxl",
                "confidence": "validated", "promoted": True, "recommended_model": "animagine",
                "recommended_settings": {"steps": 26, "sampler": "euler_ancestral"},
                "conditions": {"host_fingerprint": model_tuner._plan_host_fingerprint(home)},
            }), encoding="utf-8")
            old_home = profiles.runtime_home
            try:
                profiles.runtime_home = home
                import main as art_main

                job = {"steps": [{"id": "hero", "kind": "image", "engine": "sdxl", "model": "animagine",
                                  "cfg": 6, "scheduler": "karras", "size": [1024, 1024],
                                  "use_tuned_profile": True, "prompt": "a lantern on a table"}]}
                planned = art_main.plan(json.loads(json.dumps(job)))
                self.assertEqual(planned["tuned_overlays"]["hero"]["fields"], {"steps": 26, "sampler": "euler_ancestral"})
                full = {"steps": [{**job["steps"][0], "steps": 28, "sampler": "dpmpp_2m"}]}
                self.assertNotIn("tuned_overlays", art_main.plan(full, no_tuned=True))
            finally:
                profiles.runtime_home = old_home

    def test_model_profiles_and_fetch_audit_device_records_and_no_host_paths(self):
        import model_fetch

        cat = profiles.catalog(locks=profiles.locks())
        self.assertIn("configured_device", cat)
        self.assertIn("host_fingerprint", cat)
        self.assertIn("measured_on", cat["cost_columns"])
        m_idx = cat["cost_columns"].index("measured_on")
        klein_v = cat["variants"]["klein"]
        self.assertIn("device_fit", klein_v)
        for row in klein_v["costs"]:
            mon = row[m_idx]
            self.assertEqual(set(mon.keys()), set(host_info.DEVICE_CLASS_KEYS))

        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp) / "data/artpipe/models"
            fdir.mkdir(parents=True)
            (fdir / "fetched.json").write_text(
                json.dumps({
                    "version": 1,
                    "models": {
                        "demo-lora": {
                            "id": "demo-lora",
                            "type": "lora",
                            "base_model": "klein",
                            "version": "1",
                            "path": "comfyui/models/loras/demo-lora/demo.safetensors",
                            "abs_path": "/secret/host/path/demo.safetensors",
                            "vram_mib": 11700,
                            "weights_mib": 78,
                            "license": {"name": "apache-2.0", "url": ""},
                            "source_url": "https://example.invalid/demo",
                            "use": {"step_fields": {"lora": "demo-lora"}, "supplied_path": "/secret/host/path/demo.safetensors"},
                        }
                    },
                }),
                encoding="utf-8",
            )
            recs = model_fetch.fetched_records(Path(tmp))
            self.assertNotIn("abs_path", recs["demo-lora"])
            self.assertEqual(recs["demo-lora"]["use"]["supplied_path"], "comfyui/models/loras/demo-lora/demo.safetensors")
            self.assertNotIn("/secret/", json.dumps(recs))

    def test_model_profiles_use_the_selected_gpu_for_device_facts(self):
        devices = [{"id": "cuda:0", "name": "First GPU", "type": "cuda", "vram_mib": 16384},
                   {"id": "cuda:1", "name": "Second GPU", "type": "cuda", "vram_mib": 24576}]
        host = {"devices": devices, "os": "linux", "arch": "x86_64"}
        with tempfile.TemporaryDirectory() as directory, patch.object(profiles, "_host_inventory", return_value=host):
            home = Path(directory)
            with patch.dict("os.environ", {"ARTPIPE_GPU_DEVICE": "cuda:0"}, clear=True):
                first = profiles.configured_host_summary(home)
            with patch.dict("os.environ", {"ARTPIPE_GPU_DEVICE": "cuda:1"}, clear=True):
                second = profiles.configured_host_summary(home)
        self.assertEqual((first["configured_device"]["name"], first["configured_device"]["vram_mib"]), ("First GPU", 16384))
        self.assertEqual((second["configured_device"]["name"], second["configured_device"]["vram_mib"]), ("Second GPU", 24576))
        self.assertNotEqual(first["host_fingerprint"]["id"], second["host_fingerprint"]["id"])


class TestReproCanarySelection(unittest.TestCase):
    def test_checkpoint_and_vae_matching_rejects_finetunes_quants_and_custom_vaes(self):
        import repro_canary as rc

        klein = rc.MODEL_TARGETS["klein"]
        base = rc.MODEL_TARGETS["klein-base-4b"]
        self.assertTrue(rc.name_matches_target("flux2\\flux-2-klein-4b-fp8.safetensors", klein))
        self.assertFalse(rc.name_matches_target("flux-2-klein-base-4b.safetensors", klein))
        self.assertTrue(rc.name_matches_target("flux-2-klein-base-4b.safetensors", base))
        self.assertFalse(rc.name_matches_target("flux-2-klein-4b-Q4_K_M.gguf", klein))
        self.assertFalse(rc.name_matches_target("Kleinfetti260329", base))
        self.assertFalse(rc.name_matches_target("", klein))
        self.assertTrue(rc.vae_matches_target(None, klein))
        self.assertTrue(rc.vae_matches_target("flux2-vae.safetensors", klein))
        self.assertFalse(rc.vae_matches_target("Ultra flux vae.safetensors", rc.MODEL_TARGETS["zimage"]))
        self.assertFalse(rc.vae_matches_target("taesdxl", rc.MODEL_TARGETS["animagine"]))
        self.assertTrue(rc.vae_matches_target("sdxl_vae.safetensors", rc.MODEL_TARGETS["sdxl"]))
        self.assertFalse(rc.name_matches_target("zimageTurboByStable_2603Fp8", rc.MODEL_TARGETS["zimage"]))
        self.assertTrue(rc.name_matches_target("z_image_turbo_bf16.safetensors", rc.MODEL_TARGETS["zimage"]))

    def test_failed_leased_run_reports_resume_and_keeps_partial_renders(self):
        import subprocess
        from unittest import mock
        import repro_canary as rc

        rec = {"id": 1, "url": "https://x/1.png", "seed": 5, "width": 832, "height": 1216, "steps": 4,
               "prompt": "a lamp", "sampler": "euler", "scheduler": "simple", "cfg": 1.0}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            ref = home / "ref.png"
            ref.write_bytes(b"x")
            failed = subprocess.CompletedProcess([], 1, stdout='{"ok": false}', stderr="")
            with mock.patch.object(rc, "collect_model_canaries", return_value=[rec]), \
                    mock.patch.object(rc, "download_reference_images", return_value=([{**rec, "ref_path": str(ref)}], 0)), \
                    mock.patch.object(model_tuner, "_stage_job_file", return_value="job.json"), \
                    mock.patch.object(model_tuner, "run_art_job_leased", return_value=failed) as leased:
                out = rc.run_model_repro_canary("klein", per_model=1, home=home, art_bin="art")
            self.assertFalse(out["ok"])
            self.assertIn("resume", out)
            self.assertEqual(leased.call_args.kwargs["model_id"], "klein")
            job = json.loads((home / "output/tuning/repro_canary/klein/job.json").read_text())
            self.assertEqual(len(job["steps"]), 4)

    def test_quick_check_resolves_steps_by_render_content_not_folder_name(self):
        import subprocess
        from unittest import mock
        import repro_canary as rc

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            wroot = home / "output/tuning/repro_canary/klein"
            wroot.mkdir(parents=True)
            ref = home / "ref.png"
            ref.write_bytes(b"x")
            # Current job numbers the item c00; its renders came from an older run that called it c03.
            steps = [{"id": "c00_exact", "prompt": "a lamp", "seed": 5}] + \
                    [{"id": f"c00_base{k}", "prompt": "a lamp", "seed": 6 + k} for k in (1, 2, 3)] + \
                    [{"id": "c03_exact", "prompt": "a different thing", "seed": 9}]
            (wroot / "job.json").write_text(json.dumps({"steps": steps}))
            old_run = home / "output/artpipe/old"
            rows = []
            for st, folder in zip(steps[:4], ("c03_exact", "c03_base1", "c03_base2", "c03_base3")):
                png = old_run / folder / "pass-01.png"
                png.parent.mkdir(parents=True)
                png.write_bytes(b"p")
                rows.append(json.dumps({"key": rc.render_key(st), "png": str(png)}))
            (wroot / "render_cache.jsonl").write_text("\n".join(rows) + "\n")
            item = {"civitai_id": 1, "copy_path": str(old_run / "c03_exact/pass-01.png"), "ref_path": str(ref),
                    "beats_all_3_seeds_lpips": True, "copy_dinov3_lpips": 0.1, "baseline_dinov3_lpips_mean": 0.2}
            (wroot / "summary.json").write_text(json.dumps({"items": [item]}))
            failed = subprocess.CompletedProcess([], 1, stdout='{"ok": false}', stderr="")
            staged = {}

            def stage(doc, name, audit_copy=None):
                staged.update(doc)
                return "job.json"

            with mock.patch.object(model_tuner, "_stage_job_file", side_effect=stage), \
                    mock.patch.object(model_tuner, "run_art_job_leased", return_value=failed):
                rc.quick_check("klein", n=1, home=home, art_bin="art")
            self.assertEqual([(s["prompt"], s["seed"]) for s in staged["steps"]], [("a lamp", 5)])
            self.assertLess(rc.QUICK_MATCH_LPIPS, 0.05)  # well under seed variation (~0.1)

    def test_lease_chunks_cap_renders_and_time(self):
        steps = [{"id": str(i)} for i in range(150)]
        self.assertEqual([len(c) for c in model_tuner.lease_chunks(steps, 5.0)], [60, 60, 30])
        self.assertEqual(len(model_tuner.lease_chunks(steps, 60.0)[0]), 40)

    def test_grouped_cells_take_one_lease_per_chunk(self):
        from unittest import mock
        import subprocess as sp

        cand = {"id": "c1", "kind": "image", "engine": "flux2", "model": "klein", "est_seconds": 5.0,
                "settings": {"steps": 4}, "vars": {}}
        cases = [{"id": f"k{i}", "style": "s", "subject": "o", "sha256": f"{i:064x}", "width": 512, "height": 512,
                  "prompt_tags": "t", "prompt_sentences": "p"} for i in range(5)]
        calls = []

        def fake_run(abin, rel_job, *, model_id, priority, task):
            calls.append((model_id, priority, task))
            return sp.CompletedProcess([], 1, stdout="", stderr="boom")

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(model_tuner, "LEASE_MAX_STEPS", 2), \
                mock.patch.object(model_tuner, "run_art_job_leased", fake_run), \
                mock.patch.object(model_tuner, "_stage_job_file", lambda doc, name, audit_copy=None: "job.json"):
            rows, _s = model_tuner.execute_cells_grouped(
                [(cand, c, 7) for c in cases], out_dir=Path(td), home=Path(td), art_bin="art", priority=1)
        self.assertEqual([c[0] for c in calls], ["klein"] * 3)
        self.assertTrue(all(c[1] == 1 for c in calls))
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["pass"] is False for r in rows))

    def test_exact_dims_keep_original_latent_shape(self):
        import repro_canary as rc

        self.assertEqual(rc._snap_dims(832, 1216), (832, 1216))
        self.assertEqual(rc._snap_dims(1024, 1536), (1024, 1536))
        self.assertFalse(rc._exact_dims_ok(1000, 1500))
        w, h = rc._snap_dims(1000, 1500)
        self.assertEqual((w % 16, h % 16), (0, 0))


if __name__ == "__main__":
    unittest.main()


class TestTaskBlockChecks(unittest.TestCase):
    """`./art tune --task BLOCK`: the block's own checks decide cells; a known-bad render fails, a clean one passes."""

    def _write(self, d, name, arr):
        from PIL import Image
        p = Path(d) / name
        Image.fromarray(arr.astype(np.uint8)).save(p)
        return str(p)

    def test_figure_task_fails_a_full_frame_scene_and_passes_a_figure_on_flat_ground(self):
        import tune_tasks
        yy, xx = np.mgrid[0:256, 0:256]
        good = np.full((256, 256, 3), 235, np.uint8)
        disc = (xx - 128) ** 2 + (yy - 120) ** 2 < 60 ** 2
        good[disc] = (200, 80, 60)
        bad = np.random.default_rng(3).integers(0, 255, (256, 256, 3)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            ok = tune_tasks.score("cutout", self._write(d, "good.png", good))
            ko = tune_tasks.score("cutout", self._write(d, "bad.png", bad))
        self.assertTrue(all(c["pass"] for c in ok), ok)
        self.assertFalse(all(c["pass"] for c in ko), ko)
        with self.assertRaises(ValueError):
            tune_tasks.score("no_such_block", "x.png")

    def test_task_rows_flip_a_passing_cell_without_new_renders_and_unjudged_rows_never_fail(self):
        with tempfile.TemporaryDirectory() as d:
            bad = np.random.default_rng(4).integers(0, 255, (128, 128, 3)).astype(np.uint8)
            img = self._write(d, "bad.png", bad)
            row = {"image_path": img, "checks": [{"name": "dynamic_range_min", "pass": True}], "pass": True, "quality_score": 0.8}
            out = model_tuner._apply_task_checks(row, "cutout")
            self.assertFalse(out["pass"])
            self.assertAlmostEqual(out["quality_score"], 0.44)
            self.assertTrue(out["task_fails"])
            again = model_tuner._apply_task_checks(out, "cutout")  # idempotent on cached, task-scored rows
            self.assertEqual(len(again["checks"]), len(out["checks"]))
            from unittest import mock
            import tune_tasks
            unjudged = [{"name": "hand_anatomy", "pass": True, "judged": False}]
            with mock.patch.dict(tune_tasks.TASKS, {"hands": lambda _p: unjudged}):
                self.assertTrue(model_tuner._apply_task_checks(row, "hands")["pass"])

    def test_compare_next_points_at_tuning_the_winner_then_planning(self):
        rec = {"winner": "m1", "plan_pickup": {"m1": {"overlay": False}}}
        steps = model_tuner._compare_next(rec, ["m1", "m2"], None)
        self.assertIn("./art tune m1 --plan-only", steps[0])
        self.assertIn("./art plan", steps[1])
        rec["plan_pickup"]["m1"]["overlay"] = True
        self.assertEqual(len(model_tuner._compare_next(rec, ["m1", "m2"], None)), 1)
        self.assertIn("tie", model_tuner._compare_next({"winner": None, "plan_pickup": {}}, ["m1", "m2"], None)[0])


class TestA1111WeightTranslation(unittest.TestCase):
    def test_nested_explicit_weights_multiply_like_a1111_and_agreeing_groups_stay_unchanged(self):
        t = tune_metrics.translate_civitai_prompt
        self.assertEqual(t("(a (b:1.5) c:1.2), tail"), "(a:1.2) (b:1.8) (c:1.2), tail")
        self.assertEqual(t("((x:1.2))"), "(x:1.32)")
        self.assertEqual(t("a, (b:1.2), (c), ((d))"), "a, (b:1.2), (c), ((d))")
        self.assertEqual(t("(a (b) c:1.3)"), "(a (b) c:1.3)")  # ComfyUI already multiplies 1.3 * 1.1 here
        self.assertEqual(t("x \\(y\\), (unbalanced"), "x \\(y\\), (unbalanced")


class TestTuneOfflineContracts(unittest.TestCase):
    def test_feature_worker_uses_a_windows_comfyui_interpreter(self):
        import comfy_launch

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            python = home / "comfyui/.venv/Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            with mock.patch.object(comfy_launch, "PYTHON", Path("Scripts/python.exe")):
                self.assertEqual(model_tuner._feature_python(home), str(python))

    def setUp(self):
        from PIL import Image

        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.home = Path(sandbox.name)
        self.ref = self.home / "ref.png"
        Image.new("RGB", (17, 9), (33, 136, 77)).save(self.ref)
        self.case = dict(id="fixture/cup", style="painterly", subject="object", image=str(self.ref),
                         sha256=hashlib.sha256(self.ref.read_bytes()).hexdigest()[:16], width=320, height=192,
                         prompt_sentences="A cup in soft light.", prompt_tags="cup, soft light")
        self.device = dict(name="test accelerator", type="cuda", vram_mib=24576, free_mib=20480, shared_memory=False)
        self.host = {"devices": [self.device], "ram_mib": 49152}
        self.vram = dict(device=self.device, required_vram_mib=8960, host_vram_mib=24576, configured_placement="default",
                         placement_slowdown=1.0, fits_configured_device=True, fit_stop=False, placement_options=[],
                         fit_source="estimated", budget_warnings=[])
        self.live_probe = model_tuner._probe_host
        self.enterContext(mock.patch.object(model_tuner, "_probe_host", return_value=self.host))
        self.enterContext(mock.patch.object(model_tuner.profiles, "ROOT", self.home))
        self.enterContext(mock.patch.object(model_tuner, "_plan_host_fingerprint", return_value={"id": "test-host"}))

    def write(self, path, value):
        dest = self.home / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(value), encoding="utf-8")
        return dest

    def candidate(self, ident, *, engine="klein", steps=4, incumbent=False, settings=None):
        return dict(id=ident, is_incumbent=incumbent, engine=engine, kind="edit" if engine == "qwenedit" else "image",
                    model=engine, settings={"steps": steps, **(settings or {})}, vars={"prompt_style": "sentences"})

    def prior(self, target, family, **extra):
        return dict(target=target, family=family, target_kind="checkpoint", base_model=target, distilled=True) | extra

    def row(self, cand, case, seed, *, passed=True, quality=.8, seconds=2.):
        return dict(candidate_id=cand["id"], case=case["id"], style=case["style"], subject=case["subject"],
                    seed=seed, quality_score=quality, gpu_seconds=seconds, dinov3_cosine=.9,
                    dinov3_lpips=.2, image_path=str(self.ref), **{"pass": passed})

    def test_corpus_case_selection_preserves_prompt_and_provenance(self):
        fixtures = {
            "objects": [
                {"id": "cup", "style": "painterly", "image": "ref.png",
                 "source": {"prompt": "A ceramic cup.", "sha256": "object-digest"}, "tags": ["ceramic", "generated"]},
                {"id": "bad", "style": "painterly", "image": "missing.png", "source": {"prompt": "missing"}},
            ],
            "pixelchars": [
                {"id": "courier", "image": "ref.png", "source": {"prompt": "A pixel courier."}},
                {"id": "bad", "image": "ref.png", "source": {}},
            ],
            "chars": [
                {"id": "oak_scout", "style": "painterly", "clean_image": "ref.png",
                 "source": {"sha256": "0123456789abcdef0123"},
                 "traits": {"outfit": "blue_cloak", "hair_colour": "dark_brown", "hair_style": "braids"}},
                {"id": "trial", "style": "painterly", "clean_image": "ref.png", "is_trial_character": True},
                {"id": "field_scout", "style": "line_art", "clean_image": "ref.png"},
            ],
            "scenes": [
                {"id": "hall", "style": "painterly", "image": "ref.png",
                 "source": {"prompt": "An empty hall.", "sha256": "scene-digest"}, "tags": ["stone"]},
            ],
        }
        for folder, cases in fixtures.items():
            self.write(f"{folder}/manifest.json", {"cases": cases})
            (self.home / folder / "ref.png").write_bytes(self.ref.read_bytes())
        chosen = model_tuner.load_8style_cases(self.home, per_style=3)
        self.assertEqual([c["id"] for c in chosen],
                         ["chars/oak_scout", "objects/cup", "scenes/hall", "chars/field_scout", "pixelchars/courier"])
        scout, cup, hall, field, courier = chosen
        self.assertEqual(scout["sha256"], "0123456789abcdef")
        self.assertEqual(scout["image"], str(self.home / "chars/ref.png"))
        self.assertEqual(scout["prompt_sentences"],
                         "Full-body front-view character illustration of a scout with dark brown braids wearing blue cloak, "
                         "standing upright on a plain neutral grey background, expressive painterly illustration, visible brushwork, rich lighting.")
        self.assertEqual((cup["sha256"], cup["prompt_sentences"], cup["width"], cup["height"]),
                         ("object-digest", "A ceramic cup.", 1024, 1024))
        self.assertIn("no humans, ceramic, centered", cup["prompt_tags"])
        self.assertEqual((hall["sha256"], hall["prompt_sentences"]), ("scene-digest", "An empty hall."))
        self.assertIn("wearing adventurer outfit", field["prompt_sentences"])
        self.assertEqual((courier["sha256"], courier["width"], courier["height"]), (self.case["sha256"], 832, 1216))
        self.assertEqual(courier["prompt_sentences"], "A pixel courier.")

    def test_stage1_distinguishes_adapters_and_distillation(self):
        fetched = {"adapter": {"type": "lora", "base_model": "sdxl"}, "other": {"type": "checkpoint"}}
        meta = {"adapter": {"family": "klein"}, "z": {"family": "zimage", "sampling": {}},
                "u": {"family": "qwenedit", "sampling": {"distilled": False}}}
        with (
            mock.patch.object(model_tuner.model_fetch, "fetched_records", return_value=fetched),
            mock.patch.object(model_tuner.profiles, "metadata", side_effect=meta.__getitem__),
            mock.patch.object(model_tuner.profiles, "community_priors_for", return_value={}) as prior,
            mock.patch.object(model_tuner.civitai, "priors", side_effect=OSError("no connection")) as external,
        ):
            adapter = model_tuner.gather_stage1_priors("adapter", home=self.home, offline=True)
            self.assertEqual((adapter["target_kind"], adapter["family"], adapter["base_model"], adapter["distilled"]),
                             ("lora", "sdxl", "sdxl", False))
            self.assertFalse(model_tuner.gather_stage1_priors("adapter", base_model="zimage",
                                                             home=self.home, offline=True)["distilled"])
            external.assert_not_called()
            fallback = model_tuner.gather_stage1_priors("other", home=self.home, offline=True)
            self.assertEqual((fallback["target_kind"], fallback["family"], fallback["base_model"]),
                             ("checkpoint", "sdxl", "other"))
            image = model_tuner.gather_stage1_priors("z", home=self.home)
            self.assertTrue(image["distilled"])
            self.assertEqual(image["civitai_priors"], {"ok": False, "error": "no connection"})
            self.assertFalse(model_tuner.gather_stage1_priors("u", home=self.home, offline=True)["distilled"])
            external.assert_called_once_with("z", home=self.home)
            prior.assert_called_with("u", family="qwenedit")

    def test_fit_distinguishes_configured_and_stage_vram(self):
        self.write("data/artpipe/setup.json", {"placement": " dynamic "})
        self.assertEqual(model_tuner._configured_placement(self.home), "dynamic")
        self.assertEqual(model_tuner._configured_placement(self.home, "cpu"), "cpu")
        self.write("data/artpipe/setup.json", {"placement": "   "})
        self.assertEqual(model_tuner._configured_placement(self.home), "default")
        table = {"target": {"costs": [
            {"method": "default", "vram_mib": 25000, "ram_mib": 17000, "slowdown": 1.05},
            {"method": "dynamic", "vram_mib": 14400, "ram_mib": 24000, "slowdown": 1.87, "seconds": 9.5},
            {"method": "cpu", "vram_mib": 0, "ram_mib": 43000, "slowdown": 21.5},
        ]}}
        with (
            mock.patch.object(model_tuner.profiles, "locks", return_value={}),
            mock.patch.object(model_tuner.profiles, "variants", return_value=table),
            mock.patch.object(model_tuner.profiles, "load", return_value={}),
            mock.patch.object(model_tuner.host_info, "budget", return_value=["fixture budget"]) as budget,
        ):
            result = model_tuner._resolve_model_vram("target", "klein", home=self.home, host_doc=self.host)
            self.assertEqual((result["required_vram_mib"], result["effective_stage_vram_mib"]), (25000, 14400))
            self.assertEqual((result["placement_slowdown"], result["device"]), (1.05, self.device))
            self.assertEqual(result["budget_warnings"], ["fixture budget"])
            self.assertEqual([r["ram_mib"] for r in result["placement_options"]], [17000, 24000, 43000])
            self.assertEqual([r["fits_configured_device"] for r in result["placement_options"]], [False, True, True])
            budget.assert_called_once_with(self.host, {"min_ram_mib": 17000, "min_vram_mib": 14400})
            low_ram = {**self.host, "ram_mib": 10000}
            self.assertEqual(model_tuner._resolve_model_vram("target", "klein", home=self.home,
                                                           host_doc=low_ram)["effective_stage_vram_mib"], 25000)
        cpu = model_tuner._configured_device({"cpu_threads": 8, "os": "fixture-os", "arch": "fixture-arch"}, self.home)
        self.assertEqual(cpu, dict(name="cpu (fixture-os/fixture-arch, 8t)", type="cpu", vram_mib=None, free_mib=None,
                                   shared_memory=True))

    def test_runtime_estimates_use_prior_and_matching_device_calibration(self):
        self.write("data/artpipe/models/tuned/known.json", {
            "conditions": {"device": self.device["name"]}, "ranking": {"mean_gpu_seconds_per_image": 14},
            "recommended_settings": {"steps": 8},
        })
        estimate = model_tuner.estimate_step_gpu_seconds
        self.assertEqual(estimate("klein", "known", {"steps": 4, "resolution_mp": 1.5}, home=self.home, host_doc=self.host),
                         (10.5, "calibrated_from_configured_device"))
        source = "architecture_prior_for_configured_device"
        self.assertEqual(estimate("klein", "generic", {"steps": 5, "cfg": 4}), (5.8, source))
        self.assertEqual(estimate("qwenedit", "generic", {"steps": 5, "distill": False}), (22.75, source))
        self.assertEqual(estimate("zimage", "generic", {"steps": 7}), (3., source))
        shared = {"devices": [{**self.device, "shared_memory": True}]}
        self.assertEqual(estimate("sdxl", "generic", {"steps": 4}, home=self.home, host_doc=shared), (3.55, source))
        self.assertEqual(estimate("sdxl", "generic", {"steps": 4}, home=self.home, host_doc={}), (26.64, source))

    def test_planner_family_presets_and_installed_variants(self):
        variants = {"target": {"installed": True}, "sibling": {"installed": True, "precision": "fp16"},
                    "absent": {"installed": False}}
        with (
            mock.patch.object(model_tuner, "_resolve_model_vram", return_value=self.vram),
            mock.patch.object(model_tuner, "estimate_step_gpu_seconds", return_value=(2.5, "fixture-timing")),
            mock.patch.object(model_tuner.profiles, "locks", return_value={}),
            mock.patch.object(model_tuner.profiles, "variants", return_value=variants),
            mock.patch.object(model_tuner.profiles, "metadata", return_value={"family": "qwenedit"}),
        ):
            def plan(family, **extra):
                return model_tuner.plan_candidates(self.prior("target", family, **extra), home=self.home)
            klein = plan("klein")
            base = plan("klein", distilled=False)
            qwen = plan("qwenedit")
            turbo = plan("zimage")
            sdxl = plan("sdxl", family_community_priors={"candidate_defaults": {
                "dominant_prompt_style": "sentences", "top_scheduler": "simple", "cfg_median": 4.5,
            }})
            sdxl_tags = plan("sdxl")
            adapter = model_tuner.plan_candidates(self.prior("adapter", "sdxl", base_model="target", target_kind="lora"),
                                                  home=self.home)
            with mock.patch.object(model_tuner.profiles, "metadata", return_value={"family": "sdxl"}):
                with_te = model_tuner.plan_candidates(self.prior(
                    "adapter", "sdxl", base_model="target", target_kind="lora",
                    civitai_priors={"community_settings": {"value": {"lora_weight": {"median": .7347}}},
                                    "header_facts": {"value": {"has_te_weights": True}}},
                ), home=self.home)
        cases = (
            (klein, ["incumbent_4step", "steps_8_flux2", "civitai_12step_flux2", "res_1p5mp_4step"], [4, 8, 12, 4]),
            (base, ["incumbent_28step_cfg4", "civitai_30step_cfg5", "fast_20step_cfg4"], [28, 30, 20]),
            (qwen, ["incumbent_4step", "civitai_6step_distilled", "steps_8_distilled", "undistilled_24step_cfg4"], [4, 6, 8, 24]),
            (turbo, ["incumbent_8step_res_multistep", "fast_5step_res_multistep", "civitai_9step_euler_normal",
                     "converged_12step_res_multistep"], [8, 5, 9, 12]),
            (sdxl, ["incumbent_28step_cfg6_cs1", "clip_skip2_dpmpp2m", "civitai_28step_cfg4p5_euler_ancestral",
                    "fast_20step_cfg5_cs2", "sentences_vs_tags_cs2"], [28, 28, 28, 20, 28]),
            (adapter, ["incumbent_w0p75", "light_w0p55", "prior_w0p75"], [4, 4, 4]),
        )
        for score, ids, steps in cases:
            with self.subTest(ids=ids):
                rows = score["candidates"]
                self.assertEqual([c["id"] for c in rows], ids)
                self.assertEqual([c["settings"]["steps"] for c in rows], steps)
                self.assertEqual([c["vars"]["steps"] for c in rows], steps)
                self.assertEqual([c["is_incumbent"] for c in rows], [True] + [False] * (len(rows) - 1))
                self.assertEqual([c["est_seconds"] for c in rows], [2.5] * len(rows))
                self.assertEqual(score["cost_estimate"]["rung1_renders"], len(rows) * 8)
        self.assertEqual(klein["variant_options"], [
            dict(model="sibling", precision="fp16", required_vram_mib=8960, fits_configured_device=True,
                 compare_command="./art tune --compare target sibling --plan-only"),
        ])
        self.assertEqual(klein["cost_estimate"]["predicted_gpu_seconds"], 264.5)
        self.assertEqual(klein["cost_estimate"]["required_vram_mib"], 8960)
        self.assertEqual(klein["candidates"][0]["vars"]["sampler_scheduler"], "euler:flux2")
        self.assertEqual([c["vars"]["precision"] for c in klein["candidates"]], ["fp8"] * 4)
        self.assertEqual(klein["candidates"][-1]["settings"],
                         {"steps": 4, "sampler": "euler", "scheduler": "flux2", "resolution_mp": 1.5})
        self.assertEqual(base["candidates"][1]["settings"]["sampler"], "euler")
        self.assertEqual([c["vars"]["distill"] for c in base["candidates"]], [False] * 3)
        self.assertEqual([c["vars"]["sampler_scheduler"] for c in base["candidates"]], ["euler:flux2"] * 3)
        self.assertEqual([c["settings"]["negative"] for c in base["candidates"]], ["blurry, low quality, deformed"] * 3)
        self.assertEqual([c["kind"] for c in qwen["candidates"]], ["edit"] * 4)
        self.assertEqual([c["engine"] for c in qwen["candidates"]], ["qwenedit"] * 4)
        self.assertEqual(qwen["candidates"][-1]["settings"]["negative"], "lowres, blurry, deformed, bad quality")
        self.assertEqual([c["vars"]["sampler_scheduler"] for c in qwen["candidates"]], ["euler:simple"] * 4)
        self.assertEqual(turbo["candidates"][0]["vars"]["sampler_scheduler"], "res_multistep:simple")
        self.assertEqual([c["vars"]["cfg"] for c in turbo["candidates"]], [1.] * 4)
        self.assertEqual([c["vars"]["prediction"] for c in sdxl["candidates"]], ["eps"] * 5)
        self.assertEqual(sdxl["candidates"][0]["vars"]["prompt_style"], "sentences")
        self.assertEqual(sdxl["candidates"][1]["settings"]["scheduler"], "karras")
        self.assertEqual(sdxl["candidates"][2]["settings"]["scheduler"], "simple")
        self.assertTrue(sdxl["candidates"][3]["settings"]["negative"].endswith("watermark"))
        self.assertEqual(sdxl["candidates"][-1]["vars"]["prompt_style"], "tags")
        self.assertEqual(sdxl_tags["candidates"][-1]["vars"]["prompt_style"], "sentences")
        self.assertEqual([c["settings"]["lora"] for c in adapter["candidates"]], ["adapter"] * 3)
        self.assertEqual(adapter["candidates"][2]["settings"]["lora_weight"], .9)
        self.assertEqual(with_te["candidates"][2]["id"], "prior_w0p73")
        self.assertEqual(with_te["candidates"][2]["vars"]["lora_weight"], .88)
        self.assertEqual(with_te["candidates"][3]["settings"],
                         {"steps": 28, "lora": "adapter", "lora_weight": .75, "lora_clip_weight": .75})
        variables = {entry["name"]: entry for entry in klein["variables"]}
        self.assertEqual(variables["steps"]["values"][-1], 40)
        self.assertIn("dpmpp_2m:karras", variables["sampler_scheduler"]["values"])
        self.assertIn("sigma schedule", variables["sampler_scheduler"]["why"])
        self.assertEqual(variables["precision"]["values"], ["fp8", "bf16", "int8_convrot", "fp16"])

    def test_cell_build_pairs_dimensions_conditioning_and_inclusive_health_limits(self):
        drawing = self.candidate("render", settings={"resolution_mp": 1.5})
        drawing["vars"]["prompt_style"] = "tags"
        references = {**self.case, "conditioning": "references"}
        step = model_tuner._build_step_for_cell(drawing, references, 17, "pair", stage_inputs=True)
        self.assertEqual(step, dict(id="pair", kind="image", engine="klein", model="klein", steps=4,
                                    width=384, height=240, seed=17, prompt="cup, soft light",
                                    references=["ref.png"], use_tuned_profile=False))
        edit = model_tuner._build_step_for_cell(self.candidate("edit", engine="qwenedit"), references, 29, "pair")
        self.assertEqual((edit["kind"], edit["input"], edit["prompt"], edit["width"], edit["height"]),
                         ("edit", "ref.png", "A cup in soft light.", 320, 192))
        self.assertEqual(model_tuner._seconds_hint({"est_seconds": 1.25}), 1.25)
        self.assertIsNone(model_tuner._seconds_hint({"est_seconds": 0}))
        self.assertEqual([len(chunk) for chunk in model_tuner.lease_chunks([{}] * 52, 120.)], [20, 20, 12])
        checks, ok, score = model_tuner._cell_score({"checks": [], "health_score": .8}, .62, .25, .18,
                                                     is_edit=True, refs_case=False)
        self.assertEqual((ok, score), (True, .727))
        self.assertEqual([(c["unit"], c["limit"], c["pass"]) for c in checks],
                         [("cosine", .62, True), ("oklab", .18, True)])

    def test_host_fallback_parses_nvidia_smi_and_reads_runtime_pin(self):
        import subprocess
        import urllib.request

        self.write("comfyui.lock.json", {"comfyui": {"commit": "fixture-pin"}})
        self.assertEqual(model_tuner._read_comfyui_commit(self.home), "fixture-pin")
        with (
            mock.patch.object(urllib.request, "urlopen", side_effect=OSError),
            mock.patch.object(model_tuner.subprocess, "run",
                              return_value=subprocess.CompletedProcess([], 0, "fixture accelerator, 12400, 12000\n", "")),
            mock.patch.object(model_tuner.host_info, "inventory", return_value={"devices": []}) as inventory,
        ):
            self.assertEqual(self.live_probe(self.home), {"devices": []})
        self.assertEqual(inventory.call_args.args, (self.home, {"devices": [
            dict(name="fixture accelerator", type="cuda", vram_total=12400 * 2**20, vram_free=12000 * 2**20),
        ]}))

    def test_leased_job_groups_cases_in_the_child_and_preserves_failure(self):
        import subprocess

        error = subprocess.CompletedProcess([], 1, stdout="", stderr="render stopped")
        with mock.patch.object(model_tuner.subprocess, "run", return_value=error) as run:
            self.assertIs(model_tuner.run_art_job_leased("fixture-art", "jobs/in.json",
                                                        model_id="tiny", priority=3), error)
        self.assertEqual(run.call_args.args, (["fixture-art", "run", "jobs/in.json", "--priority", "3"],))
        self.assertEqual(run.call_args.kwargs["env"]["ARTPIPE_BENCH_GROUP"], "1")

    def test_group_isolates_failed_candidate_and_reuses_successful_cached_cell(self):
        import subprocess

        good, bad = self.candidate("good", steps=4), self.candidate("bad", steps=7)
        cells = [(c, self.case, 17) for c in (good, bad)]
        wallclock = iter([0., 2., 2., 7., 7., 10.])
        submitted = []
        def fake_run(abin, job_path, *, model_id, priority, task):
            self.assertEqual((abin, model_id, priority, task), ("fixture-art", "klein", 3, "tune:klein:0"))
            steps = json.loads((self.home / job_path).read_text())["steps"]
            self.assertTrue(all(st["use_tuned_profile"] is False for st in steps))
            submitted.append([s["steps"] for s in steps])
            if len(steps) > 1 or steps[0]["steps"] == 7:
                return subprocess.CompletedProcess([], 0 if len(steps) > 1 else 1,
                                                   json.dumps({"ok": False, "error": "rejected"}), "")
            step, = steps
            mf = self.write("fake-run/manifest.json", {"steps": [{"id": step["id"], "graphs": [{"seconds": 1.25}, {"seconds": 2.5}]}]})
            image = mf.parent / step["id"] / "replacement.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(self.ref.read_bytes())
            return subprocess.CompletedProcess([], 0, "\n".join(["runner note", json.dumps({
                "ok": True, "manifest": str(mf.relative_to(self.home)),
            })]), "")
        scratch = self.home / "bench"
        with (
            mock.patch.object(model_tuner, "run_art_job_leased", side_effect=fake_run) as spawn,
            mock.patch.object(model_tuner.time, "perf_counter", side_effect=lambda: next(wallclock)),
            mock.patch.object(model_tuner, "_extract_features_subprocess", return_value=[{}, {}]) as extract,
            mock.patch.object(tune_metrics, "measure_render_health", return_value=dict(ok=True, health_score=.9, checks=[], fails=[])),
            mock.patch.object(tune_metrics, "dinov3_cosine", return_value=.8),
            mock.patch.object(tune_metrics, "dinov3_lpips", return_value=.25),
            mock.patch.object(tune_metrics, "ms_oklab_distance", return_value=.1),
        ):
            rows, seconds = model_tuner.execute_cells_grouped(cells, out_dir=scratch, home=self.home,
                                                              art_bin="fixture-art", priority=3)
            cached, cached_seconds = model_tuner.execute_cells_grouped([cells[0]], out_dir=scratch, home=self.home,
                                                                       art_bin="fixture-art", priority=3)
        self.assertEqual((submitted, spawn.call_count, seconds, cached_seconds), ([[4, 7], [7], [4]], 3, 8.75, 0.))
        failure, success = rows
        self.assertEqual((failure["candidate_id"], failure["error"], failure["pass"], failure["gpu_seconds"]),
                         ("bad", "rejected", False, 5.))
        self.assertEqual((success["candidate_id"], success["quality_score"], success["pass"], success["gpu_seconds"]),
                         ("good", .835, True, 3.75))
        self.assertEqual(cached, [{**success, "cached": True}])
        extract.assert_called_once_with([self.ref, Path(success["image_path"])], self.home)
        self.assertEqual(json.loads((scratch / "cell_cache.jsonl").read_text()), success)

    def test_feature_worker_writes_ordered_input_and_removes_intermediates(self):
        import subprocess

        expected = np.array([[1., 2.], [3., 4.]])
        paths = [self.ref, self.home / "second.png"]
        def fake_run(argv, **options):
            self.assertEqual(argv[:2], ["fixture-python", "-c"])
            self.assertIn(f"sys.path.insert(0, {str(self.home / 'tools/artpipe')!r})", argv[2])
            self.assertEqual(json.loads(Path(argv[3]).read_text()), [str(p) for p in paths])
            np.savez(argv[4], cls=expected, patches=expected[:, None, :])
            self.assertEqual(options, dict(check=True, capture_output=True, text=True))
            return subprocess.CompletedProcess(argv, 0)
        with (
            mock.patch.object(model_tuner, "_feature_python", return_value="fixture-python"),
            mock.patch.object(model_tuner.subprocess, "run", side_effect=fake_run),
        ):
            rows = model_tuner._extract_features_subprocess(paths, self.home)
        np.testing.assert_array_equal([r["cls"] for r in rows], expected)
        np.testing.assert_array_equal([r["patches"] for r in rows], expected[:, None, :])
        self.assertEqual(list((self.home / "data/artpipe/tmp").iterdir()), [])

    def test_tune_rungs_rank_candidates_and_persist_reference_checks(self):
        from PIL import Image

        squareish = self.home / "squareish.png"
        Image.new("RGB", (4, 39), (45, 31, 90)).save(squareish)
        canvas, = model_tuner.cases_from_refs([squareish])
        self.assertEqual((canvas["width"], canvas["height"]), (320, 1536))
        ref_case = model_tuner.cases_from_refs([self.ref], "Keep the exact shape.")[0]
        inc = self.candidate("inc", incumbent=True)
        strong = self.candidate("strong", steps=8)
        secondary = self.candidate("secondary", steps=6)
        unscored = self.candidate("unscored", steps=9)
        plan = {"candidates": [unscored, secondary, strong, inc], "cost_estimate": {"predicted_gpu_seconds": 24.}}
        priors = self.prior("target", "klein")
        rungs = []
        def score(cells, **kwargs):
            rungs.append([(c["id"], seed) for c, _, seed in cells])
            self.assertEqual(kwargs["out_dir"], self.home / "tune-run/bench")
            out = [self.row(c, case, seed, quality={"strong": .9, "secondary": .8, "inc": .6, "unscored": .5}[c["id"]])
                   for c, case, seed in cells]
            for row in out:
                if row["candidate_id"] == "unscored":
                    row.pop("quality_score")
            return out, (21.0 if len(rungs) == 1 else 9.0)
        def compare(challenger, _inc, **_kwargs):
            return {"promote": challenger[0]["candidate_id"] == "strong", "reason": "synthetic paired score"}
        with (
            mock.patch.object(model_tuner, "gather_stage1_priors", return_value=priors),
            mock.patch.object(model_tuner, "plan_candidates", return_value=plan),
            mock.patch.object(model_tuner, "execute_cells_grouped", side_effect=score),
            mock.patch.object(model_tuner, "_resolve_model_vram", return_value=self.vram) as fit,
            mock.patch.object(model_tuner.profiles, "metadata", return_value={"precision": {"denoiser": "fp8"}}),
            mock.patch.object(tune_metrics, "paired_compare", side_effect=compare),
        ):
            profile = model_tuner.tune("target", home=self.home, out_dir=self.home / "tune-run", max_gpu_minutes=.75,
                                       offline=True, refs=[str(self.ref)], refs_prompt="Keep the exact shape.",
                                       job_fields={"offload": "dynamic"}, art_bin="fixture-art")
        self.assertEqual(rungs, [[("unscored", 17), ("secondary", 17), ("strong", 17), ("inc", 17)],
                                 [("inc", 29), ("strong", 29), ("secondary", 29)]])
        self.assertTrue(profile["ok"])
        self.assertTrue(profile["promoted"])
        self.assertEqual((profile["incumbent_id"], profile["recommended_id"], profile["recommended_model"]),
                         ("inc", "strong", "klein"))
        self.assertRegex(profile["date"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertEqual(profile["recommended_settings"], {"steps": 8, "offload": "dynamic"})
        self.assertEqual(profile["conditions"], {
            "device": self.device["name"], "device_info": self.device, "host_fingerprint": {"id": "test-host"},
            "required_vram_mib": 8960, "configured_placement": "default", "job_fields": {"offload": "dynamic"},
            "fit_source": "estimated", "comfyui_commit": None, "precision": {"denoiser": "fp8"}, "lora_stack": [],
            "styles_measured": ["refs"], "seeds_measured": [17, 29], "task_kind": "image",
            "refs": [ref_case["id"]], "refs_prompt": "Keep the exact shape.",
        })
        self.assertEqual({k: profile["ranking"][k] for k in ("n_cells", "n_styles", "n_cases", "within_seeds_pass_rate")},
                         dict(n_cells=2, n_styles=1, n_cases=1, within_seeds_pass_rate=1.0))
        self.assertEqual(profile["cost_accuracy"], dict(measured_on_device=self.device, predicted_gpu_seconds=24.,
                                                       actual_gpu_seconds=30., predicted_gpu_minutes=.4,
                                                       actual_gpu_minutes=.5, actual_over_predicted_ratio=1.25))
        self.assertEqual(profile["candidates"][0]["mean_quality_score"], 0.)
        self.assertEqual(profile["canary_anchor"]["step"]["references"], ["ref.png"])
        self.assertEqual(profile["canary_anchor"]["dinov3_ref_cosine"], .9)
        self.assertEqual(profile["likeness_control"], dict(measured=False, reason="needs at least 2 references and 1 rendered cell"))
        record = self.home / "data/artpipe/models/tuned/target__refs.json"
        self.assertEqual(Path(profile["profile_path"]), record)
        self.assertEqual(json.loads(record.read_text())["recommended_id"], "strong")
        self.assertTrue((self.home / "tune-run/priors.json").read_text().endswith("\n"))
        fit.assert_called_once_with("klein", "klein", home=self.home, host_doc=self.host, configured_placement="default")

    def test_single_candidate_fit_stop_reports_cost_warnings(self):
        cand = self.candidate("only")
        cost = {**self.vram, "fit_stop": True, "budget_warnings": ["insufficient fixture RAM"]}
        with (
            mock.patch.object(model_tuner, "gather_stage1_priors", return_value=self.prior("target", "klein")),
            mock.patch.object(model_tuner, "plan_candidates", return_value={"cost_estimate": cost, "candidates": [cand]}),
            mock.patch.object(model_tuner, "execute_cells_grouped") as render,
        ):
            stopped = model_tuner.tune("target", home=self.home)
        self.assertFalse(stopped["ok"])
        self.assertEqual(stopped["budget_warnings"], ["insufficient fixture RAM"])
        self.assertEqual(stopped["available_vram_mib"], 24576)
        render.assert_not_called()

    def test_likeness_filters_nonexistent_renders_and_scores_correct_reference(self):
        reference_b = self.home / "ref-b.png"
        render_b = self.home / "render-b.png"
        for path in (reference_b, render_b):
            path.write_bytes(self.ref.read_bytes())
        case_b = {**self.case, "id": "second", "image": str(reference_b)}
        measures = [{"cls": np.array(row)} for row in ([1., 0.], [0., 1.], [0., 1.])]
        rows = [{"case": "second", "image_path": str(render_b)},
                {"case": self.case["id"], "image_path": str(self.home / "missing.png")},
                {"case": "missing", "image_path": str(render_b)}]
        with (
            mock.patch.object(model_tuner, "_extract_features_subprocess", return_value=measures) as load,
            mock.patch.object(model_tuner, "_extract_siglip_subprocess", return_value=None),
        ):
            facts = model_tuner.likeness_control(rows, [self.case, case_b], self.home)
        self.assertEqual({k: v for k, v in facts.items() if k != "siglip"},
                         dict(measured=True, cells=1, own_ref_cosine_mean=1.0, other_ref_cosine_mean=0.0,
                              own_beats_every_other=1.0))
        self.assertFalse(facts["siglip"]["measured"])
        load.assert_called_once_with([self.ref, reference_b, render_b], self.home)

    def test_one_candidate_with_no_renders_reports_unmeasured(self):
        plan = {"candidates": [self.candidate("only")], "cost_estimate": {"predicted_gpu_seconds": 30}}
        with (
            mock.patch.object(model_tuner, "gather_stage1_priors", return_value=self.prior("target", "klein")),
            mock.patch.object(model_tuner, "plan_candidates", return_value=plan),
            mock.patch.object(model_tuner, "load_8style_cases", return_value=[self.case]),
            mock.patch.object(model_tuner, "execute_cells_grouped", return_value=([], 0.)),
        ):
            profile = model_tuner.tune("target", home=self.home, offline=True)
        self.assertEqual(profile["error"], "no_cells_measured")
        empty = model_tuner._summarize_candidate(plan["candidates"][0], [], device_info=self.device)
        self.assertEqual(empty, {"id": "only", "n": 0, "pass_rate": 0., "mean_quality": 0.,
                                 "measured_on_device": self.device})

    def test_drift_uses_pinned_output_and_exact_fingerprint(self):
        import subprocess

        anchor = {"step": {"id": "canary", "kind": "image"}, "reference_image": str(self.ref),
                  "sha256": hashlib.sha256(self.ref.read_bytes()).hexdigest()}
        p = self.write("profile.json", {
            "canary_anchor": anchor, "conditions": {"host_fingerprint": {"id": "other-host"}},
            "validity": {"device": "other accelerator"},
        })
        img = self.home / "run/canary/render.png"
        img.parent.mkdir(parents=True)
        img.write_bytes(self.ref.read_bytes())
        result = subprocess.CompletedProcess([], 0, json.dumps({"ok": True, "manifest": "run/manifest.json"}), "")
        with (
            mock.patch.object(model_tuner.subprocess, "run", return_value=result) as spawn,
            mock.patch.object(model_tuner, "_extract_features_subprocess", return_value=[{}, {}]) as load,
            mock.patch.object(tune_metrics, "measure_render_health", return_value={"ok": True}),
            mock.patch.object(tune_metrics, "dinov3_cosine", return_value=.980),
            mock.patch.object(tune_metrics, "dinov3_lpips", return_value=.155),
            mock.patch.object(tune_metrics, "ms_oklab_distance", return_value=.030),
        ):
            facts = model_tuner.run_drift_check("target", home=self.home, art_bin="fixture-art", profile_path=p, priority=3)
        self.assertTrue(facts["ok"])
        self.assertTrue(facts["stale_host"])
        self.assertTrue(facts["bit_exact"])
        self.assertFalse(facts["drift_detected"])
        self.assertEqual(facts["pixel_mae"], 0.0)
        self.assertEqual(facts["stored_device"], "other accelerator")
        spawn.assert_called_once_with(["fixture-art", "run", "output/tuning/_staging/jobs/drift_target.json",
                                       "--priority", "3"], cwd=str(self.home),
                                      capture_output=True, encoding="utf-8", check=False)
        load.assert_called_once_with([self.ref, img], self.home)
        self.assertEqual(json.loads((self.home / "output/tuning/drift/target/drift.json").read_text()), facts)

    def test_planted_validation_reports_failed_and_unpromoted_settings(self):
        self.write("comfyui.lock.json", {"comfyui": {"commit": "fixture"}})
        submitted = {}
        def score(cells, **kwargs):
            self.assertEqual(kwargs["out_dir"], self.home / "validation/bench")
            self.assertEqual(kwargs["home"], self.home)
            self.assertEqual(kwargs["art_bin"], "fixture-art")
            for cand, _, seed in cells:
                self.assertEqual(seed, 42)
                submitted[cand["id"]] = cand
            return [self.row(c, case, seed, passed="good" in c["id"],
                             quality=.9 if "good" in c["id"] else .2) for c, case, seed in cells], 12.
        with (
            mock.patch.object(model_tuner, "load_8style_cases", return_value=[self.case]),
            mock.patch.object(model_tuner, "execute_cells_grouped", side_effect=score),
        ):
            result = model_tuner.validate_tuner(home=self.home, out_dir=self.home / "validation", art_bin="fixture-art")
        self.assertTrue(result["ok"])
        self.assertEqual((result["families_tested"], result["planted_total"], result["caught"], len(result["results"])),
                         (5, 12, 12, 12))
        self.assertEqual({r["group"] for r in result["results"]},
                         {"noobai-xl-v11", "klein-base-4b", "klein_and_lora", "qwenedit", "zimage"})
        self.assertEqual((result["catch_rate"], result["any_planted_promoted"], result["gpu_seconds"]), (1., False, 12.))
        self.assertEqual(submitted["noobai_bad_wrong_vae"]["settings"]["cfg"], 5.)
        base = submitted["klein_base_good"]
        self.assertEqual((base["engine"], base["kind"], base["vars"]), ("klein", "image", {"prompt_style": "sentences"}))
        understepped = submitted["klein_base_bad_halfsteps_cfg1"]
        self.assertEqual((understepped["kind"], understepped["vars"]), ("image", {"prompt_style": "sentences"}))
        self.assertEqual(submitted["klein_distilled_good"]["settings"], {"steps": 4, "sampler": "euler", "scheduler": "flux2"})
        self.assertEqual(submitted["klein_lora_bad_weight_1p8"]["model"], "klein")
        self.assertEqual(submitted["qwenedit_bad_undistilled_3step_cfg1"]["model"], "qwenedit")
        self.assertEqual(submitted["zimage_good"]["kind"], "image")
        self.assertEqual(submitted["zimage_bad_shift18_2steps"]["model"], "zimage")
        self.assertTrue(all(r["defect"] and r["caught"] for r in result["results"]))
        self.assertEqual(json.loads((self.home / "validation/summary.json").read_text()), result)

    def test_comparison_reuses_matching_cache_and_records_winner_conditions(self):
        models = ["branch/early", "later"]
        for model in models:
            self.write(f"data/artpipe/models/tuned/{model}.json", {
                "family": "klein", "recommended_model": model, "recommended_settings": {"steps": 4},
                "conditions": {"task_kind": "image"},
            })
        self.write("comfyui.lock.json", {"comfyui": {"commit": "fixture-pin"}})

        def cached_record(model):
            cand = dict(id=model, engine="klein", kind="image", model=model, settings={"steps": 4},
                        vars={"prompt_style": "sentences"})
            ckey = model_tuner._cell_cache_key(cand, self.case, 17)
            source = self.home / f"output/tuning/runs/{model}/bench/cell_cache.jsonl"
            source.parent.mkdir(parents=True, exist_ok=True)
            row = {"cache_key": ckey, "image_path": str(self.ref)}
            source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            return row

        early = cached_record(models[0])
        slug = "branch_early__vs__later__painterly"
        cache = self.home / f"output/tuning/comparisons/{slug}/bench/cell_cache.jsonl"

        def score(cells, **options):
            self.assertEqual(options["out_dir"], cache.parent)
            self.assertEqual(options["art_bin"], "fixture-art")
            self.assertEqual([(c["id"], case["id"], seed) for c, case, seed in cells],
                             [(model, self.case["id"], 17) for model in models])
            return [self.row(c, case, seed, passed=c["id"] == models[0],
                             quality=.9 if c["id"] == models[0] else .4)
                    for c, case, seed in cells], 6.

        with (
            mock.patch.object(model_tuner, "load_8style_cases", return_value=[self.case]),
            mock.patch.object(model_tuner, "_resolve_model_vram", return_value=self.vram) as fit,
            mock.patch.object(model_tuner, "estimate_step_gpu_seconds", return_value=(3.5, "fixture")),
            mock.patch.object(model_tuner, "execute_cells_grouped", side_effect=score) as render,
            mock.patch.object(model_tuner.profiles, "metadata", return_value={"precision": {"denoiser": "fp8"}}),
            mock.patch.object(model_tuner.profiles, "load_tuned_profile", return_value=None),
            mock.patch.object(tune_metrics, "paired_compare", return_value={"promote": True, "reason": "fixture win"}),
        ):
            plan = model_tuner.compare_models(list(reversed(models)), home=self.home, seeds=(17,),
                                              offline=True, plan_only=True, style_filter="painterly")
            self.assertEqual((plan["total_cells"], plan["cached_cells"], plan["renders_needed"]), (2, 1, 1))
            self.assertEqual((plan["predicted_gpu_seconds"], plan["predicted_gpu_minutes"]), (12.5, .21))
            self.assertEqual([json.loads(line) for line in cache.read_text().splitlines()], [early])
            render.assert_not_called()
            later = cached_record(models[1])
            ready = model_tuner.compare_models(models, home=self.home, seeds=(17,), offline=True,
                                               plan_only=True, style_filter="painterly")
            self.assertEqual((ready["renders_needed"], ready["predicted_gpu_seconds"]), (0, 0.))
            self.assertEqual([json.loads(line) for line in cache.read_text().splitlines()], [early, later])
            record = model_tuner.compare_models(models, home=self.home, seeds=(17,), offline=True,
                                                style_filter="painterly", art_bin="fixture-art")
            render.assert_called_once()
            fit.return_value = {**self.vram, "fit_stop": True, "required_vram_mib": 50000}
            rejected = model_tuner.compare_models(models, home=self.home, seeds=(17,), offline=True,
                                                  style_filter="painterly", art_bin="fixture-art")
        self.assertFalse(rejected["ok"])
        self.assertEqual(sorted(rejected["unfit_models"]), models)
        self.assertTrue(record["ok"])
        self.assertEqual(record["models"], models)
        self.assertEqual(record["winner"], models[0])
        self.assertRegex(record["updated"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.assertEqual([e["family"] for e in record["entries"]], ["klein", "klein"])
        self.assertEqual([e["single_seed_pass_rate"] for e in record["entries"]], [1., 0.])
        self.assertEqual(record["entries"][0]["conditions"]["comfyui_commit"], "fixture-pin")
        self.assertEqual(record["entries"][0]["conditions"]["seeds_measured"], [17])
        self.assertEqual(record["entries"][0]["conditions"]["precision"], {"denoiser": "fp8"})
        target = self.home / f"data/artpipe/models/comparisons/{slug}.json"
        self.assertEqual(Path(record["comparison_path"]), target)
        self.assertEqual(json.loads(target.read_text())["winner"], models[0])

    def test_plan_overlay_exposes_only_promoted_fresh_fields(self):
        profile = {"promoted": True, "confidence": "validated", "recommended_model": "tiny",
                   "recommended_settings": {"steps": 11, "cfg": 3.}}
        with (
            mock.patch.object(model_tuner.profiles, "load_tuned_profile", return_value=profile),
            mock.patch.object(model_tuner.profiles, "tuned_profile_host", return_value=(False, None)) as stale,
        ):
            pickup = model_tuner._plan_pickup("tiny", self.home)
            self.assertEqual(pickup, {"overlay": True, "profile": "data/artpipe/models/tuned/tiny.json",
                                      "stale": False, "fields": ["cfg", "steps"]})
            stale.return_value = (True, None)
            self.assertEqual(model_tuner._plan_pickup("tiny", self.home)["fields"], [])
            stale.return_value = (False, "This host could not be identified this time: fixture.")
            pickup = model_tuner._plan_pickup("tiny", self.home)
            self.assertEqual((pickup["overlay"], pickup["stale"]), (True, None))
            self.assertIn("could not be identified", pickup["host_unidentified"])


    def test_empty_group_sets_up_work_dir_and_ranking_lists_failed_cells_first(self):
        out = self.home / "new/work"
        self.assertEqual(model_tuner.execute_cells_grouped([], out_dir=out, home=self.home, art_bin="fixture-art"), ([], 0.))
        self.assertTrue(out.is_dir())
        cand = self.candidate("first")
        records = [self.row(cand, self.case, 17, quality=.2), self.row(cand, self.case, 29, passed=False, quality=.7)]
        summary = model_tuner._summarize_candidate(cand, records, device_info=self.device)
        self.assertEqual([w["seed"] for w in summary["worst_cases"]], [29, 17])
        self.assertEqual(summary["within_seeds_pass_rate"], 1.)
        self.assertEqual(summary["mean_quality_score"], .45)
