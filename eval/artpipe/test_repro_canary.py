"""Offline coverage for reproduction-canary metadata, cached renders, and checks."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import repro_canary as canary


class ReproCanaryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.home = Path(scratch.name)
        self.enterContext(mock.patch.object(canary.model_tuner.profiles, "ROOT", self.home))
        self.host = {"cpu_threads": 4, "os": "synthetic", "arch": "cpu"}
        self.enterContext(mock.patch.object(canary.model_tuner, "_probe_host", return_value=self.host))

    def write(self, name, value):
        dest = self.home / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(value), encoding="utf-8")
        return dest

    def image(self, name, color=(60, 80, 92)):
        path = self.home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 16), color).save(path)
        return path

    def record(self, ident=12, **values):
        return dict(id=ident, seed=17 + ident, prompt=f"synthetic subject {ident}", single_pass=True,
                    uses_lora=False, needs_input_image=False, width=832, height=1216,
                    url=f"https://fixture.invalid/{ident}.png", **{"steps": 8, "cfg": 1.0}) | values

    def test_target_families_and_exact_checkpoint_vae_markers(self):
        expected = {
            "zimage": ("zimage", True, "zimage_turbo", [2442439, 3102528, 3096324], 1),
            "klein": ("klein", True, "klein_4b", [2612557], 1),
            "klein-base-4b": ("klein", False, "klein_4b_base", [2612552, 2608316], 1),
            "sdxl": ("sdxl", False, "sdxl_base", [128078, 126601], 1),
            "animagine": ("sdxl", False, "animagine", [1408658, 1337429, 1409042], 2),
            "illustrious-xl-v11": ("sdxl", False, "illustrious", [1411690, 1389133, 889818], 2),
            "noobai-xl-v11": ("sdxl", False, "noobai", [1116447], 2),
        }
        cols = ("engine", "distilled", "family_id", "version_ids", "default_clip_skip")
        self.assertEqual({k: tuple(spec[c] for c in cols) for k, spec in canary.MODEL_TARGETS.items()}, expected)
        cases = [
            ("zimage", "z-image-turbo.safetensors", "parts/flux_vae.safetensors", "bystable-zimage_turbo"),
            ("klein", "flux-2-klein-4b.safetensors", "parts/flux.2-vae.safetensors", "flux-2-klein-4b-base"),
            ("klein-base-4b", "klein-base-4b.safetensors", "parts/flux.2-vae.safetensors", "klein-base-4b-9b"),
            ("sdxl", "sdxl_base_1.0.safetensors", "parts/sd_xl_ae.safetensors", "sdxl_base_1.0-refiner"),
            ("sdxl", "sd_xl_base.safetensors", "parts/sdxl-vae.safetensors", "sd_xl_base-nf4"),
            ("noobai-xl-v11", "noobai_xl_v1.1.safetensors", "parts/sdxl-vae.safetensors", "noobai_xl_v1.1-vpred"),
        ]
        for model, filename, vae, rejected in cases:
            with self.subTest(model=model, filename=filename):
                spec = canary.MODEL_TARGETS[model]
                self.assertIs(canary.name_matches_target(f"models/{filename}", spec), True)
                self.assertIs(canary.name_matches_target(f"models/never-{filename}/different", spec), False)
                self.assertIs(canary.name_matches_target(f"models\\{filename}\\different", spec), False)
                self.assertIs(canary.name_matches_target(rejected, spec), False)
                self.assertIs(canary.vae_matches_target(vae, spec), True)
                self.assertIs(canary.vae_matches_target("custom_vae.safetensors", spec), False)
                self.assertIs(canary.vae_matches_target(f"parts/{Path(vae).stem}/different", spec), False)
                self.assertIs(canary.vae_matches_target(f"parts\\{Path(vae).stem}\\different", spec), False)

    def test_exact_and_snapped_canvas_dimensions(self):
        for w, h, accepted, snapped in ((512, 2048, True, (512, 2048)), (384, 600, False, (512, 800)),
                                         (1801, 901, False, (1344, 672)), (1, 1800, False, (64, 1344)),
                                         (901, 779, False, (896, 784))):
            with self.subTest(w=w, h=h):
                self.assertIs(canary._exact_dims_ok(w, h), accepted)
                self.assertEqual(canary._snap_dims(w, h), snapped)

    def test_translate_sampling_defaults_normalizes_a1111_and_preserves_native_workflow(self):
        record = self.record(seed=(2 ** 62) + 37, steps=300, width=1801, height=901, prompt="  a woven cup  ",
                             negative="busy backdrop", cfg=.5, comfy_workflow=True, raw_scheduler="linear_quadratic",
                             sampler="uni_pc", scheduler="mystery")
        base = canary.record_to_artpipe_step("klein-base-4b", record, step_id="copy")
        self.assertEqual(base, dict(id="copy", kind="image", engine="klein", model="klein-base-4b", prompt="a woven cup",
                                    width=1344, height=672, steps=60, seed=37, cfg=1., negative="busy backdrop",
                                    sampler="uni_pc", scheduler="linear_quadratic", use_tuned_profile=False))
        distilled = canary.record_to_artpipe_step("klein", record, step_id="copy", seed_override=2)
        self.assertEqual((distilled["seed"], distilled["scheduler"], distilled["sampler"]), (2, "linear_quadratic", "uni_pc"))
        self.assertNotIn("cfg", distilled)
        self.assertNotIn("negative", distilled)
        unfixed = canary.record_to_artpipe_step("klein", record, step_id="copy", apply_fixes=False)
        self.assertEqual(unfixed["scheduler"], "normal")
        for sampler in ("dpm_adaptive", "dpmpp_sde_gpu", "dpmpp_2m", "res_multistep_ancestral", "res_2s", "uni_pc"):
            with self.subTest(sampler=sampler):
                self.assertEqual(canary.record_to_artpipe_step("klein", {**record, "sampler": sampler}, step_id="copy")["sampler"],
                                 sampler)
        sdxl = canary.record_to_artpipe_step("animagine", self.record(prompt="", sampler="DPM++ 2M Karras",
                                             scheduler=None, cfg=42, steps=None), step_id="copy")
        self.assertEqual(sdxl, dict(id="copy", kind="image", engine="sdxl", model="animagine", prompt="illustration",
                                    width=832, height=1216, steps=28, seed=29, cfg=15., sampler="dpmpp_2m",
                                    scheduler="karras", clip_skip=2, use_tuned_profile=False))
        z = canary.record_to_artpipe_step("zimage", self.record(shift=10., sampler="unknown", scheduler="mystery",
                                             steps=None, cfg=.5, negative="irrelevant"), step_id="copy")
        self.assertEqual(z, dict(id="copy", kind="image", engine="zimage", model="zimage", prompt="synthetic subject 12",
                                 width=832, height=1216, steps=8, seed=29, cfg=1., sampler="euler", scheduler="simple",
                                 shift=10., use_tuned_profile=False))
        no_cfg = canary.record_to_artpipe_step("zimage", self.record(cfg=None), step_id="copy")
        self.assertEqual(no_cfg["cfg"], 1.)
        direct_sdxl = canary.record_to_artpipe_step("sdxl", self.record(), step_id="copy")
        self.assertEqual((direct_sdxl["model"], direct_sdxl["engine"]), ("sdxl", "sdxl"))
        unknown = canary.record_to_artpipe_step("klein", self.record(sampler="unknown"), step_id="copy")
        self.assertEqual(unknown["sampler"], "euler")
        record = self.record(steps=None, negative="poor texture", cfg=None, sampler=None)
        plain = canary.record_to_artpipe_step("klein-base-4b", record, step_id="copy")
        self.assertEqual((plain["steps"], plain["sampler"], plain["cfg"], plain["negative"]),
                         (28, "euler", 4., "poor texture"))

    def test_collection_orders_clean_workflow_and_hosted_rows_with_a1111_quota(self):
        cache = self.home / "survey"
        cache.mkdir()
        survey = self.record(35, comfy_workflow=True, family="klein_4b", model_name="flux-2-klein-4b.safetensors")
        (cache / "survey_images.jsonl").write_text("\n" + json.dumps(self.record(37, family="zimage")) +
                                                   "\ninvalid json\n" + json.dumps(survey) + "\n")
        vid = 2612557
        hosted = self.record(13, vae="flux2-vae.safetensors")
        replayable = self.record(14, comfy_workflow=True, width=512, height=768)
        a1111 = self.record(15, a1111_forge=True)
        duplicate = self.record(16, seed=hosted["seed"], prompt=hosted["prompt"])
        hosted_bad = [
            self.record(17, needs_input_image=True), self.record(18, uses_lora=True),
            self.record(19, vae="custom-flux2-vae.safetensors"), self.record(20, seed=-1),
            self.record(21, nsfw=True), self.record(22, checkpoint_version_ids=[8]),
            self.record(23, model_name="flux-2-klein-4b-base"), self.record(24, width=383),
            self.record(25, single_pass=False), self.record(26, type="video"),
            self.record(27, url="http://fixture.invalid/item"),
        ]
        calls = []
        def fetch(path, params=None, **kwargs):
            self.assertEqual(kwargs, {"cache_dir": cache, "sfw_only": True})
            calls.append((path, params))
            if path.endswith(f"/{vid}"):
                return {"images": [self.record(2, nsfwLevel=4), self.record(3, type="video"),
                                   self.record(4, comfy_workflow=True, nsfwLevel=1)]}
            if not params.get("cursor"):
                return {"items": [a1111, hosted, replayable, duplicate, hosted, *hosted_bad],
                        "metadata": {"nextCursor": "next"}}
            return {"items": []}

        with (
            mock.patch.object(canary.civitai_cache, "fetch_json", side_effect=fetch),
            mock.patch.object(canary.civitai_survey, "parse_image_record", side_effect=lambda row: row),
        ):
            rows = canary.collect_model_canaries("klein", cache_dir=cache, limit=5, a1111_quota=1)
            more = canary.collect_model_canaries("klein", cache_dir=cache, limit=25, a1111_quota=1)
            self.assertEqual(more, rows)
            with self.assertRaisesRegex(ValueError, "Unsupported canary model"):
                canary.collect_model_canaries("invalid", cache_dir=cache)
        self.assertEqual([r["id"] for r in rows], [vid * 1000 + 2, 14, 35, 15, 13])
        self.assertEqual([r["source_tag"] for r in rows],
                         [f"showcase:{vid}", f"version:{vid}", "family:klein_4b", f"version:{vid}", f"version:{vid}"])
        self.assertEqual(calls[0], (f"/api/v1/model-versions/{vid}", None))
        first = {"limit": 100, "nsfw": "None", "sort": "Most Reactions", "period": "AllTime",
                 "withMeta": True, "modelVersionId": vid}
        pages = [("/api/v1/images", first), ("/api/v1/images", {**first, "cursor": "next"})]
        self.assertEqual(calls, [(f"/api/v1/model-versions/{vid}", None), *pages] * 2)

    def test_collection_prioritizes_workflow_from_second_page_even_after_first_fills_limit(self):
        def fetch(path, params=None, **_kwargs):
            if "model-versions" in path:
                return {}
            if params.get("cursor"):
                return {"items": [self.record(4, comfy_workflow=True)], "metadata": {"nextCursor": "third"}}
            return {"items": [self.record(2)], "metadata": {"nextCursor": "second"}}
        with (
            mock.patch.object(canary.civitai_cache, "fetch_json", side_effect=fetch) as client,
            mock.patch.object(canary.civitai_survey, "parse_image_record", side_effect=lambda row: row),
        ):
            items = canary.collect_model_canaries("klein", cache_dir=self.home, limit=1, a1111_quota=0)
        self.assertEqual([i["id"] for i in items], [4])
        self.assertEqual(client.call_count, 3)

    def test_collection_fills_unused_quota_from_remaining_workflows(self):
        only_comfy = [self.record(i, comfy_workflow=True) for i in range(10, 14)]
        def fetch(path, params=None, **_kwargs):
            return {} if "model-versions" in path else {"items": only_comfy}
        with (
            mock.patch.object(canary.civitai_cache, "fetch_json", side_effect=fetch),
            mock.patch.object(canary.civitai_survey, "parse_image_record", side_effect=lambda row: row),
        ):
            found = canary.collect_model_canaries("klein", cache_dir=self.home, limit=4, a1111_quota=2)
        self.assertEqual([r["id"] for r in found], [10, 11, 12, 13])

    def test_download_reference_manifest_verifies_png_and_uses_cached_digest(self):
        data = io.BytesIO()
        Image.new("RGBA", (13, 11), (80, 40, 210, 100)).save(data, format="PNG")
        raw = data.getvalue()
        valid = self.record(1, tool="ComfyUI")
        dest = self.home / "refs"
        with mock.patch.object(canary.urllib.request, "urlopen", return_value=io.BytesIO(raw)) as request:
            rows, transferred = canary.download_reference_images([valid], dest)
        self.assertEqual(transferred, len(raw))
        self.assertEqual(request.call_args.args[0].full_url, valid["url"])
        self.assertEqual(request.call_args.kwargs["timeout"], 30)
        self.assertEqual(request.call_args.args[0].get_header("User-agent"), canary.civitai_cache.USER_AGENT)
        doc = json.loads((dest / "manifest.json").read_text())
        digest_entry, = doc["images"]
        out = dest / "1.png"
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        self.assertEqual(rows, [{**valid, "ref_path": str(out), "ref_sha256": digest}])
        self.assertEqual(digest_entry, dict(id=1, file="1.png", sha256=digest, bytes=out.stat().st_size,
                                           source_url=valid["url"], tool="ComfyUI",
                                           license="Civitai public SFW showcase/community image (local non-distributed reproduction benchmark only; untracked)"))
        with Image.open(out) as image:
            self.assertEqual((image.mode, image.size, image.getpixel((0, 0))), ("RGB", (13, 11), (80, 40, 210)))
        with mock.patch.object(canary.urllib.request, "urlopen",
                               side_effect=[io.BytesIO(b"broken"), OSError("not fetched")]) as request:
            now, size = canary.download_reference_images([valid, self.record(2), self.record(3)], dest)
        self.assertEqual((now, size, request.call_count), (rows, 6, 2))
        self.assertEqual(json.loads((dest / "manifest.json").read_text())["images"], [digest_entry])
        self.assertEqual(sorted(p.name for p in dest.iterdir()), ["1.png", "manifest.json"])
        self.assertTrue((dest / "manifest.json").read_text().startswith('{\n  "schema":'))
        out.write_bytes(b"wrong content")
        with mock.patch.object(canary.urllib.request, "urlopen", return_value=io.BytesIO(raw)) as request:
            repaired, size = canary.download_reference_images([valid], dest)
        self.assertEqual(repaired, rows)
        self.assertEqual(size, len(raw))
        request.assert_called_once()

    def test_render_cache_uses_content_key_and_skips_absent_or_failed_records(self):
        cache = self.home / "cache"
        cache.mkdir()
        first = {"id": "first", "seed": 17, "prompt": "a cup"}
        self.assertEqual(canary.render_key(first), canary.render_key({"prompt": "a cup", "seed": 17, "id": "other"}))
        self.assertNotEqual(canary.render_key(first), canary.render_key({**first, "seed": 18}))
        known = {"id": "known", "seed": 23, "prompt": "some clay"}
        failed = {"id": "failed", "seed": 29, "prompt": "a scarf"}
        missing = {"id": "missing", "seed": 42, "prompt": "a kettle"}
        result = self.image("run/first/pass-01.png")
        self.image("run/known/pass-01.png")
        self.image("run/failed/pass-01.png")
        reused = self.image("different/known.png")
        cache_file = cache / "render_cache.jsonl"
        prior = {"key": canary.render_key(known), "png": str(reused), "seconds": .25}
        cache_file.write_text("invalid\n" + json.dumps(prior) + "\n")
        manifest = self.write("run/manifest.json", {"id": "fixture-run",
            "job": {"steps": [first, known, failed, missing]}, "steps": {
                "first": {"id": "first", "state": "ok", "graphs": [{"seconds": 1.02347}, {"seconds": .2}, {"seconds": None}],
                          "provenance": {"models": [{"sha256": "fixture-model-sha"}]}},
                "known": {"id": "known", "state": "ok"},
                "failed": {"id": "failed", "state": "error"},
                "missing": {"id": "missing", "state": "ok"},
            }})
        self.assertEqual(canary.record_run(manifest, cache), 1)
        key = canary.render_key(first)
        self.assertEqual(canary.load_render_cache(cache), {
            prior["key"]: prior,
            key: {"key": key, "png": str(result), "seconds": 1.223, "run": "fixture-run", "checkpoint_sha256": "fixture-model-sha"},
        })
        self.assertEqual(canary.record_run(manifest, cache), 0)

    def test_full_canary_reuses_renders_and_records_rng_subset_scores(self):
        specs = [
            self.record(1, seed=(2 ** 31 - 1) - 10, comfy_workflow=True, tool="ComfyUI", source_tag="showcase:fixture",
                        model_name="klein-4b", sampler="euler", scheduler="flux2", model_hash="fixture-weights"),
            self.record(2, a1111_forge=True, tool="A1111", source_tag="version:fixture",
                        model_name="klein4b", sampler="euler_ancestral", scheduler="normal", model_hash="other"),
            self.record(3, tool="hosted", source_tag="version:fixture", sampler="euler", scheduler="flux2"),
        ]
        ready = [{**rec, "ref_path": str(self.image(f"reference/{i}.png"))} for i, rec in enumerate(specs)]
        metrics = [
            [(.912347, .234567, .081111), (.811114, .679911, .183333), (.822225, .891112, .266667)],
            [(.81, .321234, .123456), (.81, .452789, .260123), (.81, .534567, .310987)],
            [(.951234, .491234, .108971), (.800001, .480001, .120001), (.812346, .538762, .350678)],
        ]
        render_values = {}
        def runner(abin, rel_job, *, model_id, priority, task):
            self.assertEqual((abin, model_id, priority, task), ("fixture-art", "klein", 3, "repro:klein:0"))
            steps = json.loads((self.home / rel_job).read_text())["steps"]
            self.assertEqual([st["id"] for st in steps],
                             [f"c{i:02d}_{label}" for i in range(3) for label in ["exact", "base1", "base2"]])
            first = specs[0]["seed"]
            self.assertEqual([st["seed"] for st in steps[:3]], [first, 99993, 199999])
            for i, step in enumerate(steps):
                png = self.image(f"run/{step['id']}/pass-01.png")
                render_values[str(png)] = metrics[i // 3][i % 3]
            manifest = {"id": "fixture-run", "job": {"steps": steps}, "steps": [
                {"id": st["id"], "state": "ok", "graphs": [{"seconds": 1.2345}],
                 "provenance": {"models": [{"sha256": "fixture-weights-current"}]}}
                for st in steps
            ]}
            self.write("run/manifest.json", manifest)
            return subprocess.CompletedProcess([], 0, json.dumps({"ok": True, "manifest": "run/manifest.json"}), "")

        def fetch_refs(records, where):
            self.assertEqual(records, specs)
            self.assertEqual(where, self.home / "data/artpipe/civitai/canary_refs/klein")
            return ready, 1234

        def features(paths, home):
            self.assertEqual(home, self.home)
            self.assertEqual([str(p) for p in paths[::4]], [r["ref_path"] for r in ready])
            return [render_values.get(str(p)) for p in paths]

        def health(path):
            return {"ok": "c01_" not in str(path)}

        kwargs = dict(per_model=3, baseline_seeds=2, home=self.home, art_bin="fixture-art", priority=3)
        with (
            mock.patch.object(canary, "collect_model_canaries", return_value=specs) as collect,
            mock.patch.object(canary, "download_reference_images", side_effect=fetch_refs),
            mock.patch.object(canary.model_tuner, "run_art_job_leased", side_effect=runner) as run,
            mock.patch.object(canary.model_tuner, "_extract_features_subprocess", side_effect=features),
            mock.patch.object(canary.tune_metrics, "dinov3_cosine", side_effect=lambda tensor, _: tensor[0]),
            mock.patch.object(canary.tune_metrics, "dinov3_lpips", side_effect=lambda tensor, _: tensor[1]),
            mock.patch.object(canary.tune_metrics, "ms_oklab_distance", side_effect=lambda p, _: render_values[str(p)][2]),
            mock.patch.object(canary.tune_metrics, "measure_render_health", side_effect=health),
        ):
            result = canary.run_model_repro_canary("klein", **kwargs)
            cached = canary.run_model_repro_canary("klein", **kwargs)
        collect.assert_called_once_with("klein", limit=3)
        run.assert_called_once()
        self.assertEqual(cached, {**result, "cached": True})
        self.assertEqual(result["schema"], "artpipe.repro_canary/1")
        self.assertTrue(result["ok"])
        self.assertTrue(result["apply_fixes"])
        self.assertEqual(result["downloaded_bytes"], 1234)
        self.assertEqual((result["renders"], result["gpu_seconds"], result["seconds_per_render"]), (9, 11.11, 1.234))
        self.assertIn("renders reused", result["gpu_seconds_note"])
        self.assertEqual(result["our_checkpoint_sha256"], "fixture-weights-current")
        self.assertEqual(result["run_manifest"], "run/manifest.json")
        first, cross, hosted = result["items"]
        self.assertEqual({k: first[k] for k in ("tool", "source_tag", "model_name", "sampler", "size", "exact_weights")},
                         dict(tool="ComfyUI", source_tag="showcase:fixture", model_name="klein-4b", sampler="euler",
                              size=[832, 1216], exact_weights=True))
        self.assertFalse(cross["exact_weights"])
        self.assertFalse(cross["closer_than_seed_mean"])
        self.assertTrue(cross["beats_all_3_seeds_lpips"])
        self.assertEqual(first["baseline_dinov3_cosine_mean"], .81667)
        self.assertEqual(first["baseline_dinov3_lpips_mean"], .78551)
        self.assertEqual(first["lpips_gain"], .55094)
        self.assertEqual(first["oklab_gain"], .14389)
        self.assertEqual(result["overall"], {
            "n": 3, "health_pass_rate": .6667, "mean_copy_cosine": .8912, "mean_baseline_cosine": .8109,
            "mean_cosine_gain": .0802, "mean_copy_lpips": .349, "mean_baseline_lpips": .5962,
            "mean_lpips_gain": .2472, "mean_oklab_gain": .1441, "closer_than_seed_mean_rate": .6667,
            "beats_all_3_seeds_rate": .6667,
        })
        self.assertEqual([result[k]["n"] for k in ("comfyui_embedded", "comfyui_and_hosted", "a1111_forge_cross_rng")], [1, 2, 1])
        self.assertTrue(hosted["closer_than_seed_mean"])
        summary = self.home / "output/tuning/repro_canary/klein/summary.json"
        self.assertEqual(json.loads(summary.read_text()), result)

    def test_full_canary_reports_failure_and_partial_cache_count(self):
        ref = self.record(1, ref_path=str(self.image("ref.png")))
        root = self.home / "work"
        leaf = root / "klein_nofix"
        leaf.mkdir(parents=True)
        exact = canary.record_to_artpipe_step("klein", ref, step_id="elsewhere", apply_fixes=False)
        png = self.image("earlier/exact.png")
        old = {"key": canary.render_key(exact), "png": str(png), "seconds": 2.}
        (leaf / "render_cache.jsonl").write_text(json.dumps(old) + "\n")
        with (
            mock.patch.object(canary, "collect_model_canaries", return_value=[ref]),
            mock.patch.object(canary, "download_reference_images", return_value=([ref], 0)),
            mock.patch.object(canary.model_tuner, "run_art_job_leased",
                              return_value=subprocess.CompletedProcess([], 0, json.dumps({"ok": False}), "batch failed")),
        ):
            report = canary.run_model_repro_canary("klein", per_model=1, baseline_seeds=2, home=self.home,
                                                   art_bin="fixture-art", work_root=root, apply_fixes=False)
        self.assertFalse(report["ok"])
        self.assertEqual((report["renders_cached"], report["returncode"], report["stderr_tail"]), (1, 0, "batch failed"))
        self.assertEqual(json.loads((leaf / "job.json").read_text())["steps"][0]["scheduler"], "normal")

    def test_quick_check_selects_biggest_saved_gain_and_preserves_exact_boundary(self):
        folder = "output/tuning/repro_canary/klein"
        self.assertEqual(canary.quick_check("klein", home=self.home)["error"],
                         "no stored full canary; run ./art tune MODEL --reproduce first")
        self.write(f"{folder}/summary.json", {"items": []})
        self.write(f"{folder}/job.json", {"steps": []})
        empty = canary.quick_check("klein", home=self.home)
        self.assertFalse(empty["ok"])
        self.assertEqual(empty["error"], "stored canary has no reproduced same-RNG items")
        steps, entries, cache = [], [], []
        for i, lpips, average in ((0, .2, .8), (1, .4, .5), (2, .1, .9)):
            steps += [dict(id=f"c{i:02d}_exact", prompt=f"sample {i}", seed=i + 17),
                      dict(id=f"c{i:02d}_base1", prompt=f"sample {i}", seed=i + 117)]
            png = self.image(f"snapshots/{i}/copy.png")
            base = self.image(f"snapshots/{i}/base.png")
            ref = self.image(f"snapshots/{i}/ref.png")
            entries.append(dict(civitai_id=i, a1111_forge=i == 2, beats_all_3_seeds_lpips=True,
                                copy_dinov3_lpips=lpips, baseline_dinov3_lpips_mean=average,
                                copy_path=str(png), ref_path=str(ref)))
            cache += [{"key": canary.render_key(st), "png": str(p)} for st, p in zip(steps[-2:], [png, base])]
        summary = self.write(f"{folder}/summary.json", {"run_manifest": "initial/manifest.json", "items": entries})
        self.write(f"{folder}/job.json", {"steps": steps})
        (summary.parent / "render_cache.jsonl").write_text("".join(json.dumps(row) + "\n" for row in cache))
        result = subprocess.CompletedProcess([], 0, json.dumps({"ok": True, "manifest": "refresh/manifest.json"}), "")
        expected_paths = [Path(entries[0]["ref_path"]), self.home / "refresh/q00/pass-01.png",
                          Path(entries[0]["copy_path"]), self.home / "snapshots/0/base.png"]
        values = {
            ("base", "ref"): .6,
            ("fresh", "ref"): .8,
            ("fresh", "old"): .005,
        }
        with (
            mock.patch.object(canary.model_tuner, "run_art_job_leased", return_value=result) as launch,
            mock.patch.object(canary.model_tuner, "_extract_features_subprocess", return_value=["ref", "fresh", "old", "base"]) as load,
            mock.patch.object(canary.tune_metrics, "dinov3_lpips", side_effect=lambda a, b: values[a, b]),
            mock.patch.object(canary.tune_metrics, "dinov3_cosine", side_effect=lambda a, _: .811 if a == "fresh" else .777),
        ):
            checked = canary.quick_check("klein", n=1, home=self.home, art_bin="fixture-art", priority=3)
        self.assertEqual(launch.call_args.args, ("fixture-art", "output/tuning/_staging/jobs/repro_quick_klein.json"))
        self.assertEqual(launch.call_args.kwargs, dict(model_id="klein", task="repro_quick:klein", priority=3))
        load.assert_called_once_with(expected_paths, self.home)
        self.assertEqual((checked["schema"], checked["renders"], checked["n"], checked["pass_rate"]),
                         ("artpipe.repro_quick_check/1", 1, 1, 1.))
        self.assertEqual(checked["items"], [{
            "civitai_id": 0, "new_copy_dinov3_lpips": .8, "stored_copy_dinov3_lpips": .2, "baseline_dinov3_lpips_min": .6,
            "new_copy_dinov3_cosine": .811, "baseline_dinov3_cosine_mean": .777, "new_vs_stored_copy_dinov3_lpips": .005,
            "beats_all_baselines": False, "matches_stored_copy": True, "pass": True,
        }])
        quick_job = json.loads((summary.parent / "quick_job.json").read_text())["steps"]
        self.assertEqual(quick_job, [{"id": "q00", "prompt": "sample 0", "seed": 17}])
        self.assertEqual(json.loads((summary.parent / "quick_check.json").read_text()), checked)


if __name__ == "__main__":
    unittest.main()
