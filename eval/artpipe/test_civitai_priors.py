"""Offline unit tests for tools/artpipe/civitai.py, NSFW cache guards, and LoRA compatibility."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import civitai  # noqa: E402
import civitai_cache  # noqa: E402
import civitai_corpus  # noqa: E402
import host_info  # noqa: E402
import main  # noqa: E402
import model_profiles as profiles  # noqa: E402
from picture_choice import KLEIN  # noqa: E402


def _make_safetensors(tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> bytes:
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    blobs = []
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        end = offset + len(data)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        blobs.append(data)
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + b"".join(blobs)


class CivitaiPriorsAndToolsTests(unittest.TestCase):
    def setUp(self):
        # These catalogue fixtures model hardware through explicit test data.
        # Keep the driver fallback independent of the host and its active GPU jobs.
        self.enterContext(mock.patch("probe.nvidia", return_value=[]))
        tmp_base = ROOT / "data/artpipe/tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_base)
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.cdir = self.home / "data/artpipe/civitai"
        (self.home / "comfyui/models/loras").mkdir(parents=True)
        (self.home / "models/checkpoints").mkdir(parents=True)

    def test_publisher_settings_keep_bounds_hints_and_escaped_lora_tags(self):
        self.assertEqual(civitai.extract_concept_tags([["simple_background", 30], ["ink_outline", 9], ["a", 8]]),
                         [["ink_outline", 9]])
        for html, expected in (
            ("&lt;lora:sample:0.65&gt;", {"lora_weight": {"recommended": .65, "range": None}}),
            ("Recommended weight: 3.5. VAE: model.vae", {"vae": "model.vae"}),
            ("CFG scale: 1.5 to 5. Clip skip 2. Shift: 1.2. Steps: 8. Turbo", {
                "cfg": [1.5, 5.], "clip_skip": 2, "shift": 1.2, "steps": [8, 8], "distilled_hint": True,
            }),
            ("An untuned watercolor example", {}),
        ):
            with self.subTest(html=html):
                expected_source = "civitai:model_description+version_description"
                self.assertEqual(civitai.parse_publisher_settings(html), {
                    "source": expected_source, "value": expected, "reliability": "low_unstructured_text" if expected else "none",
                })

    def test_header_cache_round_trip_and_missing_file_diagnostics(self):
        fake_url = "https://example.invalid/model.safetensors"
        self.assertEqual(civitai.inspect_safetensors_header(self.home / "missing.safetensors", cache_dir=self.cdir),
                         {"inspected": False, "reason": "file_not_found"})
        self.assertEqual(civitai.inspect_safetensors_header(fake_url, cache_dir=self.cdir, allow_network=False),
                         {"inspected": False, "reason": "network_disabled"})
        header = {"inspected": True, "has_te_weights": False, "top_training_tags": [["brush_work", 4]]}
        with mock.patch.object(civitai.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=json.dumps(header))):
            fresh = civitai.inspect_safetensors_header(fake_url, cache_dir=self.cdir)
        self.assertEqual(fresh, {**header, "concept_tags": [["brush_work", 4]], "cached": False})
        cached, = self.cdir.glob("headers/*/*.json")
        stored = json.loads(cached.read_text())
        self.assertEqual(stored["url"], fake_url)
        self.assertRegex(stored["fetched_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z$")
        self.assertEqual(civitai.inspect_safetensors_header(fake_url, cache_dir=self.cdir, allow_network=False),
                         dict(fresh, cached=True))

    def test_checkpoint_query_keeps_version_identity_format_and_usage(self):
        file = {"name": "sample.safetensors", "sizeKB": 1024, "metadata": {"format": "safetensors"}}
        choice = {"id": 8, "baseModel": "SDXL 1.0", "name": "v2", "files": [file], "usageControl": "allow_all",
                  "publishedAt": "2025-11-01T00:00:00Z", "stats": {"downloadCount": 83}}
        model = {"id": 7, "name": "Studio", "type": "Checkpoint", "allowCommercialUse": ["Image"],
                 "modelVersions": [{"id": 6, "baseModel": "SD 1.5"}, choice]}
        responses = {"/api/v1/models": {"items": [model]}, "/api/v1/models/7": model,
                     "/api/v1/model-versions/8": dict(choice, modelId=7)}
        def cached(endpoint, *args, **kwargs):
            return responses.get(endpoint)

        with (mock.patch.object(civitai_cache, "get_cached", side_effect=cached) as cache,
              mock.patch.object(civitai.model_fetch, "resolve_configured_device",
                                return_value={"device": {"type": "cpu"}, "selection_status": "configured"})):
            out = civitai.search_models(" Studio ", model_type="checkpoint", base="sdxl", commercial_only=True,
                                        allow_network=False, home=self.home, sfw_only=True)
            endpoint, params = cache.call_args.args
            self.assertEqual(endpoint, "/api/v1/models")
            self.assertEqual(dict(params)["types"], "Checkpoint")
            self.assertEqual(dict(params)["query"], "Studio")
            self.assertEqual(out["schema"], "artpipe.civitai_search/1")
            self.assertEqual(out["filters"]["commercial_only"], True)
            item, = out["models"]
            self.assertEqual({k: item[k] for k in ("name", "ref", "base_model", "downloads", "safetensors")}, {
                "name": "Studio", "ref": "civitai:7@8", "base_model": "sdxl", "downloads": 83, "safetensors": True,
            })
            detail = civitai.priors("http://civitai.com/models/7?modelVersionId=8", inspect_header=False,
                                    sample_limit=0, allow_network=False, home=self.home, sfw_only=True)
            self.assertEqual(detail["resolved_via"], "model_id")
            self.assertEqual(detail["query"], "http://civitai.com/models/7?modelVersionId=8")
            self.assertEqual(detail["license_and_scans"]["value"]["format"], "safetensors")
            self.assertFalse(detail["license_and_scans"]["value"]["early_access_or_paid"])
            compat = detail["compatibility"]["value"]
            self.assertFalse(compat["fits_configured_device"])
            self.assertEqual(compat["device_selection_status"], "configured")
            self.assertIn(f"cpu_only_device: estimated {compat['vram_mib']} MiB GPU VRAM requires offload=cpu on configured CPU device",
                          compat["warnings"])
            v_only = civitai.priors("https://civitai.com/model-versions/8", inspect_header=False, sample_limit=0,
                                    allow_network=False, home=self.home)
            self.assertEqual((v_only["resolved_via"], v_only["identity"]["model_id"]), ("version_id", 7))

    def test_offline_local_model_and_header_only_trigger_sources(self):
        file = self.home / "unlisted.safetensors"
        file.write_bytes(b"test data")
        header = {"inspected": True, "detected_type": "lora", "concept_tags": [["etched_wood", 13]]}
        with (mock.patch.object(civitai_cache, "get_cached", return_value=None),
              mock.patch.object(civitai, "inspect_safetensors_header", return_value=header) as inspect):
            out = civitai.priors(str(file), home=self.home, allow_network=False)
        self.assertEqual(out["query"], file.name)
        self.assertEqual(out["resolved_via"], "local_file_unlisted")
        self.assertTrue(out["identity"]["sha256"])
        inspect.assert_called_once_with(file, expected_sha256=out["identity"]["sha256"], cache_dir=None, allow_network=False)
        self.assertEqual(out["trigger_words"], {
            "value": [], "trained_words_api": [], "header_concept_tags": [["etched_wood", 13]],
            "reliability": "medium_header_tag_frequency_only", "source": "civitai:version.trainedWords+safetensors:ss_tag_frequency",
        })
        self.assertEqual(out["recommended_lora_weight"], {"value": None, "source": "none", "reliability": "none"})
        for invalid in ("sha256:abc", "abcdefghij"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "10-char AutoV2 hash"):
                civitai.resolve_by_hash(invalid, cache_dir=self.cdir, allow_network=False)

    def test_png_metadata_reads_compressed_text_and_alpha_threshold(self):
        png = self.home / "sample.png"
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Title", "paper", zip=True)
        meta.add_itxt("Comment", "Encre bleue", zip=True)
        im = Image.new("RGBA", (20, 24), (240, 210, 200, 128))
        for x in range(20):
            for y in range(3):
                im.putpixel((x, y), (0, 0, 0, 127))
        im.save(png, pnginfo=meta)
        ihdr, text = civitai._read_png_metadata_and_ihdr(png)
        self.assertEqual(ihdr, (20, 24, True))
        self.assertEqual(text, {"Title": "paper", "Comment": "Encre bleue"})
        self.assertEqual(civitai._cheap_pixel_hints(png, ihdr), {
            "size": [20, 24], "has_alpha": True, "style_hint": "pixel_art",
            "style_derived_from": "pixel_statistics(unique_5bit_colors=1, exact_neighbor_repeat=0.98, size=20x24)",
            "subject_hint": "character", "subject_derived_from": "pixel_statistics(alpha_cutout_share=0.12, portrait_aspect=20x24)",
        })
        self.assertEqual(civitai._infer_text_style_and_subject("Watercolor forest at dusk"), ("painterly", "scene"))
        self.assertEqual(civitai._infer_text_style_and_subject("Watercolor swatches"), ("painterly", None))

    def test_community_uses_unique_stills_and_exact_sample_threshold(self):
        raw = [{"id": 1, "type": "video"}, *[{"id": i, "type": "image"} for i in range(2, 7)]]
        del raw[1]["type"]  # Older responses omit the type for still images.
        with mock.patch.object(civitai_cache, "fetch_json", return_value={"items": raw}):
            self.assertEqual([p["id"] for p in civitai._fetch_version_images(91, sfw_only=False)], [2, 3, 4, 5, 6])
        parsed = [dict(id=i, has_meta=True, complete_meta=True, single_pass=True, reactions=i,
                       steps=8 if i <= 3 else 24, cfg=4.0, clip_skip=2, vae=None, shift=1.25,
                       width=512, height=768, prompt_style="tags", sampler="euler", scheduler="normal",
                       prompt=f"Painterly study number {i}", negative="blurry, glare" if i > 2 else None,
                       has_comfy_api_graph=i == 2) for i in range(2, 7)]
        parsed[-1]["lora_count"] = 1
        model = {"id": 91, "images": [raw[1], raw[1], *raw[2:]]}
        with mock.patch.object(civitai.civitai_survey, "parse_image_record", side_effect=parsed):
            community, canaries = civitai.mine_version_community(model, chosen_file=None, is_lora_target=False,
                                                                  is_edit_family=False, sha256=None, sample_limit=0)
        self.assertEqual(community["images_checked"], 5)
        self.assertEqual(community["pool"], "complete_meta_fallback")
        value = community["value"]
        self.assertEqual(value["distilled"], {"n": 5, "value": False, "low_cfg_or_fast_steps_share": .25})
        self.assertEqual(value["clip_skip"]["top"][0]["value"], "2")
        self.assertEqual(value["vae"]["top"][0]["value"], "baked_or_default")
        self.assertEqual(value["shift"]["top"][0]["value"], "1.25")
        self.assertEqual(value["prompt_style"]["tags_weight_share"], 1.)
        self.assertEqual(value["prompt_style"]["negative_common"], ["blurry", "glare"])
        self.assertEqual(value["prompt_style"]["examples"], ["Painterly study number 6", "Painterly study number 5"])
        self.assertEqual([row["id"] for row in canaries["value"]], [2, 5, 4, 3, 6])
        parsed[0]["reactions"], parsed[1]["reactions"] = 0, 1
        with mock.patch.object(civitai.civitai_survey, "parse_image_record", side_effect=parsed[:2]):
            low, _ = civitai.mine_version_community({"images": raw[1:3]}, chosen_file=None, is_lora_target=False,
                                                    is_edit_family=False, sha256=None, sample_limit=0)
        self.assertEqual(low["value"]["prompt_style"]["examples"], ["Painterly study number 3", "Painterly study number 2"])
        with mock.patch.object(civitai, "_fetch_version_images", return_value=[]) as fetch:
            civitai.mine_version_community({"id": 91}, chosen_file=None, is_lora_target=False,
                                          is_edit_family=False, sha256=None)
        self.assertTrue(fetch.call_args.kwargs["allow_network"])

    def test_missing_permissions_and_multi_device_state_are_reported_separately(self):
        for declared in (None, False, ["Image"]):
            with self.subTest(declared=declared):
                record = civitai.analyze_license_and_safety({"allowCommercialUse": declared}, {}, [])["value"]
                self.assertEqual(record["commercial_images"], declared == ["Image"])
                self.assertEqual(record["warnings"], ["non_commercial: creator disallows commercial use"] if declared is False else [])
        with mock.patch.object(civitai.model_fetch, "resolve_configured_device", return_value={
            "device": None, "selection_status": "unconfigured_multi_gpu",
        }):
            compat = civitai.analyze_compatibility({"type": "LoRA"}, {"baseModel": "SDXL 1.0"},
                                                   {"sizeKB": 1024}, home=self.home)["value"]
        self.assertIsNone(compat["fits_configured_device"])
        self.assertIn("unconfigured_multi_gpu", compat["warnings"][0])

    def test_model_records_prefer_local_header_and_respect_compatible_subarch(self):
        rel = "comfyui/models/loras/etched.safetensors"
        path = self.home / rel
        path.write_bytes(b"test data")
        record = {"id": "etched", "path": rel, "slot_file": "etched.safetensors", "base_model": "klein", "sub_arch": "klein_4b"}
        records = {"unrelated": {"id": "unrelated", "slot_file": "other.safetensors"}, "etched": record}
        with (mock.patch.object(civitai.model_fetch, "fetched_records", return_value=records),
              mock.patch.object(civitai, "inspect_safetensors_header", return_value={"inspected": False}) as inspect):
            out = civitai.check_lora_compatibility(rel, "klein", target_model="klein-9b", home=self.home)
            inspect.assert_not_called()
            self.assertFalse(out["compatible"])
            self.assertEqual(out["sub_arch"], "klein_4b")
            self.assertIn("incompatible with 9B profile", out["errors"][0])
            self.assertTrue(civitai.check_lora_compatibility(rel, "klein", inspect_header=True, home=self.home)["compatible"])
            inspect.assert_called_once_with(path, cache_dir=None, allow_network=False)
            unknown = civitai.check_lora_compatibility("missing.safetensors", "klein", home=self.home)
            self.assertIsNone(unknown["lora_base"])
        pony = civitai.check_lora_compatibility({"id": "tail", "base_model": "sdxl", "upstream_base_model": "Pony"},
                                               "sdxl", home=self.home)
        self.assertTrue(pony["compatible"])
        self.assertIn("trained on Pony", pony["warnings"][0])

    def test_recency_fallback_commit_age_and_classification_boundaries(self):
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        version = {"publishedAt": "2025-12-01T00:00:00Z", "stats": {}}
        model = {"modelVersions": [{"publishedAt": "2025-11-01T00:00:00Z"}], "stats": {"downloadCount": 120, "thumbsUpCount": 6}}
        stats = civitai._compute_recency_metrics(model, version, now=now)
        self.assertEqual(stats, {"published_at": "2025-11-01T00:00:00Z", "age_months": 2.0, "stats_scope": "model",
                                 "downloads": 120, "downloads_per_month": 60., "thumbs_up": 6, "thumbs_up_per_month": 3.,
                                 "approval_ratio": 1.0})
        explicit = civitai._compute_recency_metrics(dict(model, publishedAt="2025-10-01T00:00:00Z"), version, now=now)
        self.assertEqual(explicit["published_at"], "2025-10-01T00:00:00Z")
        ranked_safe = civitai._within_family_community_rank_key({"fits_host_vram": True, "safetensors": True})
        ranked_large = civitai._within_family_community_rank_key({"fits_host_vram": False, "safetensors": True})
        self.assertEqual((ranked_safe[1], ranked_large[1]), (-1, 0))
        stale = civitai._check_conditions_staleness({"comfyui_commit": "a" * 16}, host_device=None, host_comfyui_commit="b" * 16)
        self.assertEqual(stale, (True, ["comfyui_commit='aaaaaaaaaaaa' differs from host lock 'bbbbbbbbbbbb'"]))
        self.assertEqual(civitai._classify_commercial_right("MIT", False, "yes"), "no")

    def test_cli_help_and_model_task_routes(self):
        stream = io.StringIO()
        with mock.patch.object(sys, "stdout", stream), self.assertRaises(SystemExit) as dismissed:
            civitai._cli(["--help"])
        self.assertEqual(dismissed.exception.code, 0)
        self.assertIn("Extract tuning and caller priors", stream.getvalue())
        for name, target, task in (("base_image", "character", "base_image"), ("crop_repair", "edit", "crop_repair")):
            with self.subTest(name=name):
                route = civitai._resolve_goal_to_model_step(name, ROOT)
                self.assertEqual((route["target_step"], route["artpipe_task"]), (target, task))
        self.assertIsNone(civitai._resolve_goal_to_model_step("identity", ROOT)["default_family"])
        with mock.patch.dict(profiles.FAMILIES, {"edit": ("sdxl", "klein")}):
            self.assertIsNone(civitai._resolve_goal_to_model_step("identity", ROOT)["default_family"])

    def test_pixel_hints_distinguish_ink_flat_colour_and_cutouts(self):
        png = self.home / "hints.png"
        checker = ((np.indices((300, 300)).sum(axis=0) % 2) * 255).astype(np.uint8)
        Image.fromarray(checker).save(png)
        hints = civitai._cheap_pixel_hints(png, (300, 300, False))
        self.assertEqual((hints["style_hint"], hints["subject_hint"]), ("line_art", "object"))
        chips = np.array([(24*r, 24*c, 220) for r in range(7) for c in range(7)], dtype=np.uint8).reshape(7, 7, 3)
        flat = np.repeat(np.repeat(chips, 8, axis=0), 8, axis=1)
        Image.fromarray(flat).save(png)
        hints = civitai._cheap_pixel_hints(png, (56, 56, False))
        self.assertEqual(hints["style_hint"], "flat_vector")
        self.assertEqual(hints["style_derived_from"], "pixel_statistics(unique_5bit_colors=49, flat_step_ratio=0.89)")
        y, x = np.indices((32, 32), dtype=np.uint8)
        Image.fromarray(np.stack((y*4, x*4, np.full_like(x, 190)), axis=-1)).save(png)
        self.assertEqual(civitai._cheap_pixel_hints(png, (32, 32, False))["style_hint"], "painterly")
        ink = np.zeros((20, 25, 3), dtype=np.uint8)
        ink.reshape(-1, 3)[170:340] = 255
        greys = [(v+dr, v+dg, v+db) for v in range(80, 177, 8)
                 for dr, dg, db in ((-1, 0, 0), (0, -1, 0), (0, 0, -1), (0, 0, 0))]
        ink.reshape(-1, 3)[340:] = np.resize(np.array(greys, dtype=np.uint8), (160, 3))
        Image.fromarray(ink).save(png)
        self.assertEqual(civitai._cheap_pixel_hints(png, (25, 20, False))["style_hint"], "line_art")
        cutout = Image.new("RGBA", (64, 48), "white")
        cutout.paste((0, 0, 0, 0), (0, 0, 12, 48))
        cutout.save(png)
        hints = civitai._cheap_pixel_hints(png, (64, 48, True))
        self.assertEqual(hints["subject_hint"], "object")
        self.assertEqual(hints["subject_derived_from"], "pixel_statistics(alpha_cutout_share=0.19, compact_aspect=64x48)")
        self.assertIsNone(civitai._cheap_pixel_hints(self.home / "absent.png", (129, 32, False))["style_hint"])

    def test_reference_uses_embedded_license_and_preserves_sidecar_family(self):
        image = self.home / "sample.png"
        meta = PngImagePlugin.PngInfo()
        meta.add_text("License", "CC0-1.0")
        Image.new("RGB", (32, 32), "blue").save(image, pnginfo=meta)
        (self.home / "sample.json").write_text(json.dumps({"family": "SDXL 1.0"}))
        settings = dict(step_kind="character", eligible_families=["sdxl", "klein"], base_home=self.home, code_root=ROOT)
        hints = civitai.derive_reference_hints([image], **settings)
        self.assertEqual(hints["detected_source_family"], "sdxl")
        self.assertEqual(hints["references"][0]["license"], "CC0-1.0")
        (self.home / "manifest.json").write_text(json.dumps({"exemplars": [{
            "local_path": "sample.png", "base_model": "Flux.2 Klein 4B", "rights": {"usage_scope": "local_eval_only"},
        }]}))
        restricted = civitai.derive_reference_hints([image], **settings)["references"][0]
        self.assertEqual(restricted["license"], "local_eval_only")
        self.assertEqual(restricted["source_family_hint"], "sdxl")

    def test_tuning_loader_preserves_winner_date_and_fallback_case_count(self):
        import model_tasks

        comp_dir = self.home / "data/artpipe/models/comparisons"
        comp_dir.mkdir(parents=True)
        (comp_dir / "winner.json").write_text(json.dumps({
            "schema": "artpipe.model_comparison/1", "models": ["sample"], "task_kind": "image",
            "winner": "sample", "updated": "2026-10-01", "entries": [{
                "model": "sample", "family": "sdxl", "mean_quality_score": .81,
                "mean_gpu_seconds_per_image": 2.4, "conditions": {"device": "Fixture device"},
            }],
        }))
        tasks = {"tasks": {"base_image": {"models": [{
            "id": "sweep", "family": "klein", "tested": 20, "cases_tested": 5, "pass_rate": .7,
        }]}}}
        with mock.patch.object(model_tasks, "load_tasks", return_value=tasks):
            evidence = civitai.load_tuning_evidence(self.home, root=ROOT, task_kind="image")
        comparison, = evidence["comparisons"]
        self.assertEqual((comparison["winner"], comparison["statistical_tie"], comparison["updated"]),
                         ("sample", False, "2026-10-01"))
        item, = comparison["entries"]
        self.assertEqual(item["mean_quality_score"], .81)
        self.assertEqual(item["measured_on"], host_info.device_class(None, fallback_name="Fixture device"))
        self.assertEqual(item["measured_on_device"], "Fixture device")
        self.assertEqual(evidence["by_model"]["sweep"]["confidence"], "preliminary")
        self.assertEqual(evidence["by_model"]["sweep"]["n_cases"], 5)

    def test_search_uses_header_for_version_with_download_and_skips_blank_query(self):
        url = "https://example.invalid/model.safetensors"
        result = {"items": [{"id": 1, "type": "LORA", "modelVersions": [{
            "id": 2, "baseModel": "SDXL 1.0", "files": [{"name": "sample.safetensors", "downloadUrl": url}],
        }]}]}
        with (mock.patch.object(civitai_cache, "get_cached", return_value=result) as cached,
              mock.patch.object(civitai, "inspect_safetensors_header", return_value={"inspected": True, "has_te_weights": True}) as inspect):
            out = civitai.search_models("  ", home=self.home, allow_network=False, inspect_headers=True)
        self.assertNotIn("query", dict(cached.call_args.args[1]))
        inspect.assert_called_once_with(url, expected_sha256=None, cache_dir=None, allow_network=False)
        self.assertTrue(out["models"][0]["header"]["has_te_weights"])

    def test_priors_reuses_registered_local_file_and_version_type(self):
        file = self.home / "comfyui/models/loras/saved.safetensors"
        file.write_bytes(b"test data")
        identifier = "a" * 64
        record = {"sha256": identifier, "path": file.relative_to(self.home).as_posix()}
        source = {
            "model_meta": {"name": "Registered"}, "version_meta": {"id": 91, "model": {"type": "LORA"}},
            "sha256": identifier, "resolved_via": "by_hash",
        }
        with (mock.patch.object(civitai, "_resolve_target_for_priors", return_value=source),
              mock.patch.object(civitai.model_fetch, "fetched_records", return_value={"saved": record}),
              mock.patch.object(civitai_cache, "get_cached", return_value={"items": []}),
              mock.patch.object(civitai, "inspect_safetensors_header", return_value={"inspected": False}) as inspect):
            out = civitai.priors(identifier, home=self.home, allow_network=False, sample_limit=0)
        self.assertEqual(out["identity"]["type"], "lora")
        self.assertEqual(out["identity"]["filename"], file.name)
        inspect.assert_called_once_with(file, expected_sha256=identifier, cache_dir=None, allow_network=False)
        with (mock.patch.object(civitai, "_resolve_target_for_priors", return_value=dict(source, sha256=None, local_path=file)),
              mock.patch.object(civitai.model_fetch, "fetched_records") as fetched):
            civitai.priors("saved", home=self.home, allow_network=False, inspect_header=False, sample_limit=0)
        fetched.assert_not_called()
        with (mock.patch.object(civitai, "_resolve_target_for_priors", return_value=dict(source, sha256=None)),
              mock.patch.object(civitai.model_fetch, "fetched_records") as fetched):
            civitai.priors("saved", home=self.home, allow_network=False, inspect_header=False, sample_limit=0)
        fetched.assert_not_called()

    def test_url_targets_take_precedence_over_local_files_and_records(self):
        url = "http://civitai.com/models/12"
        resolved = {"model_meta": {"id": 12}, "version_meta": {"id": 19}}
        with (mock.patch.object(Path, "is_file", return_value=True),
              mock.patch.object(civitai, "_file_sha256") as hash_file,
              mock.patch.object(civitai.model_fetch, "fetched_records") as records,
              mock.patch.object(civitai, "_fetch_civitai_model_and_version", return_value=resolved)):
            for target in (url, "civitai:12"):
                with self.subTest(target=target):
                    result = civitai._resolve_target_for_priors(target, home=self.home, allow_network=False)
                    self.assertEqual(result, {**resolved, "resolved_via": "model_id", "local_path": None, "sha256": None})
        hash_file.assert_not_called()
        records.assert_not_called()

    def test_compare_shortlist_reports_fetched_provenance_and_typed_evidence(self):
        tuned = self.home / "data/artpipe/models/tuned"
        tuned.mkdir(parents=True)
        (tuned / "fixture.json").write_text(json.dumps({
            "schema": "artpipe.tuned_profile/1", "target": "fixture", "family": "klein", "target_kind": "lora",
            "single_seed_pass_ci95": [.7, .9], "mean_gpu_seconds_per_image": 3.,
            "conditions": {"device": "Fixture device"},
        }))
        (tuned / "fixture-stale.json").write_text(json.dumps({
            "schema": "artpipe.tuned_profile/1", "target": "fixture-stale", "family": "klein", "target_kind": "lora",
            "conditions": {"device": "Different fixture device"},
        }))
        comparisons = self.home / "data/artpipe/models/comparisons"
        comparisons.mkdir(parents=True)
        (comparisons / "fetched.json").write_text(json.dumps({
            "schema": "artpipe.model_comparison/1", "task_kind": "image", "winner": "etched",
            "entries": [{"model": "etched", "family": "other_family", "single_seed_pass_rate": .4}],
        }))
        words = ["red", "linen", "blue", "rough", "felt", "ribbon"]
        fetched = {"etched": {"base_model": "klein", "type": "lora", "title": "Garment", "trigger_words": words,
                              "use": "watercolor", "path": "models/loras/etched.safetensors", "weights_mib": 2},
                   "sketch-water": {"base_model": "klein", "type": "lora", "title": "color tests", "trigger_words": ["water", "color"],
                                    "path": "models/loras/sketch.safetensors", "weights_mib": 2}}
        with (mock.patch.object(civitai.model_fetch, "fetched_records", return_value=fetched),
              mock.patch.object(civitai, "search_models", return_value={"models": []}) as search):
            out = civitai.shortlist_models("character", model_type="lora", family="klein", style="watercolor", limit=5,
                                           home=self.home, root=ROOT, host_device="Fixture device", host_vram_mib=16384,
                                           allow_network=False)
            named = civitai.shortlist_models("character", model="missing-model", home=self.home, root=ROOT,
                                            allow_network=False)
            filtered = civitai.shortlist_models("character", style="watercolor", family="klein", home=self.home, root=ROOT,
                                               limit=30, allow_network=False)
            unfiltered = civitai.shortlist_models("character", family="klein", home=self.home, root=ROOT, allow_network=False)
            other_family = civitai.shortlist_models("character", model="fixture", family="sdxl", home=self.home, root=ROOT,
                                                    allow_network=False)
        options = {row["id"]: row for row in out["installed_and_registered"]}
        self.assertEqual(options["etched"]["trigger_words"], words[:5])
        self.assertEqual(options["etched"]["fits_configured_device"], options["etched"]["fits_host_vram"])
        self.assertTrue(options["etched"]["fits_free_disk"])
        self.assertEqual((options["fixture"]["family"], options["fixture"]["type"], options["fixture"]["warnings"]), ("klein", "lora", []))
        self.assertEqual(options["fixture-stale"]["warnings"], ["stale_tuning_record: device='Different fixture device' differs from host 'Fixture device'"])
        klein = next(row for row in out["families"] if row["family"] == "klein")
        self.assertEqual(klein["single_seed_pass_ci95"], [.7, .9])
        self.assertEqual(klein["measured_on"], host_info.device_class(None, fallback_name="Fixture device"))
        self.assertEqual(klein["expected_seconds_on_host"], 3.)
        self.assertTrue(any("matching_local_loras" in reason or "local_style_loras:" in reason
                            for reason in klein["older_model_fit_reasons"]))
        self.assertEqual(search.call_args_list[0].kwargs["limit"], 10)
        self.assertIn("Unknown model 'missing-model'", named["honoured_model"]["warnings"][0])
        self.assertNotIn("sketch-water", {row["id"] for row in filtered["installed_and_registered"]})
        self.assertTrue(any(reason.startswith("local_style_loras:") for family in unfiltered["families"]
                            for reason in family["older_model_fit_reasons"]))
        self.assertTrue(other_family["honoured_model"]["candidate"]["fits_free_disk"])
        self.assertEqual(out["comparisons"][0]["winner"], "etched")

    def test_shortlist_has_cpu_only_warning_and_preserves_explicit_remote_license(self):
        with (mock.patch.object(civitai.model_fetch, "build_host_fingerprint", return_value={"comfyui_commit": "a" * 12}),
              mock.patch.object(civitai.model_fetch, "resolve_configured_device", return_value={
                  "device": {"name": "Fixture CPU", "type": "cpu"}, "selection_status": "configured",
              })):
            limits = civitai.shortlist_models("character", home=self.home, cache_dir=self.cdir, root=ROOT, family="klein", allow_network=False)
        klein = next(row for row in limits["installed_and_registered"] if row["id"] == "klein")
        self.assertFalse(klein["fits_configured_device"])
        self.assertTrue(klein["supports_reference_input"])
        self.assertTrue(any(message.startswith("cpu_only_device:") for message in klein["warnings"]))
        remote = {
            "compatibility": {"value": {"artpipe_family": "klein", "weights_mib": 40, "vram_mib": 100}},
            "identity": {"type": "checkpoint"}, "trigger_words": {"value": ["brush"]},
            "license_and_scans": {"value": {"explicit_license": "CC0-1.0", "commercial_images": True}},
            "recommended_lora_weight": {"value": None},
        }
        with mock.patch.object(civitai, "priors", return_value=remote):
            out = civitai.shortlist_models("character", model="civitai:12@34", home=self.home, cache_dir=self.cdir, root=ROOT, allow_network=False)
        self.assertEqual(out["honoured_model"]["candidate"]["license"], "CC0-1.0")

    def test_search_sends_no_nsfw_filter_unless_opted_in_and_reports_the_flag(self):
        doc = {"items": [{"id": 5, "name": "Any", "type": "LORA", "nsfw": True, "modelVersions": []}]}
        seen = []

        def fake(endpoint, params=None, **kw):
            seen.append((dict(params), kw.get("sfw_only")))
            return doc

        with mock.patch.object(civitai_cache, "fetch_json", side_effect=fake):
            res = civitai.search_models("x", sfw_only=False, cache_dir=self.cdir, home=self.home)
            civitai.search_models("x", sfw_only=True, cache_dir=self.cdir, home=self.home)
        self.assertNotIn("nsfw", seen[0][0])
        self.assertEqual(seen[1][0]["nsfw"], "false")
        self.assertIs(res["filters"]["sfw_only"], False)

    def test_nsfw_queries_refused_and_nested_nsfw_scrubbed_before_storage(self):
        with self.assertRaisesRegex(ValueError, "SFW filter is on"):
            civitai_cache.fetch_entry("/api/v1/images", {"nsfw": "Mature"}, cache_dir=self.cdir, sfw_only=True)
        with self.assertRaisesRegex(ValueError, "SFW filter is on"):
            civitai_cache.write_entry("/api/v1/models", {"nsfw": "true"}, {"items": []}, cache_dir=self.cdir, sfw_only=True)

        mixed_model = {
            "id": 9001,
            "name": "Mixed Showcase Style",
            "nsfw": False,
            "nsfwLevel": 5,
            "modelVersions": [
                {
                    "id": 9101,
                    "images": [
                        {"id": 1, "url": "https://civitai.com/1.png", "nsfw": False, "nsfwLevel": 1},
                        {"id": 2, "url": "https://civitai.com/2.png", "nsfw": False, "nsfwLevel": 4},
                        {"id": 3, "url": "https://civitai.com/3.png", "nsfw": True, "nsfwLevel": 8},
                    ],
                }
            ],
        }
        dest = civitai_cache.write_entry("/api/v1/models/9001", None, mixed_model, cache_dir=self.cdir, sfw_only=True)
        on_disk = json.loads(dest.read_text(encoding="utf-8"))["response"]
        stored_imgs = on_disk["modelVersions"][0]["images"]
        self.assertEqual([im["id"] for im in stored_imgs], [1])

    def test_isolated_header_detects_te_weights_concepts_and_klein_sub_arch(self):
        sdxl_lora = _make_safetensors(
            {
                "lora_unet_down_blocks_0.lora_down.weight": ("F16", [16, 320], b"\x00" * (16 * 320 * 2)),
                "lora_te2_text_model_encoder_layers_0.lora_down.weight": ("F16", [16, 1280], b"\x00" * (16 * 1280 * 2)),
            },
            metadata={
                "ss_base_model_version": "sdxl_base_v1-0",
                "ss_network_dim": "16",
                "ss_network_alpha": "8",
                "ss_bucket_info": json.dumps({"buckets": {"0": {"resolution": [1024, 1024], "count": 40}}}),
                "ss_tag_frequency": json.dumps({
                    "ds": {"1girl": 50, "solo": 45, "watercolor_wash": 42, "ink_outline": 38, "simple background": 30}
                }),
            },
        )
        p_sdxl = self.home / "watercolor.safetensors"
        p_sdxl.write_bytes(sdxl_lora)
        h1 = civitai.inspect_safetensors_header(p_sdxl, cache_dir=self.cdir, allow_network=False)
        self.assertTrue(h1["inspected"])
        self.assertEqual(h1["detected_type"], "lora")
        self.assertEqual(h1["detected_base"], "sdxl")
        self.assertTrue(h1["has_te_weights"])
        self.assertEqual(h1["network_dim"], 16)
        self.assertEqual(h1["alpha_over_dim"], 0.5)
        self.assertEqual(h1["training_resolution"], [1024, 1024])
        self.assertEqual(h1["concept_tags"], [["watercolor_wash", 42], ["ink_outline", 38]])

        # Stripped metadata Klein 9B LoRA (hidden dim 4096, UNet-only)
        klein9_lora = _make_safetensors(
            {"diffusion_model.double_blocks.0.img_attn.qkv.lora_a.weight": ("BF16", [32, 4096], b"\x00" * (32 * 4096 * 2))}
        )
        p_k9 = self.home / "k9.safetensors"
        p_k9.write_bytes(klein9_lora)
        h2 = civitai.inspect_safetensors_header(p_k9, cache_dir=self.cdir, allow_network=False)
        self.assertEqual(h2["detected_base"], "klein")
        self.assertEqual(h2["sub_arch"], "klein_9b")
        self.assertFalse(h2["has_te_weights"])
        self.assertEqual(h2["network_dim"], 32)

        # Klein 4B LoRA whose img_attn has 3072 even if another non-attn projection has 4096
        klein4_lora = _make_safetensors(
            {
                "diffusion_model.double_blocks.0.img_attn.qkv.lora_a.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
                "diffusion_model.txt_in.lora_a.weight": ("BF16", [4, 4096], b"\x00" * (4 * 4096 * 2)),
            },
            metadata={"ss_base_model_version": "flux2_klein_4b"},
        )
        p_k4 = self.home / "k4.safetensors"
        p_k4.write_bytes(klein4_lora)
        h3 = civitai.inspect_safetensors_header(p_k4, cache_dir=self.cdir, allow_network=False)
        self.assertEqual(h3["detected_base"], "klein")
        self.assertEqual(h3["sub_arch"], "klein_4b")

    def test_lora_header_fields_and_keys_detect_flux_anima_krea2_sd15_and_sdxl(self):
        cases = [
            # Flux.1 LoRA with img_mlp keys must not be misread as qwenedit
            ("flux_img_mlp.safetensors", {
                "lora_unet_double_blocks_0_img_mlp_0.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
                "lora_unet_double_blocks_18_img_attn_proj.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
            }, {"ss_base_model_version": "flux1", "modelspec.architecture": "flux-1-dev/lora", "ss_network_module": "networks.lora_flux"}, "flux1"),
            # Header-less Flux.1 LoRA with double_blocks.0..18 and img_mlp
            ("flux_bare.safetensors", {
                "diffusion_model.double_blocks.0.img_mlp.0.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
                "diffusion_model.double_blocks.18.img_attn.proj.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
            }, {}, "flux1"),
            # Anima LoRA mentioning qwen3 text encoder in metadata must stay anime, not qwenedit
            ("anima_qwen_te.safetensors", {
                "lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight": ("BF16", [8, 2048], b"\x00" * (8 * 2048 * 2)),
            }, {"ss_base_model_version": "anima", "modelspec.architecture": "anima-preview/lora", "ss_qwen3": "qwen_3_4b.safetensors"}, "anime"),
            # Header-less Anima LoRA with adaln_modulation_cross_attn keys
            ("anima_bare.safetensors", {
                "diffusion_model.blocks.0.adaln_modulation_cross_attn.1.lora_A.weight": ("BF16", [8, 2048], b"\x00" * (8 * 2048 * 2)),
            }, {"format": "pt"}, "anime"),
            # Krea 2 LoRA from header fields
            ("krea2_lora.safetensors", {
                "diffusion_model.blocks.0.attn.gate.lora_A.weight": ("BF16", [8, 6144], b"\x00" * (8 * 6144 * 2)),
                "diffusion_model.blocks.0.attn.wk.lora_A.weight": ("BF16", [8, 6144], b"\x00" * (8 * 6144 * 2)),
            }, {"ss_base_model_version": "krea2", "modelspec.architecture": "krea2/lora"}, "krea2"),
            # SD 1.5 LoRA whose base checkpoint filename contains 'Animated' must stay sd15, not anime
            ("sd15_revanimated.safetensors", {
                "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": ("F16", [8, 768], b"\x00" * (8 * 768 * 2)),
                "lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_attn1_to_k.lora_down.weight": ("F16", [8, 1280], b"\x00" * (8 * 1280 * 2)),
            }, {"ss_sd_model_name": "A1_revAnimated_v11.safetensors"}, "sd15"),
            # Header-less UNet-only SDXL LoRA (transformer_blocks_2+)
            ("sdxl_unet_bare.safetensors", {
                "lora_unet_input_blocks_4_1_transformer_blocks_2_attn1_to_k.lora_down.weight": ("F16", [8, 640], b"\x00" * (8 * 640 * 2)),
            }, {}, "sdxl"),
            # Diffusers Flux.1 LoRA (38 single blocks: 0..37) without header -> flux1
            ("flux_diffusers_38.safetensors", {
                "transformer.single_transformer_blocks.37.attn.to_k.lora_A.weight": ("BF16", [8, 3072], b"\x00" * (8 * 3072 * 2)),
            }, {}, "flux1"),
            # Real Qwen-Image LoRA stays qwenedit
            ("qwen_real.safetensors", {
                "transformer_blocks.0.attn.add_k_proj.lora_down.weight": ("BF16", [8, 3072], b"\x00" * (8 * 3072 * 2)),
                "transformer_blocks.0.img_mlp.net.0.proj.lora_down.weight": ("BF16", [8, 3072], b"\x00" * (8 * 3072 * 2)),
            }, {}, "qwenedit"),
        ]
        for fname, tensors, meta, expected_base in cases:
            with self.subTest(file=fname):
                p = self.home / fname
                p.write_bytes(_make_safetensors(tensors, metadata=meta))
                h = civitai.inspect_safetensors_header(p, cache_dir=self.cdir, allow_network=False)
                self.assertEqual(h["detected_base"], expected_base, h)

    def test_lora_disagreeing_or_unknown_header_requires_explicit_or_download_family_and_no_few_key_guess(self):
        """Findings 6 & 7: disagreeing header/keys or unknown keys -> unknown; explicit/download wins with note; no few-key guess."""
        import looklock

        # 1. Flux keys with false 'sdxl' header -> unknown (header and keys disagree), refused on sdxl
        flux_false_sdxl = self.home / "flux_claims_sdxl.safetensors"
        flux_false_sdxl.write_bytes(_make_safetensors({
            "lora_unet_double_blocks_0_img_mlp_0.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
            "lora_unet_double_blocks_18_img_attn_proj.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
        }, metadata={"ss_base_model_version": "sdxl"}))
        h1 = civitai.inspect_safetensors_header(flux_false_sdxl, cache_dir=self.cdir, allow_network=False)
        self.assertIsNone(h1["detected_base"])
        self.assertTrue(h1.get("header_keys_disagree"))
        c1 = civitai.check_lora_compatibility(flux_false_sdxl, "sdxl", home=self.home, cache_dir=self.cdir)
        self.assertFalse(c1["compatible"])
        self.assertIn("unknown", c1["errors"][0].lower())

        # 2. SDXL keys with false 'flux1' header -> unknown, refused without explicit family, accepted with explicit family='sdxl'
        sdxl_false_flux = self.home / "sdxl_claims_flux.safetensors"
        sdxl_false_flux.write_bytes(_make_safetensors({
            "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": ("F16", [8, 1280], b"\x00" * (8 * 1280 * 2)),
        }, metadata={"ss_base_model_version": "flux1"}))
        h2 = civitai.inspect_safetensors_header(sdxl_false_flux, cache_dir=self.cdir, allow_network=False)
        self.assertIsNone(h2["detected_base"])
        self.assertTrue(h2.get("header_keys_disagree"))
        c2_no = civitai.check_lora_compatibility(sdxl_false_flux, "sdxl", home=self.home, cache_dir=self.cdir)
        self.assertFalse(c2_no["compatible"])
        c2_exp = civitai.check_lora_compatibility(sdxl_false_flux, "sdxl", explicit_base="sdxl", home=self.home, cache_dir=self.cdir)
        self.assertTrue(c2_exp["compatible"])

        # 3. No header + unknown keys -> unknown, refused on sdxl; explicit family='sdxl' wins
        mystery = self.home / "mystery.safetensors"
        mystery.write_bytes(_make_safetensors({
            "custom_module.0.lora_down.weight": ("F16", [4, 64], b"\x00" * (4 * 64 * 2)),
        }, metadata={}))
        h3 = civitai.inspect_safetensors_header(mystery, cache_dir=self.cdir, allow_network=False)
        self.assertIsNone(h3["detected_base"])
        c3 = civitai.check_lora_compatibility(mystery, "sdxl", home=self.home, cache_dir=self.cdir)
        self.assertFalse(c3["compatible"])
        self.assertIn("unknown", c3["errors"][0].lower())
        c3_exp = civitai.check_lora_compatibility(mystery, "sdxl", explicit_base="sdxl", home=self.home, cache_dir=self.cdir)
        self.assertTrue(c3_exp["compatible"])

        # 4. Few Flux keys (only double_blocks 0..1, no header) -> unknown, NOT guessed as klein!
        few_flux = self.home / "few_flux.safetensors"
        few_flux.write_bytes(_make_safetensors({
            "diffusion_model.double_blocks.0.img_attn.proj.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
            "diffusion_model.double_blocks.1.img_attn.proj.lora_down.weight": ("BF16", [4, 3072], b"\x00" * (4 * 3072 * 2)),
        }, metadata={}))
        h4 = civitai.inspect_safetensors_header(few_flux, cache_dir=self.cdir, allow_network=False)
        self.assertIsNone(h4["detected_base"], f"few keys must not guess klein: {h4}")

        # 5. Download page base_model wins even when keys speak against it, WITH a warning note
        rec = {"id": "dl-sdxl", "path": str(flux_false_sdxl), "base_model": "sdxl"}
        c5 = civitai.check_lora_compatibility(rec, "sdxl", inspect_header=True, home=self.home, cache_dir=self.cdir)
        self.assertTrue(c5["compatible"], c5)
        self.assertTrue(any("flux1" in w for w in c5["warnings"]), c5["warnings"])

        # 6. Explicit agent family wins in looklock even if keys speak against it, with warning
        c6 = civitai.check_lora_compatibility(flux_false_sdxl, "sdxl", explicit_base="sdxl", home=self.home, cache_dir=self.cdir)
        self.assertTrue(c6["compatible"], c6)
        self.assertTrue(any("flux1" in w for w in c6["warnings"]), c6["warnings"])
        job_exp = {"kind": "image", "engine": "sdxl", "loras": [{"file": str(flux_false_sdxl), "weight": 0.7, "family": "sdxl"}]}
        with mock.patch.object(profiles, "runtime_home", self.home):
            looklock.validate_options(job_exp)
            warns = looklock.lora_warnings(job_exp)
        self.assertTrue(any("flux1" in w for w in warns), warns)

    def test_anonymous_download_401_warning_and_corpus_style_inference(self):
        lic = civitai.analyze_license_and_safety(
            {"allowCommercialUse": ["Image"], "availability": "Public"},
            {"baseModel": "Illustrious", "availability": "Public"},
            [{"name": "gated.safetensors", "primary": True, "pickleScanResult": "Success", "virusScanResult": "Success", "metadata": {"format": "SafeTensor"}}],
            header_info={"inspected": False, "anonymous_download": False, "http_status": 401},
        )["value"]
        self.assertIs(lic["anonymous_download"], False)
        self.assertTrue(any("login_required_for_download" in w for w in lic["warnings"]))

        st, subj = civitai_corpus.infer_style_and_subject("16-bit pixel art sprite of a magic potion bottle, single object, no humans")
        self.assertEqual((st, subj), ("pixel_art", "object"))
        self.assertEqual(civitai_corpus.infer_style_and_subject("line art of a lantern"), ("line_art", "object"))
        self.assertEqual(civitai_corpus.infer_style_and_subject("raw photo of a lantern"), ("photoreal", "object"))
        self.assertEqual(civitai_corpus.infer_style_and_subject("a lantern"), ("semi_real", "object"))
        self.assertEqual([warning.partition(":")[0] for warning in lic["warnings"]],
                         ["inherited_license", "login_required_for_download"])
        open_download = civitai.analyze_license_and_safety(
            {"allowCommercialUse": ["Image"], "availability": "Public"},
            {"availability": "Public", "usageControl": "allow_all"},
            [{"name": "fixture.safetensors", "primary": True, "metadata": {"format": "SafeTensors"}}],
        )["value"]
        self.assertEqual(open_download["format"], "SafeTensors")
        self.assertIs(open_download["early_access_or_paid"], False)

    def test_priors_by_hash_single_pass_target_lora_weight_and_canaries(self):
        lora_bytes = _make_safetensors(
            {"lora_unet_down_blocks_0.lora_down.weight": ("F16", [8, 320], b"\x01" * (8 * 320 * 2))},
            metadata={"ss_base_model_version": "sdxl_base_v1-0", "ss_network_dim": "8", "ss_network_alpha": "4"},
        )
        sha = hashlib.sha256(lora_bytes).hexdigest()
        autov2 = sha[:10].upper()
        local_lora = self.home / "cel_line_xl.safetensors"
        local_lora.write_bytes(lora_bytes)

        version_doc = {
            "id": 700100,
            "modelId": 600100,
            "name": "v2.0",
            "baseModel": "Illustrious",
            "air": "urn:air:sdxl:lora:civitai:600100@700100",
            "trainedWords": ["cel_line, crisp_ink,"],
            "files": [
                {
                    "name": "cel_line_xl.safetensors",
                    "primary": True,
                    "sizeKB": len(lora_bytes) / 1024.0,
                    "pickleScanResult": "Success",
                    "virusScanResult": "Success",
                    "metadata": {"format": "SafeTensor"},
                    "hashes": {"SHA256": sha.upper(), "AutoV2": autov2},
                    "downloadUrl": "https://civitai.com/api/download/models/700100",
                }
            ],
            "images": [],
        }
        model_doc = {
            "id": 600100,
            "name": "Cel Line XL",
            "type": "LORA",
            "nsfw": False,
            "allowCommercialUse": ["RentCivit"],  # NOT commercial images!
            "allowDerivatives": True,
            "allowNoCredit": False,
            "allowDifferentLicense": False,
            "description": "<p>Recommended weight: 0.6 - 0.8. Steps: 24-28, CFG: 5-6, Clip skip: 2. Sampler: Euler a Karras.</p>",
            "modelVersions": [version_doc],
        }

        # Populate 11 single-pass images + 4 multi-pass hires images (whose 50 steps & 1.5 co-LoRA weight must be excluded!)
        items = []
        for idx in range(11):
            is_comfy = idx < 2
            extra_lora = [{"type": "lora", "modelVersionId": 999999, "name": "other_helper", "weight": 1.6}] if idx >= 4 else []
            comfy_graph = (
                {
                    "prompt": {
                        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "illustrious_v11.safetensors"}},
                        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 3.0}},
                        "3": {
                            "class_type": "KSampler",
                            "inputs": {
                                "seed": 100 + idx,
                                "steps": 26,
                                "cfg": 5.5,
                                "sampler_name": "euler_ancestral",
                                "scheduler": "karras",
                                "denoise": 1.0,
                            },
                        },
                    }
                }
                if is_comfy
                else None
            )
            items.append({
                "id": 5000 + idx,
                "url": f"https://civitai.com/img/{5000 + idx}.png",
                "hash": f"bh{idx}",
                "width": 832,
                "height": 1216,
                "nsfw": False,
                "nsfwLevel": "None",
                "type": "image",
                "modelVersionIds": [700100, 888888],
                "stats": {"heartCount": 100 if idx < 6 else 10, "likeCount": 50, "laughCount": 0, "cryCount": 0},
                "meta": {
                    "prompt": "masterpiece, best quality, 1girl, cel_line, crisp_ink, medieval lantern",
                    "negativePrompt": "lowres, bad anatomy, blurry",
                    "seed": 100 + idx,
                    "steps": 26,
                    "cfgScale": 5.5,
                    "sampler": "Euler a Karras",
                    "Size": "832x1216",
                    "Clip skip": "2",
                    "Model": "Illustrious-XL-v1.1",
                    **({"comfy": comfy_graph} if comfy_graph else {}),
                    "civitaiResources": [
                        {"type": "model", "modelVersionId": 888888, "modelName": "Illustrious XL v1.1"},
                        {"type": "lora", "modelVersionId": 700100, "modelName": "Cel Line XL", "weight": 0.65},
                        *extra_lora,
                    ],
                },
            })
        for idx in range(4):
            items.append({
                "id": 6000 + idx,
                "url": f"https://civitai.com/img/{6000 + idx}.png",
                "width": 1664,
                "height": 2432,
                "nsfw": False,
                "nsfwLevel": "None",
                "type": "image",
                "stats": {"heartCount": 5000},
                "meta": {
                    "prompt": "masterpiece, 1girl, cel_line",
                    "seed": 999,
                    "steps": 60,
                    "cfgScale": 12.0,
                    "sampler": "DPM++ 2M Karras",
                    "Size": "832x1216",
                    "Hires upscale": "2",
                    "Model": "Illustrious-XL-v1.1",
                    "civitaiResources": [{"type": "lora", "modelVersionId": 700100, "weight": 1.4}],
                },
            })

        civitai_cache.write_entry(f"/api/v1/model-versions/by-hash/{sha}", None, version_doc, cache_dir=self.cdir, sfw_only=True)
        civitai_cache.write_entry("/api/v1/models/600100", None, model_doc, cache_dir=self.cdir, sfw_only=True)
        civitai_cache.write_entry(
            "/api/v1/images",
            {
                "modelVersionId": 700100,
                "nsfw": "None",
                "withMeta": True,
                "sort": "Most Reactions",
                "period": "AllTime",
                "limit": 100,
            },
            {"items": items, "metadata": {}},
            cache_dir=self.cdir,
            sfw_only=True,
        )

        pr = civitai.priors(local_lora, cache_dir=self.cdir, home=self.home, allow_network=False, sfw_only=True)
        self.assertTrue(pr["ok"])
        self.assertEqual(pr["resolved_via"], "local_file")
        self.assertEqual(pr["identity"]["version_id"], 700100)
        self.assertEqual(pr["trigger_words"]["trained_words_api"], ["cel_line", "crisp_ink"])
        self.assertEqual(pr["publisher_settings"]["value"]["lora_weight"]["recommended"], 0.7)
        self.assertEqual(pr["publisher_settings"]["value"]["sampler_scheduler"], ["euler_ancestral:karras"])

        comm = pr["community_settings"]
        self.assertEqual(comm["n"], 15)
        self.assertEqual(comm["single_pass_n"], 11)
        self.assertEqual(comm["pool"], "single_pass")
        # Multi-pass 60 steps / 12.0 CFG / 1.4 weight excluded; co-used 1.6 LoRA weight excluded!
        self.assertEqual(comm["value"]["steps"]["median"], 26)
        self.assertEqual(comm["value"]["cfg"]["median"], 5.5)
        self.assertEqual(comm["value"]["lora_weight"]["median"], 0.65)
        self.assertEqual(comm["value"]["sampler_scheduler"]["top"][0]["value"], "euler_ancestral:karras")
        self.assertEqual(comm["value"]["prompt_style"]["dominant"], "tags")
        self.assertEqual(comm["value"]["co_resources"][0]["version_id"], 888888)
        self.assertEqual(pr["recommended_lora_weight"]["value"], 0.65)

        # License check: RentCivit without Image -> commercial_images False + FAIPL warning
        lic = pr["license_and_scans"]["value"]
        self.assertFalse(lic["commercial_images"])
        self.assertTrue(any("non_commercial_images" in w for w in lic["warnings"]))
        self.assertTrue(any("Fair AI Public License" in w for w in lic["warnings"]))

        # Reference canaries: max 5, ComfyUI graph + 0 extra LoRAs ranked first
        canaries = pr["reference_canaries"]
        self.assertEqual(canaries["count"], 5)
        self.assertTrue(canaries["value"][0]["has_comfy_api_graph"])
        self.assertEqual(canaries["value"][0]["extra_lora_count"], 0)
        self.assertEqual(canaries["value"][1]["has_comfy_api_graph"], True)

    def test_null_medians_when_sample_under_five(self):
        stats = civitai._weighted_summary([(20.0, 10.0), (24.0, 5.0), (28.0, 1.0)], min_n=5)
        self.assertEqual(stats["n"], 3)
        self.assertIsNone(stats["median"])
        self.assertIsNone(stats["p25"])
        self.assertIsNone(stats["p75"])
        self.assertIsNone(stats["mode"])
        self.assertTrue(stats["insufficient_sample"])

    def test_plan_rejects_mismatched_lora_base_model_and_sub_arch(self):
        fetched_doc = {
            "version": 1,
            "models": {
                "klein4-helper": {
                    "id": "klein4-helper",
                    "type": "lora",
                    "base_model": "klein",
                    "sub_arch": "klein_4b",
                    "upstream_base_model": "Flux.2 Klein 4B",
                    "path": "comfyui/models/loras/klein4-helper/k4.safetensors",
                    "slot_file": "klein4-helper/k4.safetensors",
                },
                "klein9-helper": {
                    "id": "klein9-helper",
                    "type": "lora",
                    "base_model": "klein",
                    "sub_arch": "klein_9b",
                    "upstream_base_model": "Flux.2 Klein 9B",
                    "path": "comfyui/models/loras/klein9-helper/k9.safetensors",
                    "slot_file": "klein9-helper/k9.safetensors",
                },
            },
        }
        f_idx = self.home / "data/artpipe/models/fetched.json"
        f_idx.parent.mkdir(parents=True, exist_ok=True)
        f_idx.write_text(json.dumps(fetched_doc), encoding="utf-8")

        with mock.patch.object(profiles, "runtime_home", self.home):
            # Matching Klein 4B LoRA on Klein passes
            ok_plan = main.plan({"goal": "character", "prompt": "knight", "lora": "klein4-helper", "seed": 5, **KLEIN})
            self.assertTrue(ok_plan["ok"])

            # Klein LoRA on SDXL fails at plan time
            with self.assertRaisesRegex(ValueError, "targets base_model 'klein', incompatible with engine 'sdxl'"):
                main.plan({"goal": "character", "engine": "sdxl", "prompt": "knight", "lora": "klein4-helper", "seed": 5})

            # Klein 9B LoRA on default 4B Klein fails at plan time
            with self.assertRaisesRegex(ValueError, "FLUX.2 Klein 9B.*incompatible with 4B profile"):
                main.plan({"goal": "character", "engine": "klein", "prompt": "knight", "lora": "klein9-helper", "seed": 5})

    def test_tuning_evidence_ci95_ranking_staleness_open_family_and_tie(self):
        tuned_dir = self.home / "data/artpipe/models/tuned"
        comp_dir = self.home / "data/artpipe/models/comparisons"
        tuned_dir.mkdir(parents=True, exist_ok=True)
        comp_dir.mkdir(parents=True, exist_ok=True)

        lock_commit = json.loads((ROOT / "comfyui.lock.json").read_text(encoding="utf-8"))["comfyui"]["commit"]

        # Higher raw pass rate on tiny sample, lower CI95 low bound, stale device & comfyui_commit
        (tuned_dir / "sdxl.json").write_text(json.dumps({
            "schema": "artpipe.tuned_profile/1",
            "target": "sdxl",
            "family": "sdxl",
            "target_kind": "checkpoint",
            "confidence": "preliminary",
            "single_seed_pass_rate": 0.85,
            "single_seed_pass_ci95": [0.54, 0.97],
            "worst_style_pass_rate": 0.50,
            "mean_quality_score": 0.78,
            "mean_gpu_seconds_per_image": 3.1,
            "conditions": {
                "device": "NVIDIA GeForce RTX 4090",
                "comfyui_commit": "1111111111111111111111111111111111111111",
                "task_kind": "image",
            },
        }), encoding="utf-8")

        # Open future family ("flux3") with higher CI95 low bound, matching host device & commit, plus unknown extra fields
        (tuned_dir / "flux3-fast.json").write_text(json.dumps({
            "schema": "artpipe.tuned_profile/1",
            "target": "flux3-fast",
            "family": "flux3",
            "target_kind": "denoiser",
            "confidence": "validated",
            "single_seed_pass_rate": 0.80,
            "single_seed_pass_ci95": [0.73, 0.86],
            "worst_style_pass_rate": 0.71,
            "mean_quality_score": 0.84,
            "mean_gpu_seconds_per_image": 4.4,
            "future_extra_field": {"ignored_safely": True},
            "per_style": {"pixel_art": {"n": 12, "pass_rate": 0.83, "mean_quality": 0.86}},
            "conditions": {
                "device": "Test Workstation GPU",
                "comfyui_commit": lock_commit[:12],
                "task_kind": "image",
            },
        }), encoding="utf-8")

        # Statistical tie comparison (winner is null)
        (comp_dir / "klein__vs__sdxl.json").write_text(json.dumps({
            "schema": "artpipe.model_comparison/1",
            "models": ["klein", "sdxl"],
            "style_filter": None,
            "task_kind": "image",
            "confidence": "validated",
            "winner": None,
            "entries": [
                {
                    "model": "klein",
                    "family": "klein",
                    "single_seed_pass_rate": 0.76,
                    "single_seed_pass_ci95": [0.68, 0.83],
                    "worst_style_pass_rate": 0.67,
                    "mean_quality_score": 0.81,
                    "mean_gpu_seconds_per_image": 2.4,
                    "conditions": {"device": "Test Workstation GPU", "comfyui_commit": lock_commit},
                },
                {
                    "model": "sdxl",
                    "family": "sdxl",
                    "single_seed_pass_rate": 0.75,
                    "single_seed_pass_ci95": [0.67, 0.82],
                    "worst_style_pass_rate": 0.66,
                    "mean_quality_score": 0.80,
                    "mean_gpu_seconds_per_image": 3.9,
                    "conditions": {"device": "NVIDIA GeForce RTX 4090", "comfyui_commit": lock_commit},
                },
            ],
            "pairwise": {"klein__vs__sdxl": {"pass_rate_delta": 0.01, "promote": False, "reason": "ci95_includes_zero"}},
        }), encoding="utf-8")

        sl = civitai.shortlist_models(
            "character",
            style="pixel_art",
            home=self.home,
            root=ROOT,
            cache_dir=self.cdir,
            host_device="Test Workstation GPU",
            host_vram_mib=12288,
            allow_network=False,
            sfw_only=True,
        )
        self.assertTrue(sl["ok"])
        # Open family "flux3" ranked #1 by CI95 low bound (0.73 > 0.68 > 0.54)
        fam_names = [f["family"] for f in sl["families"]]
        self.assertEqual(fam_names[:3], ["flux3", "klein", "sdxl"])

        by_id = {c["id"]: c for c in sl["installed_and_registered"]}
        self.assertEqual(by_id["flux3-fast"]["expected_seconds_on_host"], 4.4)
        self.assertEqual(by_id["flux3-fast"]["measured_on_device"], "Test Workstation GPU")
        self.assertFalse(by_id["flux3-fast"]["measured"]["possibly_stale"])
        self.assertEqual(by_id["flux3-fast"]["measured"]["style_match"]["pass_rate"], 0.83)
        self.assertEqual(by_id["flux3-fast"]["measured"]["style_match"]["n"], 12)

        # Stale RTX 4090 record must flag staleness and NOT extrapolate expected_seconds_on_host
        self.assertTrue(by_id["sdxl"]["measured"]["possibly_stale"])
        self.assertEqual(len(by_id["sdxl"]["measured"]["stale_reasons"]), 2)
        self.assertTrue(any(message.startswith("stale_tuning_record: ") for message in by_id["sdxl"]["warnings"]))
        self.assertEqual(by_id["sdxl"]["measured_on_device"], "NVIDIA GeForce RTX 4090")
        self.assertIsNone(by_id["sdxl"]["expected_seconds_on_host"])

        # Null-winner comparison reports statistical tie and speed/VRAM/licence facts
        self.assertEqual(len(sl["comparisons"]), 1)
        comp = sl["comparisons"][0]
        self.assertTrue(comp["statistical_tie"])
        self.assertIsNone(comp["winner"])
        self.assertIn("Statistical tie", comp["tie_note"])
        tie_by_m = {r["model"]: r for r in comp["tie_break_facts"]}
        self.assertEqual(tie_by_m["klein"]["expected_seconds_on_host"], 2.4)
        self.assertIsNone(tie_by_m["sdxl"]["expected_seconds_on_host"])
        self.assertTrue(tie_by_m["sdxl"]["fits_host_vram"])
        self.assertIn("apache-2.0", tie_by_m["klein"]["license"].lower())

    def test_recency_adjusted_within_family_ranking_and_no_assumed_hardware(self):
        # Populate cached Civitai search response with an old high-total LoRA vs a recent high-velocity LoRA
        params = [
            ("nsfw", "false"),
            ("sort", "Highest Rated"),
            ("limit", 20),
            ("query", "pixel art"),
            ("types", "LORA"),
            ("types", "LoCon"),
            ("types", "DoRA"),
            *(("baseModels", cb) for cb in civitai.FAMILY_TO_CIVITAI_BASES["sdxl"]),
        ]
        civitai_cache.write_entry(
            "/api/v1/models",
            params,
            {
                "items": [
                    {
                        "id": 1001,
                        "name": "Legacy 2023 Pixel LoRA",
                        "type": "LORA",
                        "nsfw": False,
                        "allowCommercialUse": ["Image"],
                        "stats": {"downloadCount": 18000, "thumbsUpCount": 900, "thumbsDownCount": 50},
                        "modelVersions": [
                            {
                                "id": 2001,
                                "name": "v1",
                                "baseModel": "SDXL 1.0",
                                "publishedAt": "2023-06-01T00:00:00Z",
                                "trainedWords": ["old_px"],
                                "files": [{"name": "old.safetensors", "primary": True, "sizeKB": 150000, "metadata": {"format": "SafeTensor"}}],
                            }
                        ],
                    },
                    {
                        "id": 1002,
                        "name": "Recent High-Rate Pixel LoRA",
                        "type": "LORA",
                        "nsfw": False,
                        "allowCommercialUse": ["Image"],
                        "stats": {"downloadCount": 6000, "thumbsUpCount": 500, "thumbsDownCount": 5},
                        "modelVersions": [
                            {
                                "id": 2002,
                                "name": "v2",
                                "baseModel": "Illustrious",
                                "publishedAt": "2026-11-01T00:00:00Z",
                                "trainedWords": ["fresh_px"],
                                "files": [{"name": "fresh.safetensors", "primary": True, "sizeKB": 150000, "metadata": {"format": "SafeTensor"}}],
                            }
                        ],
                    },
                ]
            },
            cache_dir=self.cdir,
            sfw_only=True,
        )

        # Simulate a host with NO GPU reported -> fits_host_vram MUST be None, never assuming 16 GB!
        with mock.patch("probe.nvidia", return_value=[]):
            sl = civitai.shortlist_models(
                "prop",
                style="pixel art",
                limit=3,
                home=self.home,
                root=ROOT,
                cache_dir=self.cdir,
                allow_network=False,
                sfw_only=True,
            )
        self.assertIsNone(sl["host"]["host_vram_mib"])
        for cand in sl["installed_and_registered"]:
            self.assertIsNone(cand["fits_host_vram"])
        sdxl_dl = sl["download_candidates_by_family"]["sdxl"]
        self.assertEqual([r["ref"] for r in sdxl_dl], ["civitai:1002@2002", "civitai:1001@2001"])
        self.assertGreater(sdxl_dl[0]["thumbs_up_per_month"], sdxl_dl[1]["thumbs_up_per_month"])
        self.assertIsNone(sdxl_dl[0]["fits_host_vram"])

    def test_reference_steering_precedence_and_whole_chain_license(self):
        # Build a synthetic PNG with embedded tEXt 'parameters' chunk in pure stdlib (no agent image viewing)
        def make_tiny_png(w: int, h: int, text_chunks: dict[str, str]) -> bytes:
            def chunk(ctype: bytes, payload: bytes) -> bytes:
                crc = civitai.zlib.crc32(ctype + payload) & 0xFFFFFFFF
                return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

            ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            texts = b"".join(chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("utf-8")) for k, v in text_chunks.items())
            raw_rows = b"".join(b"\x00" + (b"\x20\x80\xe0\xff" * w) for _ in range(h))
            idat = chunk(b"IDAT", civitai.zlib.compress(raw_rows))
            iend = chunk(b"IEND", b"")
            return b"\x89PNG\r\n\x1a\n" + ihdr + texts + idat + iend

        ref_png = self.home / "ref_potion.png"
        ref_png.write_bytes(make_tiny_png(64, 64, {
            "parameters": "16-bit pixel art sprite of a magic potion bottle, single object\nSteps: 28, Model: Illustrious-XL-v1.1",
        }))
        (self.home / "ref_potion.json").write_text(
            json.dumps({"license": "CC-BY-NC-4.0", "commercial_images": False}),
            encoding="utf-8",
        )

        sl = civitai.shortlist_models(
            "prop",
            style="watercolor",
            refs=[ref_png],
            commercial_only=True,
            home=self.home,
            root=ROOT,
            cache_dir=self.cdir,
            host_device="Test GPU",
            host_vram_mib=16384,
            allow_network=False,
            sfw_only=True,
        )
        rs = sl["reference_steering"]
        self.assertTrue(rs["active"])
        self.assertEqual(rs["style_precedence"], "reference_primary_text_secondary")
        self.assertEqual(rs["primary_style"], "pixel_art")
        self.assertIn("embedded_png_metadata", rs["primary_style_derived_from"])
        self.assertEqual(rs["secondary_text_style"], "watercolor")
        self.assertEqual(rs["subject_hint"], "object")
        self.assertEqual(rs["detected_source_family"], "sdxl")
        self.assertIn("klein", rs["reference_capable_families"])
        self.assertIn("sdxl", rs["reference_capable_families"])
        self.assertNotIn("zimage", rs["reference_capable_families"])

        # Whole-chain commercial check must flag the CC-BY-NC-4.0 reference even on Apache-2.0 Klein!
        self.assertTrue(any("non_commercial_reference" in w for w in sl["warnings"]))
        klein_cand = next(c for c in sl["installed_and_registered"] if c["id"] == "klein")
        self.assertEqual(klein_cand["license_chain"]["commercial_status"], "no")
        self.assertTrue(any("reference:ref_potion.png" in b for b in klein_cand["license_chain"]["blockers"]))

    def test_practical_limits_when_nothing_fits_s2_honoured_and_s3_route(self):
        # 1. Constrained 2048 MiB GPU -> nothing fits by default (even sd15 needs ~4082 MiB) -> practical_limits.when_nothing_fits populated
        sl_low = civitai.shortlist_models(
            "character",
            home=self.home,
            root=ROOT,
            cache_dir=self.cdir,
            host_device="Small 2GB GPU",
            host_vram_mib=2048,
            allow_network=False,
            sfw_only=True,
        )
        pl = sl_low["practical_limits"]
        self.assertFalse(pl["any_candidate_fits_host"])
        wnf = pl["when_nothing_fits"]
        self.assertIsNotNone(wnf)
        self.assertTrue(wnf["vram_needed_by_model"])
        self.assertTrue(any("klein-nvfp4" == r["model"] or "klein-q4" == r["model"] for r in wnf["smaller_quantized_variants"]))
        self.assertTrue(wnf["offload_options"])
        self.assertEqual(wnf["lower_resolution_options"][0]["size"], [768, 768])

        # 2. S2: Named model that CANNOT do the task (zimage on edit) -> honoured + warnings + alternatives
        sl_bad = civitai.shortlist_models(
            "edit",
            model="zimage",
            home=self.home,
            root=ROOT,
            cache_dir=self.cdir,
            host_vram_mib=16384,
            allow_network=False,
            sfw_only=True,
        )
        hm_bad = sl_bad["honoured_model"]
        self.assertTrue(hm_bad["honoured"])
        self.assertFalse(hm_bad["can_perform_task"])
        self.assertTrue(any("cannot execute step 'edit'" in w for w in hm_bad["warnings"]))
        self.assertTrue(any(alt["family"] in ("klein", "qwenedit") for alt in hm_bad["alternatives"]))

        # 3. S2: Named model that CAN do the task (sdxl on character) -> honoured, empty alternatives
        sl_ok = civitai.shortlist_models(
            "character",
            model="sdxl",
            home=self.home,
            root=ROOT,
            cache_dir=self.cdir,
            host_vram_mib=12288,
            allow_network=False,
            sfw_only=True,
        )
        hm_ok = sl_ok["honoured_model"]
        self.assertTrue(hm_ok["honoured"])
        self.assertTrue(hm_ok["can_perform_task"])
        self.assertEqual(hm_ok["alternatives"], [])
        self.assertEqual(sl_ok["installed_and_registered"][0]["id"], "sdxl")

        # 4. S3: ./art route points model steps to Step 1 shortlist and Step 2 tune --compare
        rt = main.steer.route("pixel", main.KINDS, main.ROUTE)
        self.assertEqual(rt["model_selection"]["steps"], ["prop"])
        self.assertEqual(rt["model_selection"]["shortlist"], "./art models --for pixel")
        self.assertIn("./art tune --compare", rt["model_selection"]["compare"])

    def test_strict_single_style_and_subject_exemplar_filter(self):
        # Clean painterly scene passes
        ok1, sb1, tags1 = civitai_corpus.strict_one_style_and_subject(
            "watercolor painting of a stone bridge over a forest river, visible brushstrokes, no humans",
            ["watercolor", "traditional media"],
            target_style="painterly",
        )
        self.assertTrue(ok1)
        self.assertEqual(sb1, "scene")
        self.assertNotIn("anime", tags1)

        # Painterly prompt with conflicting 'anime' model tag is rejected!
        ok2, _, _ = civitai_corpus.strict_one_style_and_subject(
            "watercolor painting of a young girl with blue dress, soft brushwork",
            ["watercolor", "anime"],
            target_style="painterly",
        )
        self.assertFalse(ok2)

        # Anime prompt containing conflicting 'photorealistic' wording is rejected!
        ok3, _, _ = civitai_corpus.strict_one_style_and_subject(
            "1girl, anime coloring, photorealistic raw photo skin texture",
            ["anime"],
            target_style="cel_anime",
        )
        self.assertFalse(ok3)

    def test_measured_on_shape_configured_multi_gpu_fit_and_zero_host_paths(self):
        expected_keys = set(host_info.DEVICE_CLASS_KEYS)

        # Write a nested `ranking` + `device_info` tuned_profile/1
        tuned_dir = self.home / "data/artpipe/models/tuned"
        tuned_dir.mkdir(parents=True, exist_ok=True)
        (tuned_dir / "klein.json").write_text(json.dumps({
            "schema": "artpipe.tuned_profile/1",
            "target": "klein",
            "family": "klein",
            "target_kind": "profile",
            "confidence": "validated",
            "promoted": False,
            "recommended_model": "klein",
            "recommended_settings": {"steps": 4},
            "ranking": {
                "single_seed_pass_rate": 0.875,
                "single_seed_pass_ci95": [0.75, 0.96],
                "worst_style_pass_rate": 0.75,
                "mean_gpu_seconds_per_image": 2.35,
                "measured_on_device": {
                    "name": "Apple M3 Max",
                    "type": "mps",
                    "vram_mib": 36864,
                    "shared_memory": True,
                },
            },
            "conditions": {
                "device": "Apple M3 Max",
                "device_info": {
                    "name": "Apple M3 Max",
                    "type": "mps",
                    "vram_mib": 36864,
                    "shared_memory": True,
                },
            },
        }), encoding="utf-8")

        multi_gpus = [
            {"name": "NVIDIA GeForce RTX 3060", "type": "cuda", "vram_mib": 8192, "free_mib": 7900, "shared_memory": False},
            {"name": "NVIDIA GeForce RTX 4090", "type": "cuda", "vram_mib": 24576, "free_mib": 23000, "shared_memory": False},
        ]

        # 1. Multi-GPU without gpu_device in setup.json: NEVER auto-chooses 4090 or index 0!
        with mock.patch("probe.nvidia", return_value=multi_gpus):
            sl_unconf = civitai.shortlist_models(
                "character",
                home=self.home,
                root=ROOT,
                cache_dir=self.cdir,
                allow_network=False,
                sfw_only=True,
            )
        self.assertEqual(sl_unconf["host"]["selection_status"], "unconfigured_multi_gpu")
        self.assertIsNone(sl_unconf["host"]["configured_device"])
        self.assertIsNone(sl_unconf["host"]["host_vram_mib"])
        self.assertTrue(any("unconfigured_multi_gpu" in w for w in sl_unconf["warnings"]))
        by_id_u = {c["id"]: c for c in sl_unconf["installed_and_registered"]}
        self.assertIsNone(by_id_u["klein"]["fits_configured_device"])
        self.assertIsNone(by_id_u["klein"]["fits_host_vram"])
        self.assertEqual(set(by_id_u["klein"]["measured_on"].keys()), expected_keys)
        self.assertEqual(by_id_u["klein"]["measured_on"]["vendor"], "apple")
        self.assertEqual(by_id_u["klein"]["measured_on"]["vram_gib"], 36)
        self.assertNotIn("M3 Max", json.dumps(by_id_u["klein"]["measured_on"]))
        self.assertEqual(by_id_u["klein"]["measured_on"]["type"], "mps")
        self.assertTrue(by_id_u["klein"]["measured_on"]["shared_memory"])
        self.assertEqual(by_id_u["klein"]["single_seed_pass_rate"] if "single_seed_pass_rate" in by_id_u["klein"] else by_id_u["klein"]["measured"]["single_seed_pass_rate"], 0.875)

        # 2. Explicitly configuring gpu_device="cuda:0" (8 GiB RTX 3060) vs "cuda:1" (24 GiB RTX 4090) checks that exact GPU!
        setup_p = self.home / "data/artpipe/setup.json"
        setup_p.parent.mkdir(parents=True, exist_ok=True)
        setup_p.write_text(json.dumps({"downloads": "yes", "model_storage_gb": 50, "gpu_device": "cuda:0"}), encoding="utf-8")
        with mock.patch("probe.nvidia", return_value=multi_gpus):
            sl_gpu0 = civitai.shortlist_models(
                "character",
                limit=25,
                home=self.home,
                root=ROOT,
                cache_dir=self.cdir,
                allow_network=False,
                sfw_only=True,
            )
        self.assertEqual(sl_gpu0["host"]["selection_status"], "configured")
        self.assertEqual(sl_gpu0["host"]["configured_device"]["name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(sl_gpu0["host"]["host_vram_mib"], 8192)
        by_id_0 = {c["id"]: c for c in sl_gpu0["installed_and_registered"]}
        self.assertFalse(by_id_0["sdxl"]["fits_configured_device"])
        self.assertFalse(by_id_0["klein"]["fits_configured_device"])

        setup_p.write_text(json.dumps({"downloads": "yes", "model_storage_gb": 50, "gpu_device": "cuda:1"}), encoding="utf-8")
        with mock.patch("probe.nvidia", return_value=multi_gpus):
            sl_gpu1 = civitai.shortlist_models(
                "character",
                limit=25,
                home=self.home,
                root=ROOT,
                cache_dir=self.cdir,
                allow_network=False,
                sfw_only=True,
            )
        self.assertEqual(sl_gpu1["host"]["configured_device"]["name"], "NVIDIA GeForce RTX 4090")
        by_id_1 = {c["id"]: c for c in sl_gpu1["installed_and_registered"]}
        self.assertTrue(by_id_1["sdxl"]["fits_configured_device"])
        self.assertTrue(by_id_1["klein"]["fits_configured_device"])

        # 3. Zero host paths anywhere in serialized JSON outputs!
        tiny_png = self.home / "ref_check.png"
        ihdr = struct.pack(">IIBBBBB", 16, 16, 8, 6, 0, 0, 0)
        def _pchunk(ct: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + ct + data + struct.pack(">I", civitai.zlib.crc32(ct + data) & 0xFFFFFFFF)
        raw_px = b"".join(b"\x00" + (b"\x40\x80\xc0\xff" * 16) for _ in range(16))
        tiny_png.write_bytes(b"\x89PNG\r\n\x1a\n" + _pchunk(b"IHDR", ihdr) + _pchunk(b"IDAT", civitai.zlib.compress(raw_px)) + _pchunk(b"IEND", b""))

        local_st = self.home / "models/checkpoints/demo.safetensors"
        local_st.parent.mkdir(parents=True, exist_ok=True)
        local_st.write_bytes(_make_safetensors({"lora_unet_down_blocks_0.lora_down.weight": ("F16", [4, 320], b"\x00" * (4 * 320 * 2))}))

        with mock.patch("probe.nvidia", return_value=multi_gpus):
            pr_out = civitai.priors(local_st, cache_dir=self.cdir, home=self.home, allow_network=False, sfw_only=True)
            sl_ref = civitai.shortlist_models(
                "character",
                refs=[tiny_png],
                home=self.home,
                root=ROOT,
                cache_dir=self.cdir,
                allow_network=False,
                sfw_only=True,
            )

        for doc in (pr_out, sl_ref, sl_unconf, sl_gpu0):
            serialized = json.dumps(doc)
            self.assertNotIn(str(self.home), serialized)
            self.assertNotIn(str(ROOT), serialized)
        self.assertEqual(set(pr_out["compatibility"]["value"]["measured_on"].keys()), expected_keys)

    def test_fetch_measured_on_configured_device_fit_offline_error_and_zero_host_paths(self):
        import io
        import urllib.error
        import model_fetch

        class _FakeResp(io.BytesIO):
            def __init__(self, body: bytes, status: int = 200, url: str = "https://example.test/x.safetensors"):
                super().__init__(body)
                self.status = status
                self.headers = {"Content-Length": str(len(body))}
                self._url = url

            def geturl(self):
                return self._url

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()

        lora_bytes = _make_safetensors(
            {"lora_unet_down_blocks_0.lora_up.weight": ("BF16", [4, 2], b"\x05" * 16)},
            metadata={"ss_base_model_version": "klein_4b"},
        )
        lora_sha = hashlib.sha256(lora_bytes).hexdigest()
        hf_payload = {
            "sha": "2222333344445555666677778888999900001111",
            "tags": ["license:apache-2.0"],
            "cardData": {"license": "apache-2.0"},
            "siblings": [
                {"rfilename": "audit.safetensors", "size": len(lora_bytes), "lfs": {"size": len(lora_bytes), "sha256": lora_sha}},
            ],
        }

        class FakeOpener:
            def open(self, req, timeout=60):
                url = req.full_url
                if "huggingface.co/api/models/" in url:
                    return _FakeResp(json.dumps(hf_payload).encode(), url=url)
                if url.endswith("audit.safetensors"):
                    return _FakeResp(lora_bytes, url=url)
                raise AssertionError(f"Unexpected URL {url}")

        multi_gpus = [
            {"name": "NVIDIA GeForce RTX 3060", "type": "cuda", "vram_mib": 8192, "free_mib": 7900, "shared_memory": False},
            {"name": "NVIDIA GeForce RTX 4090", "type": "cuda", "vram_mib": 24576, "free_mib": 23000, "shared_memory": False},
        ]
        setup_file = self.home / "data/artpipe/setup.json"
        setup_file.parent.mkdir(parents=True, exist_ok=True)
        setup_file.write_text(json.dumps({"downloads": "yes", "model_storage_gb": 20}), encoding="utf-8")

        with mock.patch.object(model_fetch, "_opener", return_value=FakeOpener()), \
             mock.patch.object(profiles, "runtime_home", self.home), \
             mock.patch("probe.nvidia", return_value=multi_gpus):
            res = model_fetch.fetch("org/repo/audit.safetensors", model_id="audit-lora", home=self.home, reserve_bytes=0)

        self.assertTrue(res["ok"])
        rec = res["model"]
        self.assertNotIn("abs_path", rec)
        self.assertEqual(rec["use"]["supplied_path"], rec["path"])
        self.assertEqual(set(rec["measured_on"].keys()), set(host_info.DEVICE_CLASS_KEYS))
        self.assertTrue(rec["vram_estimated"])
        self.assertEqual(res["fit"]["selection_status"], "unconfigured_multi_gpu")
        self.assertIsNone(res["fit"]["configured_device"])
        self.assertIsNone(res["fit"]["fits_configured_device"])

        on_disk_raw = (self.home / "data/artpipe/models/records/audit-lora.json").read_text(encoding="utf-8")
        self.assertEqual(model_fetch.fetched_records(self.home)["audit-lora"], rec)
        self.assertNotIn(str(self.home), json.dumps(res))
        self.assertNotIn(str(self.home), on_disk_raw)
        self.assertNotIn("abs_path", on_disk_raw)

        setup_file.write_text(json.dumps({"downloads": "yes", "model_storage_gb": 20, "gpu_device": "cuda:0"}), encoding="utf-8")
        with mock.patch("probe.nvidia", return_value=multi_gpus):
            fit0 = model_fetch.check_configured_device_fit(rec["vram_mib"], measured_on=rec["measured_on"], home=self.home)
        self.assertEqual(fit0["selection_status"], "configured")
        self.assertEqual(fit0["configured_device"]["name"], "NVIDIA GeForce RTX 3060")
        self.assertFalse(fit0["fits_configured_device"])

        class OfflineDownloadOpener:
            def open(self, req, timeout=60):
                url = req.full_url
                if "huggingface.co/api/models/" in url:
                    return _FakeResp(json.dumps(hf_payload).encode(), url=url)
                raise urllib.error.URLError("Temporary failure in name resolution")

        with mock.patch.object(model_fetch, "_opener", return_value=OfflineDownloadOpener()), \
             mock.patch.object(profiles, "runtime_home", self.home):
            with self.assertRaises(model_fetch.FetchPolicyError) as off_ctx:
                model_fetch.fetch("org/repo/audit.safetensors", model_id="offline-lora", home=self.home, reserve_bytes=0)
        self.assertEqual(off_ctx.exception.code, "network_offline")
        self.assertIn(lora_sha, str(off_ctx.exception))
        self.assertIn("./art register", off_ctx.exception.fix_cmd)


if __name__ == "__main__":
    unittest.main()
