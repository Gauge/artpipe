"""Offline unit tests for Civitai metadata parsing and reaction-weighted settings mining."""

from __future__ import annotations

from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import civitai_survey


class CivitaiSurveyTests(unittest.TestCase):
    def test_sampler_aliases_and_explicit_schedule(self):
        cases = [
            ("Euler a CFG++", None, ("euler_ancestral_cfg_pp", "normal")),
            ("euler_ancestral_cfg_pp", None, ("euler_ancestral_cfg_pp", "normal")),
            ("DPM++ 2S a", None, ("dpmpp_2s_ancestral", "normal")),
            ("DPM++ 2M CFG++", None, ("dpmpp_2m_cfg_pp", "normal")),
            ("dpmpp_2m_cfg_pp", None, ("dpmpp_2m_cfg_pp", "normal")),
            ("DPM++ SDE GPU", None, ("dpmpp_sde_gpu", "normal")),
            ("dpmpp_sde_gpu", None, ("dpmpp_sde_gpu", "normal")),
            ("DPM++ 2M SDE", None, ("dpmpp_2m_sde", "normal")),
            ("DPM++ 2M SDE GPU", None, ("dpmpp_2m_sde_gpu", "normal")),
            ("dpmpp_2m_sde_gpu", None, ("dpmpp_2m_sde_gpu", "normal")),
            ("DPM++ 3M SDE", None, ("dpmpp_3m_sde", "normal")),
            ("Euler exponential", None, ("euler", "exponential")),
            ("Euler", "SGM Uniform", ("euler", "sgm_uniform")),
            ("Euler", "None", ("euler", "normal")),
            ("Euler Karras", "simple", ("euler", "simple")),
            ("n/a", None, (None, None)),
        ]
        for sampler, scheduler, expected in cases:
            with self.subTest(sampler=sampler, scheduler=scheduler):
                self.assertEqual(civitai_survey.normalize_sampler_scheduler(sampler, scheduler), expected)

    def test_short_comma_clauses_are_tags(self):
        self.assertEqual(civitai_survey.classify_prompt_style("red oak, rough stone, blue sky, tall grass"), "tags")

    def test_extract_advanced_sampler_and_enabled_loras(self):
        graph = {
            "1": {"class_type": "RandomNoise", "inputs": {"decoy": 23, "noise_seed": 731}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "An oak by the river"}},
            "3": {"class_type": "Relay", "inputs": {"source": ["2", 0]}},
            "4": {"class_type": "BasicGuider", "inputs": {"conditioning": ["3", 0]}},
            "5": {"class_type": "BasicScheduler", "inputs": {"steps": 22, "scheduler": "simple"}},
            "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
            "7": {"class_type": "KSampler", "inputs": {"seed": 301, "denoise": 0.4}},
            "8": {"class_type": "SamplerCustomAdvanced", "inputs": {
                "noise": ["1", 0], "guider": ["4", 0], "sigmas": ["5", 0], "sampler": ["6", 0],
            }},
            "9": {"class_type": "LoraLoader", "inputs": {"lora_name": "Texture.safetensors", "weight": "unknown"}},
            "10": {"class_type": "Power Lora Loader", "inputs": {
                "lora_name": "", "lora_1": {"on": True, "lora": "Grain.safetensors", "strength": 0.5},
                "lora_2": {"on": False, "lora": "Disabled.safetensors", "strength": 1.0},
            }},
            "11": {"class_type": "LoraLoader", "inputs": {"lora_name": "none"}},
        }
        rec = civitai_survey.parse_image_record({"meta": {"comfy": graph}})
        self.assertEqual(
            tuple(rec[key] for key in ("seed", "prompt", "cfg", "steps", "scheduler", "sampler")),
            (731, "An oak by the river", 1.0, 22, "simple", "euler"),
        )
        self.assertTrue(rec["has_hires"])
        self.assertEqual([(entry["name"], entry["weight"]) for entry in rec["loras"]], [
            ("texture", 1.0), ("grain", 0.5),
        ])
        graph["4"] = {"class_type": "CFGGuider", "inputs": {"positive": ["2", 0], "cfg": 6.5}}
        rec = civitai_survey.parse_image_record({"meta": {"comfy": graph}})
        self.assertEqual((rec["prompt"], rec["cfg"]), ("An oak by the river", 6.5))
        graph["8"]["inputs"].pop("noise")
        graph["8"]["inputs"]["seed"] = ["1", 0]
        self.assertEqual(civitai_survey.parse_image_record({"meta": {"comfy": graph}})["seed"], 731)

    def test_graph_links_are_bounded_and_image_encoding_marks_img2img(self):
        graph = {
            str(index): {"class_type": "Relay", "inputs": {"link": [str(index + 1), 0]}}
            for index in range(1, 10)
        }
        graph.update({
            "10": {"class_type": "CLIPTextEncode", "inputs": {"text": "An oak"}},
            "11": {"class_type": "KSampler", "inputs": {"positive": ["1", 0]}},
            "12": {"class_type": "LoadImage", "inputs": {"image": "oak.png"}},
            "13": {"class_type": "VAEEncode", "inputs": {"pixels": ["12", 0]}},
        })
        rec = civitai_survey.parse_image_record({"meta": {"comfy": graph}})
        self.assertIsNone(rec["prompt"])
        self.assertTrue(rec["has_inpaint"])
        graph["11"]["inputs"]["positive"] = ["2", 0]
        self.assertEqual(civitai_survey.parse_image_record({"meta": {"comfy": graph}})["prompt"], "An oak")

    def test_workflow_only_metadata_and_tool_detection(self):
        for meta, expected in [
            (None, ("none", False, False, False)),
            ({"comfy": {"nodes": []}}, ("comfyui_workflow", True, False, False)),
            ({"Software": "Automatic1111"}, ("a1111", False, False, True)),
            ({"Version": "Forge"}, ("forge", False, False, True)),
            ({"Emphasis": "No norm"}, ("a1111", False, False, True)),
            ({"ecosystem": "Civitai"}, ("civitai_onsite", False, True, False)),
            ({"civitaiResources": [], "Created Date": "2024-01-01"}, ("civitai_onsite", False, True, False)),
            ({"prompt": "oak"}, ("other", False, False, False)),
        ]:
            with self.subTest(meta=meta):
                rec = civitai_survey.parse_image_record({"meta": meta})
                self.assertEqual(
                    tuple(rec[key] for key in ("tool", "comfy_workflow", "civitai_onsite", "a1111_forge")),
                    expected,
                )
                self.assertFalse(rec["single_pass"])
                self.assertFalse(rec["has_inpaint"])
                if meta is None:
                    self.assertFalse(rec["has_upscaler"])

    def test_metadata_fallbacks_and_pass_detection(self):
        base = {"Model": "example", "prompt": "Weathered oak <lora:Grain:0.5>", "seed": "-18",
                "steps": 20, "cfg": 4, "sampler": "Euler", "width": 400, "height": 600}
        item = {"width": 400, "height": 600, "meta": base}
        rec = civitai_survey.parse_image_record(item)
        self.assertEqual((rec["width"], rec["height"], rec["seed"], rec["prompt_words"]), (400, 600, -18, 2))
        self.assertTrue(rec["single_pass"])
        for update, flag in [
            ({"process": "hires"}, "has_hires"),
            ({"process": "upscale"}, "has_upscaler"),
            ({"Denoise strength": "0.95"}, "has_inpaint"),
        ]:
            with self.subTest(update=update):
                row = civitai_survey.parse_image_record({**item, "meta": {**base, **update}})
                self.assertTrue(row[flag])
                self.assertFalse(row["single_pass"])
        upscaled = civitai_survey.parse_image_record({**item, "width": 500})
        self.assertTrue(upscaled["has_upscaler"])
        no_size = {k: v for k, v in base.items() if k not in {"width", "height"}}
        self.assertTrue(civitai_survey.parse_image_record({**item, "meta": no_size})["single_pass"])
        self.assertFalse(civitai_survey.parse_image_record({"meta": no_size})["complete_meta"])
        vae = civitai_survey.parse_image_record({"meta": {**base, "VAE": 42, "vaes": ["paint.vae"]}})
        self.assertEqual(vae["vae"], "paint.vae")
        self.assertIsNone(civitai_survey.parse_image_record({"meta": {**base, "VAE": " ", "vaes": [42]}})["vae"])

    def test_resources_keep_names_and_fill_missing_lora_weights(self):
        rec = civitai_survey.parse_image_record({"meta": {
            "resources": [
                {"type": "checkpoint", "name": "Base", "modelVersionId": 17},
                {"type": "lora", "name": "Separate", "modelVersionId": 18},
                {"type": "lora", "name": "Grain.safetensors", "modelVersionId": 23},
                {"type": "lora", "name": "Grain.safetensors", "modelVersionId": 23, "weight": 0.6},
                {"type": "lora", "name": "No Weight", "weight": True},
            ],
        }})
        self.assertEqual([entry["name"] for entry in rec["all_resources"]],
                         ["Base", "Separate", "Grain.safetensors", "No Weight"])
        self.assertEqual(rec["loras"], [
            {"name": "separate", "modelVersionId": 18, "hash": None, "weight": None},
            {"name": "grain", "modelVersionId": 23, "hash": None, "weight": 0.6},
            {"name": "no weight", "modelVersionId": None, "hash": None, "weight": None},
        ])

    def test_configured_family_queries_use_model_names_or_version_ids(self):
        families = {family["id"]: family for family in civitai_survey.FAMILIES}
        queries = {
            "sdxl_base": ("SDXL 1.0 Official Base", "modelVersionId", [128078, 126601]),
            "noobai": ("NoobAI XL", "baseModels", ["NoobAI"]),
            "pony": ("Pony Diffusion V6 XL", "baseModels", ["Pony"]),
            "animagine": ("Animagine XL (v3.0/v3.1/v4.0)", "modelVersionId",
                          [403131, 293564, 1408658, 1337429, 1409042]),
            "flux1_dev": ("FLUX.1 Dev", "baseModels", ["Flux.1 D"]),
            "klein_4b_base": ("FLUX.2 Klein 4B Base (Undistilled)", "baseModels", ["Flux.2 Klein 4B-base"]),
            "klein_9b": ("FLUX.2 Klein 9B (Distilled)", "baseModels", ["Flux.2 Klein 9B"]),
            "qwen_edit": ("Qwen-Image-Edit (incl. 2509 & 2511)", "modelVersionId",
                          [2133258, 2133537, 2246482, 2245830, 2532694, 2530417, 2558804]),
            "zimage_turbo": ("Z-Image Turbo", "baseModels", ["ZImageTurbo"]),
        }
        for name, (label, query, values) in queries.items():
            with self.subTest(family=name):
                family = families[name]
                with patch.object(civitai_survey.civitai_cache, "fetch_json", return_value={}) as fetch:
                    self.assertEqual(civitai_survey.fetch_family_images(family), [])
                self.assertEqual(civitai_survey.summarize_family(family, [])["label"], label)
                self.assertEqual([call.args[1][query] for call in fetch.call_args_list], values)

    def test_family_target_caps_the_ranked_result(self):
        rows = [{"id": index} for index in range(401)]
        for name in ("qwen_edit", "zimage_turbo"):
            family = next(family for family in civitai_survey.FAMILIES if family["id"] == name)
            with patch.object(civitai_survey.civitai_cache, "fetch_json", return_value={"items": rows}) as fetch:
                result = civitai_survey.fetch_family_images(family)
            self.assertEqual([item["id"] for item in result], list(range(400, 0, -1)))
            self.assertEqual(fetch.call_args_list[0].args[1]["limit"], 100)

    def test_fetch_pages_filters_and_ranks_unique_images(self):
        family = {"query_kind": "baseModels", "base_models": ["Example"], "target": 2}
        first = {"id": 1, "stats": {"likeCount": 2}}
        second = {"id": 2, "stats": {"likeCount": 4}}
        pages = [
            {"items": [first, {"id": 90, "type": "video"}, {"id": 91, "nsfw": True}],
             "metadata": {"nextCursor": "next"}},
            {"items": [first, second, {"id": 92, "nsfwLevel": "X"}]},
        ]
        with patch.object(civitai_survey.civitai_cache, "fetch_json", side_effect=pages) as fetch:
            self.assertEqual(civitai_survey.fetch_family_images(family), [second, first])
        request = {"limit": 2, "nsfw": "None", "sort": "Most Reactions", "period": "AllTime",
                   "withMeta": True, "baseModels": "Example"}
        self.assertEqual([c.args for c in fetch.call_args_list], [
            ("/api/v1/images", request),
            ("/api/v1/images", {**request, "limit": 100, "cursor": "next"}),
        ])

    def test_summary_weights_quantiles_and_metadata_shares(self):
        def parse(image_id, reactions, **overrides):
            meta = {"Version": "1.10", "prompt": "A tall oak", "Size": "512x768",
                    "seed": 5, "steps": 20, "cfgScale": 4, "sampler": "Euler", "Model": "Example"}
            return civitai_survey.parse_image_record({
                "id": image_id, "stats": {"likeCount": reactions}, "meta": {**meta, **overrides},
            })

        fam = {"id": "example", "label": "Example", "artpipe_models": ["model-a"]}
        first = parse(1, 3, negativePrompt="(blurry:1.1), blurry, noise, x", clipSkip=2,
                      prompt="A (tall oak:1.2) <lora:Grain:0.75>", VAE="example.vae")
        second = parse(2, 1, steps=30, cfgScale=6, Version="Forge", **{"ADetailer model": "example"})
        missing = civitai_survey.parse_image_record({"id": 3})
        self.assertEqual(civitai_survey.summarize_family(fam, []), {"id": "example", "label": "Example", "count": 0})
        summary = civitai_survey.summarize_family(fam, [first, second, missing])
        survey = summary["survey"]
        self.assertEqual(survey["any_metadata_share"], 0.6667)
        self.assertEqual(survey["breakdown_of_has_meta"], {
            "n_has_meta": 2, "hires_fix_share": 0.0, "adetailer_share": 0.5,
            "upscaler_share": 0.0, "inpaint_or_img2img_share": 0.0,
        })
        self.assertEqual(survey["generator_share_of_total"], {
            "comfyui_embedded_workflow": 0.0, "a1111_or_forge": 0.6667, "a1111_only": 0.3333,
            "forge_only": 0.3333, "civitai_onsite": 0.0, "other_or_no_meta": 0.3333,
        })
        self.assertEqual(survey["lora_share_of_has_meta"], 0.5)
        mined = summary["mined"]
        self.assertEqual((mined["pool"], mined["pool_n"], mined["total_reaction_weight"]), ("complete_meta", 2, 4))
        self.assertEqual(mined["steps"]["quantiles"], {"p10": 20, "p25": 20, "p50": 20, "p75": 20, "p90": 30})
        self.assertEqual(mined["cfg"]["quantiles"], {"p10": 4, "p25": 4, "p50": 4, "p75": 4, "p90": 6})
        self.assertEqual(mined["clip_skip"], {"recorded_n": 1, "distribution": [
            {"value": "2", "weight_share": 1.0, "count": 1, "count_share": 1.0},
        ]})
        self.assertEqual(mined["lora"]["used_weight_share"], 0.75)
        self.assertEqual(mined["negative_prompt"], {"used_weight_share": 0.75, "top_tokens": [
            {"token": "blurry", "weight_share": 0.75}, {"token": "noise", "weight_share": 0.75},
        ]})
        self.assertEqual(mined["candidate_defaults"]["top_sampler"], "euler")
        defaults = civitai_survey.build_checked_in_defaults(
            [summary, civitai_survey.summarize_family({"id": "empty", "label": "Empty"}, [])], "2024-05-01",
        )
        self.assertEqual((defaults["schema"], defaults["updated"]), ("artpipe.civitai_mined_settings/1", "2024-05-01"))
        self.assertNotIn("by_artpipe_model", defaults)
        self.assertEqual(defaults["families"]["example"]["artpipe_models"], ["model-a"])
        self.assertEqual(set(defaults["families"]), {"example"})
        distributions = defaults["families"]["example"]["distributions"]
        self.assertEqual(distributions["steps"], mined["steps"]["quantiles"])
        self.assertEqual(distributions["vae"], [
            {"value": "example.vae", "weight_share": 0.75, "count": 1, "count_share": 0.5},
            {"value": "baked_or_default", "weight_share": 0.25, "count": 1, "count_share": 0.5},
        ])
        self.assertEqual(distributions["emphasis_weight_share"], 0.75)
        self.assertEqual(distributions["negative_prompt"], mined["negative_prompt"])

    def test_summary_ranks_only_six_distinct_samplers(self):
        rows = [
            civitai_survey.parse_image_record({
                "stats": {"likeCount": 7 - index}, "meta": {"sampler": sampler},
            })
            for index, sampler in enumerate(["euler", "heun", "lms", "ddim", "deis", "lcm", "ipndm"])
        ]
        mined = civitai_survey.summarize_family({"id": "example", "label": "Example"}, rows)["mined"]
        self.assertEqual([r["value"] for r in mined["sampler"]], ["euler", "heun", "lms", "ddim", "deis", "lcm"])
        self.assertEqual(mined["sampler"][0], {"value": "euler", "weight_share": 0.25, "count": 1, "count_share": 0.1429})
        tied = [civitai_survey.parse_image_record({"meta": {"sampler": sampler}}) for sampler in ("heun", "euler")]
        self.assertEqual(
            [r["value"] for r in civitai_survey.summarize_family({"id": "tie", "label": "Tie"}, tied)["mined"]["sampler"]],
            ["euler", "heun"],
        )

    def test_canary_size_and_single_pass_filters(self):
        def row(image_id, width, height, **overrides):
            return {"id": image_id, "width": width, "height": height, "single_pass": True, **overrides}

        valid = [
            row(1, 256, 256, has_comfy_api_graph=True),
            row(2, 2048, 2048, a1111_forge=True),
            row(3, 640, 640),
        ]
        excluded = [
            row(4, 256, 255), row(5, 256, 2049), row(6, 255, 256),
            {**row(7, 640, 640), "single_pass": False},
        ]
        self.assertEqual(civitai_survey.select_canary_candidates(excluded + valid), valid)

    def test_canary_budget_handles_zero_and_small_limits(self):
        comfy = {"id": 1, "width": 512, "height": 512, "single_pass": True, "has_comfy_api_graph": True}
        forge = {"id": 2, "width": 512, "height": 512, "single_pass": True, "a1111_forge": True}
        self.assertEqual(civitai_survey.select_canary_candidates([comfy, forge], limit=0), [])
        self.assertEqual(civitai_survey.select_canary_candidates([comfy, forge], limit=1), [forge])

    def test_survey_serializes_metadata_and_candidate_documents(self):
        fam = {"id": "example", "label": "Example"}
        item = {"id": 5, "width": 512, "height": 768, "meta": {
            "Version": "1.10", "prompt": "Étoile", "seed": 8, "steps": 20, "cfg": 6,
            "sampler": "Euler", "Model": "Example",
        }}
        with TemporaryDirectory() as folder:
            cache = Path(folder) / "nested" / "cache"
            defaults_path = Path(folder) / "tuning" / "defaults.json"
            with (patch.object(civitai_survey, "FAMILIES", [fam]),
                  patch("sys.stderr", new_callable=StringIO) as diagnostics,
                  patch.object(civitai_survey, "fetch_family_images", return_value=[item]) as fetch):
                doc = civitai_survey.run_survey(cache_dir=cache, write_checked_in_path=defaults_path)
            fetch.assert_called_once_with(fam, cache_dir=cache, min_interval_s=0.12)
            self.assertIn("complete=100.0% single/comp=100.0% comfy=0.0% a1111=100.0% lora=0.0%", diagnostics.getvalue())
            self.assertEqual(doc["schema"], "artpipe.civitai_survey/1")
            self.assertEqual(json.loads((cache / "survey_summary.json").read_text(encoding="utf-8")), doc)
            raw_row = (cache / "survey_images.jsonl").read_text(encoding="utf-8")
            self.assertIn("Étoile", raw_row)
            rec = json.loads(raw_row)
            self.assertEqual((rec["family"], rec["id"], rec["prompt"]), ("example", 5, "Étoile"))
            self.assertEqual(json.loads((cache / "canary_candidates.json").read_text(encoding="utf-8")),
                             {"example": [civitai_survey.parse_image_record(item)]})
            self.assertEqual(json.loads(defaults_path.read_text(encoding="utf-8"))["families"]["example"]["survey_n"], 1)

    def test_sampler_scheduler_normalization(self):
        self.assertEqual(civitai_survey.normalize_sampler_scheduler("DPM++ 2M Karras"), ("dpmpp_2m", "karras"))
        self.assertEqual(civitai_survey.normalize_sampler_scheduler("DPM++ 2M", "Karras"), ("dpmpp_2m", "karras"))
        self.assertEqual(civitai_survey.normalize_sampler_scheduler("Euler a", "Automatic"), ("euler_ancestral", "normal"))
        self.assertEqual(civitai_survey.normalize_sampler_scheduler("Euler", "Simple"), ("euler", "simple"))
        self.assertEqual(civitai_survey.normalize_sampler_scheduler("res_multistep", "simple"), ("res_multistep", "simple"))
        self.assertEqual(
            civitai_survey.normalize_sampler_scheduler("dpm++_2s_ancestral_cfg++", "normal"),
            ("dpmpp_2s_ancestral_cfg_pp", "normal"),
        )
        self.assertEqual(
            civitai_survey.normalize_sampler_scheduler("dpm++_2m_trailing"),
            ("dpmpp_2m", "sgm_uniform"),
        )
        self.assertEqual(civitai_survey.normalize_sampler_scheduler("seeds_3", "beta"), ("er_sde", "beta"))
        self.assertEqual(civitai_survey.normalize_sampler_scheduler("undefined", "normal"), (None, None))

    def test_prompt_style_classification(self):
        self.assertEqual(
            civitai_survey.classify_prompt_style(
                "masterpiece, best quality, 1girl, solo, blue_hair, long_hair, school_uniform, looking_at_viewer, simple_background"
            ),
            "tags",
        )
        self.assertEqual(
            civitai_survey.classify_prompt_style(
                "A young adventurer stands on a windswept cliff overlooking a sunlit harbour. She is wearing a weathered wool cloak with brass clasps."
            ),
            "sentences",
        )
        self.assertEqual(
            civitai_survey.classify_prompt_style(
                "masterpiece, best quality, 1girl, solo, blue_hair, standing_on_cliff, wind_in_hair. She is holding a glowing lantern while waves crash against the dark rocks below."
            ),
            "hybrid",
        )
        self.assertEqual(
            civitai_survey.classify_prompt_style("rough clay mug, dark copper bowl, pale blue jug, quiet shelf"),
            "tags",
        )

    def test_parse_a1111_forge_and_inpaint_exclusion(self):
        forge_single = {
            "id": 101,
            "url": "https://image.civitai.com/a.png",
            "width": 832,
            "height": 1216,
            "stats": {"likeCount": 200, "heartCount": 50},
            "meta": {
                "Size": "832x1216",
                "seed": 123456,
                "Model": "hassakuXLIllustrious_v34",
                "steps": 28,
                "sampler": "Euler a",
                "Schedule type": "Automatic",
                "cfgScale": 5.5,
                "clipSkip": 2,
                "Version": "f1.3.0-v1.10.1RC",
                "prompt": "1girl, solo, adventurer, coat, boots, simple background <lora:detail_tweaker:0.7>",
                "negativePrompt": "lowres, bad hands, blurry",
            },
        }
        rec = civitai_survey.parse_image_record(forge_single)
        self.assertTrue(rec["complete_meta"])
        self.assertTrue(rec["single_pass"])
        self.assertTrue(rec["a1111_forge"])
        self.assertTrue(rec["is_forge"])
        self.assertFalse(rec["comfy_workflow"])
        self.assertTrue(rec["uses_lora"])
        self.assertEqual(rec["lora_count"], 1)
        self.assertEqual(rec["loras"], [{"name": "detail_tweaker", "modelVersionId": None, "hash": None, "weight": 0.7}])
        self.assertEqual(rec["sampler"], "euler_ancestral")
        self.assertEqual(rec["scheduler"], "normal")
        self.assertEqual(rec["clip_skip"], 2)
        self.assertEqual(rec["reactions"], 250)
        # weights: like + heart + 0.5 laugh + 0.5 cry; other counts ignored
        self.assertEqual(civitai_survey.reaction_total({"likeCount": 10, "heartCount": 4, "laughCount": 6, "cryCount": 2, "commentCount": 99, "collectedCount": 9, "tippedAmountCount": 9}), 18)

        self.assertIsNone(rec["model_hash"])
        hashed = civitai_survey.parse_image_record({**forge_single, "meta": {
            **forge_single["meta"], "Model hash": "6681E8E4B1", "RNG": "CPU", "Emphasis": "No norm",
            "civitaiResources": [{"type": "checkpoint", "modelVersionId": 1116447}],
        }})
        self.assertEqual(hashed["model_hash"], "6681e8e4b1")
        self.assertEqual(hashed["checkpoint_version_ids"], [1116447])
        self.assertEqual((hashed["rng"], hashed["emphasis_mode"]), ("CPU", "No norm"))

        inpaint_item = {
            **forge_single,
            "id": 102,
            "meta": {**forge_single["meta"], "Mask blur": "4", "Inpaint area": "Only masked", "Denoising strength": "0.5"},
        }
        rec_inp = civitai_survey.parse_image_record(inpaint_item)
        self.assertTrue(rec_inp["complete_meta"])
        self.assertTrue(rec_inp["has_inpaint"])
        self.assertFalse(rec_inp["single_pass"])

    def test_reference_edit_graph_is_not_single_pass(self):
        graph = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors"}},
            "2": {"class_type": "LoadImage", "inputs": {"image": "in.png"}},
            "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0]}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "make it brighter"}},
            "5": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["4", 0], "latent": ["3", 0]}},
            "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024}},
            "7": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 4, "cfg": 1.0, "sampler_name": "euler",
                                                       "scheduler": "simple", "denoise": 1.0, "positive": ["5", 0],
                                                       "latent_image": ["6", 0], "model": ["1", 0]}},
        }
        item = {"id": 7, "url": "https://image.civitai.com/e.png", "width": 1024, "height": 1024,
                "meta": {"prompt": "make it brighter", "seed": 5, "steps": 4, "cfgScale": 1, "sampler": "Euler",
                         "comfy": json.dumps({"prompt": graph})}}
        rec = civitai_survey.parse_image_record(item)
        self.assertTrue(rec["needs_input_image"])
        self.assertFalse(rec["single_pass"])
        edit = civitai_survey.parse_image_record(item, is_edit_family=True)
        self.assertTrue(edit["needs_input_image"])

    def test_parse_embedded_comfy_graph_and_summarize(self):
        comfy_graph = {
            "prompt": {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "noobaiXL_v11.safetensors"}},
                "2": {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -2}},
                "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "masterpiece, best quality, 1girl, solo, cape, forest, night_sky"}},
                "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "worst quality, lowres"}},
                "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
                "6": {
                    "class_type": "KSampler",
                    "inputs": {
                        "model": ["1", 0],
                        "positive": ["3", 0],
                        "negative": ["4", 0],
                        "latent_image": ["5", 0],
                        "seed": 9876543210123,
                        "steps": 30,
                        "cfg": 5.0,
                        "sampler_name": "euler_ancestral",
                        "scheduler": "normal",
                        "denoise": 1.0,
                    },
                },
            }
        }
        item = {
            "id": 201,
            "url": "https://image.civitai.com/b.png",
            "width": 832,
            "height": 1216,
            "stats": {"likeCount": 500},
            "meta": {"comfy": json.dumps(comfy_graph)},
        }
        rec = civitai_survey.parse_image_record(item)
        self.assertTrue(rec["comfy_workflow"])
        self.assertTrue(rec["has_comfy_api_graph"])
        self.assertTrue(rec["complete_meta"])
        self.assertTrue(rec["single_pass"])
        self.assertEqual(rec["steps"], 30)
        self.assertEqual(rec["cfg"], 5.0)
        self.assertEqual(rec["clip_skip"], 2)
        self.assertEqual(rec["width"], 832)
        self.assertEqual(rec["height"], 1216)

        summary = civitai_survey.summarize_family({"id": "noobai", "label": "NoobAI", "artpipe_models": ["noobai-xl-v11"]}, [rec])
        self.assertEqual(summary["survey"]["complete_metadata_share"], 1.0)
        self.assertEqual(summary["mined"]["candidate_defaults"]["steps_median"], 30)
        self.assertEqual(summary["mined"]["candidate_defaults"]["clip_skip_mode"], 2)


if __name__ == "__main__":
    unittest.main()
