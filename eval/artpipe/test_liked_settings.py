"""Offline unit tests for liked-pool settings table, pass separation, and new image engines."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import choice
import civitai_survey as cs
import contract
import model_profiles as profiles
import model_registry
import repaint
import repair_families
import steer
import visual


class LikedSettingsTests(unittest.TestCase):
    def test_underscore_scheduler_suffixes_normalize(self):
        self.assertEqual(cs.normalize_sampler_scheduler("res_multistep_simple"), ("res_multistep", "simple"))
        self.assertEqual(cs.normalize_sampler_scheduler("dpm++_2m_sgm_uniform"), ("dpmpp_2m", "sgm_uniform"))
        self.assertEqual(cs.normalize_sampler_scheduler("res_multistep_beta"), ("res_multistep", "beta"))
        self.assertEqual(cs.normalize_sampler_scheduler("euler_karras"), ("euler", "karras"))

    def test_profile_sampling_validation_accepts_full_range_and_rejects_bad_values(self):
        good = {
            "distilled": False,
            "steps": 28,
            "cfg": 1.0,
            "guidance": 3.5,
            "sampler": "euler_ancestral",
            "scheduler": "normal",
            "clip_skip": 2,
            "prediction": "v_prediction",
            "zsnr": True,
            "shift": 3.0,
        }
        profiles._validate_sampling(good)
        for bad in (
            {"steps": 0},
            {"cfg": 0},
            {"cfg": True},
            {"guidance": 0},
            {"guidance": True},
            {"sampler": " "},
            {"scheduler": 4},
            {"clip_skip": 0},
            {"clip_skip": 25},
            {"prediction": "bogus"},
            {"zsnr": "yes"},
            {"shift": -1.0},
            {"unknown_field": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profiles._validate_sampling(bad)

    def test_zimage_and_klein_respect_profile_sampling_in_graph(self):
        z_prof = {
            "family": "zimage",
            "files": dict(profiles.BASE["zimage"]),
            "sampling": {"distilled": False, "steps": 30, "cfg": 4.0, "sampler": "dpmpp_3m_sde", "scheduler": "simple", "shift": 2.5},
        }
        with mock.patch.object(profiles, "metadata", return_value=z_prof), mock.patch.object(profiles, "load", return_value=z_prof), \
             mock.patch.object(profiles, "load_tuned_profile", return_value=None):
            graph = visual.visual({"kind": "image", "engine": "zimage", "prompt": "a stone lantern in mist", "seed": 17}, None, lambda p: p, lambda g: g)
        ksampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
        aura = next(n["inputs"] for n in graph.values() if n["class_type"] == "ModelSamplingAuraFlow")
        self.assertEqual((ksampler["steps"], ksampler["cfg"], ksampler["sampler_name"], ksampler["scheduler"]), (30, 4.0, "dpmpp_3m_sde", "simple"))
        self.assertEqual(aura["shift"], 2.5)

        k_prof = {
            "family": "klein",
            "files": dict(profiles.BASE["klein"]),
            "sampling": {"distilled": False, "steps": 24, "cfg": 3.5, "sampler": "res_multistep", "scheduler": "simple"},
        }
        with mock.patch.object(profiles, "metadata", return_value=k_prof), mock.patch.object(profiles, "load", return_value=k_prof), \
             mock.patch.object(profiles, "load_tuned_profile", return_value=None):
            kgraph = visual.visual({"kind": "image", "engine": "klein", "prompt": "a ceramic jug on oak", "seed": 19}, None, lambda p: p, lambda g: g)
        ksel = next(n["inputs"] for n in kgraph.values() if n["class_type"] == "KSamplerSelect")
        bsched = next(n["inputs"] for n in kgraph.values() if n["class_type"] == "BasicScheduler")
        guider = next(n["inputs"] for n in kgraph.values() if n["class_type"] == "CFGGuider")
        self.assertEqual(ksel["sampler_name"], "res_multistep")
        self.assertEqual((bsched["steps"], bsched["scheduler"]), (24, "simple"))
        self.assertEqual(guider["cfg"], 3.5)

    def test_doctor_reads_a_named_weight_file_without_a_pin(self):
        registry = model_registry.Registry()
        selected = profiles.selected([{"id": "a", "kind": kind, "engine": "sd15", "checkpoint": "no/such.safetensors"} for kind in ("image", "repaint")])
        rows = profiles.weight_rows(selected, registry.rows)
        self.assertEqual([row["bytes"] for row in rows if row["path"].endswith("no/such.safetensors")], [0])
        self.assertIsInstance(registry.required(selected, rows), dict)

    def test_new_image_engines_build_graphs(self):
        # FLUX.1 Dev: FluxGuidance, EmptySD3LatentImage, LoRA, checkpoint override, CFG 1.0
        flux_step = {
            "id": "f1", "kind": "image", "engine": "flux1", "prompt": "granite pier at dawn",
            "steps": 28, "cfg": 1.0, "guidance": 3.5, "sampler": "euler", "scheduler": "simple",
            "size": [832, 1216], "checkpoint": "custom/flux_dev.safetensors",
            "loras": [{"file": "detail.safetensors", "weight": 0.7, "clip_weight": 0.5}], "seed": 21,
        }
        contract.settings(flux_step)
        fg = visual.visual(flux_step, None, lambda p: p, lambda g: g)
        self.assertEqual(next(n["inputs"]["ckpt_name"] for n in fg.values() if n["class_type"] == "CheckpointLoaderSimple"), "custom/flux_dev.safetensors")
        self.assertEqual(next(n["inputs"]["guidance"] for n in fg.values() if n["class_type"] == "FluxGuidance"), 3.5)
        self.assertTrue(any(n["class_type"] == "EmptySD3LatentImage" and n["inputs"]["width"] == 832 for n in fg.values()))
        self.assertTrue(any(n["class_type"] == "LoraLoader" and n["inputs"]["strength_model"] == 0.7 for n in fg.values()))
        fks = next(n["inputs"] for n in fg.values() if n["class_type"] == "KSampler")
        self.assertEqual((fks["steps"], fks["cfg"], fks["sampler_name"], fks["scheduler"]), (28, 1.0, "euler", "simple"))

        # Krea 2 Turbo: CLIPLoader(type=krea2), Apache-2.0 qwen_image_vae_comfyorg, ConditioningZeroOut
        krea_step = {
            "id": "k2", "kind": "image", "engine": "krea2", "prompt": "painted harbor lantern",
            "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "normal", "size": [832, 1248],
            "loras": [{"file": "style.safetensors", "weight": 0.6}], "seed": 22,
        }
        contract.settings(krea_step)
        kg = visual.visual(krea_step, None, lambda p: p, lambda g: g)
        self.assertEqual(next(n["inputs"]["type"] for n in kg.values() if n["class_type"] == "CLIPLoader"), "krea2")
        self.assertEqual(next(n["inputs"]["vae_name"] for n in kg.values() if n["class_type"] == "VAELoader"), "qwen_image_vae_comfyorg.safetensors")
        self.assertTrue(any(n["class_type"] == "ConditioningZeroOut" for n in kg.values()))
        self.assertTrue(any(n["class_type"] == "EmptyLatentImage" and (n["inputs"]["width"], n["inputs"]["height"]) == (832, 1248) for n in kg.values()))
        kks = next(n["inputs"] for n in kg.values() if n["class_type"] == "KSampler")
        self.assertEqual((kks["steps"], kks["cfg"], kks["sampler_name"], kks["scheduler"]), (8, 1.0, "euler", "normal"))

        # Chroma: CLIPLoader(type=chroma), EmptySD3LatentImage, real negative prompt
        chroma_step = {
            "id": "ch", "kind": "image", "engine": "chroma", "prompt": "oil painting of sea cliffs",
            "negative": "blurry, watermark", "steps": 26, "cfg": 3.5, "sampler": "dpmpp_2m",
            "scheduler": "sgm_uniform", "size": [832, 1216], "seed": 23,
        }
        contract.settings(chroma_step)
        cg = visual.visual(chroma_step, None, lambda p: p, lambda g: g)
        self.assertEqual(next(n["inputs"]["type"] for n in cg.values() if n["class_type"] == "CLIPLoader"), "chroma")
        self.assertTrue(any(n["class_type"] == "EmptySD3LatentImage" for n in cg.values()))
        clip_texts = [n["inputs"]["text"] for n in cg.values() if n["class_type"] == "CLIPTextEncode"]
        self.assertIn("blurry, watermark", clip_texts)
        cks = next(n["inputs"] for n in cg.values() if n["class_type"] == "KSampler")
        self.assertEqual((cks["steps"], cks["cfg"], cks["sampler_name"], cks["scheduler"]), (26, 3.5, "dpmpp_2m", "sgm_uniform"))

        # SD 1.5: native 512x512 / 512x768 / 768x512 sizes, clip_skip=2, checkpoint override
        self.assertEqual(profiles.default_canvas_size({"kind": "image", "engine": "sd15"}), (512, 512))
        self.assertEqual(profiles.default_canvas_size({"kind": "portrait", "engine": "sd15"}), (512, 768))
        self.assertEqual(profiles.default_canvas_size({"kind": "background", "engine": "sd15"}), (768, 512))
        sd15_step = {
            "id": "s15", "kind": "portrait", "engine": "sd15", "prompt": "clay teapot on linen",
            "negative": "worst quality", "steps": 25, "cfg": 6.5, "sampler": "dpmpp_2m",
            "scheduler": "karras", "clip_skip": 2,
            "checkpoint": "freshset-dreamshaper-8/DreamShaper8_pruned.safetensors", "seed": 24,
        }
        contract.settings(sd15_step)
        sg = visual.visual(sd15_step, None, lambda p: p, lambda g: g)
        self.assertEqual(next(n["inputs"]["ckpt_name"] for n in sg.values() if n["class_type"] == "CheckpointLoaderSimple"),
                         "freshset-dreamshaper-8/DreamShaper8_pruned.safetensors")
        self.assertTrue(any(n["class_type"] == "EmptyLatentImage" and (n["inputs"]["width"], n["inputs"]["height"]) == (512, 768) for n in sg.values()))
        self.assertEqual(next(n["inputs"]["stop_at_clip_layer"] for n in sg.values() if n["class_type"] == "CLIPSetLastLayer"), -2)

    def graph(self, step):
        step = {"id": "a", "kind": "image", "prompt": "a stone lantern", "seed": 5, **step}
        contract.settings(step)
        nodes = visual.visual(step, None, lambda path: path, lambda graph: graph)
        found = {}
        for node in nodes.values():
            found.setdefault(node["class_type"], []).append(node["inputs"])
        return nodes, found

    def test_every_setting_of_the_ranges_reaches_the_sampler(self):
        """Values at the edges of what liked pictures use, for each engine and each of its settings."""
        for name in ("sdxl", "anime", "zimage", *repair_families.PICTURES):
            row = choice.entry(name, name)
            wanted = choice.takes({"kind": "image", "engine": name})
            for end in (0, 2):
                step = {"engine": name, "sampler": "dpmpp_2m", "scheduler": "beta", "size": [768, 1024]}
                step.update({key: choice._span(row, key)[end] for key in ("steps", "guidance", "cfg") if key in wanted})
                step["steps"] = int(step["steps"])
                with self.subTest(engine=name, end=end):
                    nodes, found = self.graph(step)
                    sampler, = found["KSampler"]
                    self.assertEqual((sampler["steps"], sampler["sampler_name"], sampler["scheduler"], sampler["seed"]),
                                     (step["steps"], "dpmpp_2m", "beta", 5))
                    self.assertEqual(sampler["cfg"], step.get("cfg", 1.0))
                    if "guidance" in wanted:
                        self.assertIn(nodes[sampler["positive"][0]]["class_type"], "FluxGuidance")
                        self.assertEqual({item["guidance"] for item in found["FluxGuidance"]}, {step["guidance"]})
                    latent = nodes[sampler["latent_image"][0]]["inputs"]
                    self.assertEqual((latent["width"], latent["height"]), (768, 1024))

    def test_graphs_follow_the_published_workflows(self):
        """ComfyUI's own templates: Chroma at flow shift 1, no shift for the others, an empty negative zeroed at cfg 1."""
        _, chroma = self.graph({"engine": "chroma"})
        self.assertEqual([item["shift"] for item in chroma["ModelSamplingAuraFlow"]], [1.0])
        self.assertNotIn("ConditioningZeroOut", chroma)
        for name in ("flux1", "krea2"):
            _, found = self.graph({"engine": name})
            self.assertFalse([kind for kind in found if kind.startswith("ModelSampling")], name)
            self.assertIn("ConditioningZeroOut", found)

    def test_cfg_of_flux_stays_cfg_and_a_setting_of_another_family_is_refused(self):
        _, found = self.graph({"engine": "flux1", "cfg": 2.0, "guidance": 4.0, "negative": "haze"})
        self.assertEqual((found["KSampler"][0]["cfg"], found["FluxGuidance"][0]["guidance"]), (2.0, 4.0))
        for name, field, value in (("klein", "guidance", 3.5), ("sdxl", "guidance", 3.5), ("chroma", "guidance", 3.5), ("flux1", "clip_skip", 2),
                                   ("krea2", "shift", 3.0), ("flux1", "prediction", "eps"), ("krea2", "tileable", True),
                                   ("sd15", "regions", [{"box": [0, 0, 64, 64], "prompt": "x"}])):
            with self.subTest(engine=name, field=field), self.assertRaises(ValueError):
                self.graph({"engine": name, field: value})

    def test_a_named_weight_file_is_loaded_and_missed(self):
        for name, node, key, folder in (("sdxl", "CheckpointLoaderSimple", "ckpt_name", "checkpoints"),
                                        ("chroma", "UNETLoader", "unet_name", "diffusion_models")):
            step = {"id": "a", "kind": "image", "engine": name, "prompt": "x", "seed": 1, "checkpoint": "own/mine.safetensors"}
            _, found = self.graph(step)
            self.assertEqual([item[key] for item in found[node]], ["own/mine.safetensors"])
            files = {row["path"]: row for row in steer.dependencies([step], profiles.locks())["files"]}
            own = files.pop(f"comfyui/models/{folder}/own/mine.safetensors")
            self.assertEqual((own["source"], own["bytes"]), ("local", 0))
            stock = profiles.BASE[name].get("checkpoint") or profiles.BASE[name]["denoiser"]
            self.assertFalse([path for path in files if path.endswith(stock)], "the stock model is not needed")

    def test_the_twelve_recommended_models_lead_their_styles(self):
        told = {name: note for name, note in choice._notes().items() if note.get("recommended")}
        self.assertEqual(len(told), 12)
        terms = {name: model_registry.Registry().resolve(name) for name in told}
        self.assertEqual({name for name, facts in terms.items() if facts["commercial_outputs"] == "no"}, {"noobai-xl-v11", "wildcardx-xl-fusion"})
        self.assertEqual({name for name, facts in terms.items() if facts["commercial_outputs"] == "unknown"}, set())
        for name in told:
            self.assertGreater(choice.pictures(choice.entry(name, profiles.metadata(name)["family"])), 30, name)

    def test_ranges_are_those_of_the_first_pass(self):
        """Second passes run fewer pixels of change: their own rows never answer for a picture from words."""
        doc = {"families": {"sdxl_base": {"artpipe_models": ["sdxl"], "candidate_defaults": {"basis": "reaction-weighted first_pass (n=40)"},
               "distributions": {"steps": {"p10": 20, "p50": 25, "p90": 30}},
               "second_pass_distributions": {"steps": {"p10": 5, "p50": 8, "p90": 90}, "cfg": {"p10": 1, "p90": 2}},
               "detail_pass_distributions": {"steps": {"p10": 1, "p50": 2, "p90": 99}}}}, "by_artpipe_model": {"sdxl": "sdxl_base"}}
        with mock.patch.object(profiles, "load_civitai_defaults", return_value=doc):
            self.assertEqual(choice.liked({"kind": "image", "engine": "sdxl"}, "sdxl"), {"pictures": 40, "steps": "20 to 30, middle 25"})

    def test_guidance_and_cfg_of_the_survey_stay_apart(self):
        self.assertEqual(cs.split_guidance({"cfg": 3.5}), {"cfg": None, "guidance": 3.5})
        self.assertEqual(cs.split_guidance({"cfg": 1.0, "distilled_cfg": 3.0})["guidance"], 3.0)
        self.assertEqual(cs.split_guidance({"cfg": 1.0}), {"cfg": 1.0, "guidance": None})
        table = profiles.load_civitai_defaults()["families"]
        self.assertEqual(table["flux1_dev"]["distributions"]["cfg"]["p90"], 1)
        self.assertEqual([name for name, row in table.items() if "guidance" in row["distributions"]], ["flux1_dev", "flux1_krea", "flux2_dev"])

    def test_small_models_repair_at_their_own_size(self):
        self.assertEqual(repaint.area_of({"engine": "sd15"}), 512 * 768)
        self.assertEqual(repaint.area_of({"engine": "sdxl"}), 1024 * 1024)
        self.assertEqual(repaint.area_of({"engine": "sd15", "work_pixels": 0}), 0)
        self.assertEqual(repaint.repair_work_size({}, "img2img", (1248, 1824)), (1248, 1824))

    def test_repairs_share_the_conditioning_of_the_picture(self):
        for name, node, value in (("flux1", "FluxGuidance", {"guidance": 4.0}), ("chroma", "ModelSamplingAuraFlow", {"shift": 1.0})):
            for kind, extra in (("img2img", {}), ("inpaint", {"mask": "m.png"}), ("outpaint", {"pad": [64, 0, 0, 0]})):
                step = {"kind": kind, "id": "a", "engine": name, "input": "a.png", "prompt": "x", "seed": 3, **extra, **value}
                graph = repaint.repair_graph(step, Path("."))
                found = [item["inputs"] for item in graph.values() if item["class_type"] == node]
                key, wanted = next(iter(value.items()))
                self.assertTrue(found and all(item[key] == wanted for item in found), (name, kind))
                sampler = next(item["inputs"] for item in graph.values() if item["class_type"] == "KSampler")
                self.assertEqual(sampler["denoise"], profiles.REPAIR_DENOISE[kind])

    def test_build_from_liked_pool_uses_flowsdata_chains_omits_too_few_and_strips_pii(self):
        with TemporaryDirectory() as tmp:
            td = Path(tmp)
            pool_p = td / "pool.jsonl"
            chains_p = td / "chains.json"
            rows = []
            chain_rows = []
            # 35 Illustrious first_pass rows (some with traced hires second pass) + 20 later_pass rows (steps=55, cfg=9!)
            for i in range(55):
                is_later_only = i >= 35
                has_traced_hires = i < 15
                meta = {
                    "prompt": f"1girl, solo, secret prompt text number {i}",
                    "negativePrompt": "worst quality, low quality, blurry",
                    "seed": 100 + i,
                    "steps": 55 if is_later_only else 28,
                    "cfgScale": 9.0 if is_later_only else 5.0,
                    "sampler": "Euler a",
                    "Size": "832x1216",
                    "clipSkip": 2,
                    "Model": "test_ckpt_v1",
                    "civitaiResources": [
                        {"type": "checkpoint", "modelVersionId": 9001, "name": "TestCkpt"},
                        {"type": "lora", "modelVersionId": 8001, "name": "TestLora", "weight": 0.7},
                    ],
                }
                rows.append({
                    "id": 1000 + i,
                    "url": f"https://image.civitai.com/private/{i}.jpeg",
                    "width": 1248 if (is_later_only or has_traced_hires) else 832,
                    "height": 1824 if (is_later_only or has_traced_hires) else 1216,
                    "base_model": "Illustrious",
                    "model_version_ids": [9001, 8001],
                    "author": f"secret_author_{i}",
                    "stats": {"likeCount": 100, "heartCount": 20},
                    "weight": 120.0,
                    "nsfw_level": "None",
                    "prompt": meta["prompt"],
                    "negative": meta["negativePrompt"],
                    "meta": meta,
                    "stream": "image-tag:anime:4:AllTime" if i < 40 else "fam:Illustrious:AllTime",
                    "group": "anime",
                })
                if is_later_only:
                    chain_rows.append({
                        "id": 1000 + i,
                        "top_level_role": "later_pass",
                        "top_level_role_reason": "civitai_wf_img2img-hires",
                        "top_level_matched_step": 1,
                        "steps": [{"idx": 1, "kind": "hires", "w": 1248, "h": 1824, "steps": 15, "cfg": 5.0,
                                   "sampler": "euler_ancestral", "scheduler": "normal", "denoise": 0.4}],
                    })
                elif has_traced_hires:
                    chain_rows.append({
                        "id": 1000 + i,
                        "top_level_role": "first_pass",
                        "top_level_role_reason": "a1111_multipass_base",
                        "top_level_matched_step": 1,
                        "rec_w": 832, "rec_h": 1216,
                        "steps": [
                            {"idx": 1, "kind": "txt2img", "w": 832, "h": 1216, "steps": 28, "cfg": 5.0,
                             "sampler": "euler_ancestral", "scheduler": "normal", "denoise": 1.0},
                            {"idx": 2, "kind": "hires", "w": 1248, "h": 1824, "steps": 15, "cfg": 5.0,
                             "sampler": "euler_ancestral", "scheduler": "normal", "denoise": 0.4},
                            {"idx": 3, "kind": "detailer", "w": 1248, "h": 1824, "steps": 24, "cfg": 5.5,
                             "sampler": "euler_ancestral", "scheduler": "normal", "denoise": 0.35},
                        ],
                    })
                else:
                    chain_rows.append({
                        "id": 1000 + i,
                        "top_level_role": "only_pass",
                        "top_level_role_reason": "civitai_single_pass",
                        "top_level_matched_step": 1,
                        "rec_w": 832, "rec_h": 1216,
                        "steps": [{"idx": 1, "kind": "txt2img", "w": 832, "h": 1216, "steps": 28, "cfg": 5.0,
                                   "sampler": "euler_ancestral", "scheduler": "normal", "denoise": 1.0}],
                    })
                if is_later_only:
                    # Also include a detailer step on the 20 later_pass rows so detail_pass gets 15+20=35 samples (>=30)
                    chain_rows[-1]["steps"].append(
                        {"idx": 2, "kind": "detailer", "w": 1248, "h": 1824, "steps": 24, "cfg": 5.5,
                         "sampler": "euler_ancestral", "scheduler": "normal", "denoise": 0.35}
                    )
            # 5 Klein 4B rows (< 30 -> omitted from families, listed under collection.too_few_families)
            for i in range(5):
                rows.append({
                    "id": 2000 + i, "url": "https://image.civitai.com/k.jpeg", "width": 1024, "height": 1024,
                    "base_model": "Flux.2 Klein 4B", "model_version_ids": [], "author": "klein_author",
                    "stats": {"likeCount": 10}, "weight": 10.0, "nsfw_level": "None",
                    "prompt": "A brass teapot on stone.", "negative": "",
                    "meta": {"prompt": "A brass teapot on stone.", "seed": i, "steps": 4, "cfgScale": 1, "sampler": "Euler", "Size": "1024x1024", "Model": "klein"},
                    "stream": "fam:Flux.2 Klein 4B:AllTime", "group": "",
                })
                chain_rows.append({
                    "id": 2000 + i, "top_level_role": "only_pass", "top_level_matched_step": 1,
                    "steps": [{"idx": 1, "kind": "txt2img", "w": 1024, "h": 1024, "steps": 4, "cfg": 1.0,
                               "sampler": "euler", "scheduler": "normal", "denoise": 1.0}],
                })
            pool_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            chains_p.write_text(json.dumps({"schema": "artpipe.flowsdata.chains/1", "rows": chain_rows}), encoding="utf-8")

            doc = cs.build_from_liked_pool(pool_p, chains_path=chains_p, updated="2026-12-27")
            ill = doc["families"]["illustrious"]
            # First-pass steps MUST be 28 (NOT polluted by the 20 later_pass rows with steps=55!)
            self.assertEqual(ill["status"], "ok")
            self.assertEqual(ill["pass_breakdown"]["first_pass"], 35)
            self.assertEqual(ill["pass_breakdown"]["later_pass"], 20)
            self.assertEqual(ill["distributions"]["steps"]["p50"], 28)
            self.assertEqual(ill["distributions"]["steps"]["p90"], 28)
            self.assertEqual(ill["distributions"]["cfg"]["p50"], 5)
            # First-pass (steps=28), second-pass (hires steps=15, denoise=0.4), and detail-pass (steps=24, denoise=0.35) MUST stay strictly apart!
            self.assertEqual(ill["second_pass_distributions"]["n"], 35)
            self.assertEqual(ill["second_pass_distributions"]["steps"]["p50"], 15)
            self.assertEqual(ill["second_pass_distributions"]["denoise"]["p50"], 0.4)
            self.assertEqual(ill["detail_pass_distributions"]["n"], 35)
            self.assertEqual(ill["detail_pass_distributions"]["steps"]["p50"], 24)
            self.assertEqual(ill["detail_pass_distributions"]["denoise"]["p50"], 0.35)
            self.assertNotIn("later_pass_distributions", ill)
            self.assertIn("ver:9001", ill["checkpoints"])
            self.assertEqual(ill["checkpoints"]["ver:9001"]["distributions"]["steps"]["p50"], 28)
            self.assertEqual(ill["distributions"]["lora"]["top_loras"][0]["model_version_id"], 8001)
            # Compactness: "too few" families omitted from doc["families"], kept concisely in collection.too_few_families
            self.assertNotIn("klein_4b", doc["families"])
            self.assertEqual(doc["collection"]["too_few_families"]["klein_4b"]["status"], "too few")

            # Strict privacy/hygiene check: zero prompts, URLs, or author names in output
            blob = json.dumps(doc)
            for forbidden in ("secret prompt text", "secret_author", "klein_author", "https://image.civitai.com"):
                self.assertNotIn(forbidden, blob)

    def test_checked_in_civitai_defaults_compact_schema_coverage_and_privacy(self):
        path = ROOT / "workflows/artpipe/tuning/civitai_defaults.json"
        raw = path.read_text(encoding="utf-8")
        doc = json.loads(raw)
        self.assertEqual(doc["schema"], "artpipe.civitai_mined_settings/1")
        self.assertIn("collection", doc)
        self.assertIn("quota_warning", doc["collection"])
        self.assertTrue(doc["collection"]["chains_trace"]["used"])
        # Compactness check: compact layout and no empty/"too few" entries in families
        self.assertLess(len(raw.encode("utf-8")), 900_000)
        self.assertLess(raw.count("\n"), 100)
        fams = doc["families"]
        for required_fam in (
            "sdxl_base", "sdxl_ecosystem", "illustrious", "noobai", "pony", "animagine",
            "flux1_dev", "flux1_schnell", "klein_9b", "zimage_turbo", "anima",
            "krea2_turbo", "krea2", "sdxl_lightning", "sdxl_turbo", "sd15", "chroma",
        ):
            self.assertIn(required_fam, fams)
        for kept in ("klein_4b", "klein_4b_base", "klein_9b_base", "qwen_edit"):
            self.assertIn("single_pass", fams[kept]["candidate_defaults"]["basis"])
            self.assertEqual(doc["collection"]["too_few_families"][kept]["status"], "too few")
        for fid, fdoc in fams.items():
            if "source" in fdoc:
                continue
            self.assertEqual(fdoc["status"], "ok", fid)
            self.assertGreaterEqual(fdoc["pass_breakdown"]["first_pass"], 30, fid)
            for ckid, ck in (fdoc.get("checkpoints") or {}).items():
                self.assertGreaterEqual(ck["pass_breakdown"]["first_pass"], 30, f"{fid}/{ckid}")
            for st, sdoc in (fdoc.get("by_style") or {}).items():
                self.assertGreaterEqual(sdoc["first_pass_n"], 30, f"{fid}/{st}")
        self.assertGreaterEqual(fams["krea2_turbo"]["pool_share"]["images"], 5000)
        self.assertIn("second_pass_distributions", fams["illustrious"])
        self.assertIn("detail_pass_distributions", fams["illustrious"])
        self.assertNotIn("later_pass_distributions", fams["illustrious"])
        self.assertGreater(len(fams["illustrious"]["checkpoints"]), 5)
        self.assertGreater(len(fams["sdxl_ecosystem"]["checkpoints"]), 5)
        # Verify model_profiles resolves new engines & families via load_civitai_defaults()
        loaded = profiles.load_civitai_defaults()
        self.assertEqual(profiles.community_priors_for("flux1", civitai_doc=loaded)["family_id"], "flux1_dev")
        self.assertEqual(profiles.community_priors_for("krea2", civitai_doc=loaded)["family_id"], "krea2_turbo")
        self.assertEqual(profiles.community_priors_for("chroma", civitai_doc=loaded)["family_id"], "chroma")
        self.assertEqual(profiles.community_priors_for("sd15", civitai_doc=loaded)["family_id"], "sd15")
        # Privacy check: zero image CDN links or author fields anywhere in checked-in JSON
        self.assertNotIn("image.civitai.com", raw)
        self.assertNotIn('"author"', raw)
        self.assertNotIn('"post_id"', raw)

    def test_checked_in_liked_proof_results_selectors_cards_and_ranges(self):
        path = ROOT / "workflows/artpipe/tuning/liked_proof_results.json"
        raw = path.read_text(encoding="utf-8")
        doc = json.loads(raw)
        self.assertEqual(doc["schema"], "artpipe.liked_proof_results/2")
        self.assertTrue(doc["winner_rule_sha256"].startswith("e9aeb8e314d6d441"))
        self.assertEqual(doc["inter_judge_summary"]["best_model_agree"], "45/60")
        self.assertEqual(doc["prompt_modes_tried"], {"sentence": 5, "tags": 5, "hybrid": 3})
        self.assertIn("without LoRAs", doc["scope_limitations"])
        self.assertEqual(set(doc["by_style"].keys()), {"photo", "anime", "painted", "3D look", "pixel", "other"})
        seen_sd15_chain = seen_chroma_chain = False
        for st, sdoc in doc["by_style"].items():
            self.assertEqual(sdoc["scenes_tested"], 10, st)
            self.assertGreaterEqual(len(sdoc["tried"]), 3, st)
            for row in sdoc["tried"]:
                # Every caller selector must resolve via Artpipe to the exact proof weight file.
                mid = profiles.model_id({"kind": "image", **row["selector"]})
                meta = profiles.metadata(mid)
                files = meta.get("files") or {}
                self.assertIn(row["proof_weight"], files.values(), f"{row['model']} selector {row['selector']} -> {files}")
                self.assertEqual(mid, row["model"])
                # Tested settings and survey ranges stay apart.
                self.assertIn("tested_settings", row)
                self.assertIn("survey_ranges", row)
                if row["model"] == "klein":
                    self.assertEqual(row["survey_ranges"]["first_pass"]["status"], "too few")
                if row["model"] == "chroma" and row["way"] == "usual_chain":
                    seen_chroma_chain = True
                    self.assertEqual(row["survey_ranges"]["second_pass"]["hires_n"], 3)
                # Explicit per-card timing & GiB == MiB/1024; zero card-1 fallback into card0.
                tv = row["timing_and_vram"]
                for ck_card in ("card0", "card1"):
                    if tv[ck_card] is not None:
                        self.assertEqual(tv[ck_card]["peak_vram_gib"], round(tv[ck_card]["peak_vram_mib"] / 1024.0, 2))
                if row["model"] == "sd15" and row["way"] == "usual_chain":
                    seen_sd15_chain = True
                    self.assertIsNone(tv["card0"])
                    self.assertEqual(tv["card1"]["n"], 20)
        self.assertTrue(seen_sd15_chain and seen_chroma_chain)
        self.assertNotIn("image.civitai.com", raw)
        self.assertNotIn('"author"', raw)


if __name__ == "__main__":
    unittest.main()
