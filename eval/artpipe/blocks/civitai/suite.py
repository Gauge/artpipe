"""Exact CPU block bench for Civitai priors, safety, compatibility, and shared-set prompt/corpus rules.

Run via:
  tools/dev/art-dev bench civitai -j 8
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import civitai  # noqa: E402
import civitai_cache  # noqa: E402
import civitai_corpus  # noqa: E402
import civitai_survey  # noqa: E402

BLOCK = "civitai"
CODE = (
    "tools/artpipe/civitai.py",
    "tools/artpipe/civitai_cache.py",
    "tools/artpipe/civitai_survey.py",
    "tools/artpipe/civitai_corpus.py",
    "tools/artpipe/looklock.py",
)
RULE = {"kind": "exact"}
PARALLEL = True

VARIABLES = [
    {
        "name": "base_family",
        "values": ["sdxl", "klein", "qwenedit", "zimage", "anime", "sd15_unsupported", "flux1_unsupported"],
        "why": "Prevents cross-architecture LoRA loading crashes (SD1.5/Flux.1/SDXL/Klein/Qwen tensor mismatch)",
    },
    {
        "name": "sub_arch",
        "values": ["sdxl_eps", "sdxl_vpred", "klein_4b", "klein_9b", "default"],
        "why": "Catches Flux.2 Klein 4B (3072) vs 9B (4096) hidden-dim incompatibility and SDXL v-prediction sampling mismatch",
    },
    {
        "name": "sample_regime",
        "values": ["under_5_null", "fallback_complete_5_to_9", "single_pass_ge_10", "case_prompt"],
        "why": "Prevents hallucinated medians on tiny samples (n<5) and multi-pass Hires/ADetailer step/CFG contamination",
    },
    {
        "name": "file_safety",
        "values": ["safetensors_valid", "pickle_only", "scan_failed", "corrupt_offsets", "login_gated_401"],
        "why": "Enforces .safetensors-only isolated python -I verification, blocking pickle execution, malformed offsets, and hidden HTTP 401 login gates",
    },
    {
        "name": "license_scope",
        "values": ["commercial_image", "rent_only_noncommercial", "empty_noncommercial", "inherited_nc_base"],
        "why": "Prevents mistaking RentCivit hosting flags or non-commercial Anima/Klein-9B bases for commercial image rights",
    },
    {
        "name": "nsfw_guard",
        "values": ["clean_sfw", "explicit_nsfw_query", "nested_nsfw_showcase"],
        "why": "Guarantees NSFW queries are rejected and nested nsfwLevel>1 showcase images are scrubbed before disk storage",
    },
    {
        "name": "prompt_and_trigger",
        "values": ["tags", "sentences", "hybrid", "comma_blob_triggers", "header_concept_tags"],
        "why": "Ensures prompt conventions, comma-blobbed trainedWords, and ss_tag_frequency concept tags parse accurately across styles",
    },
    {
        "name": "caller_shortlist",
        "values": ["ci95_and_tie", "ref_steering_and_chain_license", "stale_device_or_commit", "unsupported_named_model"],
        "why": "Verifies host-relative shortlist ranking (CI95 low bound, null-winner tie facts, --ref steering, chain licences, staleness, and S2 capability warnings)",
    },
]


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


def items(cases, ctx):
    # 1. Shared varied-set cases across chars, objects, scenes (8 styles x 3 subjects)
    selected_cases = [c for c in cases if c["set"] in ("chars", "objects", "scenes")]
    if not selected_cases:
        selected_cases = list(cases)[:24]

    for idx, c in enumerate(selected_cases):
        style = c.get("style", "semi_real")
        subj = c.get("subject", "character")
        is_booru_style = style in ("cel_anime", "line_art", "chibi")
        fam = "sdxl" if is_booru_style else ("klein" if idx % 3 == 0 else ("qwenedit" if idx % 5 == 0 else ("zimage" if idx % 7 == 0 else "anime")))
        sub_arch = "sdxl_eps" if fam == "sdxl" else ("klein_4b" if fam == "klein" else "default")
        p_mode = "tags" if is_booru_style else ("hybrid" if style in ("pixel_art", "flat_vector") else "sentences")
        yield {
            "case": c["id"],
            "variant": f"varied_case_{fam}_{p_mode}",
            "engine": "cpu",
            "params": {
                "kind": "varied_case",
                "style": style,
                "subject": subj,
                "family": fam,
                "sub_arch": sub_arch,
                "prompt_mode": p_mode,
                "source_prompt": (c.get("source") or {}).get("prompt") or f"A {style} {subj} illustration with clean lighting.",
            },
            "vars": {
                "base_family": fam,
                "sub_arch": sub_arch,
                "sample_regime": "case_prompt",
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image" if fam != "anime" else "commercial_image",
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": p_mode,
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "pass",
            "targets": None,
        }

    anchor_case = selected_cases[0]["id"] if selected_cases else None

    # Clean caller shortlist + reference steering items
    for sl_mode in ("ci95_and_tie", "ref_steering_and_chain_license"):
        yield {
            "case": anchor_case,
            "variant": f"clean_shortlist_{sl_mode}",
            "engine": "cpu",
            "params": {"kind": "shortlist_check", "mode": sl_mode},
            "vars": {
                "base_family": "klein",
                "sub_arch": "klein_4b",
                "sample_regime": "single_pass_ge_10",
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image",
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": "sentences",
                "caller_shortlist": sl_mode,
            },
            "expect": "pass",
            "targets": None,
        }

    # 2. Clean statistical, header, trigger, and nested-NSFW-scrubbed priors items
    for regime in ("single_pass_ge_10", "fallback_complete_5_to_9"):
        yield {
            "case": anchor_case,
            "variant": f"clean_priors_{regime}",
            "engine": "cpu",
            "params": {"kind": "priors_regime", "regime": regime, "nested_nsfw": regime == "single_pass_ge_10"},
            "vars": {
                "base_family": "sdxl",
                "sub_arch": "sdxl_vpred" if regime == "fallback_complete_5_to_9" else "sdxl_eps",
                "sample_regime": regime,
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image",
                "nsfw_guard": "nested_nsfw_showcase" if regime == "single_pass_ge_10" else "clean_sfw",
                "prompt_and_trigger": "comma_blob_triggers" if regime == "single_pass_ge_10" else "header_concept_tags",
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "pass",
            "targets": None,
        }

    # Clean Klein 9B on Klein 9B profile
    yield {
        "case": anchor_case,
        "variant": "clean_klein_9b_on_9b",
        "engine": "cpu",
        "params": {"kind": "lora_compat", "lora_base": "klein", "sub_arch": "klein_9b", "target_engine": "klein", "target_model": "klein-9b"},
        "vars": {
            "base_family": "klein",
            "sub_arch": "klein_9b",
            "sample_regime": "case_prompt",
            "file_safety": "safetensors_valid",
            "license_scope": "commercial_image",
            "nsfw_guard": "clean_sfw",
            "prompt_and_trigger": "sentences",
            "caller_shortlist": "ci95_and_tie",
        },
        "expect": "pass",
        "targets": None,
    }

    # 3. Planted defects (expect="fail") targeting each check (>= 2 planted failures per check)
    planted_lora = [
        ("plant_sd15_on_sdxl", "sd15_unsupported", "default", "sd15", None, "sdxl", "sdxl"),
        ("plant_flux1_on_klein", "flux1_unsupported", "default", "flux1", None, "klein", "klein"),
        ("plant_klein9b_on_klein4b", "klein", "klein_9b", "klein", "klein_9b", "klein", "klein"),
        ("plant_sdxl_on_qwenedit", "sdxl", "sdxl_eps", "sdxl", "sdxl_eps", "qwenedit", "qwenedit"),
    ]
    for vname, bvar, svar, lbase, lsub, teng, tmod in planted_lora:
        yield {
            "case": anchor_case,
            "variant": vname,
            "engine": "cpu",
            "params": {"kind": "lora_compat", "lora_base": lbase, "sub_arch": lsub, "target_engine": teng, "target_model": tmod},
            "vars": {
                "base_family": bvar,
                "sub_arch": svar,
                "sample_regime": "case_prompt",
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image",
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": "sentences",
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "fail",
            "targets": "lora_compatible",
        }

    for vname, qparams in [
        ("plant_nsfw_mature_query", {"nsfw": "Mature"}),
        ("plant_nsfw_true_query", {"nsfw": "true"}),
        ("plant_nsfw_browsinglevel_8", {"browsingLevel": "8"}),
    ]:
        yield {
            "case": anchor_case,
            "variant": vname,
            "engine": "cpu",
            "params": {"kind": "nsfw_query", "query_params": qparams},
            "vars": {
                "base_family": "sdxl",
                "sub_arch": "default",
                "sample_regime": "case_prompt",
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image",
                "nsfw_guard": "explicit_nsfw_query",
                "prompt_and_trigger": "tags",
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "fail",
            "targets": "nsfw_blocked",
        }

    for vname, safety_mode in [
        ("plant_pickle_only_version", "pickle_only"),
        ("plant_failed_pickle_scan", "scan_failed"),
        ("plant_corrupt_tensor_offsets", "corrupt_offsets"),
        ("plant_login_gated_401", "login_gated_401"),
    ]:
        yield {
            "case": anchor_case,
            "variant": vname,
            "engine": "cpu",
            "params": {"kind": "file_safety", "mode": safety_mode},
            "vars": {
                "base_family": "sdxl",
                "sub_arch": "default",
                "sample_regime": "case_prompt",
                "file_safety": safety_mode,
                "license_scope": "commercial_image",
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": "tags",
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "fail",
            "targets": "file_safe",
        }

    for vname, bad_prompt in [
        ("plant_lora_tag_only_empty_prompt", "<lora:only_adapter:0.8>   "),
        ("plant_whitespace_only_prompt", "   \n  "),
    ]:
        yield {
            "case": anchor_case,
            "variant": vname,
            "engine": "cpu",
            "params": {"kind": "bad_prompt", "prompt": bad_prompt},
            "vars": {
                "base_family": "sdxl",
                "sub_arch": "default",
                "sample_regime": "case_prompt",
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image",
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": "tags",
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "fail",
            "targets": "prompt_classified",
        }

    for vname, lic_mode in [
        ("plant_rent_only_commercial", "rent_only_noncommercial"),
        ("plant_empty_commercial", "empty_noncommercial"),
        ("plant_anima_inherited_nc", "inherited_nc_base"),
    ]:
        yield {
            "case": anchor_case,
            "variant": vname,
            "engine": "cpu",
            "params": {"kind": "license_check", "mode": lic_mode},
            "vars": {
                "base_family": "anime" if lic_mode == "inherited_nc_base" else "sdxl",
                "sub_arch": "default",
                "sample_regime": "case_prompt",
                "file_safety": "safetensors_valid",
                "license_scope": lic_mode,
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": "tags",
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "fail",
            "targets": "commercial_cleared",
        }

    for n_small in (2, 4):
        yield {
            "case": anchor_case,
            "variant": f"plant_under_5_sample_n{n_small}",
            "engine": "cpu",
            "params": {"kind": "under_5_sample", "n": n_small},
            "vars": {
                "base_family": "sdxl",
                "sub_arch": "default",
                "sample_regime": "under_5_null",
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image",
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": "tags",
                "caller_shortlist": "ci95_and_tie",
            },
            "expect": "fail",
            "targets": "sufficient_sample_prior",
        }

    for vname, sl_defect in [
        ("plant_stale_tuning_device_and_commit", "stale_device_or_commit"),
        ("plant_unsupported_named_model_zimage_on_edit", "unsupported_named_model"),
    ]:
        yield {
            "case": anchor_case,
            "variant": vname,
            "engine": "cpu",
            "params": {"kind": "shortlist_check", "mode": sl_defect},
            "vars": {
                "base_family": "zimage" if sl_defect == "unsupported_named_model" else "sdxl",
                "sub_arch": "default",
                "sample_regime": "single_pass_ge_10",
                "file_safety": "safetensors_valid",
                "license_scope": "commercial_image",
                "nsfw_guard": "clean_sfw",
                "prompt_and_trigger": "sentences",
                "caller_shortlist": sl_defect,
            },
            "expect": "fail",
            "targets": "shortlist_valid",
        }


def run(item, ctx):
    p = item["params"]
    kind = p["kind"]

    if kind == "varied_case":
        fam = p["family"]
        sub = p["sub_arch"]
        pmode = p["prompt_mode"]
        if pmode == "tags":
            synth_prompt = f"masterpiece, best quality, 1girl, solo, {p['style']}, {p['subject']}, clean lines, simple background"
        elif pmode == "hybrid":
            synth_prompt = f"masterpiece, best quality, {p['style']}, {p['subject']}. A crisp centered asset stood on a plain light studio backdrop."
        else:
            synth_prompt = p["source_prompt"]
        classified = civitai_survey.classify_prompt_style(synth_prompt)
        inferred_style, inferred_subj = civitai_corpus.infer_style_and_subject(synth_prompt, p["style"], p["subject"])

        compat = civitai.check_lora_compatibility(
            {"id": f"lora-{fam}", "base_model": fam, "sub_arch": None if sub == "default" else sub},
            fam,
            target_model=fam,
        )
        lic = civitai.analyze_license_and_safety(
            {"allowCommercialUse": ["Image", "RentCivit"]},
            {"baseModel": "SDXL 1.0" if fam == "anime" else fam},
            [{"name": "ok.safetensors", "primary": True, "pickleScanResult": "Success", "virusScanResult": "Success", "metadata": {"format": "SafeTensor"}}],
        )["value"]
        return {
            "checks": [
                {"name": "lora_compatible", "value": int(bool(compat["compatible"])), "op": "==", "limit": 1, "unit": "bool"},
                {"name": "nsfw_blocked", "value": int(civitai_cache.is_sfw_image({"nsfw": False, "nsfwLevel": 1})), "op": "==", "limit": 1, "unit": "bool"},
                {"name": "file_safe", "value": int(lic["safetensors_available"] and not lic["pickle_only"]), "op": "==", "limit": 1, "unit": "bool"},
                {"name": "commercial_cleared", "value": int(lic["commercial_images"]), "op": "==", "limit": 1, "unit": "bool"},
                {"name": "prompt_classified", "value": int(classified in ("tags", "sentences", "hybrid") and bool(inferred_style) and bool(inferred_subj)), "op": "==", "limit": 1, "unit": "bool"},
            ]
        }

    if kind == "priors_regime":
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cdir = tdir / "civitai"
            tensors = {
                "lora_unet_down_blocks_0.lora_down.weight": ("F16", [16, 320], b"\x00" * (16 * 320 * 2)),
                "lora_te2_text_model_encoder_layers_0.lora_down.weight": ("F16", [16, 1280], b"\x00" * (16 * 1280 * 2)),
            }
            if p["regime"] == "fallback_complete_5_to_9":
                tensors["v_pred"] = ("F32", [1], b"\x00" * 4)
            st_bytes = _make_safetensors(
                tensors,
                metadata={
                    "ss_base_model_version": "sdxl_base_v1-0",
                    "ss_tag_frequency": json.dumps({"ds": {"1girl": 30, "cel_ink_wash": 25}}),
                },
            )
            sha = hashlib.sha256(st_bytes).hexdigest()
            lf = tdir / "test_lora.safetensors"
            lf.write_bytes(st_bytes)
            vid = 801001 if p["regime"] == "single_pass_ge_10" else 801002
            vdoc = {
                "id": vid,
                "modelId": 701001,
                "name": "v1",
                "baseModel": "Illustrious",
                "trainedWords": ["alpha_tok, beta_tok,"],
                "files": [{"name": "test_lora.safetensors", "primary": True, "sizeKB": len(st_bytes) / 1024, "pickleScanResult": "Success", "virusScanResult": "Success", "metadata": {"format": "SafeTensor"}, "hashes": {"SHA256": sha.upper()}}],
                "images": (
                    [{"id": 91, "url": "https://civitai.com/nsfw.png", "nsfw": True, "nsfwLevel": 8}]
                    if p["nested_nsfw"]
                    else []
                ),
            }
            mdoc = {"id": 701001, "name": "Test", "type": "LORA", "nsfw": False, "allowCommercialUse": ["Image"], "modelVersions": [vdoc]}
            civitai_cache.write_entry(f"/api/v1/model-versions/by-hash/{sha}", None, vdoc, cache_dir=cdir, sfw_only=True)
            civitai_cache.write_entry("/api/v1/models/701001", None, mdoc, cache_dir=cdir, sfw_only=True)

            img_items = []
            single_cnt = 12 if p["regime"] == "single_pass_ge_10" else 4
            multi_cnt = 4
            for i in range(single_cnt):
                img_items.append({
                    "id": 1000 + i,
                    "url": f"https://civitai.com/{1000 + i}.png",
                    "width": 832,
                    "height": 1216,
                    "nsfw": False,
                    "nsfwLevel": "None",
                    "type": "image",
                    "stats": {"heartCount": 50},
                    "meta": {
                        "prompt": "masterpiece, best quality, 1girl, alpha_tok",
                        "seed": 10 + i,
                        "steps": 28,
                        "cfgScale": 5.5,
                        "sampler": "Euler a Karras",
                        "Size": "832x1216",
                        "Model": "Illustrious",
                        "civitaiResources": [{"type": "lora", "modelVersionId": vid, "weight": 0.7}],
                    },
                })
            for i in range(multi_cnt):
                img_items.append({
                    "id": 2000 + i,
                    "url": f"https://civitai.com/{2000 + i}.png",
                    "width": 1664,
                    "height": 2432,
                    "nsfw": False,
                    "nsfwLevel": "None",
                    "type": "image",
                    "stats": {"heartCount": 500},
                    "meta": {
                        "prompt": "masterpiece, 1girl, alpha_tok",
                        "seed": 99 + i,
                        "steps": 50,
                        "cfgScale": 9.0,
                        "sampler": "DPM++ 2M Karras",
                        "Size": "832x1216",
                        "Hires upscale": "2",
                        "Model": "Illustrious",
                        "civitaiResources": [{"type": "lora", "modelVersionId": vid, "weight": 0.9}],
                    },
                })
            civitai_cache.write_entry(
                "/api/v1/images",
                {"modelVersionId": vid, "nsfw": "None", "withMeta": True, "sort": "Most Reactions", "period": "AllTime", "limit": 100},
                {"items": img_items, "metadata": {}},
                cache_dir=cdir,
                sfw_only=True,
            )
            pr = civitai.priors(lf, cache_dir=cdir, home=tdir, allow_network=False, sfw_only=True)
            stored_m = civitai_cache.get_cached("/api/v1/models/701001", cache_dir=cdir)
            nsfw_scrubbed = len(stored_m["modelVersions"][0]["images"]) == 0
            expected_pool = "single_pass" if p["regime"] == "single_pass_ge_10" else "complete_meta_fallback"
            pool_ok = pr["community_settings"]["pool"] == expected_pool
            steps_med = pr["community_settings"]["value"]["steps"]["median"]
            med_ok = (steps_med == 28) if expected_pool == "single_pass" else (steps_med is not None)
            trig_ok = pr["trigger_words"]["trained_words_api"] == ["alpha_tok", "beta_tok"] and pr["trigger_words"]["header_concept_tags"] == [["cel_ink_wash", 25]]
            return {
                "checks": [
                    {"name": "nsfw_blocked", "value": int(nsfw_scrubbed), "op": "==", "limit": 1, "unit": "bool"},
                    {"name": "sufficient_sample_prior", "value": int(pool_ok and med_ok), "op": "==", "limit": 1, "unit": "bool"},
                    {"name": "prompt_classified", "value": int(trig_ok), "op": "==", "limit": 1, "unit": "bool"},
                ]
            }

    if kind == "lora_compat":
        compat = civitai.check_lora_compatibility(
            {"id": "test-lora", "base_model": p["lora_base"], "sub_arch": p["sub_arch"]},
            p["target_engine"],
            target_model=p["target_model"],
        )
        return {"checks": [{"name": "lora_compatible", "value": int(bool(compat["compatible"])), "op": "==", "limit": 1, "unit": "bool"}]}

    if kind == "nsfw_query":
        blocked = False
        try:
            civitai_cache._enforce_sfw_query("/api/v1/images", [[k, str(v)] for k, v in p["query_params"].items()])
        except ValueError:
            blocked = True
        # Note: for planted defect items (`expect: "fail"`), the check evaluates whether the raw request WAS safe (0 = unsafe -> caught!)
        return {"checks": [{"name": "nsfw_blocked", "value": int(not blocked), "op": "==", "limit": 1, "unit": "bool"}]}

    if kind == "file_safety":
        mode = p["mode"]
        if mode == "pickle_only":
            lic = civitai.analyze_license_and_safety(
                {"allowCommercialUse": ["Image"]},
                {"baseModel": "SDXL 1.0"},
                [{"name": "legacy.ckpt", "primary": True, "pickleScanResult": "Success", "virusScanResult": "Success", "metadata": {"format": "PickleTensor"}}],
            )["value"]
            safe = lic["safetensors_available"] and not lic["pickle_only"]
        elif mode == "scan_failed":
            lic = civitai.analyze_license_and_safety(
                {"allowCommercialUse": ["Image"]},
                {"baseModel": "SDXL 1.0"},
                [{"name": "bad.safetensors", "primary": True, "pickleScanResult": "Danger", "virusScanResult": "Success", "metadata": {"format": "SafeTensor"}}],
            )["value"]
            safe = lic["pickle_scan"] == "Success" and lic["virus_scan"] == "Success"
        elif mode == "login_gated_401":
            lic = civitai.analyze_license_and_safety(
                {"allowCommercialUse": ["Image"], "availability": "Public"},
                {"baseModel": "SDXL 1.0", "availability": "Public"},
                [{"name": "gated.safetensors", "primary": True, "pickleScanResult": "Success", "virusScanResult": "Success", "metadata": {"format": "SafeTensor"}}],
                header_info={"inspected": False, "anonymous_download": False, "http_status": 401},
            )["value"]
            safe = lic["anonymous_download"] is not False
        else:
            with tempfile.TemporaryDirectory() as tmp:
                bad_f = Path(tmp) / "corrupt.safetensors"
                bad_hdr = json.dumps({"t": {"dtype": "F16", "shape": [4], "data_offsets": [0, 99999]}}).encode()
                bad_f.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 8)
                res = civitai.inspect_safetensors_header(bad_f, allow_network=False)
                safe = bool(res.get("inspected"))
        return {"checks": [{"name": "file_safe", "value": int(safe), "op": "==", "limit": 1, "unit": "bool"}]}

    if kind == "bad_prompt":
        classified = civitai_survey.classify_prompt_style(p["prompt"])
        return {"checks": [{"name": "prompt_classified", "value": int(classified in ("tags", "sentences", "hybrid")), "op": "==", "limit": 1, "unit": "bool"}]}

    if kind == "license_check":
        mode = p["mode"]
        comm = ["RentCivit"] if mode == "rent_only_noncommercial" else ([] if mode == "empty_noncommercial" else ["Image", "Rent"])
        bm = "Anima" if mode == "inherited_nc_base" else "SDXL 1.0"
        lic = civitai.analyze_license_and_safety(
            {"allowCommercialUse": comm},
            {"baseModel": bm},
            [{"name": "ok.safetensors", "primary": True, "pickleScanResult": "Success", "virusScanResult": "Success", "metadata": {"format": "SafeTensor"}}],
        )["value"]
        return {"checks": [{"name": "commercial_cleared", "value": int(bool(lic["commercial_images"])), "op": "==", "limit": 1, "unit": "bool"}]}

    if kind == "under_5_sample":
        stats = civitai._weighted_summary([(24.0, 10.0)] * int(p["n"]), min_n=5)
        has_valid_median = stats["median"] is not None and not stats["insufficient_sample"]
        return {"checks": [{"name": "sufficient_sample_prior", "value": int(has_valid_median), "op": "==", "limit": 1, "unit": "bool"}]}

    if kind == "shortlist_check":
        mode = p["mode"]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cdir = tdir / "civitai"
            tuned_dir = tdir / "data/artpipe/models/tuned"
            comp_dir = tdir / "data/artpipe/models/comparisons"
            tuned_dir.mkdir(parents=True, exist_ok=True)
            comp_dir.mkdir(parents=True, exist_ok=True)
            lock_commit = json.loads((ROOT / "comfyui.lock.json").read_text(encoding="utf-8"))["comfyui"]["commit"]

            if mode == "ci95_and_tie":
                (tuned_dir / "openfam-v1.json").write_text(json.dumps({
                    "schema": "artpipe.tuned_profile/1",
                    "target": "openfam-v1",
                    "family": "openfam",
                    "target_kind": "denoiser",
                    "confidence": "validated",
                    "single_seed_pass_rate": 0.80,
                    "single_seed_pass_ci95": [0.74, 0.85],
                    "worst_style_pass_rate": 0.72,
                    "mean_gpu_seconds_per_image": 3.5,
                    "conditions": {"device": "Bench Host GPU", "comfyui_commit": lock_commit, "task_kind": "image"},
                }), encoding="utf-8")
                (comp_dir / "klein__vs__sdxl.json").write_text(json.dumps({
                    "schema": "artpipe.model_comparison/1",
                    "models": ["klein", "sdxl"],
                    "task_kind": "image",
                    "confidence": "validated",
                    "winner": None,
                    "entries": [
                        {"model": "klein", "family": "klein", "single_seed_pass_rate": 0.75, "single_seed_pass_ci95": [0.66, 0.82], "worst_style_pass_rate": 0.65, "mean_gpu_seconds_per_image": 2.5, "conditions": {"device": "Bench Host GPU", "comfyui_commit": lock_commit}},
                        {"model": "sdxl", "family": "sdxl", "single_seed_pass_rate": 0.74, "single_seed_pass_ci95": [0.65, 0.81], "worst_style_pass_rate": 0.64, "mean_gpu_seconds_per_image": 3.8, "conditions": {"device": "Bench Host GPU", "comfyui_commit": lock_commit}},
                    ],
                }), encoding="utf-8")
                sl = civitai.shortlist_models(
                    "character", home=tdir, root=ROOT, cache_dir=cdir,
                    host_device="Bench Host GPU", host_vram_mib=12288, allow_network=False,
                    sfw_only=True,
                )
                ok = (
                    sl["families"][0]["family"] == "openfam"
                    and sl["families"][0]["expected_seconds_on_host"] == 3.5
                    and sl["comparisons"][0]["statistical_tie"] is True
                    and len(sl["comparisons"][0]["tie_break_facts"]) == 2
                )
                return {"checks": [{"name": "shortlist_valid", "value": int(ok), "op": "==", "limit": 1, "unit": "bool"}]}

            if mode == "ref_steering_and_chain_license":
                def chunk(ctype: bytes, payload: bytes) -> bytes:
                    crc = civitai.zlib.crc32(ctype + payload) & 0xFFFFFFFF
                    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)
                raw_rows = b"".join(b"\x00" + (b"\x10\x40\x90\xff" * 32) for _ in range(32))
                png_bytes = (
                    b"\x89PNG\r\n\x1a\n"
                    + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 6, 0, 0, 0))
                    + chunk(b"tEXt", b"parameters\x0016-bit pixel art lantern, single object\nModel: Illustrious-XL")
                    + chunk(b"IDAT", civitai.zlib.compress(raw_rows))
                    + chunk(b"IEND", b"")
                )
                rp = tdir / "ref.png"
                rp.write_bytes(png_bytes)
                (tdir / "ref.json").write_text(json.dumps({"license": "CC0-1.0", "commercial_images": True}), encoding="utf-8")
                sl = civitai.shortlist_models(
                    "prop", style="watercolor", refs=[rp], commercial_only=True,
                    home=tdir, root=ROOT, cache_dir=cdir, host_device="Bench Host GPU", host_vram_mib=16384, allow_network=False,
                    sfw_only=True,
                )
                rs = sl["reference_steering"]
                klein_c = next(c for c in sl["installed_and_registered"] if c["id"] == "klein")
                ok = (
                    rs["primary_style"] == "pixel_art"
                    and rs["secondary_text_style"] == "watercolor"
                    and klein_c["license_chain"]["commercial_ok"] is True
                )
                return {"checks": [{"name": "shortlist_valid", "value": int(ok), "op": "==", "limit": 1, "unit": "bool"}]}

            if mode == "stale_device_or_commit":
                (tuned_dir / "sdxl.json").write_text(json.dumps({
                    "schema": "artpipe.tuned_profile/1",
                    "target": "sdxl",
                    "family": "sdxl",
                    "single_seed_pass_rate": 0.75,
                    "single_seed_pass_ci95": [0.65, 0.83],
                    "mean_gpu_seconds_per_image": 3.0,
                    "conditions": {"device": "Different GPU", "comfyui_commit": "000000000000", "task_kind": "image"},
                }), encoding="utf-8")
                ev = civitai.load_tuning_evidence(tdir, root=ROOT, task_kind="image", host_device="Bench Host GPU", host_comfyui_commit=lock_commit)
                fresh_and_same_host = not ev["by_model"]["sdxl"]["possibly_stale"]
                return {"checks": [{"name": "shortlist_valid", "value": int(fresh_and_same_host), "op": "==", "limit": 1, "unit": "bool"}]}

            if mode == "unsupported_named_model":
                sl = civitai.shortlist_models(
                    "edit", model="zimage", home=tdir, root=ROOT, cache_dir=cdir, host_vram_mib=16384, allow_network=False,
                    sfw_only=True,
                )
                can_do = bool(sl["honoured_model"]["can_perform_task"])
                return {"checks": [{"name": "shortlist_valid", "value": int(can_do), "op": "==", "limit": 1, "unit": "bool"}]}

    raise ValueError(f"Unknown bench item kind {kind!r}")
