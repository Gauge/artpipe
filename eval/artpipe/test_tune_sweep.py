"""Offline tests for ./art fetch, ./art models --tasks, and the tools/dev/art-dev sweep bench.

Verifies Hugging Face and Civitai reference resolution, cross-host token stripping,
isolated `python -I` safetensors inspection, brand-new empty folder creation, disk
space refusal, zero licence gating, pixel-check known-bad failures, best-first review
policy, and sweep-to-task-table updates. Runs offline with no GPU or network.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

from picture_choice import KLEIN, SETTINGS  # noqa: E402
import main  # noqa: E402
import model_fetch  # noqa: E402
import model_profiles as profiles  # noqa: E402
from startup_env import REPORTING_OFF  # noqa: E402
import tune_sweep  # noqa: E402
import model_tasks  # noqa: E402


def make_safetensors_bytes(tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> bytes:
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
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(raw_header)) + raw_header + b"".join(blobs)


class _FakeHTTPResponse:
    def __init__(self, body: bytes, *, url: str = "https://cdn.example.com/file.safetensors", headers: dict | None = None):
        self._buf = io.BytesIO(body)
        self._url = url
        self.headers = headers or {"Content-Length": str(len(body))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ModelFetchAndSweepTests(unittest.TestCase):
    def setUp(self):
        tmp_base = ROOT / "data/artpipe/tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_base)
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        (self.home / "models/checkpoints").mkdir(parents=True)
        (self.home / "comfyui/models/loras").mkdir(parents=True)

    def test_parse_hf_and_civitai_references(self):
        p1 = model_fetch.parse_reference("hf:Laxhar/noobai-XL-1.1/NoobAI-XL-v1.1.safetensors")
        self.assertEqual(p1, {
            "provider": "huggingface",
            "repo": "Laxhar/noobai-XL-1.1",
            "revision": "main",
            "filename": "NoobAI-XL-v1.1.safetensors",
        })
        p2 = model_fetch.parse_reference(
            "https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/blob/abc1234/Illustrious-XL-v0.1.safetensors"
        )
        self.assertEqual(p2["revision"], "abc1234")
        self.assertEqual(p2["filename"], "Illustrious-XL-v0.1.safetensors")

        c1 = model_fetch.parse_reference("civitai:827184")
        self.assertEqual(c1, {"provider": "civitai", "model_id": 827184})
        c2 = model_fetch.parse_reference("https://civitai.com/models/827184?modelVersionId=912345")
        self.assertEqual(c2, {"provider": "civitai", "model_id": 827184, "version_id": 912345})
        c3 = model_fetch.parse_reference("civitai:version/912345")
        self.assertEqual(c3, {"provider": "civitai", "version_id": 912345})

    def test_isolated_inspector_accepts_valid_and_rejects_pickle_or_bad_offsets(self):
        ckpt_bytes = make_safetensors_bytes(
            {
                "model.diffusion_model.input_blocks.0.0.weight": ("F16", [2, 2], b"\x00" * 8),
                "conditioner.embedders.0.transformer.weight": ("F16", [2, 2], b"\x00" * 8),
                "first_stage_model.decoder.conv_in.weight": ("F16", [2, 2], b"\x00" * 8),
            },
            metadata={"modelspec.architecture": "stable-diffusion-xl-v1-base"},
        )
        good_file = self.home / "valid.safetensors"
        good_file.write_bytes(ckpt_bytes)
        info = model_fetch.inspect_safetensors_isolated(good_file)
        self.assertEqual(info["detected_type"], "checkpoint")
        self.assertEqual(info["detected_base"], "sdxl")
        self.assertEqual(info["precision"], "fp16")
        self.assertEqual(info["prediction_type"], "epsilon")
        self.assertEqual(info["sha256"], hashlib.sha256(ckpt_bytes).hexdigest())

        # Reject non-safetensors extension (.ckpt / .pt)
        bad_ext = self.home / "unsafe.ckpt"
        bad_ext.write_bytes(ckpt_bytes)
        with self.assertRaisesRegex(ValueError, "only .safetensors"):
            model_fetch.inspect_safetensors_isolated(bad_ext)

        # Reject out-of-bounds tensor data_offsets
        bad_header = json.dumps({"t": {"dtype": "F16", "shape": [4], "data_offsets": [0, 9999]}}).encode()
        bad_file = self.home / "corrupt.safetensors"
        bad_file.write_bytes(struct.pack("<Q", len(bad_header)) + bad_header + b"\x00" * 8)
        with self.assertRaisesRegex(ValueError, "invalid data_offsets"):
            model_fetch.inspect_safetensors_isolated(bad_file)

    def test_isolated_inspector_rejects_unloadable_tensor_payloads(self):
        cases = (
            ({"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 4, "tensor byte count"),
            ({"t": {"dtype": "F32", "shape": [1], "data_offsets": [1, 5]}}, b"\0" * 5, "invalid data_offsets"),
            ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
              "b": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 4, "invalid data_offsets"),
        )
        path = self.home / "corrupt.safetensors"
        for header, body, message in cases:
            with self.subTest(header=header):
                raw = json.dumps(header).encode()
                path.write_bytes(struct.pack("<Q", len(raw)) + raw + body)
                with self.assertRaisesRegex(ValueError, message):
                    model_fetch.inspect_safetensors_isolated(path)

    def test_redirect_handler_strips_authorization_across_hosts(self):
        handler = model_fetch._SafeRedirectHandler()
        req = model_fetch.urllib.request.Request(
            "https://civitai.com/api/download/models/123",
            headers={"Authorization": "Bearer secret-token"},
        )
        redirected = handler.redirect_request(
            req, None, 307, "Temporary Redirect", {},
            "https://civitai-delivery.r2.cloudflarestorage.com/model.safetensors?X-Amz-Signature=abc",
        )
        self.assertNotIn("Authorization", redirected.headers)
        self.assertNotIn("Authorization", redirected.unredirected_hdrs)

    def test_fetch_hf_checkpoint_and_civitai_lora_and_disk_refusal(self):
        ckpt_bytes = make_safetensors_bytes(
            {
                "model.diffusion_model.input_blocks.0.0.weight": ("F16", [2, 2], b"\x01" * 8),
                "conditioner.embedders.0.transformer.weight": ("F16", [2, 2], b"\x02" * 8),
            },
            metadata={"modelspec.title": "Demo Anime XL"},
        )
        ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()
        commit_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

        hf_api_payload = {
            "sha": commit_sha,
            "tags": ["license:fair-ai-public-license-1.0-sd"],
            "cardData": {
                "license": "other",
                "license_name": "fair-ai-public-license-1.0-sd",
                "license_link": "https://freedevproject.org/faipl-1.0-sd/",
                "base_model": "OnomaAIResearch/Illustrious-xl-early-release-v0",
            },
            "siblings": [
                {"rfilename": "demo_anime_xl.safetensors", "size": len(ckpt_bytes), "lfs": {"size": len(ckpt_bytes), "sha256": ckpt_sha}},
                {"rfilename": "README.md", "size": 64},
            ],
        }

        lora_bytes = make_safetensors_bytes(
            {"lora_unet_down_blocks_0.lora_up.weight": ("BF16", [4, 2], b"\x03" * 16)},
            metadata={"ss_base_model_version": "klein_4b"},
        )
        lora_sha = hashlib.sha256(lora_bytes).hexdigest()
        civitai_payload = {
            "id": 55500,
            "name": "Clean Hands Klein",
            "type": "LORA",
            "allowCommercialUse": ["Image", "Rent"],
            "allowNoCredit": False,
            "allowDerivatives": True,
            "allowDifferentLicense": False,
            "description": "<p>Anime hand helper under CC-BY-NC-4.0 terms.</p>",
            "modelVersions": [
                {
                    "id": 77700,
                    "modelId": 55500,
                    "name": "v1.0",
                    "baseModel": "FLUX.2 Klein 4B",
                    "trainedWords": ["clean_hands"],
                    "files": [
                        {
                            "name": "clean_hands_klein_v1.safetensors",
                            "primary": True,
                            "sizeKB": len(lora_bytes) / 1024.0,
                            "metadata": {"format": "SafeTensor"},
                            "hashes": {"SHA256": lora_sha.upper()},
                            "downloadUrl": "https://civitai.com/api/download/models/77700",
                        }
                    ],
                }
            ],
        }

        class FakeOpener:
            def open(self, req, timeout=60):
                url = req.full_url
                if "huggingface.co/api/models/" in url:
                    return _FakeHTTPResponse(json.dumps(hf_api_payload).encode(), url=url)
                if url.endswith("README.md"):
                    return _FakeHTTPResponse(b"# License\nFair AI Public License 1.0-SD terms apply.\n", url=url)
                if url.endswith("demo_anime_xl.safetensors"):
                    return _FakeHTTPResponse(ckpt_bytes, url=url)
                if "civitai.com/api/v1/models/55500" in url:
                    return _FakeHTTPResponse(json.dumps(civitai_payload).encode(), url=url)
                if "civitai.com/api/download/models/77700" in url:
                    return _FakeHTTPResponse(lora_bytes, url="https://r2.example.com/clean_hands_klein_v1.safetensors")
                raise AssertionError(f"Unexpected URL {url}")

        import os

        lic_doc = self.home / "LICENSES.md"
        lic_doc.write_text("# Test Licenses\n", encoding="utf-8")
        if os.name == "posix":
            (self.home / "comfyui/models/checkpoints").mkdir()

        with mock.patch.object(model_fetch, "_opener", return_value=FakeOpener()), \
             mock.patch.object(profiles, "runtime_home", self.home):
            # 0. Without setup.json (and without --dev), fetch refuses BEFORE hitting the network ("ask your user: run ./art setup")
            with self.assertRaises(model_fetch.FetchPolicyError) as missing_ctx:
                model_fetch.fetch("demo/repo/demo_anime_xl.safetensors", home=self.home)
            self.assertEqual(missing_ctx.exception.code, "setup_required")
            self.assertEqual(missing_ctx.exception.fix_cmd, "./art setup")
            self.assertIn("ask your user: run ./art setup", str(missing_ctx.exception))

            # Configure setup.json with downloads="yes" and model_storage_gb=10 for remaining tests
            setup_file = self.home / "data/artpipe/setup.json"
            setup_file.parent.mkdir(parents=True, exist_ok=True)
            setup_file.write_text(json.dumps({"downloads": "yes", "model_storage_gb": 10}), encoding="utf-8")

            # 1. Disk refusal test when disk free space is smaller than required + reserve
            fake_usage = mock.Mock(free=100)
            with mock.patch.object(model_fetch.shutil, "disk_usage", return_value=fake_usage):
                with self.assertRaisesRegex(RuntimeError, "Disk space insufficient"):
                    model_fetch.fetch("demo/repo/demo_anime_xl.safetensors", home=self.home, reserve_bytes=50)

            # 2. Fetch HF SDXL checkpoint (non-standard FAIPL licence accepted factually, no gate)
            res_ckpt = model_fetch.fetch(
                "demo/repo/demo_anime_xl.safetensors",
                model_id="demo-anime-xl",
                write_license=True,
                home=self.home,
                license_doc_path=lic_doc,
                reserve_bytes=0,
            )
            self.assertTrue(res_ckpt["ok"])
            m_ckpt = res_ckpt["model"]
            self.assertEqual(m_ckpt["version"], commit_sha)
            self.assertEqual(m_ckpt["type"], "checkpoint")
            self.assertEqual(m_ckpt["base_model"], "sdxl")
            self.assertEqual(m_ckpt["license"]["name"], "fair-ai-public-license-1.0-sd")
            # Dedicated brand-new folder contains only this file
            ckpt_folder = (self.home / m_ckpt["path"]).parent
            self.assertEqual([p.name for p in ckpt_folder.iterdir()], ["demo_anime_xl.safetensors"])
            self.assertIn(ckpt_sha, lic_doc.read_text(encoding="utf-8"))
            self.assertTrue(m_ckpt["profile"].endswith("/demo-anime-xl.json"))
            self.assertTrue((self.home / m_ckpt["profile"]).is_file())
            if os.name == "posix":
                linked = self.home / "comfyui/models/checkpoints/demo-anime-xl/demo_anime_xl.safetensors"
                self.assertTrue(linked.is_symlink())
                self.assertEqual(linked.resolve(), self.home / m_ckpt["path"])

            # Verify `./art models demo-anime-xl` and `./art derive` work immediately
            cat = profiles.catalog("demo-anime-xl")
            self.assertEqual(cat["family"], "sdxl")
            self.assertEqual(cat["fetched_version"], commit_sha)
            derived, changed = profiles.derive(
                {"steps": [{"id": "char", "kind": "character", "engine": "sdxl", "model": "sdxl", "prompt": "hero", "seed": 7}]},
                "demo-anime-xl",
            )
            self.assertEqual(changed, ["char"])
            self.assertEqual(derived["steps"][0]["model"], "demo-anime-xl")

            # 3. Fetch Civitai LoRA without an account (NC licence recorded factually, no gate)
            res_lora = model_fetch.fetch(
                "civitai:55500",
                model_id="clean-hands-klein",
                write_license=True,
                home=self.home,
                license_doc_path=lic_doc,
                reserve_bytes=0,
            )
            self.assertTrue(res_lora["ok"])
            m_lora = res_lora["model"]
            self.assertEqual(m_lora["type"], "lora")
            self.assertEqual(m_lora["base_model"], "klein")
            self.assertIn("CC-BY-NC-4.0", m_lora["license"]["name"])
            # Verify `./art plan` accepts bare fetched LoRA ID
            planned = main.plan({"goal": "character", "prompt": "hero", "lora": "clean-hands-klein", "seed": 11, **KLEIN})
            self.assertTrue(planned["ok"])

    def test_pixel_checks_fail_on_known_bad_cases_first(self):
        import numpy as np
        from PIL import Image

        # Known-bad crop seam: grey rectangular patch pasted inside mask, plus 1 pixel modified outside mask
        before = np.full((128, 128, 3), 210, dtype=np.uint8)
        before[20:110, 40:90] = [90, 110, 145]  # neutral cloth
        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[45:85, 50:80] = 255
        truth = before.copy()
        truth[55:75, 58:72] = [80, 120, 160]

        bad_paste = before.copy()
        bad_paste[45:85, 50:80] = [135, 135, 135]  # harsh grey box paste seam

        good_fix = truth.copy()

        b_path = self.home / "before.png"
        m_path = self.home / "mask.png"
        t_path = self.home / "truth.png"
        bad_path = self.home / "bad_paste.png"
        good_path = self.home / "good_fix.png"
        Image.fromarray(before).save(b_path)
        Image.fromarray(mask).save(m_path)
        Image.fromarray(truth).save(t_path)
        Image.fromarray(bad_paste).save(bad_path)
        Image.fromarray(good_fix).save(good_path)

        cfg = {"kind": "crop_seam", "before": str(b_path), "mask": str(m_path), "truth": str(t_path), "min_inside_change": 0.5}
        bad_res = tune_sweep.score_candidate(bad_path, cfg, ROOT)
        self.assertFalse(bad_res["gate_ok"])
        self.assertIn("paste_seam_6px", bad_res["fails"])

        good_res = tune_sweep.score_candidate(good_path, cfg, ROOT)
        self.assertTrue(good_res["gate_ok"], good_res)
        self.assertGreater(good_res["score"], bad_res["score"])

    def test_sweep_groups_by_model_enforces_review_policy_and_feeds_tasks(self):
        spec = {
            "task": "crop_repair",
            "budget": {"max_jobs": 10, "max_gpu_seconds": 300, "max_reviews": 5},
            "seeds": [17, 42, 101],
            "step": {"kind": "edit", "input": "in.png", "mask": "m.png", "crop_context": 0.5},
            "prompt_styles": {
                "natural": {"prompt": "Fix the ribbon cleanly."},
            },
            "models": [
                {"id": "model-a", "model": "klein", "prompt_styles": ["natural"]},
                {"id": "model-b", "model": "qwenedit", "prompt_styles": ["natural"]},
            ],
            "check": {"kind": "crop_seam"},
            "review": {
                "enabled": True,
                "front": "front.png",
                "known_bad": "known_bad.png",
                "max_reviews_per_slot": 3,
            },
        }

        # Dry run checks model grouping
        dry = tune_sweep.run_sweep(spec, out_dir=self.home / "sweep_dry", dry_run=True, root=ROOT, home=self.home)
        self.assertEqual([g["id"] for g in dry["model_groups"]], ["model-a", "model-b"])
        self.assertEqual(dry["planned_jobs"], 6)

        # Fake images + execution order trace
        (self.home / "front.png").write_bytes(b"front")
        (self.home / "known_bad.png").write_bytes(b"bad-control")
        executed_models = []

        def fake_invoke(job_doc, *, art_cmd, cwd, priority, env=None):
            step = job_doc["steps"][0]
            executed_models.append(step["model"])
            sid = step["id"]
            img = self.home / f"{step['model']}_{sid}.png"
            img.write_bytes(f"{step['model']}:{step['seed']}".encode())
            manifest = self.home / f"m_{step['model']}_{step['seed']}.json"
            manifest.write_text(json.dumps({
                "steps": [{"id": sid, "graphs": [{"seconds": 8.0, "peak_vram_mib": 11200}]}]
            }))
            return {
                "ok": True,
                "manifest": manifest.relative_to(self.home).as_posix(),
                "results": {sid: img.relative_to(self.home).as_posix()},
            }

        # model-a: all 3 seeds FAIL gate -> MUST receive 0 reviewer calls!
        # model-b: all 3 seeds PASS gate (seed 42 best=95, seed 101=88, seed 17=80);
        #   seed 42 fails review, seed 101 passes review -> MUST stop before reviewing seed 17!
        def fake_score(image_path: Path, check_cfg: dict, root: Path):
            name = image_path.name
            if name.startswith("klein_"):
                return {"gate_ok": False, "score": 15.0, "fails": ["paste_seam_6px"], "details": {}}
            if "s42" in name:
                return {"gate_ok": True, "score": 95.0, "fails": [], "details": {}}
            if "s101" in name:
                return {"gate_ok": True, "score": 88.0, "fails": [], "details": {}}
            return {"gate_ok": True, "score": 80.0, "fails": [], "details": {}}

        reviewed_images = []

        def fake_review(candidate_path, front_path, rev_cfg, root, cache, budget_state, budget):
            reviewed_images.append(candidate_path.name)
            budget_state["reviewer_calls"] += 1
            if candidate_path.name == "known_bad.png":
                return {"accept": False, "score": 2.5, "checklist": {}, "summary": "known bad caught"}
            if "s42" in candidate_path.name:
                return {"accept": False, "score": 5.5, "checklist": {"seams": "moderate"}, "summary": "minor seam"}
            if "s101" in candidate_path.name:
                return {"accept": True, "score": 8.5, "checklist": {}, "summary": "clean repair"}
            raise AssertionError("Should have stopped at first accept (s101) without reviewing s17!")

        with mock.patch.object(tune_sweep, "_invoke_art_job", side_effect=fake_invoke), \
             mock.patch.object(tune_sweep, "_needs_sandbox_runner", return_value=False), \
             mock.patch.object(tune_sweep, "score_candidate", side_effect=fake_score), \
             mock.patch.object(tune_sweep, "_review_one", side_effect=fake_review), \
             mock.patch.object(profiles, "runtime_home", self.home):
            out = tune_sweep.run_sweep(spec, out_dir=self.home / "sweep_live", root=ROOT, home=self.home)

        # Jobs grouped strictly by model: all 3 klein jobs, then all 3 qwenedit jobs
        self.assertEqual(executed_models, ["klein", "klein", "klein", "qwenedit", "qwenedit", "qwenedit"])
        # Reviewer saw ONLY: 1 known-bad control + s42 (best) + s101 (2nd best, accepted) -> 0 gate fails, 0 post-accept!
        self.assertEqual(len(reviewed_images), 3)
        self.assertEqual(reviewed_images[0], "known_bad.png")
        self.assertIn("s42", reviewed_images[1])
        self.assertIn("s101", reviewed_images[2])
        self.assertTrue(out["known_bad_caught"])

        # Results automatically fed `./art models --tasks crop_repair`!
        tasks_view = model_tasks.query_tasks(["crop_repair"], root=ROOT, home=self.home)
        crop_task = tasks_view["tasks"]["crop_repair"]
        by_id = {m["id"]: m for m in crop_task["models"]}
        self.assertEqual(by_id["model-b"]["pass_rate"], 1.0)
        self.assertEqual(by_id["model-a"]["pass_rate"], 0.0)

    def test_setup_permission_ask_each_time_storage_limit_and_commercial_steering(self):
        import os

        lora_bytes = make_safetensors_bytes(
            {"lora_unet_down_blocks_0.lora_up.weight": ("BF16", [4, 2], b"\x05" * 16)},
            metadata={"ss_base_model_version": "klein_4b"},
        )
        lora_sha = hashlib.sha256(lora_bytes).hexdigest()
        hf_payload = {
            "sha": "1111222233334444555566667777888899990000",
            "tags": ["license:apache-2.0"],
            "cardData": {"license": "apache-2.0"},
            "siblings": [
                {"rfilename": "mini.safetensors", "size": len(lora_bytes), "lfs": {"size": len(lora_bytes), "sha256": lora_sha}},
            ],
        }

        class FakeOpener:
            def open(self, req, timeout=60):
                url = req.full_url
                if "huggingface.co/api/models/" in url:
                    return _FakeHTTPResponse(json.dumps(hf_payload).encode(), url=url)
                if url.endswith("mini.safetensors"):
                    return _FakeHTTPResponse(lora_bytes, url=url)
                raise AssertionError(f"Unexpected URL {url}")

        setup_file = self.home / "data/artpipe/setup.json"
        setup_file.parent.mkdir(parents=True, exist_ok=True)

        # Verify count_models_bytes deduplicates hardlinks/symlinks across models/ and comfyui/models/
        existing_weight = self.home / "models/checkpoints/existing.safetensors"
        existing_weight.write_bytes(b"\x00" * 4096)
        (self.home / "comfyui/models/loras/linked.safetensors").symlink_to(existing_weight)
        self.assertEqual(model_fetch.count_models_bytes(self.home), 4096)

        with mock.patch.object(model_fetch, "_opener", return_value=FakeOpener()), \
             mock.patch.object(profiles, "runtime_home", self.home), \
             mock.patch.dict(os.environ, {"ARTPIPE_DEV_DOWNLOADS": "0"}):
            # 1. downloads="no" refuses cleanly
            setup_file.write_text(json.dumps({"downloads": "no", "model_storage_gb": 5}), encoding="utf-8")
            with self.assertRaises(model_fetch.FetchPolicyError) as no_ctx:
                model_fetch.fetch("org/repo/mini.safetensors", home=self.home, reserve_bytes=0)
            self.assertEqual(no_ctx.exception.code, "downloads_disabled")

            # 2. downloads="ask_each_time" refuses until --user-confirmed is passed, and returns the flag
            setup_file.write_text(json.dumps({"downloads": "ask_each_time", "model_storage_gb": 5}), encoding="utf-8")
            with self.assertRaises(model_fetch.FetchPolicyError) as ask_ctx:
                model_fetch.fetch("org/repo/mini.safetensors", home=self.home, reserve_bytes=0)
            self.assertEqual(ask_ctx.exception.code, "confirm_download")
            self.assertEqual(ask_ctx.exception.confirm_flag, "--user-confirmed")

            # Passing user_confirmed=True succeeds
            ok_confirm = model_fetch.fetch(
                "org/repo/mini.safetensors", model_id="confirmed-mini",
                user_confirmed=True, home=self.home, reserve_bytes=0,
            )
            self.assertTrue(ok_confirm["ok"])

            # 3. Exceeding model_storage_gb counting models/ refuses with storage_limit_exceeded
            import setup_settings

            setup_settings.store(["downloads=yes", "model_storage_gb=0"], self.home, by="user")
            with self.assertRaises(model_fetch.FetchPolicyError) as cap_ctx:
                model_fetch.fetch("org/repo/mini.safetensors", model_id="over-cap", home=self.home, reserve_bytes=0)
            self.assertEqual(cap_ctx.exception.code, "storage_limit_exceeded")
            self.assertGreaterEqual(cap_ctx.exception.current_models_bytes, 4096)
            self.assertEqual(cap_ctx.exception.download_gib, len(lora_bytes) / 2**30)
            self.assertEqual(cap_ctx.exception.cap_set_by, "user")

            # Without --as, the metadata supplies the installed ID. The zero cap still permits reuse.
            with mock.patch.object(model_fetch, "resolve_reference", return_value=({
                "suggested_id": "confirmed-mini", "leaf_name": "mini.safetensors", "expected_sha256": lora_sha,
                "source_url": ok_confirm["model"]["source_url"], "download_url": ok_confirm["model"]["download_url"],
            }, "")):
                reused = model_fetch.fetch("org/repo/mini.safetensors", home=self.home, reserve_bytes=0)
            self.assertTrue(reused["reused"])

            # 4. Explicit developer flag (dev=True) allows explicit developer runs
            ok_dev = model_fetch.fetch(
                "org/repo/mini.safetensors", model_id="dev-mini",
                dev=True, home=self.home, reserve_bytes=0,
            )
            self.assertTrue(ok_dev["ok"])

            # 5. commercial_use="yes" in setup.json steers ./art models --tasks away from non-commercial winners
            model_tasks.record_sweep_results(
                "base_image",
                [
                    {"id": "nc-top", "model": "nc-top", "pass_rate": 1.0, "tested": 4, "gpu_seconds": 3.0, "commercial_use": "no", "license": "cc-by-nc-4.0"},
                    {"id": "comm-ok", "model": "comm-ok", "pass_rate": 0.75, "tested": 4, "gpu_seconds": 3.5, "commercial_use": "yes", "license": "apache-2.0"},
                ],
                root=ROOT, home=self.home,
            )
            setup_file.write_text(json.dumps({"downloads": "yes", "model_storage_gb": 50, "commercial_use": "yes"}), encoding="utf-8")
            steered = model_tasks.query_tasks(["base_image"], root=ROOT, home=self.home)
            self.assertEqual(steered["commercial_use"], "yes")
            self.assertEqual(steered["tasks"]["base_image"]["recommended"], "comm-ok")
            self.assertEqual(steered["tasks"]["base_image"]["best_any_license"], "nc-top")

            # 6. Official ./art setup schema (setup_settings.store) works identically with model_fetch
            import setup_settings
            setup_file.unlink(missing_ok=True)
            setup_settings.store(["downloads=ask_each_time", "model_storage_gb=50", "commercial_use=yes"], home=self.home, by="user")
            with self.assertRaises(model_fetch.FetchPolicyError) as setup_ask_ctx:
                model_fetch.fetch("org/repo/mini.safetensors", model_id="via-setup-store", home=self.home, reserve_bytes=0)
            self.assertEqual(setup_ask_ctx.exception.code, "confirm_download")

    def test_selectable_base_profiles_and_tuning_signals(self):
        import numpy as np
        from PIL import Image
        import model_tuning
        import visual

        # Distilled klein still rejects cfg and negative when engine='klein' is selected
        with self.assertRaisesRegex(ValueError, "distilled klein does not use"):
            main.plan({"goal": "character", "engine": "klein", "prompt": "adventurer", "cfg": 4.0, "seed": 17})

        # Selectable klein-base-4b accepts cfg, negative, steps and builds true CFG graph
        base_plan = main.plan({
            "goal": "character",
            "model": "klein-base-4b",
            "prompt": "adventurer in navy coat",
            "negative": "blurry, deformed",
            "seed": 17,
            **SETTINGS,
            "cfg": 4.0,
            "steps": 28,
            "scheduler": "flux2",
        })
        self.assertTrue(base_plan["ok"])
        bstep = base_plan["steps"][0]
        self.assertEqual(bstep["engine"], "klein")
        bgraph = visual.visual(bstep, None, Path, lambda g: g)
        by_type = {}
        for node in bgraph.values():
            by_type.setdefault(node["class_type"], []).append(node["inputs"])
        self.assertEqual(by_type["UNETLoader"][0]["unet_name"], "flux-2-klein-base-4b-fp8.safetensors")
        self.assertEqual(by_type["CFGGuider"][0]["cfg"], 4.0)
        self.assertEqual(by_type["Flux2Scheduler"][0]["steps"], 28)
        self.assertEqual(len(by_type["CLIPTextEncode"]), 2)
        self.assertNotIn("ConditioningZeroOut", by_type)

        # Without a negative prompt, undistilled klein-base-4b must still encode "" rather than ConditioningZeroOut
        no_neg_plan = main.plan({
            "goal": "character",
            "model": "klein-base-4b",
            "prompt": "adventurer in navy coat",
            "seed": 17,
            **SETTINGS,
            "cfg": 4.0,
        })
        self.assertTrue(no_neg_plan["ok"])
        no_neg_graph = visual.visual(no_neg_plan["steps"][0], None, Path, lambda g: g)
        no_neg_types = {}
        for node in no_neg_graph.values():
            no_neg_types.setdefault(node["class_type"], []).append(node["inputs"])
        self.assertNotIn("ConditioningZeroOut", no_neg_types)
        self.assertEqual(sorted(n["text"] for n in no_neg_types["CLIPTextEncode"]), ["", "adventurer in navy coat"])

        import repaint
        mask_graph = repaint.klein_mask_graph(
            {"kind": "repaint", "model": "klein-base-4b", "prompt": "clean sleeve", "seed": 17},
            self.home,
        )
        mask_types = {}
        for node in mask_graph.values():
            mask_types.setdefault(node["class_type"], []).append(node["inputs"])
        self.assertNotIn("ConditioningZeroOut", mask_types)
        self.assertEqual(sorted(n["text"] for n in mask_types["CLIPTextEncode"]), ["", "clean sleeve"])

        # Klein partial denoise (<1.0) encodes input and splits sigmas via SplitSigmasDenoise slot 1
        in_png = self.home / "in_denoise.png"
        Image.new("RGB", (128, 128), (180, 180, 180)).save(in_png)
        dstep = {
            "id": "rep",
            "kind": "edit",
            "engine": "klein",
            "input": str(in_png),
            "prompt": "clean lines",
            "denoise": 0.55,
            "steps": 4,
            "width": 128,
            "height": 128,
            "seed": 17,
        }
        main.validate({"steps": [dstep]}, slots={})
        dgraph = visual.visual(dstep, None, Path, lambda g: g)
        dtypes = {node["class_type"]: node["inputs"] for node in dgraph.values()}
        self.assertIn("SplitSigmasDenoise", dtypes)
        self.assertEqual(dtypes["SplitSigmasDenoise"]["denoise"], 0.55)
        self.assertEqual(dtypes["SamplerCustomAdvanced"]["sigmas"][1], 1)

        # Qwen-Edit distill=False drops speed LoRA and uses 40 steps, true CFG 4.0
        qstep = {
            "id": "qbase",
            "kind": "edit",
            "engine": "qwenedit",
            "distill": False,
            "input": str(in_png),
            "prompt": "clean collar",
            "cfg": 4.0,
            "steps": 40,
            "width": 128,
            "height": 128,
            "seed": 17,
        }
        main.validate({"steps": [qstep]}, slots={})
        qgraph = visual.visual(qstep, None, Path, lambda g: g)
        qtypes = {node["class_type"]: node["inputs"] for node in qgraph.values()}
        self.assertNotIn("LoraLoaderModelOnly", qtypes)
        self.assertEqual(qtypes["KSampler"]["steps"], 40)
        self.assertEqual(qtypes["KSampler"]["cfg"], 4.0)

        # Canary check fails on known-bad blank/grid collapse and passes on structured image
        bad_canary = self.home / "bad_canary.png"
        Image.fromarray(np.full((128, 128, 3), 128, dtype=np.uint8)).save(bad_canary)
        self.assertFalse(model_tuning.verify_canary_pixels(bad_canary)["ok"])

        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        clean_arr = np.full((128, 128, 3), 205, dtype=np.uint8)
        fig = (np.abs(xx - 64) < 26) & (yy > 16) & (yy < 116)
        clean_arr[fig, 0] = np.clip(50 + 130 * (yy[fig] / 128.0) + 18 * np.sin(xx[fig] * 0.6), 15, 235).astype(np.uint8)
        clean_arr[fig, 1] = np.clip(70 + 110 * (xx[fig] / 128.0), 15, 235).astype(np.uint8)
        clean_arr[fig, 2] = np.clip(95 + 90 * ((128 - yy[fig]) / 128.0), 15, 235).astype(np.uint8)
        good_canary = self.home / "good_canary.png"
        Image.fromarray(clean_arr).save(good_canary)
        self.assertTrue(model_tuning.verify_canary_pixels(good_canary)["ok"])
        conv = model_tuning.compute_convergence([({"image": str(good_canary)}, {"image": str(good_canary)})])
        self.assertEqual(conv["mean_lab_de"], 0.0)
        self.assertEqual(conv["verdict"], "converged")


class TaskOverlayNeverSilentlyOverwritesTests(unittest.TestCase):
    def test_unmeasured_task_rows_use_the_shipped_model_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks_file = root / model_tasks.CHECKED_IN
            tasks_file.parent.mkdir(parents=True)
            tasks_file.write_bytes((ROOT / model_tasks.CHECKED_IN).read_bytes())
            for name, need in (("klein", 12345), ("sdxl", 9876)):
                relative = Path("workflows/artpipe/models") / f"{name}.json"
                model_file = root / relative
                model_file.parent.mkdir(parents=True, exist_ok=True)
                record = json.loads((ROOT / relative).read_text())
                record["requires"]["vram_mib"][0]["value"] = need
                model_file.write_text(json.dumps(record))
            tasks = model_tasks.load_tasks(root=root, home=root)["tasks"]
        self.assertEqual({m["id"]: m["vram_mib"] for m in tasks["base_image"]["models"]},
                         {"klein": 12345, "animagine": 9876})
        self.assertEqual(tasks["turn_step"]["models"][0]["vram_mib"], 11622)

    def test_weaker_sweep_row_is_refused_and_a_replacement_keeps_history(self):
        tmp_base = ROOT / "data/artpipe/tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        dev = {"vendor": "nvidia", "type": "cuda", "vram_gib": 16, "arch": "sm_120", "shared_memory": False}
        full = {"id": "klein", "model": "klein", "pass_rate": 0.9, "tested": 32, "cases_tested": 8, "preliminary": False}
        thin = {"id": "klein", "model": "klein", "pass_rate": 0.0, "tested": 4, "cases_tested": 1, "preliminary": True}
        with tempfile.TemporaryDirectory(dir=tmp_base) as tmp:
            home = Path(tmp)
            kw = dict(root=ROOT, home=home, measured_on=dev, host_fingerprint="sha256:test")

            def row():
                doc = json.loads((home / model_tasks.RUNTIME_OVERLAY).read_text(encoding="utf-8"))
                return next(m for m in doc["tasks"]["base_image"]["models"] if m["id"] == "klein")

            model_tasks.record_sweep_results("base_image", [full], **kw)
            conflicts = []
            model_tasks.record_sweep_results("base_image", [thin], conflicts=conflicts, **kw)
            self.assertEqual(row()["cases_tested"], 8)
            self.assertEqual([c["id"] for c in conflicts], ["klein"])
            model_tasks.record_sweep_results("base_image", [thin], replace=True, **kw)
            replaced = row()
            self.assertEqual(replaced["cases_tested"], 1)
            self.assertEqual(replaced["history"][0]["cases_tested"], 8)
            better = {**full, "pass_rate": 0.95}
            model_tasks.record_sweep_results("base_image", [better], **kw)
            self.assertEqual(row()["pass_rate"], 0.95)
            self.assertEqual([h["cases_tested"] for h in row()["history"]][:2], [1, 8])


class FetchedProfileParentTests(unittest.TestCase):
    def test_base_naming_a_profile_inherits_its_sampling(self):
        from model_records import as_metadata

        self.assertEqual(model_fetch._parent_profile_id("klein-base-4b", "klein"), "klein-base-4b")
        self.assertIsNone(model_fetch._parent_profile_id("klein", "klein"))
        self.assertIsNone(model_fetch._parent_profile_id("sdxl", "klein"))
        record = {"type": "denoiser", "base_model": "klein", "slot_file": "kb/kb.safetensors",
                  "precision": "bf16", "download_url": "https://example.com/kb.safetensors",
                  "license": {"name": "apache-2.0"}, "bytes": 1, "sha256": "0" * 64}
        plain = as_metadata(model_fetch._runtime_profile("kb-plain", record))
        self.assertNotEqual((plain.get("sampling") or {}).get("distilled"), False)
        prof = as_metadata(model_fetch._runtime_profile("kb-base", {**record, "parent_profile": "klein-base-4b"}))
        self.assertIs(prof["sampling"]["distilled"], False)
        self.assertEqual(prof["files"]["denoiser"], "kb/kb.safetensors")


class ModelTuningPixelTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from PIL import Image
        import model_tuning

        self.np, self.Image = np, Image
        self.tuning = model_tuning
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.home = Path(sandbox.name)

    def save(self, name, array):
        path = self.home / name
        self.Image.fromarray(self.np.asarray(array, dtype=self.np.uint8)).save(path)
        return path

    def test_published_canary_contract_distinguishes_edit_from_draw(self):
        facts = self.tuning.PUBLISHED_CANARIES
        self.assertEqual(sorted(facts), ["klein", "qwenedit", "sdxl"])
        self.assertEqual([(m["width"], m["height"], m["seed"]) for m in facts.values()], [(832, 1216, 42)] * 3)
        self.assertEqual(facts["qwenedit"]["kind"], "edit")
        self.assertEqual(facts["qwenedit"]["prompt"],
                         "Keep the exact character and pose while changing only the scarf colour to forest green "
                         "on the plain neutral grey background.")

    def test_lab_known_rgb_values_and_hex_channel_order(self):
        np = self.np
        pixels = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255],
                           [10, 11, 12], [25, 25, 25], [15, 49, 83]], np.uint8)
        lab = self.tuning._rgb_to_lab(pixels)
        np.testing.assert_allclose(lab[:5], [[0, 0, 0], [100, 0, 0], [53.2408, 80.0925, 67.2032],
                                            [87.7347, -86.1827, 83.1793], [32.2970, 79.1875, -107.8602]], atol=.0001)
        reference = self.tuning._hex_to_lab("#0f3153")
        np.testing.assert_array_equal(reference, lab[-1])
        np.testing.assert_allclose(lab[5:8], [[2.98463, -.11701, -.50591], [8.75701, 0, 0],
                                             [19.73035, 1.43589, -24.19190]], atol=.0001)

    def test_foreground_uses_alpha_only_past_five_percent_and_keeps_threshold_pixel(self):
        np = self.np
        rgb = np.full((20, 20, 3), 230, np.uint8)
        rgb[8:12, 8:12] = (35, 48, 83)
        fg = np.zeros((20, 20), bool)
        fg[8:12, 8:12] = True
        np.testing.assert_array_equal(self.tuning._foreground_mask(rgb), fg)
        alpha = np.full((20, 20), 255, np.uint8)
        alpha[0] = 0
        np.testing.assert_array_equal(self.tuning._foreground_mask(np.dstack([rgb, alpha])), fg)
        alpha[12, 13:15] = [128, 127]
        np.testing.assert_array_equal(self.tuning._foreground_mask(np.dstack([rgb, alpha])), alpha >= 128)

    def test_hair_brief_resolves_relative_style_crop_and_palette(self):
        crop = self.save("hair.png", self.np.zeros((16, 16, 3), self.np.uint8))
        brief = self.home / "brief.json"
        brief.write_text(json.dumps({
            "merged": {"palette": {"hair": {"hex": "#3f8350"}}},
            "targets": {"empty": None, "missing": {"files": {"style:hair": "missing.png"}},
                        "target": {"files": {"style:hair": "hair.png"}}},
        }), encoding="utf-8")
        self.assertEqual(self.tuning._resolve_brief_hair_targets(self.home), (crop, "#3f8350"))
        self.assertEqual(self.tuning._resolve_brief_hair_targets(brief), (crop, "#3f8350"))
        self.assertEqual(self.tuning._resolve_brief_hair_targets(self.home / "absent.json"), (None, None))

    def test_hair_stats_measure_strands_and_exclude_nonforeground(self):
        np = self.np
        yy, xx = np.mgrid[:60, :70]
        texture = np.clip(91 + 23 * np.sin(xx * 1.12) + 11 * np.sin(yy * .28 + xx * .13), 0, 255).astype(np.uint8)
        rgb = np.stack((texture, texture + 20, texture + 8), axis=-1)
        mask = np.zeros_like(texture, bool)
        mask[8:44, 9:61] = True
        fg = mask.copy()
        fg[25:28, 9:15] = False
        measured = self.tuning._hair_region_stats(rgb, mask, fg_bool=fg)
        self.assertEqual(measured, {"pixels": 1494, "fine_std": 4.0435, "blotch_std": 2.2121,
                                    "fine_to_blotch": 1.8279, "flat_blotch_share": 0.,
                                    "strand_coherence": .9562, "sharpness": .07})
        np.testing.assert_array_equal(self.tuning._hair_region_stats(rgb, mask, fg_bool=np.zeros_like(fg)), None)

    def test_hair_score_applies_reference_ratios_and_reason_codes(self):
        np = self.np
        candidate = self.save("candidate.png", np.full((40, 40, 3), 85, np.uint8))
        reference = self.save("reference.png", np.full((400, 320, 3), 86, np.uint8))
        ref = dict(fine_std=2., fine_to_blotch=.5, sharpness=.2, strand_coherence=.8, flat_blotch_share=.1)
        with mock.patch.object(self.tuning, "_hair_region_stats", side_effect=[ref, ref]) as stats:
            identical = self.tuning.measure_hair_texture(candidate, style_hair_path=reference, hair_hex="#555555")
        self.assertEqual([c.args[0].shape for c in stats.call_args_list], [(40, 40, 3), (256, 205, 3)])
        self.assertEqual(identical["score"], 100.)
        self.assertTrue(identical["ok"])
        self.assertEqual(identical["metrics"], {
            "candidate": ref, "style_hair_ref": ref, "fine_std_ratio_vs_ref": 1.,
            "fine_to_blotch_ratio_vs_ref": 1., "sharpness_ratio_vs_ref": 1.,
            "coherence_ratio_vs_ref": 1., "flat_blotch_excess": 0.,
        })
        candidate_stats = {**ref, "fine_std": 1., "sharpness": .113, "fine_to_blotch": .215,
                           "strand_coherence": .35, "flat_blotch_share": .45}
        with mock.patch.object(self.tuning, "_hair_region_stats", side_effect=[candidate_stats, ref]):
            quality = self.tuning.measure_hair_texture(candidate, style_hair_path=reference, hair_hex="#555555")
        self.assertEqual(quality["fails"], ["blotchy_or_blurred_hair", "incoherent_mottled_hair"])
        self.assertEqual(quality["metrics"]["fine_to_blotch_ratio_vs_ref"], .43)
        self.assertEqual(quality["score"], -1.14)
        self.assertFalse(quality["ok"])

    def test_hair_decision_boundaries_with_and_without_reference(self):
        np = self.np
        candidate = self.save("candidate.png", np.full((40, 40, 3), 75, np.uint8))
        ref = dict(fine_std=1., fine_to_blotch=1., sharpness=1., strand_coherence=1., flat_blotch_share=0.)
        edge = dict(fine_std=.52, fine_to_blotch=.75, sharpness=.58, strand_coherence=.68, flat_blotch_share=.30)
        with mock.patch.object(self.tuning, "_hair_region_stats", side_effect=[edge, ref]):
            actual = self.tuning.measure_hair_texture(candidate, style_hair_path=candidate)
        self.assertEqual(actual["fails"], [])
        self.assertEqual(actual["score"], 57.8)
        for sharpness, coherence, ftb, issues, score in (
            (.46, .34, .42, [], 91.3),
            (.461, .339, .419, ["blotchy_or_blurred_hair", "over_sharpened_or_noisy_hair", "incoherent_mottled_hair"], 16.28),
            (.129, .7, .9, ["blotchy_or_blurred_hair"], 73.5),
        ):
            checked = {**ref, "sharpness": sharpness, "strand_coherence": coherence, "fine_to_blotch": ftb}
            with (
                self.subTest(sharpness=sharpness, coherence=coherence),
                mock.patch.object(self.tuning, "_hair_region_stats", return_value=checked),
            ):
                actual = self.tuning.measure_hair_texture(candidate)
            self.assertEqual(actual["fails"], issues)
            self.assertEqual(actual["score"], score)
        self.assertEqual(self.tuning.measure_hair_texture(candidate),
                         {"ok": False, "score": 0.0, "fails": ["hair_mask_empty"], "metrics": {}})

    def test_canary_signal_reports_precise_pixel_statistics(self):
        np = self.np
        yy, xx = np.mgrid[:48, :64]
        base = np.rint(104 + 42 * np.sin(xx * .65) + 26 * np.cos(yy * .71)).astype(np.uint8)
        rgb = np.stack([base + 40, base, base - 10], axis=-1)
        crisp = self.save("regular.png", rgb)
        observed = self.tuning.verify_canary_pixels(crisp)
        self.assertEqual(observed["metrics"], {
            "mean_luma": 114.53, "dynamic_range": 131.0, "p98_chroma": 22.88, "hf_chroma": .631,
            "vae_grid8_ratio": .81, "checkerboard_flip_rate": .1653, "laplacian_var": 333.41,
            "sharpness": .048, "structure_coherence": .4121,
        })
        self.assertEqual(observed["fails"], [])
        self.assertTrue(observed["ok"])

    def test_canary_thresholds_distinguish_flatness_grid_and_checkerboard(self):
        np = self.np
        yy, xx = np.mgrid[:64, :64]
        def verify(name, grey):
            return self.tuning.verify_canary_pixels(self.save(name, np.repeat(grey[..., None], 3, axis=2)))

        checked = verify("dyn45.png", np.where(xx < 31, 60, 105))
        self.assertEqual(checked["metrics"]["dynamic_range"], 45.)
        self.assertEqual(checked["fails"], [])
        checked = verify("flat.png", np.full((64, 64), 128, np.uint8))
        self.assertEqual(checked["fails"], ["precision_collapse_or_blank", "broken_scheduler_or_steps"])
        self.assertEqual(checked["metrics"]["mean_luma"], 128.)
        checked = verify("grid.png", np.where((xx // 8) % 2, 190, 75))
        self.assertEqual(checked["fails"], ["wrong_vae_artifact"])
        self.assertEqual(checked["metrics"]["vae_grid8_ratio"], 460.)
        checked = verify("exact-flip.png", np.where(xx % 2, 124, 120))
        self.assertEqual(checked["metrics"]["checkerboard_flip_rate"], 0.)
        checked = verify("checker.png", np.where((xx + yy) % 2, 200, 55))
        self.assertEqual(checked["metrics"]["checkerboard_flip_rate"], 1.)
        self.assertEqual(checked["fails"], ["wrong_vae_artifact"])
        red = self.save("red.png", np.broadcast_to([255, 0, 0], (64, 64, 3)))
        red_check = self.tuning.verify_canary_pixels(red)
        self.assertGreater(red_check["metrics"]["p98_chroma"], 102.)
        self.assertEqual(red_check["metrics"]["hf_chroma"], 0.)
        self.assertEqual(red_check["fails"], ["precision_collapse_or_blank", "broken_scheduler_or_steps"])

    def test_convergence_compares_foreground_channels_and_handles_missing_pairs(self):
        np = self.np
        rgba = np.zeros((30, 32, 4), np.uint8)
        rgba[4:24, 5:25] = [78, 41, 96, 255]
        paired = rgba.copy()
        paired[4:24, 5:25] = [90, 40, 100, 255]
        paired[0:3, :, :3] = [210, 211, 212]
        before = {"image": str(self.save("before.png", rgba))}
        after = {"image": str(self.save("after.png", paired))}
        missing = {"image": str(self.home / "missing.png")}
        opts = {"hair_hex": "#4e2960"}
        selected = self.tuning.compute_convergence([(before, after), (before, missing)], **opts)
        self.assertEqual(selected, {
            "pairs": 1, "mean_lab_de": 5.413, "p95_lab_de": 5.413, "mean_rgb_l1": 5.667, "converged": False,
            "under_converged": True, "verdict": "too_few_steps", "hair_fine_to_blotch_gain_2x": .2981,
        })
        self.assertEqual(self.tuning.compute_convergence([(missing, after)]),
                         {"pairs": 0, "mean_lab_de": None, "verdict": "unmeasured"})
        self.assertEqual(self.tuning.compute_convergence([]),
                         {"pairs": 0, "mean_lab_de": None, "verdict": "unmeasured"})
        same = self.tuning.compute_convergence([(before, before)], **opts)
        self.assertEqual((same["pairs"], same["mean_lab_de"], same["mean_rgb_l1"], same["verdict"]),
                         (1, 0., 0., "converged"))

    def test_seed_spread_preserves_zero_seed_and_equal_endpoint_gate(self):
        rows = [
            {"seed": 29, "gate_ok": True, "accepted": False, "check_score": 88},
            {"seed": 17, "gate_ok": False, "accepted": True, "check_score": 72},
            {"gate_ok": True, "check_score": 90},
            {"seed": 42, "gate_ok": True, "check_score": "unscored"},
        ]
        self.assertEqual(self.tuning.compute_seed_spread(rows), {
            "seeds": [0, 17, 29, 42], "pass_rate": .75, "gate_pass_rate": .75,
            "per_seed_gate": [True, False, True, True], "score_min": 72., "score_max": 90.,
            "score_range": 18., "score_std": 8.055, "unstable": False,
        })
        self.assertEqual(self.tuning.compute_seed_spread([]), {"seeds": [], "pass_rate": None, "score_std": None})
        self.assertTrue(self.tuning.compute_seed_spread(rows[:2])["unstable"])
        self.assertEqual(self.tuning.compute_seed_spread([{"seed": 9, "check_score": 81}])["score_std"], 0.)


    def test_canary_pixel_report_is_finite_for_single_pixel_axes(self):
        np = self.np
        colors = np.array([[120, 22, 80], [30, 120, 220]] * 12, np.uint8)
        for transposed in (False, True):
            a = colors[:, None, :] if transposed else colors[None, :, :]
            path = self.save(f"stripe-{transposed}.png", a)
            observed = self.tuning.verify_canary_pixels(path)
            chroma = np.linalg.norm(self.tuning._rgb_to_lab(colors)[:, 1:], axis=-1)
            self.assertEqual(observed["metrics"]["hf_chroma"], round(float(np.abs(np.diff(chroma)).mean()) / 2, 3))
            json.dumps(observed, allow_nan=False)


    def test_lab_piecewise_boundary_preserves_dark_channel_precision(self):
        np = self.np
        colors = np.array([[0, 29, 5], [1, 11, 25]], np.uint8)
        expected = [[8.035891, -15.518703, 9.697437], [2.853931, .298753, -8.872091]]
        np.testing.assert_allclose(self.tuning._rgb_to_lab(colors), expected, rtol=0., atol=1e-6)

    def test_hair_local_variance_detects_flat_locks_next_to_fine_strands(self):
        np = self.np
        yy, xx = np.mgrid[:60, :70]
        texture = np.where(xx < 35, 81, np.clip(81 + 14 * np.sin(xx * 1.21) + 5 * np.sin(yy * .3), 0, 255))
        array = np.repeat(texture.astype(np.uint8)[..., None], 3, axis=-1)
        stats = self.tuning._hair_region_stats(array, np.ones(texture.shape, bool))
        self.assertEqual(stats["pixels"], 4200)
        self.assertEqual(stats["flat_blotch_share"], .4498)
        self.assertEqual(stats["strand_coherence"], .9777)

    def test_hair_masks_follow_chroma_and_reference_coverage_thresholds(self):
        np = self.np
        path = self.save("fixture.png", np.full((12, 12, 3), 95, np.uint8))
        base = dict(fine_std=1., fine_to_blotch=.75, sharpness=.3, strand_coherence=.68, flat_blotch_share=.2)
        lab = np.full((12, 12, 3), [60., 30., 22.])
        fg = np.ones((12, 12), bool)
        with (
            mock.patch.object(self.tuning, "_rgb_to_lab", return_value=lab),
            mock.patch.object(self.tuning, "_foreground_mask", return_value=fg),
            mock.patch.object(self.tuning, "_hair_region_stats", return_value=base) as stats,
        ):
            generic = self.tuning.measure_hair_texture(path)
        self.assertEqual(generic["score"], 96.25)
        self.assertEqual(stats.call_args.args[1].sum(), 7 * 12)

        candidate_lab = np.full(lab.shape, [30., 0., 0.])
        candidate_lab[:4, :, 0] = 24.
        reference_lab = np.full(lab.shape, [30., 0., 0.])
        reference_lab.reshape(-1, 3)[:80, 0] = 26.
        sharp = {**base, "sharpness": .13333}
        with (
            mock.patch.object(self.tuning, "_rgb_to_lab", side_effect=[candidate_lab, reference_lab]),
            mock.patch.object(self.tuning, "_hex_to_lab", return_value=np.zeros(3)),
            mock.patch.object(self.tuning, "_foreground_mask", return_value=fg),
            mock.patch.object(self.tuning, "_hair_region_stats", side_effect=[sharp, base]) as stats,
        ):
            actual = self.tuning.measure_hair_texture(path, style_hair_path=path, hair_hex="#795546")
        self.assertEqual([int(call.args[1].sum()) for call in stats.call_args_list], [48, 80])
        self.assertEqual(actual["metrics"]["sharpness_ratio_vs_ref"], .444)
        self.assertIn("blotchy_or_blurred_hair", actual["fails"])

    def test_hair_reference_scaling_uses_candidate_height_and_strict_resize_boundary(self):
        np = self.np
        heights = (1020, 1020)
        widths = (360, 400)
        base = dict(fine_std=1., fine_to_blotch=1., sharpness=1., strand_coherence=1., flat_blotch_share=0.)
        for h, width, expected in zip(heights, widths, [(100, 360, 3), (76, 306, 3)]):
            candidate = self.save("tall.png", np.full((h, 15, 3), 100, np.uint8))
            ref = self.save("wide.png", np.full((100, width, 3), 100, np.uint8))
            with mock.patch.object(self.tuning, "_hair_region_stats", side_effect=[{**base, "fine_std": 2.15}, base]) as stats:
                report = self.tuning.measure_hair_texture(candidate, style_hair_path=ref, hair_hex="#646464")
            self.assertEqual(stats.call_args_list[1].args[0].shape, expected)
            self.assertEqual(report["fails"], [])

    def test_canary_fractional_chroma_checker_and_small_grayscale(self):
        np = self.np
        bands = np.broadcast_to(np.arange(24, dtype=np.uint8)[None, :], (24, 24))
        faint = self.save("faint.png", np.stack((np.zeros_like(bands), np.zeros_like(bands), bands), axis=-1))
        with mock.patch("refbrief_image.sharpness", return_value={"ratio": .457852}):
            dim = self.tuning.verify_canary_pixels(faint)["metrics"]
        self.assertEqual(dim["dynamic_range"], 1.66)
        self.assertEqual(dim["sharpness"], .4579)
        self.assertEqual(dim["structure_coherence"], .9968)
        checker = np.full((16, 16, 3), 40, np.uint8)
        checker[:, ::2, 0] = 59
        self.assertEqual(self.tuning.verify_canary_pixels(self.save("bare-checker.png", checker))["metrics"]["checkerboard_flip_rate"], 1.)
        tiny = self.tuning.verify_canary_pixels(self.save("narrow-grey.png", bands[:, :4]))
        self.assertEqual(tiny["metrics"]["vae_grid8_ratio"], 1.)
        json.dumps(tiny, allow_nan=False)
        rng = np.random.default_rng(4)
        raw = self.save("noisy.png", rng.integers(30, 180, size=(96, 96), dtype=np.uint8))
        with mock.patch("refbrief_image.sharpness", return_value={"ratio": .45}):
            exact = self.tuning.verify_canary_pixels(raw)
        self.assertLess(exact["metrics"]["structure_coherence"], .28)
        self.assertNotIn("broken_scheduler_or_steps", exact["fails"])

    def test_convergence_falls_back_to_whole_small_image_and_skips_one_empty_hair_mask(self):
        np = self.np
        first = self.save("small-gray.png", np.full((7, 9), 81, np.uint8))
        second = self.save("second-gray.png", np.full((7, 9), 101, np.uint8))
        pairs = [({"image": str(first)}, {"image": str(second)})]
        with mock.patch.object(self.tuning, "_hair_region_stats", side_effect=[None, {"fine_to_blotch": .5}]):
            result = self.tuning.compute_convergence(pairs, hair_hex="#515151")
        self.assertEqual(result["mean_rgb_l1"], 20.)
        self.assertEqual(result["verdict"], "too_few_steps")
        self.assertNotIn("hair_fine_to_blotch_gain_2x", result)

    def test_convergence_hair_mask_includes_twenty_four_delta_but_excludes_larger(self):
        np = self.np
        a = self.save("shape.png", np.full((4, 4), 100, np.uint8))
        b = self.save("shape2.png", np.full((4, 4), 101, np.uint8))
        lab = np.zeros((4, 4, 3))
        lab[:2, :, 0] = 24.
        lab[2:, :, 0] = 24.5
        with (
            mock.patch.object(self.tuning, "_rgb_to_lab", return_value=lab),
            mock.patch.object(self.tuning, "_hex_to_lab", return_value=np.zeros(3)),
            mock.patch.object(self.tuning, "_hair_region_stats", side_effect=[{"fine_to_blotch": .6}, {"fine_to_blotch": .8}]) as stats,
        ):
            report = self.tuning.compute_convergence([({"image": str(a)}, {"image": str(b)})], hair_hex="#646464")
        self.assertEqual([int(c.args[1].sum()) for c in stats.call_args_list], [8, 8])
        self.assertEqual(report["hair_fine_to_blotch_gain_2x"], .2)

    def test_seed_spread_orders_missing_before_one_and_measures_two_scores(self):
        rows = [{"seed": 1, "gate_ok": False, "check_score": 80}, {"gate_ok": True, "check_score": 40}]
        result = self.tuning.compute_seed_spread(rows)
        self.assertEqual(result["seeds"], [0, 1])
        self.assertEqual(result["per_seed_gate"], [True, False])
        self.assertEqual(result["score_std"], 20.)


class TuneSweepContractTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from PIL import Image

        self.np, self.Image = np, Image
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.home = self.root / "runtime"
        self.home.mkdir()
        self.spec = {"task": "fixture", "budget": {"max_jobs": 12}, "seeds": [17],
                     "step": {"kind": "image", "prompt": "A cup on a shelf."}, "models": [{"id": "fixture"}]}

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def image(self, name, values):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.Image.fromarray(self.np.asarray(values, self.np.uint8)).save(path)
        return path

    def test_sweep_rejects_missing_or_nonfinite_job_gpu_and_review_limits(self):
        for key, value in (("max_jobs", float("inf")), ("max_gpu_seconds", float("nan")),
                           ("max_gpu_seconds", -1), ("max_reviews", float("inf")), ("max_reviews", True)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, f"budget.{key}"):
                tune_sweep.validate_spec({**self.spec, "budget": {**self.spec["budget"], key: value}})
        with self.assertRaisesRegex(ValueError, "requires an up-front 'budget'"):
            tune_sweep.validate_spec({**self.spec, "budget": {"max_reviews": 2}})
        with self.assertRaisesRegex(ValueError, "requires a nonempty 'models' list"):
            tune_sweep.validate_spec({**self.spec, "models": []})
        self.assertEqual(tune_sweep.validate_spec(self.spec), self.spec)

    def test_expand_applies_case_style_and_model_precedence_without_mutating_spec(self):
        spec = {**self.spec, "runner": "sandbox", "seeds": [17, 29], "step": {"kind": "image", "cfg": 5, "negative": "dust"},
                "prompt_styles": {"plain": {"cfg": 3, "negative": None}, "tags": {"cfg": 6}},
                "cases": [{"id": "Cup + Light", "step": {"width": 120, "height": 128},
                           "prompt_styles": {"plain": {"width": 126, "prompt": "A cup."}}}],
                "models": [{"id": "base", "prompt_style": "plain", "engine": "sdxl", "step": {"width": 144, "cfg": None}},
                           {"id": "other", "runner": "standard", "prompt_style": "tags"}],
                "post": [{"kind": "transform", "input": "$prev"}]}
        before = json.dumps(spec, sort_keys=True)
        a, b = tune_sweep.expand_plan(spec)
        self.assertEqual([g["runner"] for g in (a, b)], ["sandbox", "standard"])
        self.assertEqual([item["runner"] for g in (a, b) for item in g["items"]], ["sandbox"] * 2 + ["standard"] * 2)
        self.assertEqual([it["step"] for it in a["items"]], [
            dict(id=f"c_Cup_Light_plain_s{seed}", kind="image", engine="sdxl", width=144,
                 height=128, prompt="A cup.", seed=seed) for seed in (17, 29)
        ])
        self.assertEqual([it["step"]["model"] for it in b["items"]], ["other", "other"])
        self.assertEqual(b["items"][0]["step"]["width"], 120)
        self.assertEqual(b["items"][0]["step"]["cfg"], 6)
        self.assertEqual(json.dumps(spec, sort_keys=True), before)
        inherited = tune_sweep.expand_plan({**self.spec, "step": {**self.spec["step"], "model": "preset"}})
        self.assertEqual(inherited[0]["items"][0]["step"]["model"], "preset")
        job, end = tune_sweep._build_single_job(a["items"][0])
        self.assertEqual(job["steps"][1], {"kind": "transform", "input": "@c_Cup_Light_plain_s17",
                                           "id": "c_Cup_Light_plain_s17_p1", "seed": 17})
        self.assertEqual(end, "c_Cup_Light_plain_s17_p1")
        self.assertIn("--dry-run", tune_sweep.describe()["command"])

    def test_model_license_and_sandbox_route_consider_adapter_and_fetched_slots(self):
        records = {
            "fetched": {"type": "checkpoint", "license": {"name": "model terms", "url": "fixture-model"},
                        "slot_file": "recent.safetensors", "vram_mib": 3700},
            "adapter": {"type": "lora", "license": {"name": "adapter terms", "url": "fixture-adapter"},
                        "slot_file": "new-adapter.safetensors", "vram_mib": 4100},
            "same": {"type": "lora", "license": {"name": "model terms"}, "vram_mib": 3800},
            "new-upsampler": {"type": "upscaler", "slot_file": "test-upscaler.safetensors"},
        }
        available = {"/models/checkpoints": ["recent.safetensors"], "/models/loras": [], "/models/upscale_models": []}
        with (
            mock.patch.object(tune_sweep.model_fetch, "fetched_records", return_value=records),
            mock.patch.object(tune_sweep.model_registry, "Registry") as registry,
            mock.patch("comfy_server.api", side_effect=available.__getitem__) as api,
        ):
            first = tune_sweep._model_license_info("fetched", "adapter", self.home)
            self.assertEqual(first, dict(license="model terms + adapter terms", license_url="fixture-adapter",
                                         commercial_use="check_terms", vram_mib=4100))
            second = tune_sweep._model_license_info("fetched", "same", self.home)
            self.assertEqual((second["license"], second["vram_mib"]), ("model terms", 3800))
            registry.return_value.resolve.return_value = {"license": "public", "source": "fixture", "commercial_use": "yes"}
            third = tune_sweep._model_license_info("generic", None, self.home)
            self.assertEqual(third, dict(license="public", license_url="fixture", commercial_use="yes", vram_mib=8665))
            self.assertTrue(tune_sweep._needs_sandbox_runner({"model": "fetched", "lora": "adapter"}, self.home))
            self.assertEqual(api.call_args_list, [mock.call("/models/checkpoints"), mock.call("/models/loras")])
            for source in ("@train/lora.safetensors", str(self.root / "adapter.safetensors")):
                api.reset_mock()
                self.assertFalse(tune_sweep._needs_sandbox_runner({"model": "fetched", "lora": source}, self.home))
                api.assert_called_once_with("/models/checkpoints")
            api.reset_mock()
            self.assertTrue(tune_sweep._needs_sandbox_runner({"model": "new-upsampler"}, self.home))
            api.assert_called_once_with("/models/upscale_models")

    def test_budget_uses_exact_job_charge_endpoint_metrics_for_success_and_failure(self):
        row = tune_sweep.expand_plan(self.spec)[0]["items"][0]
        current = {"jobs_run": 0, "gpu_seconds": 0.25}
        failed = tune_sweep._finalize_run_item(row, {"ok": False, "error": "synthetic failure"}, "leaf", 3.567,
                                               self.home, self.root, current)
        self.assertEqual(failed["wall_seconds"], 3.567)
        self.assertEqual(failed["error"], "synthetic failure")
        self.assertEqual(current, {"jobs_run": 1, "gpu_seconds": 3.82})
        self.write("runtime/render/manifest.json", {"steps": [{"id": "leaf", "graphs": [
            {"seconds": 2.125, "peak_vram_mib": 4500},
            {"seconds": .75, "peak_vram_mib": 4700},
        ]}]})
        png = self.image("runtime/render/out.png", self.np.zeros((3, 3, 3)))
        ok = tune_sweep._finalize_run_item(row, {"ok": True, "manifest": "render/manifest.json",
                                               "results": {"leaf": "render/out.png"}}, "leaf", 8.,
                                          self.home, self.root, current)
        self.assertEqual(ok["image"], str(png))
        self.assertEqual(ok["image_rel"], "render/out.png")
        self.assertEqual(ok["sha256"], hashlib.sha256(png.read_bytes()).hexdigest())
        self.assertEqual(ok["endpoint"], "local")
        self.assertEqual(ok["gpu_seconds"], 2.88)
        self.assertEqual(current, {"jobs_run": 2, "gpu_seconds": 6.7})
        self.assertEqual(tune_sweep._budget_exhausted(current, {"max_jobs": 2}), "max_jobs (2) reached")

    def test_sandbox_uses_private_boundaries_and_mocked_process_only(self):
        import os
        import subprocess
        from contextlib import contextmanager

        import comfy_sandbox

        controlled = self.root / "custom/bin/python"
        controlled.parent.mkdir(parents=True)
        controlled.write_text("fixture")
        comfy = self.home / "comfyui"
        out = self.root / "out"
        out.mkdir()
        process = mock.MagicMock()
        process.poll.return_value = None
        caps = {"jobs_run": 0, "gpu_seconds": 0.}
        groups = tune_sweep.expand_plan({**self.spec, "models": [{"id": "first"}, {"id": "second"}]})
        @contextmanager
        def hold(*_args):
            yield 340
        lane = mock.Mock()
        lane.lease.side_effect = hold
        lane.has_waiters.return_value = False
        with (
            mock.patch.dict(os.environ, {"ARTPIPE_PYTHON": str(controlled)}),
            mock.patch.object(comfy_sandbox, "_paths", return_value=(self.home, comfy, None)),
            mock.patch.object(comfy_sandbox, "_environ", return_value=(Path("/fixture/python"), {"PATH": "/fixture/bin"})),
            mock.patch.object(comfy_sandbox, "Lane", return_value=lane) as make_lane,
            mock.patch.object(comfy_sandbox, "listening", return_value=False),
            mock.patch.object(comfy_sandbox, "api", return_value={"system": {"argv": [str(comfy / "main.py")]}}) as api,
            mock.patch.object(comfy_sandbox, "stop") as stop,
            mock.patch.object(subprocess, "Popen", return_value=process) as popen,
            mock.patch.object(tune_sweep, "_invoke_art_job", return_value={"ok": False, "error": "fixture"}) as invoke,
            mock.patch.object(tune_sweep.time, "monotonic", side_effect=[1., 2., 3., 4., 5.]),
        ):
            rows = tune_sweep._run_groups_on_sandbox(groups, home=self.home, root=self.root, priority=2,
                                                    budget_state=caps, budget={"max_jobs": 6, "max_gpu_seconds": 100},
                                                    out_dir=out)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["wall_seconds"] for r in rows], [1., 1.])
        make_lane.assert_called_once_with(self.home, budget=340, priority=2)
        lane.lease.assert_called_once_with("sweep-first+second")
        args = popen.call_args.args[0]
        self.assertEqual(args[:12], ["/fixture/python", "-B", "-u", "-c", mock.ANY, str(comfy / "main.py"),
                                     "--listen", "127.0.0.1", "--port", str(comfy_sandbox.PORT),
                                     "--output-directory", str(comfy / "output")])
        self.assertEqual(args[12:14], ["--input-directory", str(comfy / "input")])
        self.assertEqual(popen.call_args.kwargs["env"]["PATH"], "/fixture/bin")
        self.assertEqual(invoke.call_count, 2)
        self.assertEqual(invoke.call_args.kwargs["env"]["ARTPIPE_BROKER_HELD"], "1")
        self.assertEqual(invoke.call_args.kwargs["env"]["ARTPIPE_PYTHON"], str(controlled))
        lane.record_child.assert_called_once_with(process.pid)
        self.assertEqual(api.call_args_list, [
            mock.call(comfy_sandbox.PORT, "/system_stats", timeout=3),
            mock.call(comfy_sandbox.PORT, "/free", {"unload_models": True, "free_memory": True}),
        ])
        stop.assert_called_once_with(process)

    def test_mock_sandbox_startup_timeout_still_closes_its_owned_process(self):
        import subprocess
        from contextlib import nullcontext
        import comfy_sandbox

        process = mock.MagicMock(poll=mock.Mock(return_value=None))
        groups = tune_sweep.expand_plan(self.spec)
        lane = mock.Mock(lease=mock.Mock(return_value=nullcontext(540)))
        with (
            mock.patch.object(comfy_sandbox, "_paths", return_value=(self.home, self.home, None)),
            mock.patch.object(comfy_sandbox, "_environ", return_value=(Path("/synthetic/python"), {"PATH": "/fixture"})),
            mock.patch.object(comfy_sandbox, "Lane", return_value=lane),
            mock.patch.object(comfy_sandbox, "listening", return_value=False),
            mock.patch.object(comfy_sandbox, "api"),
            mock.patch.object(comfy_sandbox, "stop") as stop,
            mock.patch.object(subprocess, "Popen", return_value=process),
            mock.patch.object(tune_sweep.time, "monotonic", return_value=540.),
        ):
            with self.assertRaisesRegex(RuntimeError, "startup timed out"):
                tune_sweep._run_groups_on_sandbox(groups, home=self.home, root=self.root, priority=1,
                                                  budget_state={"jobs_run": 0}, budget={"max_jobs": 0},
                                                  out_dir=self.root)
        stop.assert_called_once_with(process)

    def test_lab_foreground_and_seam_known_answer_metrics(self):
        np = self.np
        colors = np.array([[0, 0, 0], [9, 18, 3], [0, 80, 193], [145, 121, 75], [235, 185, 197]], np.uint8)
        np.testing.assert_allclose(tune_sweep._rgb_to_lab(colors), [
            [0., 0., 0.], [4.491663, -5.211823, 5.399737], [37.088657, 25.376305, -64.430580],
            [52.066467, 2.936304, 28.610659], [79.837334, 19.811184, .861096],
        ], atol=.0001)
        arr = np.full((25, 31, 3), 240, np.uint8)
        arr[5:10, 5:14] = [18, 67, 97]
        path = self.image("rgb.png", arr)
        _, mask = tune_sweep._load_rgba_and_fg(path)
        target = np.zeros((25, 31), bool)
        target[5:10, 5:14] = True
        np.testing.assert_array_equal(mask, target)

        yy, xx = np.mgrid[:50, :66]
        before = np.repeat(np.clip(95 + 27 * np.sin(xx * .5) + 18 * np.cos(yy * .35), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        region = np.zeros(yy.shape, bool)
        region[9:41, 18:50] = True
        actual = tune_sweep._multiscale_seam_metrics(before, before, region)
        self.assertEqual(actual, {"outside_changed": 0, "inside_mean_diff": 0., "seam_1px": 0., "seam_6px": 0.})
        self.assertEqual(tune_sweep._multiscale_seam_metrics(before, before, ~np.zeros_like(region)), actual)
        candidate = before.copy()
        candidate[region] += 24
        candidate[4, 5] += 1
        self.assertEqual(tune_sweep._multiscale_seam_metrics(candidate, before, region),
                         {"outside_changed": 1, "inside_mean_diff": 24., "seam_1px": 4.417, "seam_6px": .737})

    def test_rectangular_seam_detects_short_box_and_ignores_uniform_change(self):
        np = self.np
        before = np.full((80, 100, 3), 100, np.uint8)
        candidate = before.copy()
        candidate[20:23, 40:52] += 23
        self.assertEqual(tune_sweep._rect_paste_step_excess(candidate, before), .48)
        self.assertEqual(tune_sweep._rect_paste_step_excess(before + 15, before), 0.)
        candidate[22:26, 39:53] -= 8
        self.assertEqual(tune_sweep._rect_paste_step_excess(candidate, before), .56)
        ramp = np.repeat((np.arange(30, dtype=np.uint8) * 4)[None, :, None], 30, axis=0)
        ramp = np.repeat(ramp, 3, axis=2)
        self.assertEqual(tune_sweep._rect_paste_step_excess(ramp, np.zeros_like(ramp)), 0.)
        self.assertEqual(tune_sweep._rect_paste_step_excess(ramp.transpose(1, 0, 2), np.zeros_like(ramp)), 0.)
        self.assertEqual([tune_sweep._turn_view_label(yaw) for yaw in (0, 45, 90, 135, 180, 225, 270, -45)],
                         ["front", "three_quarter", "side", "back", "back", "back", "side", "three_quarter"])

    def test_crop_checker_combines_allowed_pixel_changes_seams_and_truth_improvement(self):
        np = self.np
        before = np.full((40, 50, 3), 80, np.uint8)
        mask = np.zeros((40, 50), np.uint8)
        mask[12:30, 15:39] = 255
        truth = before.copy()
        truth[mask > 0] += 2
        candidate = truth.copy()
        candidate[1, 1] += 1
        self.image("before.png", before)
        self.image("mask.png", mask)
        self.image("truth.png", truth)
        path = self.image("modified.png", candidate)
        cfg = {"before": "before.png", "mask": "mask.png", "truth": "truth.png"}
        actual = tune_sweep.score_crop_candidate(path, cfg, self.root)
        self.assertEqual(actual["fails"], ["outside_mask_changed"])
        self.assertEqual(actual["details"]["outside_changed"], 1)
        self.assertEqual(actual["details"]["inside_mean_diff"], 2.)
        self.assertEqual(actual["details"]["truth_lab_de"], 0.)
        stricter = tune_sweep.score_crop_candidate(path, {**cfg, "min_inside_change": 3.}, self.root)
        self.assertEqual(stricter["fails"], ["outside_mask_changed", "unchanged_defect"])
        bad = tune_sweep.score_crop_candidate(self.root / "before.png", cfg, self.root)
        self.assertEqual(bad["fails"], ["unchanged_defect", "did_not_improve_over_defect"])

    def test_brief_check_uses_precomputed_or_requested_view_and_fallback_geometry(self):
        import types

        np = self.np
        dummy = self.root / "fixture.png"
        answer = {"pass": False, "fails": ["cutoff"], "advisory_fails": ["roughness"]}
        cfg = {"brief": "brief", "view": "side", "blocking": ["crop"]}
        with mock.patch.dict(sys.modules, {"refbrief_check": types.SimpleNamespace(check=mock.Mock(return_value={"results": [answer]}))}):
            expected = dict(gate_ok=False, score=78., fails=["cutoff"], advisory_fails=["roughness"], details=answer)
            self.assertEqual(tune_sweep.score_candidate(dummy, {**cfg, "_precomputed_brief": answer}, self.root), expected)
            sys.modules["refbrief_check"].check.assert_not_called()
            self.assertEqual(tune_sweep.score_brief_candidate(dummy, cfg, self.root), expected)
            sys.modules["refbrief_check"].check.assert_called_once_with(str(self.root / "brief"), [str(dummy)],
                                                                       view="side", blocking=["crop"])

        items = {"merged": {"palette": {}}, "targets": {"outfit": {"role": "outfit",
                 "values": {"base": "#ececec", "items": {"pin": {"base": "#4a2a1a"}, "distractor": {"base": 12}}}}}}
        blank = np.zeros((80, 88, 4), np.uint8)
        short = blank.copy()
        short[36:78, 42:86] = [74, 42, 26, 255]
        short[36:39, 42:46] = [130, 90, 50, 255]
        filled = self.image("figure.png", short)
        empty = self.image("empty.png", blank)
        pose = {"people": 1, "body": {"nose": [], "l_ankle": []}, "l_hand": None, "r_hand": None}
        with (
            mock.patch.dict(sys.modules, {"refbrief_check": None}),
            mock.patch("refbrief.load", return_value=items),
            mock.patch("refbrief_image.sharpness", return_value={"ratio": .15}),
            mock.patch.object(tune_sweep, "_shared_dwpose", return_value=mock.Mock(return_value=pose)),
        ):
            self.assertEqual(tune_sweep.score_brief_candidate(empty, cfg, self.root)["fails"], ["figure_coverage"])
            brief = tune_sweep.score_brief_candidate(filled, cfg, self.root)
            items["merged"]["palette"] = {"valid": {"hex": "#4a2a1a"}}
            with_palette = tune_sweep.score_brief_candidate(filled, cfg, self.root)
        self.assertEqual(with_palette["details"]["item_palette_de"], {"valid": 0.})
        self.assertEqual(brief["score"], -101.34)
        self.assertEqual(brief["fails"], ["cropped:bottom,sides", "figure_too_small", "palette_miss"])
        self.assertEqual(brief["details"]["height_frac"], .512)
        self.assertEqual(brief["details"]["item_palette_de"], {"outfit": 75.64, "pin": 0.})
        self.assertTrue(brief["details"]["pose"]["has_face"])

    def test_hand_checker_uses_mask_support_native_crop_and_distinct_tips(self):
        np = self.np
        rgb = np.full((80, 100, 3), 100, np.uint8)
        before = self.image("before.png", rgb)
        change = rgb.copy()
        change[20:22, 10:15] += 15
        change[22, 10] += 15
        change[70, 87] += 1
        candidate = self.image("candidate.png", change)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[20:22, 10:15] = 255
        mask[22, 10] = 255
        mask[70, 87] = 16
        self.image("mask.png", mask)
        pts = np.zeros((133, 2), dtype=np.float32)
        conf = np.zeros(133, dtype=np.float32)
        pts[91:112, 0] = 10 + np.arange(21) * .1
        pts[91:112, 1] = 20 + np.arange(21) * .31
        pts[111] = pts[107]
        pts[112:133, 0] = 1 + np.arange(21) * .1
        pts[112:133, 1] = 19 + np.arange(21) * .31
        conf[91:112] = .6233
        conf[112:133] = .9812
        estimator = mock.Mock(keypoints=mock.Mock(return_value=(pts, conf)))
        cfg = {"before": str(before), "mask": "mask.png", "min_distinct_tips": 5}
        with (
            mock.patch.object(tune_sweep, "_shared_dwpose", return_value=estimator),
            mock.patch("refbrief_image.sharpness", return_value={"ratio": .5}) as sharp,
        ):
            partial = tune_sweep.score_hand_candidate(candidate, cfg, self.root)
            self.assertEqual(sharp.call_args.args[0].shape, (26, 26, 3))
            mask[22, 10] = 0
            self.image("mask.png", mask)
            too_small = tune_sweep.score_hand_candidate(candidate, cfg, self.root)
        self.assertEqual(partial["details"], dict(outside_changed=1, inside_mean_diff=15., seam_1px=6.067, seam_6px=6.067,
                                                    hand_confidence=.623, finger_extension=.195, distinct_tips=4, hand_sharpness=.5))
        self.assertEqual(partial["score"], 17.76)
        self.assertEqual(partial["fails"], ["outside_mask_changed", "merged_fingers_mitten"])
        self.assertEqual(too_small["details"]["hand_confidence"], .981)
        with (
            mock.patch.object(tune_sweep, "_shared_dwpose", return_value=estimator),
            mock.patch("refbrief_image.sharpness", return_value={"ratio": .139}),
        ):
            blurred = tune_sweep.score_hand_candidate(candidate, {}, self.root)
        self.assertEqual(blurred["fails"], ["blurred_or_smeared_fingers"])

    def test_expression_checker_combines_independent_identity_and_seam_thresholds(self):
        np = self.np
        before = np.full((48, 64, 3), 110, np.uint8)
        change = before.copy()
        change[8:25, 20:45] += 12
        change[1, 1] += 20
        neutral = self.image("neutral.png", before)
        actual = self.image("expression.png", change)
        clean = self.image("clean-expression.png", np.where(
            np.indices(before.shape[:2])[0][..., None] == 1, before, change,
        ))
        pts = np.zeros((133, 2), np.float32)
        conf = np.zeros(133, np.float32)
        conf[:3] = [.85, .75, .72]
        conf[23:91] = .3
        estimator = mock.Mock(keypoints=mock.Mock(return_value=(pts, conf)))
        cfg = {"neutral": neutral.name, "max_nonface_de": 0., "max_nonface_p98_de": 0.,
               "max_seam_6px": 1., "max_rect_step": 2.}
        with mock.patch.object(tune_sweep, "_shared_dwpose", return_value=estimator):
            drift = tune_sweep.score_expression_candidate(actual, cfg, self.root)
            preserved = tune_sweep.score_expression_candidate(clean, cfg, self.root)
            subtle = before.copy()
            subtle[10:21, 16:29] += np.array([20, 10, 7], dtype=np.uint8)
            subtle_case = self.image("subtle.png", subtle)
            measured = tune_sweep.score_expression_candidate(subtle_case, cfg, self.root)
        self.assertEqual(measured["details"]["expr_top_diff"], 7.055)
        self.assertEqual(drift["fails"], ["nonface_identity_drift", "face_box_paste_seam"])
        self.assertEqual(preserved["fails"], ["face_box_paste_seam"])
        self.assertEqual(drift["details"], dict(face_confidence=.773, nonface_lab_de=.003, nonface_p98_de=0.,
                                               expr_region_diff=6.641, expr_top_diff=12., seam_6px=1.403, rect_paste_step=1.))
        self.assertEqual(drift["score"], 21.18)

    def test_turn_checker_palette_provenance_and_precomputed_brief(self):
        import types

        np = self.np
        rgba = np.zeros((80, 84, 4), np.uint8)
        rgba[10:70, 20:63] = [45, 110, 170, 255]
        rgba[25:48, 30:40] = [84, 130, 19, 255]
        frame = self.image("front.png", rgba)
        blank = self.image("blank.png", np.zeros_like(rgba))
        gate = mock.Mock()
        gate.palette_drift.return_value = 6.54329
        angle = mock.Mock(return_value={"ok": True, "why": "fixture", "torso_sym": .9, "face": True, "face_ok": True})
        cfg = {"front": frame.name, "yaw": 315, "brief": "synthetic",
               "_precomputed_brief": {"pass": True, "fails": [], "advisory_fails": ["faint texture"], "colours": {"pin": 1}}}
        local_modules = {"gate": gate, "turnangle": types.SimpleNamespace(measure=angle)}
        with (
            mock.patch.dict(sys.modules, local_modules),
            mock.patch.object(sys, "path", sys.path.copy()),
            mock.patch.object(tune_sweep, "_shared_dwpose", return_value=object()),
            mock.patch("refbrief_image.sharpness", return_value={"ratio": .15}),
        ):
            empty = tune_sweep.score_turn_candidate(blank, cfg, self.root)
            turned = tune_sweep.score_turn_candidate(frame, cfg, self.root)
            self.assertEqual(sys.path[:2], [str(self.root / "eval/artpipe/quality2d"), str(self.root / "eval/artpipe/refset")])
        self.assertEqual(empty["fails"], ["empty_figure"])
        self.assertEqual(turned["fails"], ["palette_drift"])
        self.assertEqual(turned["advisory_fails"], ["brief:faint texture"])
        self.assertEqual(turned["score"], 40.08)
        self.assertEqual(turned["details"]["sharpness"], .15)
        self.assertEqual(turned["details"]["palette_drift"], 6.543)
        self.assertTrue(turned["details"]["brief_check"]["pass"])
        self.assertEqual(angle.call_args.args[1], 315.)
        values = gate.palette_drift.call_args.args[0]
        self.assertEqual([r["hex"] for r in values], ["#3070B0", "#509010"])
        self.assertAlmostEqual(sum(r["share"] for r in values), 1.)
        self.assertEqual(values, gate.palette_drift.call_args.args[1])

    def test_review_cache_distinguishes_pass_number_and_preserves_summary(self):
        import types
        import numpy as np

        cand = self.image("candidate.png", np.full((3, 4, 3), 40, np.uint8))
        front = self.image("front.png", np.full((3, 4, 3), 95, np.uint8))
        review = mock.Mock()
        review.review_view.return_value = {"ok": True, "accept": True, "score": 91., "est_yaw": 50,
                                           "summary": "fixture review"}
        api = types.SimpleNamespace(ReviewerClient=mock.Mock(return_value=review))
        cache = {}
        state = {"reviewer_calls": 0}
        cfg = {"max_tokens": 120, "yaw": 45, "pose": "standing", "note": "look at the collar"}
        with (
            mock.patch.dict(sys.modules, {"standard_reviewer": api}),
            mock.patch.object(sys, "path", sys.path.copy()),
        ):
            first = tune_sweep._review_one(cand, front, cfg, self.root, cache, state, {"max_reviews": 3})
            repeated = tune_sweep._review_one(cand, front, {**cfg, "pass_number": 1}, self.root, cache, state, {"max_reviews": 3})
            second = tune_sweep._review_one(cand, front, {**cfg, "pass_number": 2}, self.root, cache, state, {"max_reviews": 3})
        self.assertEqual(first["summary"], "fixture review")
        self.assertEqual(repeated, {**first, "cached": True})
        self.assertEqual(second, first)
        self.assertEqual(state["reviewer_calls"], 2)
        self.assertEqual(len(cache), 2)
        self.assertEqual(api.ReviewerClient.call_args_list, [mock.call(max_tokens=120, timeout=None)] * 2)
        self.assertEqual(review.review_view.call_args_list,
                         [mock.call(cand, fresh=False, front=front, yaw=45, pose="standing",
                                    notes="look at the collar")] * 2)

    def test_sweep_resumes_one_cached_slot_and_batches_visual_checks_before_review(self):
        import types
        from PIL import Image

        out = self.root / "existing"
        out.mkdir()
        case_ids = ["ab", "bc", "cd", "de", "ef", "fg", "gh", "hi"]
        cases = [{"id": name, "style": "tags" if i % 2 else "sentences", "step": {"prompt": name},
                  "check": {"view": "back", "blocking": "fit"} if name == "hi" else {},
                  "review": {"note": "case review"} if name == "hi" else {}} for i, name in enumerate(case_ids)]
        spec = {**self.spec, "seeds": [17, 29, 42], "budget": {"max_jobs": 24, "max_reviews": 20},
                "models": [{"id": "fixture", "runner": "standard", "denoise": .53}], "cases": cases,
                "check": {"kind": "brief", "brief": "fixture-brief"},
                "review": {"enabled": True, "front": "front.png", "known_bad": "bad.png", "second_pass_final_pick": True}}
        Image.new("RGB", (16, 16)).save(self.root / "front.png")
        Image.new("RGB", (16, 16)).save(self.root / "bad.png")
        cached = Image.new("RGB", (16, 16))
        cached_path = self.root / "ab-17.png"
        cached.save(cached_path)
        self.write("existing/partial_runs.json", [
            dict(entry_id="fixture", case_id="ab", prompt_style="default", seed=17, image=str(cached_path),
                 run_ok=True, gpu_seconds=2.75, peak_vram_mib=6644),
        ])
        def invoke(job, **kw):
            self.assertEqual(kw, dict(art_cmd=["fixture-art"], cwd=self.root, priority=3))
            step, = job["steps"]
            item, seed = step["prompt"], step["seed"]
            if item == "ab" and seed == 42:
                return {"ok": False, "error": "synthetic render failure"}
            rel = f"{item}-{seed}.png"
            Image.new("RGB", (16, 16)).save(self.home / rel)
            return {"ok": True, "manifest": "run/manifest.json", "results": {step["id"]: rel}}
        precompute = mock.Mock(side_effect=lambda brief, imgs, **kw: {"results": [{"image": p, "brief_checked": True} for p in imgs]})
        calls = []
        def measure(path, config, root):
            self.assertEqual(root, self.root)
            self.assertTrue(config["_precomputed_brief"]["brief_checked"])
            item, seed_str = path.stem.split("-")
            seed = int(seed_str)
            index = case_ids.index(item)
            passed = seed != 17 or index >= 4
            score = [76., 89., 68., 85., 81., 63., 87., 96.][index] - (seed - 17) / 10.
            return {"gate_ok": passed, "score": score, "fails": [] if passed else ["blur"], "details": {"fixture": path.name}}
        def review(path, front, cfg, root, cache, state, budget):
            self.assertEqual(front, self.root / "front.png")
            state["reviewer_calls"] += 1
            calls.append((path.name, cfg.get("note"), cfg.get("pass_number")))
            return {"accept": path.name != "bad.png" and cfg.get("pass_number") != 2,
                    "score": 99. if path.name.startswith("hi") else 70.}
        lic = dict(license="fixture terms", license_url="fixture", commercial_use="yes", vram_mib=5500)
        self.write("runtime/run/manifest.json", {"steps": [{"id": "generated", "graphs": [{"seconds": 2.25}]}]})
        with (
            mock.patch.dict(sys.modules, {"refbrief_check": types.SimpleNamespace(check=precompute)}),
            mock.patch.object(tune_sweep, "_invoke_art_job", side_effect=invoke) as render,
            mock.patch.object(tune_sweep.time, "monotonic", return_value=10.),
            mock.patch.object(tune_sweep, "score_candidate", side_effect=measure) as score,
            mock.patch.object(tune_sweep, "_review_one", side_effect=review),
            mock.patch.object(tune_sweep, "_model_license_info", return_value=lic),
        ):
            public = tune_sweep.run_sweep(spec, out_dir=out, root=self.root, home=self.home,
                                         art_executable="fixture-art", priority=3, record_task=False)
        self.assertEqual(render.call_count, 23)
        self.assertEqual(score.call_count, 23)
        self.assertEqual(precompute.call_count, 2)
        self.assertEqual(precompute.call_args_list[1].kwargs,
                         {"out": out / "brief_checks/batch_01_back", "view": "back", "blocking": ("fit",)})
        self.assertEqual([str(Path(p).relative_to(self.home)) for p in precompute.call_args.args[1]], ["hi-17.png", "hi-29.png", "hi-42.png"])
        self.assertTrue(public["known_bad_caught"])
        self.assertEqual(public["spent"]["reviewer_calls"], 10)
        self.assertEqual(public["spent"]["gpu_seconds"], 52.25)
        self.assertEqual(calls[0], ("bad.png", None, None))
        self.assertEqual(calls[-1], ("hi-17.png", "case review", 2))
        doc = json.loads(Path(public["report"]).read_text())
        good = next(r for r in doc["runs"] if r["case_id"] == "hi" and r["seed"] == 17)
        self.assertFalse(good["final_pick_confirmed"])
        summary, = doc["models"]
        self.assertFalse(summary["preliminary"])
        self.assertEqual(summary["settings"], {"denoise": .53})
        self.assertEqual(summary["gate_pass_rate"], .792)
        self.assertEqual([r["case"] for r in summary["worst_cases"]], ["fg", "cd", "ab"])
        failed = next(r for r in doc["runs"] if not r["run_ok"])
        self.assertEqual((failed["error"], failed["gate_ok"], failed["check_score"]),
                         ("synthetic render failure", False, -999.))

    def test_sweep_unreviewed_passes_and_profiles_are_recorded_without_reviewer(self):
        spec = {**self.spec, "models": [{"id": "model", "runner": "standard"}], "check": {"kind": "crop_seam", "brief": "ignored-for-crop"}}
        path = self.image("runtime/fixture.png", self.np.zeros((6, 6, 3), self.np.uint8))
        self.write("runtime/run.json", {"steps": [{"id": "generated", "graphs": [{"seconds": 3.5}]}]})
        def invoke(job, **_options):
            return {"ok": True, "manifest": "run.json", "results": {job["steps"][-1]["id"]: path.name}}
        no_brief = mock.Mock()
        with (
            mock.patch.object(tune_sweep, "_invoke_art_job", side_effect=invoke),
            mock.patch.dict(sys.modules, {"refbrief_check": no_brief}),
            mock.patch.object(tune_sweep, "_model_license_info",
                              return_value=dict(license="fixture", license_url="", commercial_use="yes", vram_mib=4000)),
            mock.patch.object(tune_sweep, "score_candidate", return_value=dict(gate_ok=True, score=82, fails=[], details={})),
            mock.patch.object(tune_sweep, "_review_one") as review,
            mock.patch.object(tune_sweep.model_tasks, "record_sweep_results", return_value=self.root / "record.json") as save,
        ):
            summary = tune_sweep.run_sweep(spec, out_dir=self.root / "report", root=self.root, home=self.home,
                                           art_executable="fixture-art")
        review.assert_not_called()
        no_brief.check.assert_not_called()
        self.assertEqual(summary["spent"]["jobs_run"], 1)
        self.assertEqual(summary["spent"]["gpu_seconds"], 3.5)
        self.assertEqual(summary["spent"]["reviewer_calls"], 0)
        self.assertEqual(summary["models"][0]["pass_rate"], 1.)
        self.assertIsNone(summary["models"][0]["review_pass_rate"])
        self.assertEqual(save.call_args.args[0], "fixture")
        self.assertEqual(save.call_args.kwargs["home"], self.home)


    def test_plan_only_can_create_missing_parent_directories(self):
        dest = self.root / "new" / "nested" / "out"
        report = tune_sweep.run_sweep(self.spec, out_dir=dest, root=self.root, home=self.home, dry_run=True)
        self.assertTrue(dest.is_dir())
        self.assertEqual(report["planned_jobs"], 1)


class ModelFetchContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.fetch = model_fetch
        self.asc = "a" * 40

    def test_fetch_settings_policy_tokens_and_storage_reports(self):
        import os
        import setup_settings

        path = self.home / "fetch.json"
        path.write_text(json.dumps({"huggingface": {"token": " sample "}, "civitai_token": " other ",
                                    "prefs": {"legacy": " example "}}), encoding="utf-8")
        self.assertEqual(self.fetch.read_token("huggingface", path, home=self.home), "sample")
        self.assertEqual(self.fetch.read_token("civitai", path, home=self.home), "other")
        self.assertEqual(self.fetch.read_token("huggingface", path, "prefs.legacy", home=self.home), "example")
        self.assertEqual(self.fetch.read_token("unknown", path, home=self.home), "")
        path.write_text("[]", encoding="utf-8")
        self.assertEqual(self.fetch._read_settings_doc(path, home=self.home), {})
        override = self.home / "override.json"
        override.write_text('{"answers":{"downloads":{"value":"ask_each_time"},"model_storage_gb":1}}')
        with (mock.patch.dict(os.environ, {"ARTPIPE_SETUP_FILE": str(override)}),
              mock.patch.object(setup_settings, "load", return_value={}),
              mock.patch.object(self.fetch, "count_models_bytes", return_value=123456789)):
            self.assertEqual(self.fetch.load_setup_policy(self.home), {"downloads": "ask_each_time", "model_storage_gb": 1})
            with self.assertRaises(self.fetch.FetchPolicyError) as confirm:
                self.fetch.check_download_policy("sample/item", home=self.home, needed_bytes=237)
            self.assertEqual((confirm.exception.code, confirm.exception.action, confirm.exception.download_bytes),
                             ("confirm_download", "confirm_with_user", 237))
            self.assertEqual(self.fetch.check_download_policy("sample/item", home=self.home, dev=True), {
                "allowed": True, "mode": "dev", "current_models_bytes": 123456789, "current_models_gb": .115,
                "model_storage_gb": None, "limit_bytes": None,
            })
            with self.assertRaises(self.fetch.FetchPolicyError) as denied:
                self.fetch.check_download_policy("sample/item", home=self.home, user_confirmed=True,
                                                 needed_bytes=1_000_000_000)
            self.assertEqual(denied.exception.code, "storage_limit_exceeded")
            self.assertIn("0.931 GiB", str(denied.exception))
            self.assertEqual(self.fetch.check_download_policy("sample/item", home=self.home,
                                                             user_confirmed=True)["limit_bytes"], 2**30)

    def test_fetch_extracts_pinned_license_and_publisher_hints(self):
        names = ("cc-by-sa-4.0", "creativeml-openrail-m", "openrail++")
        for name in names:
            with self.subTest(name=name):
                result = self.fetch._extract_hf_license({"tags": [f"license:{name}"]}, "fixture/model", self.asc, set(), "")
                self.assertEqual(result["name"], name)
                self.assertNotIn("fixture/model", result["url"])
        license_ = self.fetch._extract_hf_license({}, "fixture/klein-9b", self.asc, set(), "")
        self.assertEqual(license_["name"], "flux-non-commercial-license")
        self.assertTrue(license_["url"].endswith("/LICENSE.md"))
        with mock.patch.object(self.fetch, "_http_text_head", return_value=" License text \n Further terms \n") as text:
            lic = self.fetch._extract_hf_license({"cardData": {"license": "other"}}, "fixture/model", self.asc, {"LICENSE"}, "")
            self.assertEqual((lic["summary"], lic["url"]),
                             ("License text Further terms", f"https://huggingface.co/fixture/model/blob/{self.asc}/LICENSE"))
            text.assert_called_once_with(f"https://huggingface.co/fixture/model/resolve/{self.asc}/LICENSE",
                                         token="", max_bytes=12000)

        body = {"sha": self.asc, "siblings": [{"rfilename": "Model export.safetensors",
                                              "lfs": {"size": 437, "sha256": "B" * 64}}],
                "tags": ["base_model:lab/z-image", "controlnet"], "cardData": {
                    "license_name": "Local terms", "license_link": "/terms.md", "instance_prompt": ["sun", "arch"],
                }}
        with mock.patch.object(self.fetch, "_http_json", return_value=body) as request:
            resolved = self.fetch.resolve_huggingface({"repo": "fixture/model", "revision": "dev/ref"}, token="sample")
        request.assert_called_once_with("https://huggingface.co/api/models/fixture/model/revision/dev%2Fref?blobs=true",
                                        token="sample")
        self.assertEqual((resolved["trigger_words"], resolved["hinted_base"], resolved["hinted_type"],
                          resolved["expected_bytes"], resolved["expected_sha256"]),
                         (["sun", "arch"], "zimage", "controlnet", 437, "b" * 64))
        self.assertEqual(resolved["download_url"], f"https://huggingface.co/fixture/model/resolve/{self.asc}/Model%20export.safetensors")
        self.assertEqual(resolved["license"]["url"], f"https://huggingface.co/fixture/model/blob/{self.asc}/terms.md")
        for kind, expected in (("VAE", "vae"), ("UpScaler", "upscaler"), ("LoCon", "lora")):
            self.assertEqual(self.fetch._normalize_civitai_type(kind), expected)
        self.assertEqual(self.fetch._normalize_base("LAB/z_image"), "zimage")
        self.assertEqual(self.fetch._normalize_base("fixture/SD 1.5"), "sd15")
        self.assertEqual(self.fetch.parse_reference("civitai:v/614"), {"provider": "civitai", "version_id": 614})

    def test_fetch_civitai_metadata_prefers_primary_files_and_keeps_upstream_details(self):
        version = {"id": 21, "modelId": 13, "name": "New", "baseModel": "z_image", "trainedWords": ["sun,flower"],
                   "description": "MIT License", "model": {"name": "fallback", "type": "LoRA"}, "files": [
                       {"name": "small.safetensors"},
                       {"metadata": {"format": "SafeTensor"}, "primary": True, "sizeKB": 8.125,
                        "hashes": {"SHA256": "C" * 64}, "downloadUrl": "https://example.invalid/large.safetensors"},
                   ]}
        model = {"name": "Example asset", "type": "VAE", "allowCommercialUse": ["Image", "Rent"],
                 "description": "1.2", "allowDerivatives": True,
                 "allowDifferentLicense": False, "allowNoCredit": False}

        def upstream(endpoint, **opts):
            return version if endpoint.endswith("21") else model

        with mock.patch.object(self.fetch, "_civitai_json", side_effect=upstream):
            resolved = self.fetch.resolve_civitai({"version_id": 21}, home=self.home)
        self.assertEqual((resolved["model_id"], resolved["version_id"], resolved["title"], resolved["suggested_id"]),
                         (13, 21, "Example asset (New)", "example-asset-new"))
        self.assertEqual((resolved["expected_bytes"], resolved["approx_bytes"], resolved["expected_sha256"]),
                         (None, 8320, "c" * 64))
        self.assertEqual((resolved["leaf_name"], resolved["hinted_type"], resolved["hinted_base"]),
                         ("civitai_21.safetensors", "vae", "zimage"))
        self.assertEqual(resolved["license"]["name"], "MIT License")
        self.assertIn("allowCommercialUse=Image,Rent", resolved["license"]["summary"])
        self.assertEqual(resolved["trigger_words"], ["sun", "flower"])
        self.assertEqual(resolved["source_url"], "https://civitai.com/models/13?modelVersionId=21")
        version["name"] = "n" * 650
        with mock.patch.object(self.fetch, "_civitai_json", side_effect=upstream):
            metadata = self.fetch.resolve_civitai({"version_id": 21}, home=self.home)
        self.assertEqual(len(metadata["license"]["summary"]), 600)

    def test_fetch_type_normalization_and_configured_device_selection_use_inventory_only(self):
        import host_info

        inv = {"os": "fixture-os", "arch": "arm64", "python": "3.12.0", "cpu_threads": 8, "ram_mib": 20000}
        fixtures = [{"name": "CPU fixture", "type": "cpu", "free_mib": 12000},
                    {"name": "Quadro fixture", "vram_mib": 4096, "free_mib": 3002.4},
                    {"name": "Radeon fixture", "vram_mib": 8192, "free_mib": 7040.6},
                    {"name": "MPS fixture", "vram_mib": 32768, "shared_memory": True}]
        with mock.patch.object(host_info, "inventory", return_value=inv):
            for selector, expected in (
                (None, ("unconfigured_multi_gpu", None, None, None)),
                ("cpu", ("configured", "CPU fixture", "cpu", 12000)),
                ("0", ("configured", "Quadro fixture", "cuda", 3002)),
                ("rocm:0", ("configured", "Radeon fixture", "rocm", 7041)),
                ("mps fixture", ("configured", "MPS fixture", "mps", None)),
                ("3", ("configured_device_missing", None, None, None)),
                ("type-missing", ("configured_device_missing", None, None, None)),
                ("fixture", ("ambiguous_configured_device", None, None, None)),
            ):
                with self.subTest(selector=selector), mock.patch.object(self.fetch, "_configured_gpu_selector", return_value=selector):
                    found = self.fetch.resolve_configured_device(self.home, devices=fixtures)
                    dev = found["device"] or {}
                    actual = (found["selection_status"], dev.get("name"), dev.get("type"), found["free_vram_mib"])
                    self.assertEqual(actual, expected)
                    report = self.fetch.check_configured_device_fit(4096, home=self.home, devices=fixtures)
                    if selector == "cpu":
                        self.assertFalse(report["fits_configured_device"])
                        self.assertIn("cpu_only_device", report["warnings"][0])
                    elif selector == "0":
                        self.assertTrue(report["fits_configured_device"])
                    elif selector == "3":
                        self.assertIn("gpu_device='3'", report["warnings"][0])
                    elif selector is None:
                        self.assertIn("Quadro fixture (4096 MiB), 2:Radeon fixture", report["warnings"][0])
            with mock.patch.object(self.fetch, "_configured_gpu_selector", return_value="cpu"):
                fallback = self.fetch.resolve_configured_device(self.home, devices=fixtures[1:])
                self.assertEqual(fallback["device"], {"name": "cpu (fixture-os/arm64)", "type": "cpu",
                                                      "vram_mib": None, "shared_memory": True})
            with mock.patch.object(self.fetch, "_configured_gpu_selector", return_value=None):
                found = self.fetch.resolve_configured_device(self.home, devices=[fixtures[0]])
                self.assertEqual(found["selection_status"], "cpu_only")
                lock = self.home / "comfyui.lock.json"
                lock.write_text('{"comfyui":{"commit":" abc "}}')
                fingerprint = self.fetch.build_host_fingerprint(self.home, code_root=self.home, devices=[fixtures[1]])
                self.assertEqual((fingerprint["python"], fingerprint["comfyui_commit"]), ("3.12.0", "abc"))
        self.assertEqual(self.fetch.estimate_vram_mib("denoiser", "klein", 2 * 1048576 + 1), 7741)

    def test_fetch_registered_records_and_next_actions_keep_only_relative_files(self):
        self.assertEqual(self.fetch._use_hint("guide", {"type": "controlnet"}),
                         {"step_fields": {"kind": "pose", "controlnet": "guide"},
                          "derive_cmd": "./art derive JOB --model guide"})
        self.assertEqual(self.fetch._use_hint("variant", {"type": "checkpoint", "profile": "profile.json"}),
                         {"step_fields": {"model": "variant"}, "derive_cmd": "./art derive JOB --model variant"})
        self.assertEqual(self.fetch._tune_hint("guide", {"type": "controlnet"}), {})
        self.assertEqual(self.fetch._tune_hint("variant", {"type": "denoiser"}), {"next": "./art tune variant --plan-only"})
        clean = self.fetch._sanitize_fetched_record({"vram_mib": 500, "path": "models/fixture.safetensors",
                                                     "abs_path": str(self.home / "secret"),
                                                     "use": {"supplied_path": str(self.home / "secret")}})
        self.assertTrue(clean["vram_estimated"])
        self.assertEqual(clean["use"]["supplied_path"], "models/fixture.safetensors")
        self.assertNotIn(str(self.home), json.dumps(clean))
        text = self.home / "LICENSES.md"
        text.write_text("# Fixture\n")
        rec = {"id": "test", "sha256": "d" * 64, "license": {"name": "MIT", "url": "https://example.invalid/license"},
               "path": "models/sample.safetensors", "version": "1", "bytes": 1877,
               "source_url": "https://example.invalid/pinned"}
        self.assertTrue(self.fetch.append_license_log(text, rec))
        snap = text.read_text()
        self.assertIn("| [MIT](https://example.invalid/license) | 1,877 |", snap)
        self.assertFalse(self.fetch.append_license_log(text, rec))
        self.assertEqual(text.read_text(), snap)

    def test_fetch_resumes_verified_test_stream_and_reuses_license_record(self):
        self.assertIn("lora", self.fetch.SLOT_FOLDERS)
        fixture = make_safetensors_bytes({"lora_unet_a.lora_up.weight": ("F32", [1, 1], b"\0" * 4)})
        resolved = {"provider": "civitai", "title": "Test model", "version": "3", "hinted_type": "lora",
                    "source_url": "https://example.invalid/model", "download_url": "https://example.invalid/model.safetensors",
                    "leaf_name": "model.safetensors", "suggested_id": "fixture",
                    "expected_bytes": len(fixture), "expected_sha256": hashlib.sha256(fixture).hexdigest(),
                    "license": {"name": "MIT", "url": "https://example.invalid/license"}}
        first = _FakeHTTPResponse(fixture[:28], headers={"Content-Length": str(len(fixture))})
        first.read = mock.Mock(wraps=first.read)
        rest = _FakeHTTPResponse(fixture[28:])
        rest.status = 206
        opts = {"home": self.home, "dev": True, "reserve_bytes": 0, "write_license": True,
                "license_doc_path": self.home / "LICENSES.md"}
        opts["license_doc_path"].write_text("# Fixture\n")
        with (mock.patch.object(self.fetch, "_opener") as opener,
              mock.patch.object(self.fetch, "resolve_reference", return_value=(resolved, "fixture-token")),
              mock.patch.object(self.fetch, "check_configured_device_fit", return_value={"fits_configured_device": None}) as fit,
              mock.patch.object(self.fetch, "build_host_fingerprint", return_value={"fixture": True}),
              mock.patch.object(self.fetch, "check_download_policy", wraps=self.fetch.check_download_policy) as policy,
              mock.patch.object(self.fetch.time, "sleep") as sleep):
            opener.return_value.open.side_effect = [first, rest]
            report = self.fetch.fetch("civitai:13", **opts)
            self.assertEqual(report["downloaded_bytes"], len(fixture))
            self.assertIsNone(policy.call_args_list[0].kwargs["needed_bytes"])
            first.read.assert_has_calls([mock.call(4194304), mock.call(4194304)])
            self.assertEqual(report["model"]["path"], "comfyui/models/loras/fixture/model.safetensors")
            self.assertEqual((self.home / report["model"]["path"]).read_bytes(), fixture)
            net = opener.return_value.open.call_args_list
            self.assertEqual([c.kwargs["timeout"] for c in net], [120, 120])
            self.assertEqual(net[1].args[0].get_header("Range"), "bytes=28-")
            self.assertEqual(net[1].args[0].get_header("Authorization"), "Bearer fixture-token")
            # time is the shared module: subprocess waits under load also poll time.sleep with short delays.
            self.assertEqual([c for c in sleep.call_args_list if c.args[0] >= 1], [mock.call(1)])
            self.assertEqual(fit.call_args.args[0], report["model"]["vram_mib"])
            self.assertTrue(report["model"]["license_logged"])
            with mock.patch.object(self.fetch, "append_license_log", wraps=self.fetch.append_license_log) as license_log:
                reused = self.fetch.fetch("civitai:13", **opts)
                self.assertTrue(reused["reused"])
                license_log.assert_called_once()
                self.assertEqual(fit.call_args.args[0], reused["model"]["vram_mib"])
                self.assertTrue(self.fetch.fetch("civitai:13", model_id="fixture", **opts)["reused"])
        self.assertEqual(opener.return_value.open.call_count, 2)
        self.assertEqual(list((self.home / "data/artpipe/models/staging").iterdir()), [])
        log = json.loads((self.home / self.fetch.DOWNLOAD_LOG).read_text())
        self.assertEqual((log["status"], log["sha256"]), ("verified", resolved["expected_sha256"]))
        self.assertNotIn("fixture-token", json.dumps(log))

    def test_fetch_license_row_stays_in_the_fetched_model_table(self):
        doc = self.home / "LICENSES.md"
        body = ("# Fixture\n\n## Fetched 2D character evaluation models\n\n"
                "| Local path and pinned source | License | Bytes | SHA-256 |\n"
                "|---|---|---:|---|\n")
        after = "\nThe current weights have separate notes.\n\n## Other downloads\n\nOther notes.\n"
        doc.write_text(body + after, encoding="utf-8")
        record = {"id": "fixture", "sha256": "d" * 64, "license": {"name": "MIT"},
                  "path": "models/fixture.safetensors", "version": "1", "bytes": 16,
                  "source_url": "https://example.invalid/weights"}
        self.assertTrue(self.fetch.append_license_log(doc, record))
        text = doc.read_text(encoding="utf-8")
        self.assertTrue(text.endswith(after), text)
        self.assertTrue(text.removeprefix(body).startswith("| [models/fixture.safetensors]"), text)

    def test_fetch_license_section_without_a_table_gets_one(self):
        doc = self.home / "LICENSES.md"
        doc.write_text("# Fixture\n\n## Fetched 2D character evaluation models\n\nNotes.\n\n## Other downloads\n", encoding="utf-8")
        record = {"id": "fixture", "sha256": "d" * 64, "license": {"name": "MIT"}, "path": "models/fixture.safetensors",
                  "version": "1", "bytes": 16, "source_url": "https://example.invalid/weights"}
        self.assertTrue(self.fetch.append_license_log(doc, record))
        section = doc.read_text(encoding="utf-8").partition("Notes.\n\n")[2].partition("\n\n## Other downloads\n")[0].splitlines()
        self.assertEqual([line[:7] for line in section], ["| Local", "|---|--", "| [mode"])

    def test_fetch_rejects_inconsistent_content_length_and_honors_reserve(self):
        fixture = make_safetensors_bytes({"fixture.weight": ("F32", [1], b"\0" * 4)})
        resolved = {"provider": "huggingface", "title": "Example", "version": "3", "hinted_type": "checkpoint",
                    "source_url": "https://example.invalid/model", "download_url": "https://example.invalid/model.safetensors",
                    "leaf_name": "model.safetensors", "suggested_id": "fixture",
                    "expected_bytes": len(fixture) + 1, "expected_sha256": None, "license": {"name": "MIT"}}
        with (mock.patch.object(self.fetch, "resolve_reference", return_value=(resolved, "")),
              mock.patch.object(self.fetch, "_opener") as opener,
              mock.patch.object(self.fetch.shutil, "disk_usage", return_value=mock.Mock(free=len(fixture) + 1))):
            with self.assertRaisesRegex(RuntimeError, "reserve"):
                self.fetch.fetch("hf:fixture/model", home=self.home, dev=True, reserve_bytes=1)
            opener.assert_not_called()
            opener.return_value.open.return_value = _FakeHTTPResponse(fixture)
            with self.assertRaisesRegex(ValueError, f"Content-Length {len(fixture)} disagrees with expected {len(fixture)+1}"):
                self.fetch.fetch("hf:fixture/model", home=self.home, dev=True, reserve_bytes=0)
        self.assertEqual(list((self.home / "data/artpipe/models/staging").iterdir()), [])
        log = json.loads((self.home / self.fetch.DOWNLOAD_LOG).read_text())
        self.assertEqual(log["status"], "failed")

    def test_fetch_rejects_a_different_source_for_an_existing_id(self):
        fixture = make_safetensors_bytes({"fixture.weight": ("F32", [1], b"\0" * 4)})
        first = {"provider": "huggingface", "title": "Fixture", "version": self.asc,
                 "source_url": f"https://huggingface.co/fixture/one/blob/{self.asc}/model.safetensors",
                 "download_url": f"https://huggingface.co/fixture/one/resolve/{self.asc}/model.safetensors",
                 "leaf_name": "model.safetensors", "suggested_id": "fixture",
                 "expected_bytes": len(fixture), "expected_sha256": None, "license": {"name": "MIT"}}
        second = {**first, "source_url": first["source_url"].replace("/one/", "/two/"),
                  "download_url": first["download_url"].replace("/one/", "/two/")}
        options = {"home": self.home, "dev": True, "reserve_bytes": 0}
        with (mock.patch.object(self.fetch, "resolve_reference", side_effect=[(first, ""), (second, ""), (second, "")]),
              mock.patch.object(self.fetch, "_opener") as opener,
              mock.patch.object(self.fetch, "check_configured_device_fit", return_value={}),
              mock.patch.object(self.fetch, "build_host_fingerprint", return_value={})):
            opener.return_value.open.return_value = _FakeHTTPResponse(fixture)
            installed = self.fetch.fetch("hf:fixture/one", model_id="fixture", **options)
            self.assertTrue(self.fetch.fetch(first["source_url"], model_id="fixture", **options)["reused"])
            for id_ in ("fixture", None):
                with self.subTest(model_id=id_), self.assertRaisesRegex(ValueError, "already exists with different files"):
                    self.fetch.fetch("hf:fixture/two", model_id=id_, **options)
            opener.return_value.open.assert_called_once()
        self.assertEqual((self.home / installed["model"]["path"]).read_bytes(), fixture)

    def test_fetch_reuses_the_same_file_offline_and_after_an_upstream_commit(self):
        fixture = make_safetensors_bytes({"fixture.weight": ("F32", [1], b"\0" * 4)})
        first = {"provider": "huggingface", "title": "Fixture", "version": self.asc,
                 "source_url": f"https://huggingface.co/fixture/one/blob/{self.asc}/sub/model.safetensors",
                 "download_url": f"https://huggingface.co/fixture/one/resolve/{self.asc}/sub/model.safetensors",
                 "leaf_name": "model.safetensors", "suggested_id": "fixture", "expected_bytes": len(fixture),
                 "expected_sha256": hashlib.sha256(fixture).hexdigest(), "license": {"name": "MIT"}}
        moved = {**first, "source_url": first["source_url"].replace(self.asc, "f" * 40),
                 "download_url": first["download_url"].replace(self.asc, "f" * 40)}
        options = {"home": self.home, "dev": True, "reserve_bytes": 0}
        with (mock.patch.object(self.fetch, "resolve_reference", side_effect=[(first, ""), (moved, "")]) as resolve,
              mock.patch.object(self.fetch, "_opener") as opener,
              mock.patch.object(self.fetch, "check_configured_device_fit", return_value={}),
              mock.patch.object(self.fetch, "build_host_fingerprint", return_value={})):
            opener.return_value.open.return_value = _FakeHTTPResponse(fixture)
            self.fetch.fetch("hf:fixture/one", model_id="fixture", **options)
            for ref in ("hf:fixture/one", "fixture/one/sub/model.safetensors", f"hf:fixture/one@{self.asc}"):
                with self.subTest(ref=ref):
                    self.assertTrue(self.fetch.fetch(ref, model_id="fixture", **options)["reused"])
            resolve.assert_called_once()
            self.assertTrue(self.fetch.fetch("hf:fixture/one", **options)["reused"])
            opener.return_value.open.assert_called_once()
        record = {"source_url": first["source_url"]}
        for ref in ("hf:fixture/one/other.safetensors", "hf:fixture/one@v2", "hf:fixture/two", "civitai:12"):
            self.assertFalse(self.fetch._asks_for(ref, record), ref)
        civitai = {"source_url": "https://civitai.com/models/12?modelVersionId=34"}
        self.assertEqual([self.fetch._asks_for(ref, civitai) for ref in ("civitai:12", "civitai:version/34", "civitai:12@35")],
                         [True, True, False])

    def test_fetch_can_retry_when_required_loader_link_creation_fails(self):
        payload = make_safetensors_bytes({"fixture.weight": ("F32", [1], b"\0" * 4)})
        source = "https://example.invalid/model"
        resolved = {"provider": "huggingface", "title": "Fixture", "version": "1",
                    "source_url": source, "download_url": source + ".safetensors",
                    "leaf_name": "model.safetensors", "suggested_id": "fixture",
                    "expected_bytes": len(payload), "expected_sha256": None, "license": {"name": "MIT"}}
        slot = self.home / "comfyui/models/checkpoints"
        slot.mkdir(parents=True)
        options = {"home": self.home, "model_type": "checkpoint", "dev": True, "reserve_bytes": 0}
        with (mock.patch.object(self.fetch, "resolve_reference", return_value=(resolved, "")),
              mock.patch.object(self.fetch, "_opener") as opener):
            opener.return_value.open.side_effect = lambda *args, **kwargs: _FakeHTTPResponse(payload)
            with (mock.patch.object(Path, "symlink_to", side_effect=PermissionError("link unavailable")),
                  self.assertRaisesRegex(PermissionError, "link unavailable")):
                self.fetch.fetch("hf:fixture/model", **options)
            self.assertFalse((self.home / "models/checkpoints/fixture").exists())
            self.assertFalse((slot / "fixture").exists())
            self.assertFalse(self.fetch.fetched_records(self.home))

            # The shared store is already visible to a managed installation.
            with (mock.patch.object(self.fetch.paths, "shared_models", return_value=self.home / "models/checkpoints"),
                  mock.patch.object(Path, "symlink_to", side_effect=PermissionError("link unavailable")) as link):
                saved = self.fetch.fetch("hf:fixture/model", **options)
                link.assert_not_called()
        self.assertEqual((self.home / saved["model"]["path"]).read_bytes(), payload)

    def test_fetch_links_the_file_into_a_loader_folder_on_another_drive(self):
        payload = make_safetensors_bytes({"fixture.weight": ("F32", [1], b"\0" * 4)})
        source = "https://example.invalid/model"
        resolved = {"provider": "huggingface", "title": "Fixture", "version": "1", "source_url": source,
                    "download_url": source + ".safetensors", "leaf_name": "model.safetensors", "suggested_id": "fixture",
                    "expected_bytes": len(payload), "expected_sha256": None, "license": {"name": "MIT"}}
        with tempfile.TemporaryDirectory() as drive:
            (self.home / "comfyui/models").mkdir(parents=True)
            try:
                (self.home / "comfyui/models/checkpoints").symlink_to(drive, target_is_directory=True)
            except OSError:
                self.skipTest("symbolic links are not allowed here")
            with (mock.patch.object(self.fetch, "resolve_reference", return_value=(resolved, "")),
                  mock.patch.object(self.fetch, "_opener") as opener):
                opener.return_value.open.return_value = _FakeHTTPResponse(payload)
                self.fetch.fetch("hf:fixture/model", home=self.home, model_type="checkpoint", dev=True, reserve_bytes=0)
            self.assertEqual((Path(drive) / "fixture/model.safetensors").read_bytes(), payload)

    def test_fetch_slug_model_metadata_fallbacks_and_optional_fields(self):
        self.assertEqual(self.fetch._slug("17 texture"), "m-17-texture")
        self.assertEqual(self.fetch.parse_reference("civitai:13@21"), {
            "provider": "civitai", "model_id": 13, "version_id": 21,
        })
        self.assertEqual(self.fetch._extract_hf_license({}, "fixture/plain", self.asc, set(), "")["name"], "unlisted")
        lic = self.fetch._extract_hf_license({"tags": ["license:custom:with-terms"]}, "fixture/plain", self.asc, set(), "")
        self.assertEqual(lic["name"], "custom:with-terms")
        doc = {"sha": self.asc, "siblings": [{"rfilename": "sample.safetensors", "size": "unknown"}],
               "cardData": {"license": "mit"}}
        with mock.patch.object(self.fetch, "_http_json", return_value=doc):
            info = self.fetch.resolve_huggingface({"repo": "fixture/sample", "revision": "main"})
        self.assertEqual((info["expected_bytes"], info["expected_sha256"], info["trigger_words"]), (None, None, []))
        with mock.patch.object(self.fetch, "load_setup_policy", return_value={"downloads": "yes", "model_storage_gb": 1}):
            with mock.patch.object(self.fetch, "count_models_bytes", return_value=2**30):
                result = self.fetch.check_download_policy("fixture/model", home=self.home, needed_bytes=None)
                with self.assertRaisesRegex(self.fetch.FetchPolicyError, "size is unknown"):
                    self.fetch.check_download_policy("fixture/model", home=self.home, needed_bytes=0)
        self.assertEqual(result["limit_bytes"], result["current_models_bytes"])
        self.assertIsNone(self.fetch._runtime_profile("variant", {"type": "lora", "base_model": "sdxl"}))
        self.assertEqual(self.fetch.estimate_vram_mib("denoiser", "zimage", 1), 7739)
        self.assertEqual(self.fetch.format_device_record({"name": "generic", "type": "XPU"})["type"], "xpu")
        self.assertEqual(self.fetch.format_device_record({"name": "Radeon fixture"})["type"], "rocm")
        self.assertEqual(self.fetch.format_device_record({"name": "generic"})["type"], "unknown")
        self.assertTrue(self.fetch.format_device_record({"name": "MPS fixture", "type": "mps"})["shared_memory"])
        self.assertEqual(self.fetch.format_device_record({"name": "MPS fixture", "type": "mps",
                                                          "shared_memory": False})["shared_memory"], False)

    def test_fetch_inspection_uses_a_size_scaled_isolated_timeout(self):
        from types import SimpleNamespace

        model = self.home / "fixture.safetensors"
        runner = mock.Mock(return_value=SimpleNamespace(returncode=0, stdout='{"bytes": 9}', stderr=""))
        with mock.patch.object(Path, "stat", return_value=SimpleNamespace(st_size=200 * 10 * 1048576)):
            with mock.patch.object(model_fetch.subprocess, "run", runner):
                self.assertEqual(self.fetch.inspect_safetensors_isolated(model), {"bytes": 9})
        self.assertEqual(runner.call_args.args[0][:5], [sys.executable, "-I", "-S", "-B", "-c"])
        self.assertEqual(runner.call_args.args[0][-1], str(model))
        self.assertEqual(runner.call_args.kwargs, {"env": REPORTING_OFF, "capture_output": True, "text": True, "timeout": 380})

    def test_fetch_limits_retries_and_reports_permission_and_format_failures(self):
        import urllib.error

        resolved = {"provider": "civitai", "title": "Fixture", "version": "3",
                    "source_url": "https://example.invalid/source", "download_url": "https://example.invalid/artifact.safetensors",
                    "leaf_name": "model.safetensors", "suggested_id": "fixture",
                    "expected_bytes": 73, "expected_sha256": None, "license": {"name": "MIT"}}
        with (mock.patch.object(self.fetch, "resolve_reference", return_value=(resolved, "")),
              mock.patch.object(self.fetch, "_opener") as opener,
              mock.patch.object(self.fetch.time, "sleep") as sleep):
            stream = opener.return_value.open
            stream.side_effect = lambda *a, **k: _FakeHTTPResponse(b"", headers={
                "Content-Length": "73", "Content-Disposition": 'attachment; filename="model.safetensors"',
            })
            with self.assertRaisesRegex(OSError, "Incomplete download"):
                self.fetch.fetch("civitai:3", home=self.home, dev=True)
            self.assertEqual(stream.call_count, 6)
            self.assertEqual(sleep.call_args_list, [mock.call(i) for i in (1, 3, 5, 7, 8)])
            sleep.reset_mock()
            broken = _FakeHTTPResponse(b"", headers={"Content-Length": "73"})
            broken.read = mock.Mock(side_effect=[b"sample", OSError("interrupted")])
            resumed = _FakeHTTPResponse(b"")
            resumed.status = 206
            resumed.read = mock.Mock(side_effect=OSError("still interrupted"))
            stream.side_effect = [broken, resumed, resumed, resumed, resumed, resumed]
            with self.assertRaisesRegex(OSError, "still interrupted"):
                self.fetch.fetch("civitai:3", home=self.home, dev=True)
            self.assertEqual(sleep.call_args_list, [mock.call(i) for i in (1, 3, 5, 7, 8)])
            disp = 'attachment; filename="' + "p" * 130 + '.txt"'
            stream.side_effect = lambda *a, **k: _FakeHTTPResponse(b"", headers={"Content-Disposition": disp})
            with self.assertRaises(ValueError) as rejected:
                self.fetch.fetch("civitai:3", home=self.home, dev=True)
            self.assertEqual(str(rejected.exception),
                             f"Technical safety check failed: Content-Disposition is not .safetensors ({disp[:120]})")
            stream.side_effect = urllib.error.HTTPError(resolved["download_url"], 403, "access required", {}, None)
            with self.assertRaisesRegex(PermissionError, "Gated file on civitai .*configure 'civitai_token'"):
                self.fetch.fetch("civitai:3", home=self.home, dev=True)
        trials = [json.loads(line) for line in (self.home / self.fetch.DOWNLOAD_LOG).read_text().splitlines()]
        self.assertEqual([entry["status"] for entry in trials], ["failed"] * 4)
        self.assertEqual(list((self.home / "data/artpipe/models/staging").iterdir()), [])


    def test_fetch_base_precedence_preserves_explicit_family_and_defaults(self):
        fixture = make_safetensors_bytes({"lora_unet_a.lora_up.weight": ("F32", [1, 1], b"\0" * 4)})
        resolved = {"provider": "huggingface", "title": "Fixture", "version": "1", "hinted_type": "lora",
                    "source_url": "https://example.invalid/source", "download_url": "https://example.invalid/model.safetensors",
                    "leaf_name": "model.safetensors", "suggested_id": "fixture", "expected_bytes": len(fixture),
                    "expected_sha256": None, "license": {"name": "MIT"}}
        for model_id, base, expected in (("custom", "fixture-family", "fixture-family"), ("default", None, "sdxl")):
            with (self.subTest(base=base), mock.patch.object(self.fetch, "resolve_reference", return_value=(resolved, "")),
                  mock.patch.object(self.fetch, "_opener") as opener,
                  mock.patch.object(self.fetch, "check_configured_device_fit", return_value={}),
                  mock.patch.object(self.fetch, "build_host_fingerprint", return_value={})):
                opener.return_value.open.return_value = _FakeHTTPResponse(fixture)
                result = self.fetch.fetch("hf:fixture/model", model_id=model_id, base_model=base, dev=True, home=self.home)
                self.assertEqual(result["model"]["base_model"], expected)


class ModelTaskContractTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.home = self.root / "runtime"
        self.kwargs = {"root": self.root, "home": self.home}

    def write_fixture(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_defaults_and_sorting(self):
        doc = model_tasks.load_tasks(**self.kwargs)
        self.assertEqual(doc["schema"], "artpipe.character2d_tasks/1")
        self.assertRegex(doc["updated"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertEqual(tuple(doc["tasks"]), model_tasks.KNOWN_TASKS)
        self.assertEqual(model_tasks.KNOWN_TASKS,
                         ("base_image", "hand_repair", "crop_repair", "turn_step", "expression"))
        self.assertEqual(doc["tasks"]["crop_repair"], {
            "description": "Local element, garment, ornament or seam crop repair in place",
            "kind": "edit", "default": "klein", "recommended": "klein", "models": [],
        })
        self.assertEqual(doc["tasks"]["turn_step"]["default"], "klein")
        entries = [
            {"id": "untested", "tested": 0, "pass_rate": 1},
            {"id": "preliminary", "tested": 15, "pass_rate": 1, "preliminary": True},
            {"id": "narrow", "tested": 20, "cases_tested": 7, "pass_rate": 1},
            {"id": "missing-rate", "tested": 8, "gpu_seconds": 1},
            {"id": "solid", "tested": 8, "pass_rate": .5},
            {"id": "weak-zero", "tested": 8, "pass_rate": 0, "gpu_seconds": 4},
        ]
        self.assertEqual([e["id"] for e in sorted(entries, key=model_tasks._sort_key)],
                         ["solid", "missing-rate", "weak-zero", "narrow", "preliminary", "untested"])
        self.assertEqual(model_tasks._sort_key(entries[0]), (0, 0, -1., 1., -0., 9999., "untested"))

    def test_overlay_labels_and_merges_only_actual_rows(self):
        sample_device = {"vendor": "fixture", "vram_gib": 6}
        prior_device = {"vendor": "prior"}
        checked = self.root / model_tasks.CHECKED_IN
        overlay = self.home / model_tasks.RUNTIME_OVERLAY
        self.write_fixture(checked, {
            "schema": model_tasks.SCHEMA, "updated": "2004-04-01",
            "tasks": {"base_image": {"default": "fixture", "models": [
                {"id": "timed", "gpu_seconds": 2},
                {"id": "labeled", "vram_mib": 80, "measured_on": prior_device},
                {"id": "undecided"},
            ]}},
        })
        self.write_fixture(overlay, {
            "updated": "2004-06-01", "host_fingerprint": "previous", "measured_on": sample_device,
            "tasks": {"base_image": {"models": [None, {}, {"id": "untimed", "vram_mib": 110}]},
                      "new_task": {"models": []}, "typed_task": {"kind": "edit"}, "invalid": None},
        })
        doc = model_tasks.load_tasks(**self.kwargs)
        self.assertEqual(doc["updated"], "2004-06-01")
        self.assertEqual(doc["overlay_host_fingerprint"], "previous")
        self.assertEqual(doc["tasks"]["base_image"]["recommended"], "fixture")
        rows = {row["id"]: row for row in doc["tasks"]["base_image"]["models"]}
        self.assertEqual(rows["timed"]["measured_on"], model_tasks.REFERENCE_BENCHMARK_DEVICE)
        self.assertEqual(set(rows["timed"]["measured_on"]), {"vendor", "type", "vram_gib", "arch", "shared_memory"})
        self.assertEqual(rows["labeled"]["measured_on"], prior_device)
        self.assertNotIn("measured_on", rows["undecided"])
        self.assertEqual(rows["untimed"]["measured_on"], sample_device)
        self.assertEqual(doc["tasks"]["new_task"], {
            "description": "new_task", "kind": "image", "default": "klein", "recommended": "klein", "models": [],
        })
        self.assertEqual(doc["tasks"]["typed_task"]["kind"], "edit")
        self.assertNotIn("invalid", doc["tasks"])
        self.assertEqual(model_tasks._merge_task({"models": [None, {}]}, {"recommended": "manual"}),
                         {"models": [], "recommended": "manual"})
        self.write_fixture(checked, {"schema": "other", "tasks": []})
        self.assertEqual(model_tasks.load_tasks(**self.kwargs)["schema"], model_tasks.SCHEMA)

    def test_host_detection_uses_offline_fallback_only_for_empty_inventory(self):
        import host_info
        import probe
        import setup_settings

        device = {"id": "fixture:0"}
        with (mock.patch.object(host_info, "inventory") as inventory,
              mock.patch.object(probe, "offline_devices", return_value=[device]) as offline,
              mock.patch.object(host_info, "annotate_devices", return_value=[device]) as annotate,
              mock.patch.object(setup_settings, "configured_gpu_device", return_value="chosen"),
              mock.patch.object(host_info, "resolve_device", return_value={"device": device}) as resolve,
              mock.patch.object(host_info, "host_fingerprint", return_value="fixture-fingerprint")):
            inventory.return_value = {"devices": [], "ram_mib": 1234}
            report = model_tasks._detect_host(self.home)
            offline.assert_called_once_with(ram_mib=1234)
            annotate.assert_called_once_with([device], os_name="linux", arch="x86_64")
            resolve.assert_called_once_with([device], "chosen", os_name="linux", arch="x86_64")
            self.assertEqual(report["devices"], [device])
            self.assertEqual(report["host_fingerprint"], "fixture-fingerprint")
            offline.reset_mock()
            inventory.return_value = {"devices": [device], "os": "windows", "arch": "arm64"}
            annotated = {"id": "fixture:0", "support": "ready"}
            annotate.return_value = [annotated]
            report = model_tasks._detect_host(self.home)
            offline.assert_not_called()
            annotate.assert_called_with([device], os_name="windows", arch="arm64")
            resolve.assert_called_with([annotated], "chosen", os_name="windows", arch="arm64")
            self.assertEqual(report["devices"], [annotated])

    def test_query_preserves_measurements_and_reports_fit(self):
        import host_info
        import setup_settings

        rows = [
            {"id": "uncertified", "tested": 8, "pass_rate": 1, "commercial_use": "no", "vram_mib": 12},
            {"id": "untested", "tested": 0, "pass_rate": 1, "commercial_use": "yes"},
            {"id": "profiled", "tested": 1, "pass_rate": .9, "commercial_use": "yes"},
            {"id": "installed", "tested": 1, "pass_rate": 0, "commercial_use": "yes", "installed": False},
        ]
        fixtures = {
            "updated": "2004-01-03", "overlay_host_fingerprint": "old",
            "tasks": {"turn_step": {"models": rows, "recommended": "uncertified"}},
        }
        device = {"id": "fixture:0", "name": "Example", "vram_mib": 15, "free_mib": 8}
        host = {"devices": [device], "disk_free_mib": 100, "host_fingerprint": "active"}
        storage = {"disk_free_mib": 30, "remaining_cap_mib": 45, "cap_exceeded": False}
        profile = {"budget": {"min_vram_mib": 28}}
        facts = {
            "profiled": {"costs": [{"method": "other", "vram_mib": 1}, {"method": "default", "vram_mib": 20}],
                         "installed": False, "weights_mib": 55, "missing_mib": 32},
            "installed": {"installed": True, "weights_mib": 11},
        }
        with (mock.patch.object(model_tasks, "load_tasks", return_value=fixtures),
              mock.patch.object(model_fetch, "load_setup_policy", return_value={"commercial_use": True}) as policy,
              mock.patch.object(setup_settings, "configured_gpu_device", return_value="chosen"),
              mock.patch.object(setup_settings, "storage_facts", return_value=storage) as get_storage,
              mock.patch.object(host_info, "resolve_device", return_value={
                  "ok": True, "configured": "chosen", "device": device,
              }) as resolve,
              mock.patch.object(profiles, "BASE", {"profiled", "installed"}),
              mock.patch.object(profiles, "_profile_names", return_value=[]),
              mock.patch.object(profiles, "metadata", return_value=profile),
              mock.patch.object(profiles, "locks", return_value=()),
              mock.patch.object(profiles, "facts", side_effect=lambda mid, *_: facts[mid])):
            def query():
                return model_tasks.query_tasks(["turn_step"], host=host, **self.kwargs)

            report = query()
            get_storage.assert_called_once_with(self.home, free_mib_override=100)
            resolve.assert_called_once_with([device], "chosen", os_name="linux", arch="x86_64")
            self.assertEqual(report["host"], {
                "configured_device": "chosen", "target_device": "fixture:0", "device_name": "Example",
                "vram_mib": 15, "free_mib": 8, "host_fingerprint": "active",
            })
            self.assertIs(report["ok"], True)
            self.assertEqual(report["updated"], "2004-01-03")
            self.assertEqual(report["commercial_use"], "yes")
            self.assertEqual(report["stale_overlay"], {
                "recorded_host_fingerprint": "old", "current_host_fingerprint": "active",
                "fix_cmd": "Remove stale data/artpipe/models/tasks_2d.json, or re-measure on this host with tools/dev/art-dev sweep from a dev checkout",
            })
            task = report["tasks"]["turn_step"]
            self.assertEqual((task["recommended"], task["best_any_license"]), ("profiled", "uncertified"))
            models = {m["id"]: m for m in task["models"]}
            self.assertEqual(models["profiled"], dict(rows[2], vram_mib=20, installed=False, weights_mib=55,
                                                       fits_device=False, fits_free_vram=False,
                                                       vram_deficit_mib=5, fits_storage=False))
            self.assertIs(models["installed"]["installed"], False)
            self.assertEqual(models["installed"]["vram_mib"], 28)
            self.assertEqual(models["installed"]["weights_mib"], 11)
            self.assertIs(models["installed"]["fits_storage"], True)
            self.assertIs(models["uncertified"]["fits_device"], True)
            self.assertIs(models["uncertified"]["fits_free_vram"], False)
            self.assertNotIn("vram_deficit_mib", models["uncertified"])

            storage["disk_free_mib"] = None
            resolve.return_value = {"ok": True, "mode": "configured_cpu", "device": None}
            policy.return_value = {"commercial_use": "unsure"}
            report = query()
            self.assertEqual(report["commercial_use"], "unsure")
            self.assertEqual(report["host"]["target_device"], "cpu")
            models = {m["id"]: m for m in report["tasks"]["turn_step"]["models"]}
            self.assertIs(models["profiled"]["fits_storage"], True)
            self.assertIs(models["profiled"]["fits_device"], False)
            self.assertIs(models["profiled"]["fits_free_vram"], False)
            self.assertIs(models["untested"]["fits_device"], True)
            self.assertIs(models["untested"]["fits_free_vram"], True)

            storage["cap_exceeded"] = True
            report = query()
            models = {m["id"]: m for m in report["tasks"]["turn_step"]["models"]}
            self.assertIs(models["profiled"]["fits_storage"], False)
            self.assertIs(models["installed"]["fits_storage"], True)
            resolve.return_value = {"ok": False, "code": "bad-device", "available_devices": [device]}
            report = query()
            self.assertEqual(report["host"]["device_error"], {
                "code": "bad-device", "available_devices": [device], "error": None, "fix_cmd": None,
            })
            self.assertTrue(all(m["fits_device"] is None and m["fits_free_vram"] is None
                                for m in report["tasks"]["turn_step"]["models"]))
            with self.assertRaisesRegex(ValueError, r"^Unknown 2D character task \['missing'\]; available: \['turn_step'\]$"):
                model_tasks.query_tasks(["missing"], host=host, **self.kwargs)

    def test_sweep_results_keep_limited_history_and_label_new_measurements(self):
        device = {"vendor": "example"}
        args = dict(self.kwargs, measured_on=device, host_fingerprint="history-host")
        for seconds in range(1, 8):
            entry = {"id": "fixture", "tested": 8, "cases_tested": 8, "pass_rate": .8, "gpu_seconds": seconds}
            result = model_tasks.record_sweep_results("Example task", [entry], **args)
        self.assertEqual(result, self.home / model_tasks.RUNTIME_OVERLAY)
        raw = result.read_text()
        self.assertTrue(raw.startswith('{\n  "schema":'))
        doc = json.loads(raw)
        self.assertEqual(doc["host_fingerprint"], "history-host")
        self.assertRegex(doc["updated"], r"^\d{4}-\d{2}-\d{2}$")
        task = doc["tasks"]["Example task"]
        self.assertEqual((task["kind"], task["default"], task["recommended"]), ("image", "klein", "fixture"))
        current, = task["models"]
        self.assertEqual(current["measured_on"], device)
        self.assertEqual([old["gpu_seconds"] for old in current["history"]], [6, 5, 4, 3, 2])
        self.assertTrue(all("history" not in old for old in current["history"]))
        self.assertIsNone(model_tasks._weaker_evidence({"cases_tested": 4}, {}))
        self.assertIsNone(model_tasks._weaker_evidence({}, {"cases_tested": 4}))
        self.assertEqual(model_tasks._weaker_evidence({"cases_tested": 3}, {"cases_tested": 4}),
                         "3 cases tested would replace 4")

        with (mock.patch.object(Path, "replace", autospec=True, side_effect=Path.replace) as replace,
              mock.patch.object(model_tasks, "datetime") as clock):
            clock.now.return_value.strftime.return_value = "2004-09-01"
            model_tasks.record_sweep_results("Example task", [current], **args)
        replace.assert_called_once_with(result.with_suffix(".json.tmp"), result)
        updated = json.loads(result.read_text())
        self.assertEqual(updated["updated"], "2004-09-01")
        self.assertEqual(updated["tasks"]["Example task"]["models"], [current])
        weaker = dict(current, cases_tested=2)
        conflicts = []
        model_tasks.record_sweep_results("Example task", [weaker], conflicts=conflicts, **args)
        self.assertEqual(conflicts[0]["reason"], "2 cases tested would replace 8")
        self.write_fixture(result, {"tasks": [], "old": "invalid overlay"})
        self.assertEqual(model_tasks.record_sweep_results("Example task", [entry], **args), result)
        recovered = json.loads(result.read_text())
        self.assertNotIn("old", recovered)
        self.assertEqual(recovered["tasks"]["Example task"]["models"], [dict(entry, measured_on=device)])


if __name__ == "__main__":
    unittest.main()
