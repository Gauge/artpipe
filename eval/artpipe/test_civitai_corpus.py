"""Offline corpus classification, transport, diversity and provenance checks."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import civitai_cache as cache
import civitai_corpus as corpus
import civitai_survey as survey


class CorpusTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))

    def test_classification_precedence_and_strict_agreement(self):
        for prompt, expected in [
            ("16-bit anime lantern", ("pixel_art", "object")),
            ("line art portrait", ("line_art", "character")),
            ("minimalist icon of a lantern", ("flat_vector", "object")),
            ("3d render of a lantern", ("toon_3d", "object")),
            ("watercolor forest landscape", ("painterly", "scene")),
            ("brush stroke by a lake", ("painterly", "character")),
            ("raw photo of mountains", ("photoreal", "scene")),
            ("photorealistic village", ("photoreal", "scene")),
            ("anime knight in a forest", ("cel_anime", "character")),
            (None, ("semi_real", "character")),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(corpus.infer_style_and_subject(prompt), expected)
        for prompt, tags, style, base, expected in [
            ("kettle", [], "photoreal", None, (False, None, [])),
            ("scenery in the hills", [], "cel_anime", "Illustrious", (True, "scene", ["anime", "cel shading"])),
            ("quiet vase on a shelf", [], "cel_anime", "Illustrious", (False, None, [])),
            ("scenery in the hills", [], "cel_anime", "SDXL", (False, None, [])),
            ("1girl wearing a coat", [], "cel_anime", "Illustrious", (True, "character", ["anime", "cel shading"])),
            ("line art of a lantern", [], "line_art", None, (True, "object", ["lineart", "ink", "monochrome"])),
            ("flat color lantern icon", [], "flat_vector", None, (True, "object", ["flat color", "vector"])),
            ("photorealistic vase", [" watercolor "], "photoreal", None, (False, None, [])),
            ("digital painting of a lantern", ["digital painting", "soft light", "study"], "semi_real", None,
             (True, "object", ["semi-realistic", "digital painting", "soft light"])),
            ("photorealistic forest", [], "photoreal", None, (True, "scene", ["photorealistic", "photography"])),
            ("photorealistic vase in a forest, isolated on white", [], "photoreal", None,
             (True, "object", ["photorealistic", "photography"])),
        ]:
            with self.subTest(strict=prompt, base=base):
                self.assertEqual(corpus.strict_one_style_and_subject(prompt, tags, target_style=style, base_model=base),
                                 expected)

    def test_default_exemplars_send_bounded_queries_for_every_style(self):
        with (patch.object(cache, "iter_entries", return_value=[]),
              patch.object(cache, "fetch_json", return_value={"items": []}) as fetch):
            result = corpus.build_style_exemplars(cache_dir=self.root)
        self.assertEqual(result["counts_by_style"], dict.fromkeys(
            ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "pixel_art", "toon_3d"), 0))
        requests = [(call.args[0], call.args[1]) for call in fetch.call_args_list if len(call.args) == 2]
        models = [params for resource, params in requests if resource == "/api/v1/models"]
        self.assertEqual(len(models), 24)
        self.assertEqual([p["limit"] for p in models],
                         [10] * 3 + [12] * 6 + [8, 12, 12] + [12] * 6 + [14, 12, 12] + [12] * 3)
        self.assertEqual([i for i, p in enumerate(models) if p["types"] == "Checkpoint"], [0, 9])
        self.assertTrue(all(p["types"] in {"Checkpoint", "LORA"} for p in models))
        self.assertTrue(all(p["sort"] == "Highest Rated" and p["nsfw"] == "false" and p["query"] for p in models))
        self.assertEqual(models[1]["query"], "product photography still life")
        self.assertEqual(models[15]["query"], "lineart ink monochrome")
        supplemental = [(p["baseModels"], p["limit"]) for resource, p in requests
                        if resource == "/api/v1/images" and "baseModels" in p]
        self.assertEqual(supplemental, [("SDXL 1.0", 100), ("Flux.2 Klein 4B", 100), ("SDXL 1.0", 100),
                                        ("Illustrious", 100), ("Animagine", 80)])

    def test_download_validates_dimensions_and_preserves_alpha(self):
        for size, mode in [((128, 256), "RGBA"), ((4096, 128), "L"), ((127, 128), "RGB"), ((4097, 128), "RGB")]:
            with self.subTest(size=size):
                path = self.root / "nested" / f"{size[0]}.png"
                source = io.BytesIO()
                Image.new(mode, size).save(source, format="PNG")
                payload = source.getvalue()
                with patch.object(corpus.urllib.request, "urlopen", return_value=io.BytesIO(payload)) as fetch:
                    if min(size) < 128 or max(size) > 4096:
                        with self.assertRaisesRegex(ValueError, "outside validation range"):
                            corpus._download_verified_png("https://example.invalid/asset", path, max_bytes=len(payload))
                    else:
                        result = corpus._download_verified_png("https://example.invalid/asset", path,
                                                               max_bytes=len(payload), timeout=4.5)
                        self.assertEqual(result, {
                            "mode": "RGBA" if mode == "RGBA" else "RGB", "size": list(size),
                            "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        })
                        request = fetch.call_args.args[0]
                        self.assertEqual(request.get_header("Accept"), "image/*")
                        self.assertEqual(fetch.call_args.kwargs["timeout"], 4.5)
                self.assertFalse(path.with_suffix(".png.tmp").exists())
        with patch.object(corpus.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
            with self.assertRaisesRegex(ValueError, "per-file byte limit"):
                corpus._download_verified_png("https://example.invalid/asset", path, max_bytes=8)

    @staticmethod
    def item(iid, reactions, *, prompt="photorealistic portrait of a knight", **fields):
        return {
            "id": iid, "url": f"https://example.invalid/{iid}.png", "postId": iid + 100,
            "username": "contributor", "baseModel": "SDXL 1.0", "modelVersionIds": [77],
            "stats": {"likeCount": reactions}, "meta": {
                "prompt": prompt, "negativePrompt": "blur", "seed": 123, "steps": 22, "cfgScale": 6,
                "sampler": "Euler", "Size": "128x128",
            },
            **fields,
        }

    def save_image(self, url, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", (128, 128), (3, 8, 15, 128)).save(path)
        data = path.read_bytes()
        return dict(size=[128, 128], mode="RGBA", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def test_reaction_pairs_filter_rank_record_and_reuse(self):
        families = [{"id": "sdxl_base"}, {"id": "klein_4b"}, {"id": "unknown"}]
        rows = [self.item(2, 20), self.item(4, 1), self.item(1, 99), self.item(3, 5),
                self.item(5, 500, nsfw=True), self.item(6, 600, meta={})]

        def fetch(family, **kwargs):
            self.assertEqual(family["target"], 100)
            offset = 0 if family["id"] == "sdxl_base" else 10
            return [dict(item, id=item["id"] + offset) for item in rows]

        cache_dir = self.root / "new" / "cache"
        with (patch.object(survey, "FAMILIES", families),
              patch.object(survey, "fetch_family_images", side_effect=fetch) as fetch_mock,
              patch.object(corpus, "_download_verified_png", side_effect=self.save_image) as download,
              patch.object(corpus.time, "sleep") as sleep,
              patch.object(corpus.paths, "runtime_home", ROOT)):
            result = corpus.build_matched_reaction_corpus(cache_dir=cache_dir, pairs_target=2, min_interval_s=.125)
            manifest = cache_dir / "reaction_corpus/manifest.json"
            document = json.loads(manifest.read_text())
            self.assertEqual(document["pairs"], 2)
            self.assertFalse(document["allow_as_reference"])
            self.assertTrue(manifest.read_text().endswith("\n"))
            self.assertEqual([v["id"] for v in document["cases"]],
                             ["sdxl_base_high_1", "sdxl_base_low_4", "klein_4b_high_11", "klein_4b_low_14"])
            high = document["cases"][0]
            image_path = manifest.parent / high["image"]
            size = image_path.stat().st_size
            self.assertGreater(size, 256)
            self.assertEqual(high["props"], {
                "size": [128, 128], "mode": "RGBA", "alpha": "soft", "bit_depth": 8, "palette": False,
            })
            self.assertEqual(high["source"], {
                "kind": "collected", "provider": "civitai", "family": "sdxl_base",
                "pair_id": "pair_01_sdxl_base", "reaction_tier": "high", "image_id": 1,
                "post_id": 101, "username": "contributor", "url": "https://example.invalid/1.png",
                "page_url": "https://civitai.com/images/1", "created_at": None, "base_model": "SDXL 1.0",
                "model_version_ids": [77], "reactions": 99, "stats": {"likeCount": 99},
                "prompt": "photorealistic portrait of a knight", "negative": "blur", "steps": 22,
                "cfg": 6., "sampler": "euler", "scheduler": "normal", "seed": 123, "bytes": size,
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "allow_as_reference": False,
            })
            self.assertIn("data/artpipe/civitai/", high["licence"])
            self.assertIn("never commit, ship, or use as a generation reference", high["licence"])
            self.assertEqual(result, {"ok": True, "manifest": manifest.relative_to(ROOT).as_posix(), "cases": 4, "pairs": 2,
                                      "downloaded": 4, "reused": 0, "downloaded_bytes": 4 * size})
            self.assertEqual([call.args for call in sleep.call_args_list], [(.125,)] * 4)
            self.assertEqual([call.args[0]["id"] for call in fetch_mock.call_args_list], ["sdxl_base", "klein_4b"])
            result = corpus.build_matched_reaction_corpus(cache_dir=cache_dir, pairs_target=2, max_total_bytes=0)
            self.assertEqual((result["downloaded"], result["reused"], result["downloaded_bytes"]), (0, 4, 0))
            self.assertEqual(download.call_count, 4)
            rejected = corpus.build_matched_reaction_corpus(
                cache_dir=self.root, corpus_dir=self.root / "limited", max_total_bytes=0, pairs_target=2)
            self.assertEqual((rejected["cases"], rejected["pairs"], rejected["downloaded"]), (0, 0, 0))

    def test_reaction_download_ceiling_drops_an_incomplete_pair(self):
        rows = [self.item(i, i) for i in range(1, 5)]
        info = dict(size=[128, 128], mode="RGB", bytes=157_286_400, sha256="a" * 64)
        with (patch.object(survey, "FAMILIES", [{"id": "sdxl_base"}]),
              patch.object(survey, "fetch_family_images", return_value=rows),
              patch.object(corpus, "_download_verified_png", return_value=info) as download,
              patch.object(corpus.time, "sleep")):
            result = corpus.build_matched_reaction_corpus(cache_dir=self.root)
        self.assertEqual((result["downloaded"], result["downloaded_bytes"]), (1, info["bytes"]))
        self.assertEqual((result["cases"], result["pairs"]), (0, 0))
        download.assert_called_once()

    def test_exemplars_limit_version_queries_when_no_candidates_qualify(self):
        spec = dict(style="photoreal", seed_versions=[(1, n) for n in range(100, 126)])
        with (patch.object(corpus, "STYLE_EXEMPLAR_SOURCES", (spec,)),
              patch.object(cache, "iter_entries", return_value=[]),
              patch.object(cache, "fetch_json", return_value={}) as fetch):
            result = corpus.build_style_exemplars(cache_dir=self.root)
        queried_versions = [c.args[1]["modelVersionId"] for c in fetch.call_args_list if c.args[0] == "/api/v1/images"]
        self.assertEqual(queried_versions, list(range(100, 124)))
        self.assertEqual(result["total_exemplars"], 0)

    def test_exemplars_prefer_distinct_posts_and_record_model_rights(self):
        spec = {"style": "photoreal", "model_queries": [{"query": "photo"}],
                "seed_versions": [(11, 78), (11, 78)], "image_queries": [{"baseModels": "SDXL 1.0"}],
                "style_tags": ["photorealistic", "photography"]}
        cache_dir = self.root / "new" / "cache"
        stale = cache_dir / "style_exemplars/images/photoreal/unused.png"
        first = self.item(8, 70, postId=8)
        second = self.item(9, 60, postId=8)
        third = self.item(4, 30, postId=7)
        fourth = self.item(7, 20, postId=7)
        obj = self.item(6, 10, prompt="photorealistic vase")
        queried = []

        def fetch(path, params=None, **kwargs):
            self.assertTrue(kwargs["sfw_only"])
            queried.append((path, params))
            if path == "/api/v1/models/11":
                return {"tags": ["photography"], "allowCommercialUse": "Image"}
            if path == "/api/v1/models":
                self.assertEqual(params, {"query": "photo", "nsfw": "false"})
                return {"items": [{"id": 12, "nsfw": True, "modelVersions": [{"id": 79}]},
                                  {"id": 13, "modelVersions": [{"id": 80}, {"id": 81}]}]}
            self.assertTrue(params["withMeta"])
            self.assertEqual(params["nsfw"], "None")
            if params.get("modelVersionId") == 78:
                return {"items": [first, second, third, fourth]}
            if params.get("modelVersionId") == 80:
                return {"items": []}
            self.assertEqual(params["baseModels"], "SDXL 1.0")
            return {"items": [obj]}

        quotas = {"character": 3, "object": 1, "scene": 0}
        cached = [None, {"id": 2}, self.item(11, 100, meta={}), self.item(11, 100),
                  self.item(12, 1, postId=8), self.item(13, 1, postId=7),
                  self.item(14, 1, prompt="photorealistic vase", postId=6)]
        with (patch.object(corpus, "STYLE_EXEMPLAR_SOURCES", (spec,)),
              patch.object(cache, "iter_entries", return_value=[{"response": {"items": cached}}]),
              patch.object(cache, "fetch_json", side_effect=fetch),
              patch.object(corpus, "_download_verified_png", side_effect=self.save_image),
              patch.object(corpus.time, "sleep")):
            report = corpus.build_style_exemplars(cache_dir=cache_dir, subject_quotas=quotas)
            self.assertEqual([path for path, _ in queried],
                             ["/api/v1/models/11", "/api/v1/models"] + ["/api/v1/images"] * 3)
            self.assertEqual(report["counts_by_style_and_subject"], {"photoreal": quotas})
            self.assertEqual(report["total_exemplars"], 4)
            self.assertEqual(report["dropped_stale_files"], 0)
            self.assertTrue(report["ok"])
            manifest = stale.parents[2] / "manifest.json"
            doc = json.loads(manifest.read_text())
            self.assertEqual(doc["target_subject_quotas"], quotas)
            self.assertEqual([row["image_id"] for row in doc["exemplars"]], [8, 4, 9, 6])
            picked = doc["exemplars"][0]
            self.assertEqual((picked["subject"], picked["base_model"], picked["stats"]),
                             ("character", "SDXL 1.0", {"likeCount": 70}))
            self.assertEqual(picked["model_version_ids"], [78, 77])
            self.assertEqual(picked["rights"]["model_allow_commercial_use"], ["Image"])
            self.assertFalse(picked["rights"]["allow_as_generation_reference"])
            stale.write_bytes(b"old")
            unrelated = manifest.with_suffix("")
            unrelated.write_bytes(b"keep")
            report = corpus.build_style_exemplars(cache_dir=cache_dir, subject_quotas=quotas, max_total_bytes=0)
            self.assertEqual((report["reused"], report["downloaded"], report["dropped_stale_files"]), (4, 0, 0))
            self.assertEqual(stale.read_bytes(), b"old")
            self.assertEqual(unrelated.read_bytes(), b"keep")
