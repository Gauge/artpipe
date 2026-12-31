"""Model record projections and compatibility with local profiles and downloads."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools/artpipe", ROOT / "tools/dev"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import model_records as R  # noqa: E402
import model_snapshot as S  # noqa: E402
import model_fetch  # noqa: E402

SHA = "ab" * 32


def _fetched(mid, **extra):
    return {"id": mid, "title": "Generic test file", "source": "huggingface", "source_url": "https://example.invalid/p",
            "download_url": "https://example.invalid/d", "version": "r1", "type": "lora", "base_model": "sdxl",
            "upstream_base_model": "SDXL 1.0", "path": f"comfyui/models/loras/{mid}/f.safetensors",
            "slot_file": f"{mid}/f.safetensors", "bytes": 10, "weights_mib": 1, "vram_mib": 8700, "sha256": SHA,
            "precision": "bf16", "tensors": 4, "prediction_type": None, "trigger_words": ["word"],
            "license": {"name": "apache-2.0", "url": "https://example.invalid/l", "summary": "s"},
            "fetched_at": "2026-12-18T00:00:00+00:00", "use": {"step_fields": {"lora": mid}}, "vram_estimated": True,
            **extra}


class Base(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        models = self.home / "data/artpipe/models"
        (models / "profiles").mkdir(parents=True)
        (models / "tuned").mkdir()
        (models / "tuned/sdxl.json").write_text("{}")
        profile = {"family": "sdxl", "variant_of": "sdxl", "files": {"checkpoint": "local-ckpt/c.safetensors"},
                   "precision": {"checkpoint": "fp16"}, "source": "https://example.invalid/c",
                   "license": "test-licence", "pins": {"checkpoint": {"bytes": 10, "sha256": SHA}}}
        (models / "profiles/local-ckpt.json").write_text(json.dumps(profile))
        ck = _fetched("local-ckpt", type="checkpoint", slot_file="local-ckpt/c.safetensors", sha256="cd" * 32,
                      license={"name": "other-licence", "url": "u", "summary": "s"},
                      profile="data/artpipe/models/profiles/local-ckpt.json", odd_new_field=[1])
        (models / "fetched.json").write_text(json.dumps({"version": 1, "models": {
            "generic-lora": _fetched("generic-lora"), "local-ckpt": ck}}))


class RecordTests(Base):
    def test_migration_preserves_legacy_views_and_sources(self):
        fetched = model_fetch.fetched_records(self.home)
        profile = R.metadata("local-ckpt", self.home)
        result = R.migrate_local(self.home)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(len(result["written"]), 2)
        self.assertEqual(R.metadata("local-ckpt", self.home), profile)
        self.assertEqual(model_fetch.fetched_records(self.home), fetched)
        self.assertTrue((self.home / R.LEGACY_FETCHED).is_file())
        self.assertEqual(R.migrate_local(self.home)["written"], [])

    def test_records_link_components_and_evidence(self):
        klein = R.shipped()["klein"]
        comp = R.components()[klein["files"]["denoiser"]["component"]]
        self.assertTrue(comp["path"].endswith("/" + klein["files"]["denoiser"]["file"]))
        self.assertIn("base_image", klein["links"]["tasks"])

    def test_approved_terms_and_generated_indexes(self):
        self.assertTrue(R.sync_indexes()["ok"])
        self.assertEqual(R.component_terms(R.components()["t5gemma"])["license"], "Gemma Terms of Use")
        self.assertEqual(R.components()["t5gemma"]["terms"]["inherited"], ["stable-audio"])
        self.assertEqual(R.component_terms(R.components()["dinov3.vit-l"])["license"], "DINOv3 License (Aug 2025)")

    def test_civitai_links_match_the_survey_families(self):
        import civitai_survey
        survey = {}
        for family in civitai_survey.FAMILIES:
            for name in family.get("artpipe_models", []):
                survey.setdefault(name, family["id"])
        links = R.civitai_families()
        self.assertEqual({name: links.get(name) for name in survey}, survey)
        # A community checkpoint has a row of its own; its link names the family whose ranges stand in for a missing one.
        known = json.loads((ROOT / "workflows/artpipe/tuning/civitai_defaults.json").read_text())["families"]
        self.assertEqual({name: family for name, family in links.items() if family not in known}, {})

    def test_save_preserves_existing_records(self):
        name = "unique-test"
        record = {"schema": R.SCHEMA, "record": "model", "id": name, "origin": "fetched",
                  "fetched": _fetched(name)}
        path = self.home / R.save(self.home, record)
        with self.assertRaisesRegex(ValueError, "Existing profiles are preserved"):
            R.save(self.home, {**record, "fetched": {}})
        self.assertEqual(json.loads(path.read_text()), record)

    def test_profiles_registered_into_an_older_code_store_stay_readable(self):
        root = self.home / "checkout"
        (root / "workflows/artpipe/models").mkdir(parents=True)
        profile = {"family": "sdxl", "files": {"checkpoint": "alt.safetensors"}, "license": "check"}
        (root / "workflows/artpipe/models/sdxl-alt.json").write_text(json.dumps(profile))
        self.assertEqual(R.shipped(root), {})
        self.assertIn("sdxl-alt", R.profile_names(self.home, root=root))
        self.assertNotIn("sdxl-alt", R.profile_names(self.home, local=False, root=root))
        self.assertEqual(R.metadata("sdxl-alt", self.home, root=root), profile)
        (root / "workflows/artpipe/models/broken.json").write_text(json.dumps({"files": {"a": {"file": "x"}}}))
        R._store.cache_clear()
        with self.assertRaisesRegex(ValueError, "Invalid model record broken.json"):
            R.shipped(root)

    def test_migration_preserves_partial_legacy_download_metadata(self):
        legacy = self.home / R.LEGACY_FETCHED
        value = json.loads(legacy.read_text())
        value["models"]["older-lora"] = {"id": "older-lora", "license": {}}
        legacy.write_text(json.dumps(value))
        self.assertTrue(R.migrate_local(self.home)["ok"])
        self.assertEqual(R.fetched_records(self.home)["older-lora"], value["models"]["older-lora"])


class SnapshotTests(unittest.TestCase):
    def test_normalise_replaces_run_paths_and_timestamps_only(self):
        value = {"p": "/x/snap/inputs/a.png", "t": "at 2026-12-18T01:02:03.5+00:00", "n": [1, 2.5, None, True]}
        self.assertEqual(S.normalise(value, [("/x/snap", "<SNAP>")]),
                         {"p": "<SNAP>/inputs/a.png", "t": "at <TS>", "n": [1, 2.5, None, True]})

    def test_diff_names_changed_added_and_removed_probes(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            for name, probes in (("a", {"plans/x": {"v": 1}, "plans/gone": 1}), ("b", {"plans/x": {"v": 2}, "plans/new": 1})):
                d = Path(tmp) / name
                d.mkdir()
                (d / "plans.json").write_text(json.dumps(probes))
                (d / "index.json").write_text(json.dumps({"probes": {k: S.digest(v) for k, v in probes.items()}}))
            out = S.diff(Path(tmp) / "a", Path(tmp) / "b")
        self.assertEqual((out["ok"], out["changed"], out["added"], out["removed"]),
                         (False, ["plans/x"], ["plans/new"], ["plans/gone"]))
        self.assertEqual(out["details"]["plans/x"], ["/v: 1 -> 2"])

    def test_fill_adds_reported_fields_and_keeps_fields_under_test(self):
        def validate(job, slots):
            step = job["steps"][0]
            if "input" not in step:
                raise ValueError("s: missing input")
            if "prompt" in step:
                raise ValueError("s: unsupported keys ['prompt', 'variant'], see ./art describe")
        step = S._fill("upscale", {"variant": "v"}, {"image": "i.png", "mask": "m.png"}, validate)
        self.assertEqual(step, {"id": "s", "kind": "upscale", "seed": 17, "variant": "v", "input": "i.png"})

    def test_the_shape_from_four_pictures_is_known_to_run_on_a_small_card(self):
        import model_records
        views = {"kind": "mesh", "front": "a", "left": "b", "back": "c", "right": "d", "resolution": 1024}
        self.assertTrue(model_records.default_size(views))
        self.assertFalse(model_records.default_size({"kind": "mesh", "front": "a", "resolution": 1024}))     # another model, tried at 512
        self.assertFalse(model_records.default_size({**views, "resolution": 1536}))
        self.assertEqual(model_records.small_card(["pixal3d"], 8188)["vram_gib"], 8)
        self.assertIsNone(model_records.small_card(["pixal3d"], 6144))


if __name__ == "__main__":
    unittest.main()
