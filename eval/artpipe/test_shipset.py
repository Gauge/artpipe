"""Shippable known-answer set: local_only skip rule, rights traced through provenance, and the store
round trip (lossless alpha, few-colour images kept lossless, decoded pixel hashes)."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
sys.path.insert(0, str(ROOT / "eval/artpipe/shipset"))

import harness  # noqa: E402
import shipset  # noqa: E402


def _write(root, name, cases, **top):
    (root / name).mkdir(parents=True, exist_ok=True)
    (root / name / "manifest.json").write_text(json.dumps({"schema": harness.SCHEMA, "set": name, **top, "cases": cases}))


class ShipsetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "validation"
        r = self.root
        gen = {"kind": "generated", "engine": "klein", "seed": 1, "prompt": "a lamp"}
        _write(r, "objects", [
            {"id": "lamp", "style": "flat_vector", "subject": "object", "image": "a.png", "source": gen,
             "licence": "Generated with FLUX.2 klein 4B (apache-2.0 weights)"},
            {"id": "norecipe", "style": "flat_vector", "subject": "object", "image": "b.png",
             "source": {"kind": "generated"}, "licence": "Apache-2.0 (FLUX.2-klein-4B)"}])
        (r / "chars").mkdir()
        (r / "chars/manifest.json").write_text(json.dumps({"schema": "artpipe.char_validation_manifest/1", "cases": [
            {"id": "trial", "style": "cel_anime", "clean_image": "c.png", "is_trial_character": True, "licence": "CC BY 3.0"},
            {"id": "plate", "style": "painterly", "clean_image": "d.png", "licence": "Public domain (CC0)",
             "source": {"kind": "licensed"}}]}))
        _write(r, "comps", [
            {"id": "ok", "style": "flat_vector", "subject": "scene", "image": "e.png", "licence": "CC0-1.0 (project composite)",
             "source": {"kind": "composited", "fg": "objects/cases/lamp/cutout.png", "bg": "chars/cases/plate/clean.png"}},
            {"id": "tainted", "style": "cel_anime", "subject": "scene", "image": "f.png", "licence": "CC0-1.0 (project composite)",
             "source": {"kind": "composited", "inputs": ["objects/lamp", "chars/trial"]}},
            {"id": "nc", "style": "cel_anime", "subject": "scene", "image": "g.png", "licence": "CC BY-NC 3.0"}])
        _write(r, "private", [{"id": "x", "style": "photoreal", "subject": "scene", "image": "h.png",
                               "licence": "CC0-1.0"}], local_only=True)
        _write(r, "mixed", [{"id": "keep", "style": "photoreal", "subject": "scene", "image": "i.png", "licence": "CC0-1.0"},
                            {"id": "skip", "style": "photoreal", "subject": "scene", "image": "j.png", "licence": "CC0-1.0",
                             "local_only": True}])

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_only_sets_and_cases_are_skipped_unless_asked(self):
        ids = {c["id"] for c in harness.load_cases(self.root)}
        self.assertNotIn("private/x", ids)
        self.assertNotIn("mixed/skip", ids)
        self.assertIn("mixed/keep", ids)
        self.assertIn("private/x", {c["id"] for c in harness.load_cases(self.root, include_local=True)})
        self.assertIn("private/x", {c["id"] for c in harness.load_cases(self.root, sets={"private"})})

    def test_rights_follow_provenance_and_recipes(self):
        recs = shipset.classify(self.root)
        cls = {k: (v["class"], v["reasons"]) for k, v in recs.items()}
        self.assertEqual(cls["objects/lamp"][0], "shippable")
        self.assertEqual(cls["objects/norecipe"], ("dev_only", ["generated_without_recipe"]))
        self.assertEqual(cls["chars/trial"], ("dev_only", ["trial_character"]))
        self.assertEqual(cls["chars/plate"][0], "shippable")
        self.assertEqual(cls["comps/ok"][0], "shippable")
        self.assertEqual(cls["comps/tainted"], ("dev_only", ["input:chars/trial"]))
        self.assertEqual(cls["comps/nc"], ("dev_only", ["non_commercial"]))
        self.assertEqual(cls["private/x"], ("dev_only", ["local_only"]))

    def test_licence_families(self):
        v = shipset.licence_verdict
        self.assertEqual(v("CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)"), ("attribution", "cc_by"))
        self.assertEqual(v("CC BY-SA 3.0")[0], "dev_only")
        self.assertEqual(v("Official artwork (c) Example Co.")[1], "third_party_copyright")
        self.assertEqual(v("something else"), ("dev_only", "unclear_licence"))

    def test_store_keeps_alpha_and_few_colour_images_lossless(self):
        import numpy as np
        from PIL import Image
        tmp = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        rgba = np.concatenate([rng.integers(0, 256, (64, 48, 3)), rng.integers(0, 256, (64, 48, 1))], -1).astype("uint8")
        Image.fromarray(rgba, "RGBA").save(tmp / "cut.png")
        flat = np.zeros((32, 32, 3), "uint8")
        flat[:, 16:] = (200, 30, 40)
        Image.fromarray(flat, "RGB").save(tmp / "flat.png")
        old = shipset.HERE
        shipset.HERE = tmp
        try:
            cut = shipset._encode(tmp / "cut.png", tmp / "store/cut")
            fl = shipset._encode(tmp / "flat.png", tmp / "store/flat")
        finally:
            shipset.HERE = old
        self.assertEqual(cut["format"], "webp")
        back = np.asarray(Image.open(tmp / cut["path"]).convert("RGBA"))
        self.assertTrue(np.array_equal(back[..., 3], rgba[..., 3]))
        self.assertEqual(cut["sha256"], shipset.sha_pixels(Image.open(tmp / cut["path"]).convert("RGBA")))
        self.assertEqual(fl["format"], "png")
        self.assertTrue(np.array_equal(np.asarray(Image.open(tmp / fl["path"]).convert("RGB")), flat))

    def test_image_and_cutout_of_one_case_get_distinct_blobs(self):
        import numpy as np
        from PIL import Image
        tmp = Path(self.tmp.name)
        rng = np.random.default_rng(5)
        rgb = rng.integers(0, 256, (40, 30, 3)).astype("uint8")
        Image.fromarray(rgb, "RGB").save(tmp / "img.png")
        same = np.concatenate([rgb, np.full((40, 30, 1), 128, "uint8")], -1)
        Image.fromarray(same, "RGBA").save(tmp / "same.png")
        changed = same.copy()
        changed[..., 0] ^= 1
        Image.fromarray(changed, "RGBA").save(tmp / "changed.png")
        old = shipset.HERE
        shipset.HERE = tmp
        try:
            img = shipset._encode(tmp / "img.png", tmp / "store/x.image")
            a = shipset._encode_cutout(tmp / "same.png", tmp / "img.png", img, tmp / "store/x.cutout")
            b = shipset._encode_cutout(tmp / "changed.png", tmp / "img.png", img, tmp / "store/y.cutout")
        finally:
            shipset.HERE = old
        self.assertTrue(a["alpha_only"])
        self.assertNotIn("alpha_only", b)
        self.assertEqual(len({img["path"], a["path"], b["path"]}), 3)
        self.assertEqual(shipset._rebuild_cutout(tmp / img["path"], tmp / a["path"]).getchannel("A").getextrema(), (128, 128))

    def test_cutout_roles_drop_dev_only_characters_and_add_regime_rows(self):
        (self.root / "chars/cutout_roles.json").write_text(json.dumps({
            "pocket_chars": ["chars/trial", "chars/plate"],
            "longhair_gap": [["lg_trial", "cel_anime", "trial", "flat", None, False, 1]],
            "white_on_white": [["w1", "painterly", "character", "chars/cases/plate/cutout.png", "chars/cases/plate/clean.png", "plate"],
                               ["w2", "cel_anime", "character", "chars/cases/trial/cutout.png", "chars/cases/trial/clean.png", "trial"]]}))
        cases = [{"id": "plate", "set": "chars", "style": "painterly"},
                 {"id": "cel_anime_courier", "set": "chars", "style": "cel_anime", "regimes": ["long_hair_gaps"]}]
        roles = shipset.cutout_roles(self.root, cases)
        self.assertEqual(roles["pocket_chars"], ["chars/plate"])
        self.assertEqual([r[0] for r in roles["white_on_white"]], ["w1"])
        self.assertEqual([r[2] for r in roles["longhair_gap"]], ["cel_anime_courier"])

    def test_fetch_follows_setup_json_downloads_policy(self):
        import os
        from unittest import mock
        home = Path(self.tmp.name) / "home"
        setup = home / "data/artpipe/setup.json"
        setup.parent.mkdir(parents=True, exist_ok=True)
        empty_collected = Path(self.tmp.name) / "collected.json"
        empty_collected.write_text(json.dumps({"cases": []}))
        env = {k: v for k, v in os.environ.items() if k not in ("ARTPIPE_DEV_DOWNLOADS", "ARTPIPE_SETUP_FILE")}
        env["ARTPIPE_HOME"] = str(home)
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(shipset, "COLLECTED", empty_collected):
            self.assertFalse(shipset.fetch()["ok"])
            self.assertTrue(shipset.fetch(dev=True)["ok"])
            setup.write_text(json.dumps({"schema": "artpipe.setup/2", "answers": {"downloads": {"value": "no"}}}))
            self.assertFalse(shipset.fetch()["ok"])
            setup.write_text(json.dumps({"schema": "artpipe.setup/2", "answers": {"downloads": {"value": "ask_each_time"}}}))
            self.assertFalse(shipset.fetch()["ok"])
            self.assertTrue(shipset.fetch(user_confirmed=True)["ok"])
            setup.write_text(json.dumps({"schema": "artpipe.setup/2", "answers": {"downloads": {"value": "yes"}}}))
            self.assertTrue(shipset.fetch()["ok"])


if __name__ == "__main__":
    unittest.main()
