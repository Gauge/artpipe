"""Fast deterministic tests for building block 9 (generate): the brief split, each measured check failing on a known-bad image and
passing on a clean one, the plant and control rows, and the rule that only commercial-class recipes can be defaults."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BLOCK = ROOT / "eval/artpipe/blocks/generate"
for _p in (str(BLOCK), str(ROOT / "eval/artpipe/blocks"), str(ROOT / "tools/artpipe")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gbriefs
import gmetrics
import gplants
import harness


def _load(name):
    spec = importlib.util.spec_from_file_location(f"generate_{name}", BLOCK / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _brief(subject="prop", style="photoreal", colour="red"):
    """A real brief of the subject group (any style), restyled and recoloured: the checks only read these fields."""
    b = next(b for b in gbriefs.briefs("tune") if b["subject"] == subject)
    return {**b, "style": style, "colour": colour, "dark": style == "dark_moody", "size": list(gbriefs.SIZES[subject])}


def _object(brief, size=None):
    w, h = size or brief["size"]
    img = np.full((h, w, 3), 236, np.uint8)
    cv2.ellipse(img, (w // 2, int(h * 0.55)), (w // 4, h // 4), 0, 0, 360, (200, 30, 30), -1)
    cv2.rectangle(img, (w // 2 - w // 16, int(h * 0.2)), (w // 2 + w // 16, int(h * 0.32)), (190, 25, 25), -1)
    return img


def _failed(rgb, brief):
    return {c["name"] for c in gmetrics.score(rgb, brief) if not c["pass"]}


class Briefs(unittest.TestCase):
    def test_split_uses_other_nouns(self):
        for subject in gbriefs.SUBJECTS:
            tune, held = set(gbriefs.NOUNS[subject]["tune"]), set(gbriefs.NOUNS[subject]["held"])
            self.assertFalse(tune & held, subject)
        used = {s: {(b["subject"], b["noun"]) for b in gbriefs.briefs(s)} for s in ("tune", "held")}
        self.assertFalse(used["tune"] & used["held"])
        # round 1's held nouns are tuning nouns now, so round 2's held set is fresh
        self.assertFalse({n for b in gbriefs.briefs("held") for n in [b["noun"]]} & {b["noun"] for b in gbriefs.briefs("held1")})

    def test_cells_ids_and_sizes(self):
        every = gbriefs.briefs()
        self.assertEqual(len({b["id"] for b in every}), len(every))
        for part in ("tune", "held"):
            budget = {k: max(n, gbriefs.TAXONOMY["styles"][k]["weighted_briefs"]) for k, n in gbriefs.TAXONOMY["briefs"]["style"][part].items()}
            self.assertEqual(len(gbriefs.briefs(part)), sum(budget.values()))
            for style, n in budget.items():  # the base layer plus the weight layer: a style holds its weighted total, pixel art only its base
                self.assertEqual(sum(b["style"] == style for b in gbriefs.briefs(part)), n)
            self.assertEqual(sum(b["layer"] == "base" for b in gbriefs.briefs(part)), sum(gbriefs.TAXONOMY["briefs"]["style"][part].values()))
            seen = {b["subject"] for b in gbriefs.briefs(part)}
            self.assertEqual(seen, set(gbriefs.SUBJECTS))
        self.assertGreaterEqual(len(gbriefs.STYLES), 22)
        self.assertGreaterEqual(len(gbriefs.SUBJECTS), 18)
        for part in ("tune", "held"):  # round 2: at least 8 briefs for every style group and every subject group, in each split
            for key in ("style", "subject"):
                for group in getattr(gbriefs, key.upper() + "S"):
                    self.assertGreaterEqual(sum(b[key] == group for b in gbriefs.briefs(part)), 8, (part, group))
            for cluster in gbriefs.TAXONOMY["gap_clusters"]:
                self.assertGreaterEqual(sum(b.get("cluster") == cluster for b in gbriefs.briefs(part)), 6, (part, cluster))
        for b in every:
            self.assertTrue(all(v % 16 == 0 for v in b["size"]), b["id"])
        self.assertTrue(all(b["colour"] is None for b in every if b["style"] in gbriefs.NO_COLOUR))
        self.assertTrue(all(b["colour"] in gbriefs.COLOURS for b in every if b["style"] not in gbriefs.NO_COLOUR))
        for b in every:
            self.assertEqual(b["isolated"], b["subject"] not in gbriefs.SCENES and not gbriefs.is_pattern(b["subject"], b["noun"]))
            self.assertEqual(b["dark"], b["style"] == "dark_moody")
            self.assertEqual("dark background" in b["prompt"], b["dark"] and b["isolated"], b["id"])

    def test_manifest_loads_in_the_harness(self):
        doc = gbriefs.manifest()
        self.assertEqual(doc["schema"], harness.SCHEMA)
        self.assertEqual(doc["blocks"], ["generate"])
        self.assertTrue(all(c["style"] in gbriefs.STYLES and c["subject"] in gbriefs.SUBJECTS for c in doc["cases"]))


class Checks(unittest.TestCase):
    def test_clean_object_passes_every_check(self):
        b = _brief()
        self.assertEqual(_failed(_object(b), b), set())

    def test_each_plant_fails_its_target_and_the_clean_source_passes_it(self):
        b = _brief()
        src = _object(b)
        rng = np.random.default_rng(3)
        for check, kinds in gplants.PLANTS.items():
            if check not in gmetrics.applicable(b):
                continue
            for name, fn, strength in kinds:
                self.assertIn(check, _failed(fn(src, b, rng, strength), b), f"{check}/{name}")

    def test_style_checks_on_their_own_styles(self):
        rng = np.random.default_rng(5)
        px = _brief("prop", "pixel_art")
        cells = rng.integers(0, 3, (64, 64, 3), np.uint8) * 100
        grid = cv2.resize(cells, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        self.assertEqual({"pixel_grid", "pixel_palette"} & _failed(grid, px), set())
        for name, fn, strength in gplants.PLANTS["pixel_grid"]:
            self.assertIn("pixel_grid", _failed(fn(grid, px, rng, strength), px), name)
        line = _brief("prop", "line_art", None)
        paper = np.full((1024, 1024, 3), 250, np.uint8)
        cv2.circle(paper, (512, 512), 300, (10, 10, 10), 6)
        self.assertEqual({"line_paper", "line_colour", "line_ink", "line_tones"} & _failed(paper, line), set())
        flat = _brief("prop", "flat_vector")
        sheet = np.full((1024, 1024, 3), 235, np.uint8)
        cv2.circle(sheet, (512, 512), 300, (200, 30, 30), -1)
        self.assertEqual({"flat_regions", "flat_colours"} & _failed(sheet, flat), set())

    def test_applicability_follows_the_brief(self):
        self.assertIn("plain_bg", gmetrics.applicable(_brief("human")))
        self.assertNotIn("plain_bg", gmetrics.applicable(_brief("environment")))
        self.assertNotIn("pixel_grid", gmetrics.applicable(_brief("prop", "photoreal")))
        self.assertIn("pixel_grid", gmetrics.applicable(_brief("prop", "pixel_art")))
        self.assertNotIn("colour_hit", gmetrics.applicable(_brief("prop", "line_art", None)))
        self.assertNotIn("single_subject", gmetrics.applicable(_brief("multi_character")))
        self.assertIn("single_subject", gmetrics.applicable(_brief("animal")))
        dark = gmetrics.applicable(_brief("prop", "dark_moody"))
        self.assertIn("dark_bg", dark)
        self.assertNotIn("light_bg", dark)
        self.assertIn("light_bg", gmetrics.applicable(_brief("prop")))
        self.assertNotIn("dark_bg", gmetrics.applicable(_brief("prop")))
        self.assertIn("mono_chroma", gmetrics.applicable(_brief("prop", "pencil_sketch", None)))
        self.assertNotIn("mono_chroma", gmetrics.applicable(_brief("prop")))

    def test_dark_and_mono_checks(self):
        rng = np.random.default_rng(7)
        dark = _brief("prop", "dark_moody")
        img = np.full((1024, 1024, 3), 18, np.uint8)
        cv2.ellipse(img, (512, 560), (256, 256), 0, 0, 360, (200, 90, 40), -1)
        cv2.rectangle(img, (480, 200), (544, 330), (190, 80, 30), -1)
        self.assertNotIn("dark_bg", _failed(img, dark))
        for name, fn, strength in gplants.PLANTS["dark_bg"]:
            self.assertIn("dark_bg", _failed(fn(img, dark, rng, strength), dark), name)
        mono = _brief("prop", "pencil_sketch", None)
        sketch = np.full((1024, 1024, 3), 238, np.uint8)
        cv2.circle(sketch, (512, 540), 280, (60, 60, 60), 8)
        self.assertNotIn("mono_chroma", _failed(sketch, mono))
        for name, fn, strength in gplants.PLANTS["mono_chroma"]:
            self.assertIn("mono_chroma", _failed(fn(sketch, mono, rng, strength), mono), name)

    def test_wrong_size_and_blank_are_caught(self):
        b = _brief()
        self.assertIn("size_exact", _failed(cv2.resize(_object(b), (512, 512)), b))
        self.assertIn("blank", _failed(np.full((b["size"][1], b["size"][0], 3), 128, np.uint8), b))


class Rows(unittest.TestCase):
    def _pool(self):
        out = []
        for i, b in enumerate(gbriefs.briefs("tune")[:60]):
            out.append({"brief": b, "engine": "klein", "seed": 17, "path": f"/x/{i}.png", "key": f"k{i:03d}"})
        return out

    def test_items_are_deterministic_unique_and_target_checks_that_apply(self):
        pool = self._pool()
        a = list(gplants.items(pool, 6, controls=8))
        self.assertEqual(a, list(gplants.items(pool, 6, controls=8)))
        uids = [(r["case"], r["variant"]) for r in a]
        self.assertEqual(len(uids), len(set(uids)))
        for r in a:
            self.assertIn(r["engine"], ("zplants", "zlearned"))
            if r.get("targets") in gmetrics.CHECKS:
                brief = gbriefs.by_id()[r["case"].split("/", 1)[1]]
                self.assertIn(r["targets"], gmetrics.applicable(brief))
        self.assertTrue(any(r.get("role") == "control" for r in a))
        self.assertEqual(list(gplants.items([], 6)), [])

    def test_benign_variants_pass_the_checks(self):
        b = _brief()
        src = _object(b)
        rng = np.random.default_rng(1)
        for name in gplants.BENIGN:
            self.assertEqual(_failed(gplants.benign(name, src, rng), b), set(), name)


class Defaults(unittest.TestCase):
    def test_rule_is_accepted_by_the_harness_and_defaults_are_commercial(self):
        suite = _load("suite")
        harness.check_rule(suite.RULE, "generate")
        report = _load("report")
        for name, rec in suite.RECIPES.items():
            self.assertEqual(rec["class"] == "non_commercial", name in report.NON_COMMERCIAL, name)
        tune = {(e, s): {"n": 6, "single": 6 if e == "anime" else 2, "within": 6 if e == "anime" else 3}
                for e in ("klein", "anime", "sdxl") for s in gbriefs.STYLES}
        self.assertNotIn("anime", report.choose(tune, ["klein", "anime", "sdxl"]).values())

    def test_render_key_changes_with_seed_wording_and_options(self):
        suite = _load("suite")
        b = _brief()
        keys = {suite.render_key("klein", 17, b), suite.render_key("klein", 29, b), suite.render_key("klein_exp", 17, b),
                suite.render_key("sdxl", 17, b), suite.render_key("sdxl_neg", 17, b)}
        self.assertEqual(len(keys), 5)
        self.assertEqual(suite.render_key("klein", 17, b), suite.render_key("klein", 17, dict(b)))


if __name__ == "__main__":
    unittest.main()


class RoundTwo(unittest.TestCase):
    def test_held1_is_read_from_the_held_briefs_of_the_round_one_manifest(self):
        import paths
        cases = [{"brief": {"id": f"{split}_{style}_prop_0", "split": split, "noun": "jar"}} for split in ("tune", "held") for style in ("ink", "oil")]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(paths, "runtime_home", Path(tmp)):
            self.assertEqual(gbriefs.briefs("held1"), [])       # the manifest lies beside the bench outputs, most computers have none
            file = Path(tmp) / "output/blocks/generate/r1_manifest.json"
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps({"cases": cases}))
            self.assertEqual(gbriefs.briefs("held1"), [{"id": f"held1_{style}_prop_0", "split": "held1", "noun": "jar"} for style in ("ink", "oil")])

    def test_text_reading_counts_missing_words(self):
        import gtext
        self.assertEqual(gtext.missing_words("Harvest Moon", "HARVEST MOON"), 0)
        self.assertEqual(gtext.missing_words("Harvest Moon", "Harvst Moon"), 0)  # one edit on a long word
        self.assertEqual(gtext.missing_words("OPEN", "DPEN"), 1)               # none on a short one
        self.assertEqual(gtext.missing_words("GAME OVER", "GAMEOVER"), 0)
        self.assertEqual(gtext.missing_words("Level Up", "Levl"), 1)
        text = next(b for b in gbriefs.briefs("tune") if b["subject"] == "text_graphic")
        self.assertEqual(text["text"], text["noun"])
        self.assertFalse(text["single"])
        self.assertIsNone(__import__("gembed").prompt_name(text))

    def test_wording_changes_the_render_key_only_when_the_request_changes(self):
        suite = _load("suite")
        b = next(b for b in gbriefs.briefs("tune") if b["subject"] == "vfx")
        keys = {r: [suite.render_key(r, s, b) for s in suite.SEEDS] for r in ("klein", "klein_exp", "klein_tuned", "klein_retry")}
        self.assertEqual(keys["klein_retry"][0], keys["klein"][0])        # first seed: plain
        self.assertEqual(keys["klein_retry"][1], keys["klein_exp"][1])    # second: explicit, the same request as klein_exp
        self.assertEqual(suite.wording_at("klein_retry", 9), "tuned")
        if not gbriefs.tuned(b) and gbriefs.tuned_style(b) == b["style_text"]:
            self.assertEqual(keys["klein_tuned"], keys["klein"])           # an empty pack asks what klein asks
        else:
            self.assertNotEqual(keys["klein_tuned"][0], keys["klein"][0])
