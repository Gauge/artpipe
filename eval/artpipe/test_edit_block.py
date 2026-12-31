"""Fast deterministic unit tests for building block 8 (edit): the keep_source finish and the bench's checks (each
fails on a known-bad output and passes on a clean one)."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "eval/artpipe/blocks/edit"), str(ROOT / "eval/artpipe/blocks"), str(ROOT / "tools/artpipe")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ecases
import edit_recipe
import emetrics as M
import eplants
import escore
import contract
import model_profiles as profiles
import pixel_edits
import repaint
import visual


def _reference_scales(job, size, extra=None):
    """[(scale node, its width, its height)] in front of each reference latent of the edit graph of a picture of `size`."""
    seen = []

    class Drawn(Exception):
        pass

    def render(graph):
        for node in graph.values():
            if node["class_type"] == "ReferenceLatent":
                scale = graph[graph[node["inputs"]["latent"][0]]["inputs"]["pixels"][0]]
                row = scale["class_type"], scale["inputs"].get("width"), scale["inputs"].get("height")
                if row not in seen:
                    seen.append(row)
        raise Drawn

    with tempfile.TemporaryDirectory() as tmp:
        Image.new("RGB", size).save(Path(tmp) / "in.png")
        Image.new("RGB", (300, 900)).save(Path(tmp) / "style.png")
        try:
            visual.visual({"kind": "edit", "prompt": "Make it red.", "seed": 1, "input": "in.png", "id": "e", **job, **(extra or {})},
                          Path(tmp), lambda name: Path(tmp) / Path(name).name, render)
        except Drawn:
            pass
    return seen


class ReferenceGridTests(unittest.TestCase):
    """What an edit keeps stays on its pixels only when the edited picture is encoded on the grid of the result."""

    def test_the_edited_picture_is_encoded_at_the_size_of_the_result(self):
        for engine in ("klein", "qwenedit"):
            for size, result in (((1024, 768), (1024, 768)), ((1216, 832), (1216, 832)), ((1152, 896), (1152, 896)),
                                 ((700, 500), (704, 496)), ((2048, 1152), (1488, 832))):
                with self.subTest(engine=engine, size=size):
                    self.assertEqual(_reference_scales({"engine": engine}, size), [("ImageScale", *result)])

    def test_other_references_keep_their_own_size(self):
        for engine in ("klein", "qwenedit"):
            with self.subTest(engine):
                self.assertEqual(_reference_scales({"engine": engine, "references": ["style.png"]}, (1216, 832)),
                                 [("ImageScale", 1216, 832), ("ImageScaleToTotalPixels", None, None)])

    def test_another_shape_asked_for_keeps_the_old_way(self):
        self.assertEqual(_reference_scales({"engine": "klein", "size": [1024, 1024]}, (1216, 832)),
                         [("ImageScaleToTotalPixels", None, None)])
        self.assertEqual(_reference_scales({"engine": "qwenedit", "size": [1024, 1024]}, (1216, 832)), [])

    def test_preflight_uses_the_grid_of_an_existing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.png"
            Image.new("RGB", (700, 500)).save(source)
            for engine in ("klein", "qwenedit"):
                step = {"kind": "edit", "input": str(source), "engine": engine, "prompt": "Edit it.", "seed": 1}
                for size, expected in (({}, [(704, 496)]), ({"size": [1024, 1024]}, [])):
                    with self.subTest(engine=engine, size=size):
                        graph = visual.visual({**step, **size}, None, Path, lambda graph: graph)
                        scales = [(n["inputs"]["width"], n["inputs"]["height"]) for n in graph.values()
                                  if n["class_type"] == "ImageScale"]
                        self.assertEqual(scales, expected)

    def test_input_can_supply_only_identity(self):
        for engine in ("klein", "qwenedit"):
            scales = _reference_scales({"engine": engine, "_in_place": False}, (1024, 1024))
            self.assertTrue(all(kind != "ImageScale" for kind, _, _ in scales))

    def test_edit_dependencies_include_both_reference_encoders(self):
        import main
        import steer

        for engine in ("klein", "qwenedit"):
            step = {"kind": "edit", "input": "source.png", "references": ["style.png"],
                    "engine": engine, "prompt": "Edit it.", "seed": 1}
            with self.subTest(engine=engine):
                nodes = steer.dependencies([step], main.locks())["nodes"]
                self.assertLessEqual({"ImageScale", "ImageScaleToTotalPixels", "VAEEncode", "ReferenceLatent"},
                                     nodes)

    def test_a_guide_drawn_over_the_result_is_encoded_at_its_size(self):
        total = ("ImageScaleToTotalPixels", None, None)
        for engine in ("klein", "qwenedit"):
            with self.subTest(engine):
                # The input keeps its own shape here, the skeleton is drawn at the size of the result.
                self.assertEqual(_reference_scales({"engine": engine, "pose": "wave", "size": [832, 1216]}, (1024, 1024)),
                                 [total, ("ImageScale", 832, 1216)])
                self.assertEqual(_reference_scales({"engine": engine, "references": ["in.png"], "_guide": True}, (1216, 832)),
                                 [("ImageScale", 1216, 832)])
        # A guide of another shape is no map of the result.
        self.assertEqual(_reference_scales({"engine": "klein", "references": ["style.png"], "_guide": True}, (1216, 832)),
                         [("ImageScale", 1216, 832), total])

    def test_a_region_control_lies_on_the_result_and_a_region_reference_does_not(self):
        total = ("ImageScaleToTotalPixels", None, None)
        for region, scale in (({"control": "in.png"}, None), ({"control": "style.png"}, total),
                              ({"reference": "in.png"}, total), ({"reference": "in.png", "control": None}, total)):
            with self.subTest(region):
                job = {"engine": "klein", "regions": [{"mask": "in.png", **region}]}
                self.assertEqual(_reference_scales(job, (1216, 832)), [("ImageScale", 1216, 832), *([scale] if scale else [])])

    def test_guide_flag_does_not_claim_character_input_or_break_with_pose_or_cwd_control(self):
        # _guide without references must never crash on empty refs or treat an _in_place=False input as a guide.
        self.assertEqual(visual.grid_refs({"_guide": True}, [], 1024, 1024, planning=True), set())
        for engine in ("klein", "qwenedit"):
            with self.subTest(case="guide_without_refs", engine=engine):
                scales = _reference_scales({"engine": engine, "_in_place": False, "_guide": True}, (1024, 1024))
                self.assertTrue(all(kind != "ImageScale" for kind, _, _ in scales))
        # _guide with references plus a drawn skeleton keeps both on the result grid.
        with tempfile.TemporaryDirectory() as tmp:
            guide = Path(tmp) / "guide.png"
            Image.new("RGB", (832, 1216)).save(guide)
            src = Path(tmp) / "src.png"
            Image.new("RGB", (1024, 1024)).save(src)
            self.assertEqual(
                visual.grid_refs({"input": str(src), "references": [str(guide)], "_guide": True},
                                 [src, guide, "control.png"], 832, 1216, drawn=True, planning=True),
                {1, 2},
            )
            # A stale control.png of another shape in the working directory must not divert plan from run.
            stale = Path(tmp) / "control.png"
            Image.new("RGB", (300, 900)).save(stale)
            self.assertEqual(
                visual.grid_refs({"input": str(src), "pose": "wave"}, [src, stale], 832, 1216, drawn=True, planning=True),
                {1},
            )

    def test_same_shape_allows_only_the_rounding_of_each_side(self):
        for size, w, h, same in (((700, 500), 704, 496, True), ((1000, 1000), 1024, 1024, True), ((1216, 832), 1232, 832, True),
                                 ((1216, 832), 1248, 832, False), ((1024, 768), 768, 1024, False), ((512, 512), 1024, 960, False)):
            with self.subTest(size=size, result=(w, h)):
                self.assertIs(visual.same_shape(size, w, h), same)


def _scene(w=96, h=80, alpha=False):
    """A red disc and a green bar with dark outline strokes on a flat blue-grey backdrop (optionally a cutout)."""
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.full((h, w, 3), (150, 160, 175), np.uint8)
    disc = (xx - 30) ** 2 + (yy - 40) ** 2 < 18 ** 2
    rgb[disc] = (210, 40, 40)
    rgb[20:60, 62:84] = (40, 170, 70)
    ring = ((xx - 30) ** 2 + (yy - 40) ** 2 < 20 ** 2) & ~((xx - 30) ** 2 + (yy - 40) ** 2 < 18 ** 2)
    rgb[ring] = (15, 15, 15)
    rgb[::4, 40:60] = (60, 60, 60)  # fine lines in the backdrop: detail a blur removes
    rgb[10:16, 62:84] = (15, 15, 15)
    a = np.full((h, w), 255, np.uint8)
    if alpha:
        a[:] = 0
        a[10:70, 8:90] = 255
    return np.dstack([rgb, a])


def _prep(instr="recolour", alpha=False):
    src = _scene(alpha=alpha)
    hue = ecases.hue_deg(src[..., :3])
    sat = ecases.hsv(src[..., :3])[1]
    target = ecases.in_band(hue, "red") & (sat > 0.3)
    subject = src[..., 3] / 255.0
    reg = ecases.regions(src, subject, target, alpha, backdrop_is_target=False)
    return {"src": src, "instr": instr, "colour": "blue", "regions": reg, "has_cutout": alpha, "alpha": subject}


def _ideal(prep):
    out = prep["src"].copy()
    t = prep["regions"]["target"]
    out[..., :3][t] = (40, 70, 220)
    return out


class KeepSourceTests(unittest.TestCase):
    def _files(self, tmp, src_size, out_size, alpha):
        src = Image.new("RGBA" if alpha else "RGB", src_size, (10, 20, 30, 255) if alpha else (10, 20, 30))
        if alpha:
            a = Image.new("L", src_size, 255)
            a.paste(0, (0, 0, src_size[0] // 2, src_size[1]))
            src.putalpha(a)
        out = Image.new("RGB", out_size, (200, 100, 50))
        s, o = Path(tmp) / "src.png", Path(tmp) / "out.png"
        src.save(s)
        out.save(o)
        return s, o

    def test_resizes_to_the_input_and_restores_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, o = self._files(tmp, (50, 37), (48, 32), True)
            changed = pixel_edits.keep_source(o, s)
            self.assertEqual(set(changed), {"resized", "alpha"})
            with Image.open(o) as image:
                self.assertEqual(image.mode, "RGBA")
                self.assertEqual(image.size, (50, 37))
                self.assertEqual(image.getchannel("A").getextrema(), (0, 255))
                self.assertEqual(image.getchannel("A").tobytes(), Image.open(s).getchannel("A").tobytes())

    def test_an_opaque_input_of_the_same_size_is_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, o = self._files(tmp, (48, 32), (48, 32), False)
            before = o.read_bytes()
            self.assertEqual(pixel_edits.keep_source(o, s), {})
            self.assertEqual(o.read_bytes(), before)

    def test_option_gates(self):
        edit = {"kind": "edit", "input": "a.png", "prompt": "x"}
        self.assertTrue(pixel_edits.keeps_source(edit))
        self.assertFalse(pixel_edits.keeps_source({**edit, "keep_source": False}))
        for key in ("width", "height", "size", "cutout", "tileable"):
            self.assertFalse(pixel_edits.keeps_source({**edit, key: 1}), key)
        self.assertFalse(pixel_edits.keeps_source({"kind": "klein", "input": "a.png"}))
        self.assertFalse(pixel_edits.keeps_source({"kind": "edit", "prompt": "x"}))


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.prep = _prep()
        self.ideal = _ideal(self.prep)
        self.rng = np.random.default_rng(5)

    def _failed(self, out, prep=None):
        checks = escore.score(prep or self.prep, "photo", out)
        return {c["name"] for c in checks if c["name"] not in escore.ADVISORY and not _ok(c)}

    def test_the_ideal_edit_and_benign_variants_pass_every_check(self):
        self.assertEqual(self._failed(self.ideal), set())
        for name in eplants.BENIGN:
            self.assertEqual(self._failed(eplants.benign(name, self.ideal, self.rng)), set(), name)

    def test_aligned_review_facts_are_advisory(self):
        names = {c["name"] for c in escore.score(self.prep, "photo", self.ideal, style="photoreal", subject="character")}
        self.assertLessEqual({"aligned_margin", "aligned_outside"} & names, set(escore.ADVISORY))
        self.assertTrue({"aligned_margin", "aligned_outside"} <= set(escore.ADVISORY))
        self.assertEqual(self._failed(self.ideal), set())

    def test_the_input_unchanged_fails_the_instruction(self):
        self.assertEqual(self._failed(self.prep["src"].copy()), {"recolour_hit"})

    def test_half_done_and_wrong_colour_fail_the_instruction(self):
        half = self.prep["src"].copy()
        t = self.prep["regions"]["target"].copy()
        t[:, 30:] = False
        half[..., :3][t] = (40, 70, 220)
        self.assertIn("recolour_hit", self._failed(half))
        wrong = self.ideal.copy()
        wrong[..., :3][self.prep["regions"]["target"]] = (230, 200, 30)
        self.assertEqual(self._failed(wrong), {"recolour_hit"})

    def test_size_and_alpha_changes_are_caught(self):
        self.assertEqual(self._failed(self.ideal[:-3]), {"size_exact"})
        alpha = _prep(alpha=True)
        out = _ideal(alpha)
        self.assertEqual(self._failed(out, alpha), set())
        opaque = out.copy()
        opaque[..., 3] = 255
        self.assertEqual(self._failed(opaque, alpha), {"alpha_error"})

    def test_a_change_outside_the_region_is_caught(self):
        out = self.ideal.copy()
        out[2:20, 2:30, :3] = (255, 255, 0)
        self.assertIn("outside_changed", self._failed(out))
        tint = self.ideal.copy()
        tint[..., :3][~self.prep["regions"]["near"]] = np.clip(
            tint[..., :3][~self.prep["regions"]["near"]].astype(int) + (12, 0, -12), 0, 255)
        self.assertIn("palette_drift", self._failed(tint))

    def test_blur_noise_and_blocks_are_caught(self):
        for check, name, args in (("structure_loss", "blur", {"sigma": 1.5}), ("flat_noise", "gauss", {"sigma": 6.0}),
                                  ("blockiness", "jpeg", {"q": 6}), ("edge_energy_dev", "blur", {"sigma": 1.8})):
            out, effective = eplants.apply(check, name, args, self.ideal, self.prep, self.rng)
            self.assertTrue(effective, check)
            self.assertIn(check, self._failed(out), check)

    def test_plants_need_a_real_change(self):
        flat = _prep()
        flat["src"][...] = (100, 100, 100, 255)
        out, effective = eplants.apply("structure_loss", "blur", {"sigma": 1.5}, flat["src"], flat, self.rng)
        self.assertFalse(effective)

    def test_background_instruction(self):
        src = _scene(alpha=True)
        subject = src[..., 3] / 255.0
        back = subject <= 0.02
        reg = ecases.regions(src, subject, back, True, backdrop_is_target=True)
        reg["target"] = ecases.erode(back, 2)
        prep = {"src": src, "instr": "background", "colour": "green", "regions": reg, "has_cutout": True, "alpha": subject}
        prep["src"] = src.copy()
        prep["src"][..., 3] = 255
        ideal = prep["src"].copy()
        ideal[..., :3][back] = (40, 200, 60)
        self.assertEqual(self._failed(ideal, prep), set())
        self.assertIn("backdrop_hit", self._failed(prep["src"].copy(), prep))
        noisy = ideal.copy()
        noisy[..., :3][back] = np.clip(noisy[..., :3][back] + self.rng.normal(0, 30, (int(back.sum()), 3)), 0, 255).astype(np.uint8)
        self.assertIn("backdrop_flat", self._failed(noisy, prep))


def own_suite():
    """Every block has a `suite`: load the one of this block afresh, whatever ran before in this process."""
    with mock.patch.dict(sys.modules), mock.patch.object(sys, "path", [str(ROOT / "eval/artpipe/blocks/edit"), *sys.path]):
        sys.modules.pop("suite", None)
        return importlib.import_module("suite")


class RecipeTests(unittest.TestCase):
    """The masked recipe the bench measures: option merging and the three prompt wordings."""

    def setUp(self):
        self.suite = own_suite()

    def test_masked_engines_carry_the_recipe_and_null_drops_it(self):
        s = self.suite
        self.assertEqual(s._options("klein_masked"), {"crop_context": 0.25})
        self.assertEqual(s._options("klein"), {})
        self.assertEqual(s._options("klein_masked2"), {"crop_context": 0.5})
        saved = s.ENGINE_OPTIONS
        try:
            s.ENGINE_OPTIONS = {"crop_context": None, "steps": 8}
            self.assertEqual(s._options("klein_masked"), {"steps": 8})
        finally:
            s.ENGINE_OPTIONS = saved

    def test_prompt_wording_is_selected_by_name(self):
        s = self.suite
        prep = {"plain": "p", "prompt": "k", "strict": "s"}
        saved = s.PROMPT_STYLE
        try:
            for name, want in (("strict", "s"), ("plain", "p"), ("keep", "k")):
                s.PROMPT_STYLE = name
                self.assertEqual(s._prompt(prep), want)
        finally:
            s.PROMPT_STYLE = saved


class DefaultRecipeTests(unittest.TestCase):
    """The production defaults for a masked Klein edit: the measured context and the strict wording, both per step
    overridable (`tools/artpipe/edit_recipe.py`)."""

    step = {"id": "e", "kind": "edit", "input": "in.png", "mask": "m.png", "seed": 17}
    recipe = {"instruction": "recolour", "source": "red", "colour": "blue"}

    def test_a_masked_edit_takes_the_measured_context_and_the_strict_wording(self):
        out = edit_recipe.apply({**self.step, "prompt_recipe": self.recipe})
        self.assertEqual(out["crop_context"], edit_recipe.CROP_CONTEXT)
        self.assertEqual(out["crop_context"], 0.25)
        self.assertEqual(out["prompt"], "Change the red parts of the image to blue. Recolour every red area "
                                       "completely and evenly, so no red is left. Keep everything else exactly the same.")
        self.assertTrue(repaint.wanted(out))  # the cropped path is the one that runs

    def test_a_step_chooses_its_own_wording(self):
        texts = {style: edit_recipe.apply({**self.step, "prompt_recipe": dict(self.recipe, style=style)})["prompt"]
                 for style in edit_recipe.STYLES}
        self.assertEqual(texts["plain"], "Change the red parts of the image to blue.")
        self.assertEqual(texts["keep"], texts["plain"] + " Keep everything else exactly the same.")
        self.assertIn("so no red is left", texts["strict"])
        self.assertEqual(len(set(texts.values())), 3)

    def test_a_prompt_and_a_crop_context_on_the_step_win(self):
        out = edit_recipe.apply({**self.step, "crop_context": 0.5, "prompt": "Mine.", "prompt_recipe": self.recipe})
        self.assertEqual((out["crop_context"], out["prompt"]), (0.5, "Mine."))
        self.assertEqual(edit_recipe.apply({**self.step, "crop_context": 0})["crop_context"], 0)

    def test_no_region_and_no_measured_engine_take_no_context(self):
        for extra in ({"engine": "qwenedit"}, {"size": [512, 512]}, {"regions": [{"mask": "m.png"}]},
                      {"batch_size": 2}, {"tileable": True},
                      {"recolor": [{"name": "n", "mask": "m.png", "color": "#ff0000"}]}):
            self.assertNotIn("crop_context", edit_recipe.apply({**self.step, **extra}), extra)
        unmasked = edit_recipe.apply({"id": "e", "kind": "edit", "input": "in.png", "prompt": "Mine.", "seed": 17})
        self.assertNotIn("crop_context", unmasked)
        self.assertTrue(edit_recipe.masked({**self.step, "prompt": "x"}))

    def test_the_wording_is_the_only_default_the_recipe_adds(self):
        self.assertTrue(pixel_edits.keeps_source({"kind": "edit", "input": "in.png", "prompt": "x"}))
        self.assertNotIn("keep_source", edit_recipe.apply(self.step))

    def test_the_recipe_follows_the_family_default_engine(self):
        """The engine the recipe belongs to is the one an `edit` step resolves to when it names none, read from the
        family default (`model_profiles.FAMILIES["edit"]`) rather than copied into the recipe: move the default and
        the recipe moves with it."""
        default, other = profiles.FAMILIES["edit"][0], profiles.FAMILIES["edit"][-1]
        self.assertTrue(edit_recipe.masked({**self.step, "engine": default}))
        self.assertNotIn("crop_context", edit_recipe.apply({**self.step, "engine": other}))
        saved = profiles.FAMILIES["edit"]
        try:
            profiles.FAMILIES["edit"] = (other, default)  # the family default moves
            self.assertEqual(profiles.default_engine({"kind": "edit"}), other)
            self.assertEqual(edit_recipe.measured_engine(self.step), other)  # a step naming no engine
            self.assertTrue(edit_recipe.masked(self.step))
            self.assertEqual(edit_recipe.apply(self.step)["crop_context"], edit_recipe.CROP_CONTEXT)
            self.assertNotIn("crop_context", edit_recipe.apply({**self.step, "engine": default}))
            described = contract.describe()["edit"]["defaults"]  # describe reads the same family default
            self.assertEqual(described["crop_context"]["when"]["engine"], other)
            self.assertEqual(described["engine"].split(" for ")[0], other)
        finally:
            profiles.FAMILIES["edit"] = saved
        self.assertEqual(profiles.default_engine({"kind": "edit"}), default)
        self.assertIn("crop_context", edit_recipe.apply({**self.step, "engine": default}))
        self.assertNotIn("crop_context", edit_recipe.apply({**self.step, "engine": other}))

    def test_planning_accepts_a_recipe_and_rejects_a_broken_one(self):
        contract.step({"id": "e", "kind": "edit", "input": "$a", "mask": "$m", "seed": 17,
                       "prompt_recipe": {"instruction": "background", "colour": "green"}}, {}, lambda p: Path(p), {})
        for bad in ({"instruction": "recolour", "colour": "blue"},  # no source
                    {"instruction": "shade"}, {"colour": "blue"}, "strict", {"instruction": "background",
                                                                               "colour": "green", "style": "loud"}):
            with self.assertRaises(ValueError, msg=bad):
                contract.settings(dict(self.step, prompt_recipe=bad))

    def test_describe_reports_the_defaults(self):
        fields = contract.describe()["edit"]
        self.assertEqual(fields["defaults"]["crop_context"]["value"], edit_recipe.CROP_CONTEXT)
        self.assertEqual(fields["defaults"]["keep_source"], True)
        self.assertTrue(fields["prompt_recipe"]["style"].startswith(edit_recipe.DEFAULT_STYLE))
        self.assertIn("prompt_recipe", fields["fields"])

    def test_describe_scopes_the_crop_default_to_the_steps_that_take_it(self):
        """The described condition is the predicate's own: a step built from it is cropped, and each key it says
        disqualifies the crop really does."""
        scope = contract.describe()["edit"]["defaults"]["crop_context"]
        self.assertEqual(scope, edit_recipe.crop_default())
        self.assertEqual(scope["when"]["engine"], profiles.default_engine({"kind": "edit"}))
        self.assertEqual(contract.describe()["edit"]["defaults"]["engine"].split(" for ")[0], scope["when"]["engine"])
        scope["when"]["engine"] = "changed"  # a caller editing the described dict changes no later answer
        self.assertNotEqual(edit_recipe.crop_default()["when"]["engine"], "changed")
        self.assertEqual(scope["null"], "no crop")
        self.assertIn("crop_context", scope["override"])
        when = edit_recipe.crop_default()["when"]
        step = {"kind": when["kind"], "engine": when["engine"], "prompt": "x"}
        step[when["region_one_of"][0]] = "m.png"
        self.assertTrue(edit_recipe.masked(step), when["region_one_of"])
        self.assertEqual(edit_recipe.apply(step)["crop_context"], scope["value"])
        without = {key: value for key, value in step.items() if key not in when["region_one_of"]}
        self.assertFalse(edit_recipe.masked(without))
        self.assertFalse(edit_recipe.masked({**step, "batch_size": when["batch_size"] + 1}))
        self.assertFalse(edit_recipe.masked({**step, "engine": "qwenedit"}))
        for reason, keys in when["keys_absent"].items():
            for key in keys:
                self.assertFalse(edit_recipe.masked({**step, key: True}), (reason, key))
        named = set(when["region_one_of"]) | {key for keys in when["keys_absent"].values() for key in keys}
        for key in contract.FIELDS["edit"].split():  # nothing else takes the crop off
            # outline_only and rejoin draw nothing, so there is no crop to take off
            if key not in named and key not in ("engine", "batch_size", "outline_only", "rejoin"):
                self.assertTrue(edit_recipe.masked({**step, key: True}), key)
        self.assertTrue(edit_recipe.masked({**step, "keep_unchanged": False}))
        self.assertNotIn("crop_context", edit_recipe.apply({**step, "crop_context": None}))

    def test_the_default_context_reaches_the_crop_and_a_step_overrides_it(self):
        prep = _prep()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, msk = root / "in.png", root / "mask.png"
            Image.fromarray(prep["src"]).save(src)
            Image.fromarray((prep["regions"]["target"] * 255).astype(np.uint8), "L").save(msk)

            def render(graph):  # the engine's own canvas: the step pastes it back through the mask
                raw = root / "raw.png"
                Image.new("RGB", (32, 32), (20, 200, 60)).save(raw)
                return raw

            crops = {}
            for name, extra in (("", {}), ("_wide", {"crop_context": 0.75})):
                dest = root / f"out{name}"
                step = {"id": "e", "kind": "edit", "input": str(src), "mask": str(msk), "seed": 17, "prompt": "x"}
                self.assertEqual(Path(visual.visual({**step, **extra}, dest,  # visual() applies the recipe itself
                                                    lambda p: Path(p), render)).name, "edited.png")
                crops[name] = json.loads((dest / "crop.json").read_text())
        self.assertEqual(crops[""]["context"], edit_recipe.CROP_CONTEXT)
        self.assertEqual(crops["_wide"]["context"], 0.75)
        area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
        self.assertLess(area(crops[""]["box"]), area(crops["_wide"]["box"]))

    def test_a_null_context_turns_the_default_crop_off(self):
        off = {**self.step, "prompt": "x", "crop_context": None}
        self.assertNotIn("crop_context", edit_recipe.apply(off))
        self.assertFalse(repaint.wanted(edit_recipe.apply(off)))
        contract.settings(off)
        self.assertNotIn("crop.json", contract.outputs(off, {}))
        with self.assertRaises(ValueError):  # a repair has no default to turn off
            contract.settings({"id": "r", "kind": "repair", "mode": "inpaint", "input": "in.png", "mask": "m.png",
                               "prompt": "x", "crop_context": None})

    def test_planning_sees_the_default_crop(self):
        masked = {**self.step, "prompt": "x"}
        self.assertIn("crop.json", contract.outputs(masked, {}))  # the renderer writes it, so the plan names it
        self.assertNotIn("crop.json", contract.outputs({**masked, "engine": "qwenedit"}, {}))
        contract.settings({**masked, "ramp": 8})  # ramp needs a crop, and the default is one
        with self.assertRaises(ValueError):
            contract.settings({**masked, "ramp": 8, "crop_context": None})

    def test_a_recipe_slot_is_a_colour_name(self):
        for bad in (5, "", "  ", ["red"]):
            with self.assertRaises(ValueError, msg=bad):
                contract.settings(dict(self.step, prompt_recipe=dict(self.recipe, colour=bad)))

    def test_a_bench_study_without_the_crop_reaches_the_step(self):
        s = own_suite()
        saved = s.ENGINE_OPTIONS
        try:
            s.ENGINE_OPTIONS = {"crop_context": None}
            self.assertEqual(s._options("klein_masked", step=True), {"crop_context": None})
            self.assertEqual(s._options("klein_masked"), {})  # the render key is unchanged
        finally:
            s.ENGINE_OPTIONS = saved

    def test_the_bench_prompts_are_the_production_wordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in.png"
            Image.fromarray(_scene()).save(source)
            prep = ecases.prepare({"image": str(source), "id": "c1"}, "photo", "recolour")
        self.assertIsNotNone(prep)
        for style, key in (("plain", "plain"), ("keep", "prompt"), ("strict", "strict")):
            self.assertEqual(prep[key], edit_recipe.prompt("recolour", style, source=prep["source_colour"],
                                                          colour=prep["colour"]), style)

    def test_the_background_wordings_are_the_measured_sentences(self):
        plain = edit_recipe.prompt("background", "plain", colour="green")
        self.assertEqual(plain, "Replace the background with a flat solid green colour.")
        self.assertEqual(edit_recipe.prompt("background", "keep", colour="green"),
                         plain + " Keep the subject in the foreground exactly the same.")
        self.assertEqual(edit_recipe.prompt("background", "strict", colour="green"),
                         "Replace the entire background with one perfectly flat solid green colour: a uniform fill "
                         "with no texture, no gradient, no brush strokes and no shadows. Keep the subject in the "
                         "foreground exactly the same.")

    def test_a_material_change_asks_for_a_surface_and_nothing_else(self):
        text = edit_recipe.prompt("material", material="bleached bone", colour="crimson")
        self.assertTrue(text.startswith("Repaint the main object: all of its parts, large and small, get the same crimson surface that "
                                        "looks like bleached bone."))
        self.assertIn("Keep the exact shape, every part", text)
        self.assertTrue(text.endswith("Add nothing."))
        step = {"id": "e", "kind": "edit", "input": "in.png", "seed": 17,
                "prompt_recipe": {"instruction": "material", "material": "cork", "colour": "blue", "source": "kettle"}}
        contract.settings(dict(step))
        self.assertIn("Repaint the kettle: all of its parts, large and small, get the same blue surface that looks like cork.",
                      edit_recipe.apply(step)["prompt"])
        with self.assertRaises(ValueError):
            contract.settings(dict(step, prompt_recipe={"instruction": "material", "colour": "blue"}))

    def test_every_region_option_alone_qualifies_the_step_for_the_crop(self):
        for region in ("mask", "box", "element"):  # the contract names all three, whatever the module lists
            step = {"id": "e", "kind": "edit", "input": "in.png", "seed": 17, region: "r.png"}
            self.assertTrue(edit_recipe.masked(step), region)

    def test_masked_answers_false_to_every_step_it_declines(self):
        repair = {"id": "r", "kind": "repair", "mode": "inpaint", "input": "in.png", "mask": "m.png", "prompt": "x"}
        unregioned = {"id": "e", "kind": "edit", "input": "in.png", "prompt": "x", "seed": 17}
        self.assertIs(edit_recipe.masked(repair), False)  # another kind of step
        self.assertIs(edit_recipe.masked({**self.step, "engine": "qwenedit"}), False)  # another engine
        self.assertIs(edit_recipe.masked(unregioned), False)  # no region at all
        self.assertIs(edit_recipe.masked({**self.step, "tileable": True}), False)  # another canvas asked for

    def test_every_disqualifying_option_takes_the_crop_off(self):
        for key in ("width", "height", "size", "cutout", "tileable",  # another canvas
                    "regions", "pose", "keypoints", "tile_size",  # crop blocked
                    "recolor", "transform", "repose", "canvas", "cleanup", "hand_repair"):  # a CPU edit
            self.assertFalse(edit_recipe.masked({**self.step, key: True}), key)

    def test_a_recipe_may_use_every_known_key(self):
        contract.settings(dict(self.step, prompt_recipe={"instruction": "recolour", "source": "red",
                                                          "colour": "blue", "style": "keep"}))

    def test_an_unknown_recipe_key_is_rejected(self):
        with self.assertRaises(ValueError):
            contract.settings(dict(self.step, prompt_recipe={"instruction": "recolour", "source": "red",
                                                              "colour": "blue", "junk": 1}))

    def test_a_recipe_source_must_be_a_colour_name(self):
        for bad in (5, "", "  ", ["red"]):
            with self.assertRaises(ValueError, msg=bad):
                contract.settings(dict(self.step, prompt_recipe=dict(self.recipe, source=bad)))

    def test_a_broken_recipe_is_rejected_even_when_a_prompt_wins(self):
        with self.assertRaises(ValueError):  # the wording check is validate's own, not apply's
            contract.settings(dict(self.step, prompt="Mine.",
                                   prompt_recipe={"instruction": "recolour", "colour": "blue"}))

    def test_unmasked_edit_warns_in_plan_and_result_without_blocking(self):
        import execution
        import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.png"
            msk = root / "m.png"
            Image.new("RGB", (64, 64), (100, 120, 140)).save(src)
            Image.new("L", (64, 64), 255).save(msk)
            hw = {"devices": [{"name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 14000}],
                  "device_resolution": {"device": {"name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 14000}},
                  "ram_mib": 65536, "ram_available_mib": 32768}
            unmasked = {"id": "e_plain", "kind": "edit", "input": "in.png", "prompt": "Change red to blue", "seed": 17}
            masked = {**unmasked, "id": "e_mask", "mask": "m.png"}
            cpu_edit = {"id": "e_cpu", "kind": "edit", "input": "in.png", "seed": 17,
                        "recolor": [{"name": "part", "mask": "m.png", "color": "#2040a0"}]}
            with (mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"),
                  mock.patch.object(main, "diagnostic_hardware", return_value=hw)):
                plan = main.plan({"steps": [unmasked, masked, cpu_edit]})
            self.assertTrue(plan["ok"])
            mask_notes = [w for w in plan.get("warnings", ()) if "without a mask" in w]
            self.assertEqual(len(mask_notes), 1)
            self.assertIn("e_plain:", mask_notes[0])
            self.assertIn("1 %", mask_notes[0])
            self.assertIn("90 %", mask_notes[0])
            self.assertIn("segment", mask_notes[0])
            import contract
            for region in ("mask", "protect"):
                self.assertIsNone(edit_recipe.unmasked_warning({**unmasked, region: "m.png"}))
                self.assertIn(region, contract.FIELDS["edit"].split())       # the advice names fields the step takes

            def fake_dispatch(j, dest, *args, **kwargs):
                out = dest / "edited.png"
                Image.new("RGB", (64, 64), (40, 80, 200)).save(out)
                return out, {"ok": True, "checks": [], "sha256": "0" * 64}

            import installation
            with (mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"),
                  mock.patch.object(main, "diagnostic_hardware", return_value=hw),
                  mock.patch.object(installation.Plan, "require", return_value=None),
                  mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}),
                  mock.patch.object(execution, "dispatch", side_effect=fake_dispatch)):
                res = main.run({"seed": 17, "steps": [unmasked, masked]})
            self.assertTrue(res["ok"])
            manifest = json.loads((root / res["manifest"]).read_text(encoding="utf-8"))
            by_id = {s["id"]: s["result"].get("warnings", []) for s in manifest["steps"]}
            self.assertTrue(any("without a mask" in w and "segment" in w for w in by_id["e_plain"]))
            self.assertFalse(any("without a mask" in w for w in by_id["e_mask"]))


class CaseTests(unittest.TestCase):
    def test_hue_names_cover_the_wheel(self):
        for deg in range(0, 360, 5):
            hits = [n for n, *_ in ecases.HUES if ecases.in_band(np.float32(deg), n)]
            self.assertEqual(len(hits), 1, deg)

    def test_limits_name_only_known_checks(self):
        prep = _prep()
        names = set(escore.LIMITS)
        for instr in ("recolour", "background"):
            prep["instr"] = instr
            for kind in ("photo", "alpha"):
                self.assertLessEqual(set(escore.applicable(prep, kind)), names)
        for check in eplants.PLANTS:
            self.assertIn(check, names)


def _ok(c):
    v, lim = c["value"], c["limit"]
    return v is not None and (v <= lim if c["op"] == "<=" else v >= lim)


if __name__ == "__main__":
    unittest.main()
