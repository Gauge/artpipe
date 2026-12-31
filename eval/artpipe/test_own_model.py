"""A repair runs on the model that made the picture, with its LoRAs, sampler, cfg and words, unless the caller names one."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import choice  # noqa: E402
import main  # noqa: E402
import model_profiles as profiles  # noqa: E402
import model_records  # noqa: E402
import own_model  # noqa: E402
import repair_families  # noqa: E402
import repaint  # noqa: E402
import visual  # noqa: E402

WORDS = "An ink drawing of a harbour with fishing boats"
LORA = {"file": "ink/ink-lines.safetensors", "weight": 0.7}
MADE = {
    "sdxl": {"engine": "sdxl", "steps": 31, "cfg": 5.5, "sampler": "euler_ancestral", "scheduler": "normal", "negative": "blurry",
             "clip_skip": 2, "loras": [LORA]},
    "animagine": {"model": "animagine", "steps": 27, "cfg": 6.5, "sampler": "euler_ancestral", "scheduler": "simple", "negative": "text"},
    "anime": {"engine": "anime", "steps": 33, "cfg": 4.5, "sampler": "euler", "scheduler": "beta", "negative": "text"},
    "klein": {"engine": "klein", "steps": 7, "sampler": "dpmpp_2m", "scheduler": "simple", "loras": [LORA]},
    "zimage": {"engine": "zimage", "steps": 11, "cfg": 1, "sampler": "euler", "scheduler": "beta"},
    "flux1": {"engine": "flux1", "steps": 22, "guidance": 2.7, "sampler": "dpmpp_2m", "scheduler": "beta"},
    "krea2": {"engine": "krea2", "steps": 9, "cfg": 1.0, "sampler": "euler", "scheduler": "beta"},
    "chroma": {"engine": "chroma", "steps": 26, "cfg": 4.2, "sampler": "euler", "scheduler": "beta", "shift": 1.7, "negative": "blurry"},
    "sd15": {"engine": "sd15", "steps": 31, "cfg": 6.5, "sampler": "dpmpp_2m", "scheduler": "karras", "clip_skip": 2, "negative": "blurry"},
}
WORK = {
    "inpaint": {"kind": "repair", "mask": "$mask", "method": "paint", "prompt": "Weathered planks, same drawing"},
    "fill": {"kind": "inpaint", "mask": "$mask", "method": "fill", "prompt": "A small brass lantern"},
    "outpaint": {"kind": "outpaint", "pad": [128, 0, 128, 0], "prompt": WORDS},
    "img2img": {"kind": "img2img", "prompt": WORDS},
}


def judge(step):
    return "now", SimpleNamespace(download=0, licences=[], items=[])


def finder(root=ROOT):
    return own_model.Finder(main.Bindings(root, root), lambda name: root / name)


def settle(doc, root=ROOT, **options):
    with mock.patch.object(choice, "rows", lambda step, judge, at=(), work=None: (choice.candidates(step, work), "")):
        return choice.settle(doc, lambda: judge, find=finder(root), **options)


def job(made, **fix):
    picture = {"id": "picture", "kind": "image", "seed": 3, "prompt": WORDS, "size": [1024, 1024], **made}
    return {"steps": [picture, {"id": "fix", "seed": 5, "input": "@picture", **fix}]}


def nodes(step):
    """{node type: [inputs]} of the graph this step builds."""
    step = dict(step)
    profiles.bind(step)
    if step["kind"] == "repaint":
        graph = repaint.preflight_graph(step)
    else:
        repaint.set_method(step)
        graph = visual.visual(step, None, lambda path: Path(str(path).strip("@$") + ".png"), lambda built: built)
    found = {}
    for node in graph.values():
        found.setdefault(node["class_type"], []).append(node["inputs"])
    return found


class TheGraph(unittest.TestCase):
    """The settings of the picture reach the graph of the repair."""

    def setUp(self):
        # The stock inpainting build is there, and must not take the place of another checkpoint.
        self.enterContext(mock.patch.object(repaint, "_installed_unet", return_value=True))
        self.enterContext(mock.patch.object(repaint, "_installed_controlnet", return_value=True))

    def test_selective_edit_keeps_the_compatible_source_model_and_loras(self):
        made = {**MADE["klein"], "loras": [LORA, {"file": "other.safetensors", "weight": 0.4}]}
        answer, doc, lines = settle(job(made, kind="edit", prompt="Add an ink blot", keep_unchanged=True, operation="edit"))
        self.assertIsNone(answer)
        step = doc["steps"][1]
        self.assertIn("the model that made the picture", lines["fix"])
        self.assertEqual((step["engine"], step["loras"], step["sampler"]), ("klein", made["loras"], made["sampler"]))
        self.assertEqual(step["prompt"], "Add an ink blot")

    def test_selective_edit_explains_incompatible_source_model(self):
        answer, _, _ = settle(job(MADE["sdxl"], kind="edit", prompt="Add an ink blot", keep_unchanged=True, operation="edit"))
        self.assertEqual(answer["code"], "choose_model")
        self.assertIn("use repaint", answer["error"])

    def test_named_addition_defaults_to_klein_only_when_no_draft_model_is_named(self):
        for model in (None, "flux3-klein"):
            with self.subTest(model=model):
                draw = {"edit_model": model} if model else {}
                answer, doc, _ = settle(job(MADE["sdxl"], kind="edit", prompt="Add one lantern on the bench.",
                                            keep_unchanged=True, operation="add", **draw))
                self.assertIsNone(answer)
                self.assertEqual(doc["steps"][1]["edit_model"], model or "klein-4b")

    def test_masked_removal_can_keep_a_native_model_and_its_loras(self):
        answer, doc, lines = settle(job(MADE["sdxl"], kind="repaint", box=[3, 4, 33, 44],
                                        method="paint", prompt="Remove the latch"))
        self.assertIsNone(answer)
        step = doc["steps"][-1]
        self.assertEqual((step["engine"], step["loras"], step["cfg"]), ("sdxl", [LORA], 5.5))
        self.assertIn("the model that made the picture", lines["fix"])

    def test_fixed_masked_fill_keeps_compatible_source_settings(self):
        made = {**MADE["klein"], "checkpoint": "custom.safetensors"}
        answer, doc, _ = settle(job(made, kind="repaint", box=[3, 4, 33, 44],
                                    prompt="Bare wall", method="fill"))
        self.assertIsNone(answer)
        step = doc["steps"][-1]
        repaint.set_method(step)
        self.assertEqual((step["engine"], step["checkpoint"], step["loras"], step["sampler"]),
                         ("klein", made["checkpoint"], [LORA], made["sampler"]))

    def test_repaint_remove_is_refused_with_edit_guidance(self):
        with self.assertRaisesRegex(ValueError, 'repaint has no method "remove"'):
            settle(job(MADE["sdxl"], kind="repaint", box=[3, 4, 33, 44],
                       prompt="Remove the latch", method="remove"))

    def test_picture_families_do_not_crash_on_keep_unchanged_without_mocking_rows(self):
        real_judge = lambda step: ({"verdict": "now", "vram_mib": 0, "reason": ""}, SimpleNamespace(download=0, required=[], problems=[], models=None))  # noqa: E731
        for model in MADE.keys() - {"klein"}:
            for fix in ({"kind": "edit", "keep_unchanged": True, "operation": "edit", "prompt": "Add a lantern"},):
                with self.subTest(model=model, kind=fix["kind"]):
                    answer, _, _ = choice.settle(job(MADE[model], **fix), lambda: real_judge, find=finder(ROOT))
                    self.assertEqual(answer["code"], "choose_model")
                    self.assertTrue(answer["ways"])

    def test_whole_picture_edit_uses_compatible_model_or_explains_klein_fallback(self):
        answer, doc, lines = settle(job(MADE["klein"], kind="edit", prompt="Make it dusk"))
        self.assertIsNone(answer)
        self.assertEqual((doc["steps"][1]["engine"], doc["steps"][1]["loras"]), ("klein", [LORA]))
        self.assertIn("the model that made the picture", lines["fix"])
        for model in ("sdxl", "zimage"):
            with self.subTest(model=model):
                answer, doc, lines = settle(job(MADE[model], kind="edit", prompt="Make it dusk"))
                self.assertIsNone(answer)
                self.assertIn("Runs on klein", lines["fix"])
                self.assertIn(model, lines["fix"])
                self.assertIn("repaint", lines["fix"])

    def fixed(self, name, work, **more):
        answer, doc, lines = settle(job(MADE[name], **WORK[work], **more))
        self.assertIsNone(answer, answer)
        self.assertIn("the model that made the picture", lines["fix"])
        step = doc["steps"][1]
        main.validate({"steps": doc["steps"]}, slots={})
        return step, nodes(step)

    def test_each_family_paints_with_its_own_weights_and_sampling(self):
        for name, made in MADE.items():
            family = profiles.metadata(name)["family"]
            for work in WORK:
                if repair_families.cannot(family, work):
                    continue
                with self.subTest(model=name, work=work):
                    step, graph = self.fixed(name, work)
                    files = profiles.metadata(name)["files"]
                    loaded = str(graph)
                    self.assertIn(files.get("checkpoint") or files["denoiser"], loaded)
                    self.assertNotIn("inpaint-01", loaded)
                    self.assertEqual("ink/ink-lines.safetensors" in loaded, "loras" in made)
                    sampler = graph.get("KSampler", [{}])[0]
                    if family == "klein":
                        if work != "inpaint":
                            self.assertEqual(graph["KSamplerSelect"][0]["sampler_name"], made["sampler"])
                            self.assertEqual(graph["BasicScheduler"][0]["steps"], made["steps"])
                        else:
                            self.assertEqual(graph["Flux2Scheduler"][0]["steps"], made["steps"])
                        continue
                    self.assertEqual([sampler[key] for key in ("steps", "sampler_name", "scheduler")],
                                     [made[key] for key in ("steps", "sampler", "scheduler")])
                    self.assertEqual(sampler["cfg"], made.get("cfg", 1.0))
                    if "negative" in made:
                        self.assertIn(made["negative"], [row["text"] for row in graph["CLIPTextEncode"]])
                    for key, node in (("guidance", "FluxGuidance"), ("shift", "ModelSamplingAuraFlow")):
                        if key in made:
                            self.assertEqual({row[key] for row in graph[node]}, {made[key]})

    def test_a_named_weight_file_repairs_its_own_picture(self):
        made = {**MADE["sd15"], "checkpoint": "mix/other.safetensors"}
        for more in (*WORK.values(), {"kind": "repaint", "mask": "$mask", "prompt": "Weathered planks", "method": "paint"}):
            _, doc, _ = settle(job(made, **more))
            self.assertEqual({row["ckpt_name"] for row in nodes(doc["steps"][1])["CheckpointLoaderSimple"]}, {"mix/other.safetensors"}, more)

    def test_the_denoise_stays_the_steps_own(self):
        for work, usual in (("inpaint", 1.0), ("img2img", 0.45)):
            for asked in (None, 0.6):
                with self.subTest(work=work, asked=asked):
                    _, graph = self.fixed("animagine", work, **({"denoise": asked} if asked else {}))
                    self.assertEqual(graph["KSampler"][0]["denoise"], asked or usual)

    def test_sdxl_and_klein_keep_their_own_fill_paths(self):
        step, graph = self.fixed("animagine", "fill")
        self.assertIn("DifferentialDiffusion", graph)
        self.assertIn("SetLatentNoiseMask", graph)
        self.assertNotIn("VAEEncodeForInpaint", graph)
        step, _ = self.fixed("klein", "fill")
        self.assertEqual((step["engine"], step["method"]), ("klein", "fill"))

    def test_the_stock_model_never_swaps_to_inpainting_build_silently(self):
        made = {key: value for key, value in MADE["sdxl"].items() if key != "loras"}
        _, doc, _ = settle(job(made, **WORK["inpaint"]))
        self.assertNotIn("inpaint-01", str(nodes(doc["steps"][1])))

    def test_explicit_fill_keeps_known_source_checkpoint_loras_sampler_cfg_and_prompt(self):
        made = {**MADE["sdxl"], "checkpoint": "custom/mix.safetensors"}
        answer, doc, lines = settle(job(made, kind="repaint", mask="$mask", method="fill"))
        self.assertIsNone(answer)
        step = doc["steps"][1]
        self.assertEqual((step["engine"], step["checkpoint"], step["loras"], step["sampler"], step["cfg"], step["prompt"]),
                         ("sdxl", "custom/mix.safetensors", [LORA], made["sampler"], 5.5, WORDS))
        self.assertEqual((step["method"], step["inpaint_latent"]), ("fill", "noise_mask"))
        self.assertIn("the model that made the picture", lines["fix"])
        # Unknown source falls back to Klein.
        unknown = {"steps": [{"id": "fix", "kind": "repaint", "input": "$photo", "mask": "$mask", "method": "fill", "prompt": "a jug", "seed": 5}]}
        ans, out, _ = settle(unknown)
        self.assertIsNone(ans)
        repaint.set_method(out["steps"][0])
        self.assertEqual(out["steps"][0]["engine"], "klein")

    def test_a_named_area_is_painted_the_same_way(self):
        _, doc, lines = settle(job(MADE["animagine"], kind="repaint", mask="$mask", method="paint", prompt="Weathered planks"))
        graph = nodes(doc["steps"][1])
        self.assertIn(profiles.metadata("animagine")["files"]["checkpoint"], str(graph))
        self.assertNotIn("UNETLoader", graph)
        self.assertEqual(graph["KSampler"][0]["cfg"], 6.5)


class WhatIsTaken(unittest.TestCase):
    def test_the_caller_keeps_every_field_that_is_named(self):
        _, doc, _ = settle(job(MADE["sdxl"], **WORK["inpaint"], cfg=3, sampler="lcm", loras=[]))
        step = doc["steps"][1]
        self.assertEqual((step["cfg"], step["sampler"], step["steps"], step["loras"]), (3, "lcm", 31, []))
        self.assertEqual(step["prompt"], WORK["inpaint"]["prompt"])

    def test_the_words_of_the_picture_serve_when_the_caller_gives_none(self):
        _, doc, lines = settle(job({**MADE["sdxl"], "style": "sepia"}, kind="outpaint", pad=[64, 0, 0, 0]))
        self.assertEqual((doc["steps"][1]["prompt"], doc["steps"][1]["style"]), (WORDS, "sepia"))
        self.assertIn("prompt", lines["fix"])

    def test_a_named_method_with_a_fixed_engine_is_left_alone(self):
        asked = job(MADE["sdxl"], **{**WORK["inpaint"], "method": "mend"})
        answer, doc, lines = settle(asked)
        self.assertEqual((answer, doc, lines), (None, asked, {}))

    def test_an_explicit_klein_fill_keeps_supported_source_settings(self):
        answer, doc, _ = settle(job(MADE["klein"], **WORK["fill"], engine="klein"))
        self.assertIsNone(answer)
        step = doc["steps"][-1]
        self.assertEqual((step["steps"], step["sampler"], step["scheduler"], step["loras"]),
                         (7, "dpmpp_2m", "simple", [LORA]))

    def test_orders_for_an_instruction_model_stay_where_they_were(self):
        for fix in ({"kind": "edit", "engine": "klein", "prompt": "make it night"},
                    {"kind": "repaint", "element": "coat", "method": "surface", "prompt": "A coat made of glass"},
                    {"kind": "inpaint", "mask": "$mask", "method": "mend", "prompt": "Repair the damage"},
                    {"kind": "img2img", "recolor": [{"name": "a", "mask": "m.png", "color": "#112233"}]}):
            with self.subTest(prompt=fix.get("prompt")):
                answer, _, lines = settle(job(MADE["sdxl"], **fix))
                self.assertEqual((answer, lines), (None, {}))

    def test_the_picture_is_followed_through_steps_that_keep_its_look(self):
        doc = job(MADE["animagine"], **WORK["inpaint"])
        doc["steps"][1:1] = [{"id": "big", "kind": "upscale", "input": "@picture", "scale": 2, "seed": 1},
                             {"id": "patched", "kind": "inpaint", "method": "fill", "input": "@big", "mask": "$m", "prompt": "a jug", "seed": 1}]
        doc["steps"][-1]["input"] = "@patched"
        _, doc, _ = settle(doc)
        self.assertEqual(doc["steps"][-1]["model"], "animagine")

    def test_a_picture_that_a_model_edited_takes_the_model_but_not_the_order(self):
        doc = job(MADE["sdxl"], kind="outpaint", pad=[64, 0, 0, 0])
        doc["steps"].insert(1, {"id": "night", "kind": "edit", "engine": "klein", "input": "@picture", "prompt": "make it night", "seed": 2})
        doc["steps"][-1]["input"] = "@night"
        _, doc, _ = settle(doc)
        self.assertEqual(doc["steps"][-1]["engine"], "klein")
        self.assertNotIn("prompt", doc["steps"][-1])


class Asked(unittest.TestCase):
    def ask(self, doc, **options):
        answer = settle(doc, **options)[0]
        self.assertEqual(answer["code"], "choose_model")
        return answer, [name for name, _ in answer["ways"]]

    def test_a_family_that_cannot_says_so_and_what_can_is_offered(self):
        for name, work, why, more in (("klein", "img2img", "only by instruction", {}), ("zimage", "outpaint", "cannot extend", {}),
                                      ("anime", "inpaint", "no control model", {"control": "$pose"})):
            with self.subTest(model=name):
                answer, offered = self.ask(job(MADE[name], **WORK[work], **more))
                self.assertIn(f"{name} made it and", answer["error"])
                self.assertIn(why, answer["error"])
                self.assertNotIn(name, offered)
                self.assertIn("sdxl", offered)

    def test_an_unknown_picture_is_asked_for_in_briefs_and_in_jobs(self):
        for doc in ({"goal": "inpaint", "input": "$photo", "mask": "$mask", "method": "paint", "prompt": "A brass lantern"},
                    {"steps": [{"id": "a", "kind": "outpaint", "input": "$photo", "pad": [64, 0, 0, 0], "prompt": WORDS}]}):
            with self.subTest(doc=list(doc)):
                answer, offered = self.ask(doc)
                self.assertIn("$photo is not filled in yet", answer["error"])
        ways = dict(self.ask({"goal": "inpaint", "input": "$p", "mask": "$m", "method": "paint", "prompt": "A brass lantern"})[0]["ways"])
        self.assertEqual(ways["klein"], {"engine": "klein"})
        self.assertEqual(ways["zimage"]["engine"], "zimage")
        self.assertEqual(ways["animagine"]["inpaint_latent"], "noise_mask")

    def test_a_brief_or_step_that_names_an_engine_is_asked_for_its_settings_without_a_size(self):
        for doc in ({"goal": "img2img", "input": "$photo", "engine": "sdxl", "prompt": WORDS},
                    {"steps": [{"id": "a", "kind": "img2img", "input": "$photo", "engine": "sdxl", "prompt": WORDS}]}):
            answer = settle(doc)[0]
            self.assertEqual((answer["code"], answer["set"]), ("choose_settings", {
                "engine": "sdxl", "steps": "?", "cfg": "?", "sampler": "?", "scheduler": "?"}))

    def test_the_models_answer_can_be_put_into_the_brief(self):
        """Every way that is offered makes a job that validates and builds a graph."""
        for work, fix in WORK.items():
            step = {"id": "fix", "seed": 5, "input": "$photo", **fix}
            for name, fields in choice.candidates(step, work):
                with self.subTest(work=work, model=name):
                    ready = main.validate({"steps": [{**step, **fields}]}, slots={})["steps"][0]
                    self.assertTrue(nodes(ready))


class OnRecord(unittest.TestCase):
    """Pictures of earlier runs, and files that carry their settings."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Models added to this machine's home must not decide a test.
        names = model_records.profile_names(local=False)
        self.enterContext(mock.patch.object(model_records, "profile_names", return_value=names))

    def run_of(self, made, name="20270101T000000Z-0a0b0c0d", **more):
        folder = self.root / "output/artpipe" / name
        (folder / "asset").mkdir(parents=True)
        step = {"id": "asset", "kind": "image", "seed": 3, "prompt": WORDS, **made, **more}
        Image.new("RGB", (64, 64), "grey").save(folder / "asset/pass-01.png")
        (folder / "manifest.json").write_text(json.dumps({
            "id": name, "state": "ok", "manifest": f"output/artpipe/{name}/manifest.json", "job": {"steps": [step]},
            "steps": [{"id": "asset", "state": "ok", "result": {}, "outputs": {"primary": {"type": "image", "path": "pass-01.png"}}}]}))
        return f"output/artpipe/{name}/asset/pass-01.png"

    def recipe(self, source):
        return finder(self.root)(source)

    def picture(self, name, **text):
        info = PngImagePlugin.PngInfo()
        for key, value in text.items():
            info.add_text(key, value)
        Image.new("RGB", (64, 64), "grey").save(self.root / name, pnginfo=info)
        return name

    def test_a_file_of_a_run_has_the_settings_of_its_step(self):
        recipe, _ = self.recipe(self.run_of(MADE["animagine"], loras=[{"file": "@trained", "weight": 1}]))
        self.assertEqual((recipe["model"], recipe["engine"], recipe["cfg"], recipe["prompt"]), ("animagine", "sdxl", 6.5, WORDS))
        self.assertEqual(recipe["loras"][0]["file"], "@20270101T000000Z-0a0b0c0d:trained")

    def test_a_graph_in_the_file_is_read(self):
        built = visual.visual({"id": "a", "kind": "image", "seed": 3, "prompt": WORDS, "size": [1024, 1024], **MADE["animagine"]},
                              None, Path, lambda graph: graph)
        recipe, why = self.recipe(self.picture("a.png", prompt=json.dumps(built)))
        self.assertIsNone(why)
        self.assertEqual({key: recipe[key] for key in ("model", "steps", "cfg", "sampler", "scheduler", "negative", "prompt")},
                         {**MADE["animagine"], "prompt": WORDS})

    def test_guidance_and_shift_are_read_from_a_graph_and_from_text(self):
        for made in ({"engine": "flux1", "steps": 22, "guidance": 2.7, "sampler": "dpmpp_2m", "scheduler": "beta"},
                     {"engine": "chroma", "steps": 26, "cfg": 4.2, "sampler": "euler", "scheduler": "beta", "shift": 1.7, "negative": "blurry"}):
            built = visual.visual({"id": "a", "kind": "image", "seed": 3, "prompt": WORDS, "size": [1024, 1024], **made}, None, Path, lambda graph: graph)
            recipe, _ = self.recipe(self.picture("g.png", prompt=json.dumps(built)))
            self.assertEqual({key: recipe[key] for key in made}, made)
        file = Path(profiles.metadata("flux1")["files"]["checkpoint"]).stem
        for text, guidance, cfg in (("CFG scale: 1, Distilled CFG Scale: 2.5", 2.5, 1), ("CFG scale: 3.5", 3.5, 1), ("CFG scale: 1", None, 1)):
            recipe, _ = self.recipe(self.picture("t.png", parameters=(
                f"{WORDS}\nSteps: 24, Sampler: Euler, Schedule type: Simple, {text}, Seed: 5, Size: 1024x1024, Model: {file}")))
            self.assertEqual((recipe.get("guidance"), recipe["cfg"]), (guidance, cfg), text)

    def test_a_lora_that_is_missing_is_named(self):
        text = (f"{WORDS} <lora:ink:0.7>\nNegative prompt: blurry\nSteps: 24, Sampler: Euler a, Schedule type: Karras, CFG scale: 6, Seed: 5, "
                f"Size: 1024x1024, Model: {Path(profiles.metadata('sdxl')['files']['checkpoint']).stem}")
        recipe, why = self.recipe(self.picture("b.png", parameters=text))
        self.assertIsNone(why)
        self.assertEqual((recipe["engine"], recipe["cfg"], recipe["sampler"], recipe["prompt"]), ("sdxl", 6, "euler_ancestral", WORDS))
        self.assertIn("without LoRA ink", recipe["notes"][0])

    def test_a_checkpoint_that_is_no_model_here_is_named_and_never_replaced(self):
        text = f"{WORDS}\nSteps: 24, Sampler: Euler a, CFG scale: 6, Seed: 5, Size: 1024x1024, Model: somebodysMix_v3, Model hash: abcdef0123"
        recipe, why = self.recipe(self.picture("c.png", parameters=text))
        self.assertIsNone(recipe)
        self.assertIn("somebodysMix_v3 made it, which is not a model here", why)

    def test_a_plain_photo_is_unknown(self):
        self.assertEqual(self.recipe(self.picture("d.png")), (None, own_model.UNKNOWN))

    def test_add_replace_and_remove_pick_the_same_draft_model(self):
        import layer_fill_shared
        import remove_shared

        imported = self.picture("plain.png")
        graph = layer_fill_shared._build_flux3_edit_graph(imported, "Swap the lamp", 3, 64, 64)
        (self.root / "flux3.json").write_text(json.dumps(graph))
        sources = (
            ("imported", imported, "klein-4b"),
            ("Klein", self.run_of({"engine": "klein", "variant": "klein-9b"}, "20270101T000000Z-0a0b0c01"), "klein-9b"),
            ("SDXL community", self.run_of(MADE["animagine"], "20270101T000000Z-0a0b0c02"), "klein-4b"),
            ("FLUX.3", self.run_of({"kind": "comfygraph", "graph": "flux3.json", "files": [imported]},
                                  "20270101T000000Z-0a0b0c03"), "klein-4b"),
            ("Anima", self.run_of(MADE["anime"], "20270101T000000Z-0a0b0c04"), "klein-4b"),
        )
        operations = (
            ("add", {"prompt": "Add one cup to the right of the lamp"}, None),
            ("replace", {"box": [8, 8, 24, 24], "prompt": "Put one cup where the lamp stands"}, None),
            ("remove", {"element": "lamp", "behind": "the bare tabletop"}, None),
            ("remove", {"element": "lamp", "behind": "the bare tabletop", "engine": "qwenedit"}, "qwenedit"),
            ("remove", {"element": "lamp", "behind": "the bare tabletop", "edit_model": "flux3-klein"}, "flux3-klein"),
        )
        with mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe",
                                 diagnostic_hardware=lambda *_: {"devices": [], "ram_mib": 64000},
                                 holder=lambda *_: None, comfy_cache=lambda **_: None):
            for source, path, default in sources:
                for op, fields, explicit in operations:
                    with self.subTest(source=source, operation=op, explicit=explicit):
                        plan = main.plan({"goal": "edit", "input": path, "operation": op,
                                          "keep_unchanged": True, "seed": 17, **fields})
                        self.assertTrue(plan["ok"], plan.get("error"))
                        expected = explicit or default
                        self.assertEqual(remove_shared.asks(plan["steps"][-1])[0]["edit_model"], expected)
                        if not explicit:
                            line = plan["picked"]["asset"]
                            self.assertIn(f"Runs on {expected}", line)
                            if source in ("SDXL community", "Anima"):
                                self.assertIn("animagine" if source == "SDXL community" else "anime", line)

    def test_plan_and_doctor_ask_for_removal_target_then_background(self):
        path = self.root / "job.json"
        step = {"goal": "edit", "input": self.picture("plain.png"), "operation": "remove", "seed": 17}
        cases = (({}, "set `box`"),
                 ({"element": "lamp", "edit_model": "no-such-model"}, "what should appear behind"),
                 ({"element": "lamp", "behind": "bare tabletop", "edit_model": "no-such-model"}, "unsupported edit_model"))
        with (mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe"),
              mock.patch.object(main.gpu_cards, "bind"),
              mock.patch.object(main, "doctor", side_effect=AssertionError("the brief is incomplete"))):
            for fields, expected in cases:
                path.write_text(json.dumps({**step, **fields}))
                for args in (["plan", path.name], ["doctor", "--job", path.name]):
                    with self.subTest(command=args[0], fields=fields), mock.patch.object(sys, "argv", ["art", *args]):
                        try:
                            error = main.main()["error"]
                        except ValueError as exc:
                            error = str(exc)
                        self.assertIn(expected, error)

    def test_whole_edit_explains_unknown_source_and_keeps_named_saved_choice(self):
        for source in (self.picture("plain.png"), self.run_of({"model": "old-unregistered-profile"})):
            step = {"id": "fix", "kind": "edit", "input": source, "prompt": "At dusk", "seed": 5}
            out, pending, _ = own_model.apply([step], finder(self.root))
            self.assertFalse(pending)
            self.assertIn("Runs on klein", out["fix"])
            saved = {**step, "engine": "qwenedit", "steps": 23}
            self.assertEqual(own_model.apply([saved], finder(self.root), lambda _: {})[0], {})
            self.assertEqual((saved["engine"], saved["steps"]), ("qwenedit", 23))


class OneRow(unittest.TestCase):
    """A new family needs one row in repair_families."""

    ROW = {"native": True, "inpaint": {"takes": ("steps", "sampler", "scheduler", "guidance"), "set": {}},
           "fill": {"takes": (), "set": {}}, "outpaint": "cannot extend a picture", "img2img": {"takes": (), "set": {}},
           "control": "has no control model", "references": "has no path for a second picture"}

    def test_the_row_puts_a_family_into_every_list(self):
        families = {"image": ("klein", "newone"), "repair": ("sdxl",), "outpaint": ("sdxl",)}
        block = {"models": ["sdxl"], "options": {"engine": {"enum": ["sdxl"]}}}
        with mock.patch.dict(repair_families.ROWS, newone=self.ROW):
            repair_families.complete(families, block)
            self.assertEqual(repair_families.cannot("newone", "outpaint"), "cannot extend a picture")
        self.assertIn("newone", families["inpaint"])
        self.assertIn("newone", families["img2img"])
        self.assertNotIn("newone", families["outpaint"])
        self.assertIn("newone", block["options"]["engine"]["enum"])
        self.assertEqual(families["repaint"], tuple(block["models"]))

    def test_the_lists_of_today_did_not_change(self):
        self.assertEqual(profiles.FAMILIES["repair"][:4], ("sdxl", "anime", "zimage", "klein"))
        self.assertEqual(profiles.FAMILIES["repaint"][:5], ("sdxl", "klein", "anime", "zimage", "qwenedit"))
        self.assertEqual(repaint.EMULATED_ENGINES, ("klein", "qwenedit"))
        for name in repair_families.ROWS:
            for work in repair_families.WORKS:
                self.assertIsInstance(repair_families.ROWS[name][work], (dict, str))


class Commands(unittest.TestCase):
    def test_run_make_and_queue_ask_for_open_settings(self):
        brief = {"goal": "image", "prompt": WORDS, "engine": "sdxl"}
        with mock.patch.object(main, "choice_judge", lambda: judge):
            with self.assertRaises(choice.ChoiceNeeded) as told:
                main.chosen(brief)
            self.assertEqual(told.exception.answer["code"], "choose_settings")
            step = {"id": "asset", "kind": "image", "prompt": WORDS, "engine": "sdxl"}
            for kw in ({"brief": True}, {}):
                with self.assertRaises(choice.ChoiceNeeded) as told2:
                    main.chosen({"steps": [step]}, **kw)
                self.assertEqual(told2.exception.answer["code"], "choose_settings")

    def test_make_marks_its_fields_as_a_brief_and_queue_stores_the_filled_job(self):
        with mock.patch.object(sys, "argv", ["art", "make", "image", json.dumps({"prompt": WORDS, "engine": "sdxl"})]), \
                mock.patch.object(main, "choice_judge", lambda: judge), self.assertRaises(choice.ChoiceNeeded):
            main.main()
        import catalog_cli
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            path = Path(folder) / "job.json"
            path.write_text(json.dumps(job(MADE["animagine"], **WORK["inpaint"])))
            with mock.patch.object(sys, "argv", ["art", "queue", "add", path.relative_to(ROOT).as_posix()]), \
                    mock.patch.object(catalog_cli, "dispatch") as sent:
                main.main()
            check = sent.call_args.args[2]
            with mock.patch.object(main, "validate", lambda doc: doc):
                self.assertEqual(check(json.loads(path.read_text()))["steps"][1]["model"], "animagine")

    def test_the_plan_says_what_was_taken_and_saves_it(self):
        with mock.patch.object(main, "diagnostic_hardware", return_value={"devices": [], "ram_mib": 16000, "device_resolution": {}}):
            plan = main.plan(job(MADE["animagine"], **{**WORK["inpaint"], "mask": "@picture"}))
        self.assertIn("Runs on animagine, the model that made the picture", plan["picked"]["fix"])
        self.assertEqual(plan["steps"][1]["model"], "animagine")

    def test_second_pass_same_family_checkpoint_keeps_loras_clip_skip_and_negative_with_override(self):
        src = {**MADE["sdxl"], "clip_skip": 2, "negative": "blurry, watermark"}
        doc = job(src, kind="img2img", denoise=0.4, model="animagine",
                  steps=20, cfg=5.0, sampler="dpmpp_2m", scheduler="karras")
        answer, out, lines = settle(doc)
        self.assertIsNone(answer)
        step = out["steps"][1]
        self.assertEqual(step["loras"], [LORA])
        self.assertEqual(step["clip_skip"], 2)
        self.assertEqual(step["negative"], "blurry, watermark")
        self.assertIn("kept", lines["fix"].lower())
        self.assertIn("clip_skip", lines["fix"])
        self.assertIn("negative", lines["fix"])
        self.assertIn("LoRA", lines["fix"])

        # Caller can always override any kept field (including clearing loras or negative)
        override = job(src, kind="img2img", denoise=0.4, model="animagine",
                       steps=20, cfg=5.0, sampler="dpmpp_2m", scheduler="karras",
                       loras=[], clip_skip=1, negative="custom neg")
        answer2, out2, _ = settle(override)
        self.assertIsNone(answer2)
        self.assertEqual((out2["steps"][1]["loras"], out2["steps"][1]["clip_skip"], out2["steps"][1]["negative"]),
                         ([], 1, "custom neg"))

        # Cross-family switch drops them and states what was left out and why
        cross = job(src, kind="img2img", denoise=0.4, engine="flux1",
                    steps=20, guidance=3.5, sampler="euler", scheduler="simple")
        answer3, out3, lines3 = settle(cross)
        self.assertIsNone(answer3)
        self.assertNotIn("loras", out3["steps"][1])
        self.assertNotIn("clip_skip", out3["steps"][1])
        self.assertIn("loras", lines3["fix"])
        self.assertIn("sdxl", lines3["fix"])
        self.assertIn("because", lines3["fix"].lower())

    def test_second_pass_across_sdxl_lines_warns_and_klein_9b_drops_4b_lora(self):
        """Findings 9 & 10: SDXL line swap notes different line; klein 4B -> 9B drops incompatible 4B LoRA."""
        src = {**MADE["sdxl"], "clip_skip": 2, "negative": "blurry, lowres"}
        for target_model, extra, expected_line in (
            ("pony-diffusion-v6-xl", {"steps": 24, "cfg": 6.0, "sampler": "euler_ancestral", "scheduler": "karras"}, "pony"),
            ("wai-illustrious-v14", {"steps": 24, "cfg": 5.5, "sampler": "dpmpp_2m", "scheduler": "karras"}, "illustrious"),
            ("juggernaut-xl-v9-lightning", {"steps": 6, "cfg": 2.0, "sampler": "dpmpp_sde", "scheduler": "karras"}, "sdxl_lightning"),
        ):
            with self.subTest(target=target_model):
                doc = job(src, kind="img2img", denoise=0.4, model=target_model, **extra)
                answer, out, lines = settle(doc)
                self.assertIsNone(answer)
                self.assertEqual(out["steps"][1]["loras"], [LORA])
                self.assertEqual(out["steps"][1]["clip_skip"], 2)
                self.assertIn("line", lines["fix"].lower())
                self.assertIn(expected_line, lines["fix"].lower())

        # Klein 4B -> Klein 9B drops 4B LoRA whose tensors do not fit 9B and says so
        klein_src = {"engine": "klein", "steps": 4, "sampler": "euler", "scheduler": "flux2",
                     "loras": [{"file": "klein4b_style.safetensors", "weight": 0.7}]}
        doc_k = job(klein_src, kind="repaint", method="paint", box=[10, 10, 50, 50], model="klein-9b", steps=4)
        answer_k, out_k, lines_k = settle(doc_k)
        self.assertIsNone(answer_k)
        self.assertNotIn("loras", out_k["steps"][1])
        self.assertIn("klein4b_style.safetensors", lines_k["fix"])
        self.assertIn("9b", lines_k["fix"].lower())


if __name__ == "__main__":
    unittest.main()
