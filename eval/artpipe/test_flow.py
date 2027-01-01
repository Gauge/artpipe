"""Making a picture as a process: what the answers say, what the record keeps and what the stages carry on."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))

import contract  # noqa: E402
import flow  # noqa: E402
import main  # noqa: E402
import model_profiles as profiles  # noqa: E402
import model_records  # noqa: E402
from paths import Store  # noqa: E402
import test_own_model as own  # noqa: E402
import repaint  # noqa: E402
import steer  # noqa: E402
from test_own_model import MADE, WORDS, LORA, nodes, settle  # noqa: E402

RUN = "20270101T000000Z-0a0b0c0d"


def drawn(made, **more):
    return {"id": "asset", "kind": "image", "seed": 3, "prompt": WORDS, "size": [1024, 1024], **made, **more}


def record(folder, steps, done=None):
    folder = Path(folder) / RUN
    folder.mkdir(exist_ok=True)
    rows = {}
    for step in steps:
        name = step["id"]
        output = folder / name / "picture.png"
        output.parent.mkdir(exist_ok=True)
        output.touch()
        rows[name] = {"id": name, "state": "ok", "graphs": [{"seconds": 12}], "result": {"path": str(output)}}
    run = main.Run.__new__(main.Run)
    run.root, run.folder, run.steps = folder.parent, folder, steps
    run.store = Store(run.root, run.root)
    run.done = rows if done is None else done
    return run


class TheAnswer(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())

    def test_rejoining_an_edit_describes_the_saved_draft_instead_of_the_default_seed(self):
        step = {"id": "asset", "kind": "edit", "operation": "remove", "seed": 42,
                "input": "input/scene.png", "rejoin": f"@{RUN}:asset/removal.json", "pick": "whole_2"}
        self.assertEqual(flow.block([step])["used"], "rejoined saved draft whole_2")
        self.assertIn("seed 42", flow.used({**step, "redraw": "failed"}))

    def test_it_stays_short_for_every_model(self):
        checked = set()
        for name in model_records.profile_names(local=False):
            for count in (1, 4):
                steps = [drawn({"model": name, "steps": 28, "sampler": "dpmpp_2m_sde_heun_gpu", "scheduler": "sgm_uniform"},
                               id=f"asset_variant_number_{at}", seed=10 ** 9 + at) for at in range(count)]
                try:
                    if not flow.ends(steps):
                        continue
                except (KeyError, ValueError):
                    continue
                with self.subTest(model=name, count=count):
                    checked.add(name)
                    info = flow.of_run(record(self.folder, steps))
                    self.assertLessEqual(len(json.dumps(info, ensure_ascii=False)), flow.LIMIT)
                    supported = [goal for goal in flow.STAGES if flow.whole(goal, name) or not flow.refused(goal, name)]
                    unavailable = [goal for goal in flow.STAGES if goal not in supported]
                    self.assertEqual(list(info["next"]), [*supported, *unavailable])
        self.assertGreater(len(checked), 8)

    def test_partly_reviewed_batch_with_long_ids_stays_short(self):
        steps = [drawn(made, id="x" * 62 + str(i), steps=28, sampler="dpmpp_2m_sde_heun_gpu", scheduler="sgm_uniform")
                 for i, made in enumerate(MADE.values())]
        run = record(self.folder, steps)
        for step in steps[4:]:
            flow.say(run, step["id"], "Good framing")
        info = flow.of_run(run)
        self.assertIn("not looked at yet", info["stage"])
        self.assertIn(steps[0]["id"], info["stage"])
        self.assertLessEqual(len(json.dumps(info, ensure_ascii=False)), flow.LIMIT)

    def test_it_names_what_was_used_and_every_range_has_a_source(self):
        info = flow.of_run(record(self.folder, [drawn(MADE["sdxl"])]))
        for part in ("sdxl", "steps 31", "cfg 5.5", "euler_ancestral normal", "1024x1024", "1 LoRA", "seed 3"):
            self.assertIn(part, info["used"])
        for goal in flow.GOALS:
            for key in ("scale", "denoise", "steps"):
                if key in info["next"][goal]:
                    self.assertRegex(info["next"][goal][key], r"(liked|workflows)$")
        self.assertEqual(info["next"]["finish"]["ranges"], "no data")
        self.assertIn("needs eyes", info["eyes"])

    def test_no_step_is_recommended(self):
        text = json.dumps(flow.full(record(self.folder, [drawn(MADE["sdxl"])]))).lower()
        for word in ("recommend", "suggest", "best next", "default"):
            self.assertNotIn(word, text)

    def test_draft_status_and_next_ask_about_construction(self):
        run = record(self.folder, [drawn(MADE["klein"])])
        for info in (flow.of_run(run), flow.full(run)):
            self.assertIn("what holds what", info["look_at"])
            self.assertIn("in front", info["look_at"])
        self.assertIn("./art route repaint", flow.full(run)["or"]["repaint (extend, textures, faults)"])

    def test_picture_routes_offer_a_construction_check_without_selecting_a_way(self):
        for info in (flow.route("photo"), flow.opened("image", {})):
            self.assertIn("what holds what", info["construction"])
            self.assertIn("in front", info["construction"])
            self.assertNotIn("engine", info)

    def test_a_model_that_cannot_says_so(self):
        info = flow.full(record(self.folder, [drawn(MADE["klein"])]))
        self.assertIn("klein", info["next"]["second_pass"]["model"])
        self.assertIn("no data", info["next"]["second_pass"]["liked_from"])

    def test_klein_detail_reports_only_controls_applied_by_the_recipe(self):
        run = record(self.folder, [drawn(MADE["klein"])])
        detail = flow.full(run)["next"]["detail"]
        self.assertEqual(set(detail["settings"]), {"element", "box", "mask", "prompt", "steps", "loras", "seed"})
        self.assertIn("element", detail["brief"])
        self.assertNotIn("part", detail["brief"])
        self.assertNotIn("denoise", detail["what_others_use"]["ranges"])
        self.assertIn("public ComfyUI workflows", detail["what_others_use"]["source"])
        self.assertNotIn("lower denoise", detail["goes_wrong"])
        self.assertNotIn("cfg", detail["taken_from_the_picture"])

    def test_a_job_that_makes_no_picture_gets_none(self):
        self.assertIsNone(flow.block([{"id": "a", "kind": "sfx", "prompt": "rain", "seed": 1}]))
        self.assertIsNone(flow.block([drawn(MADE["sdxl"]), {"id": "clip", "kind": "video", "input": "@asset", "seed": 1}]))


class WhatWasSeen(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())

    def test_a_picture_is_a_draft_until_somebody_said_what_it_shows(self):
        run = record(self.folder, [drawn(MADE["sdxl"])])
        self.assertEqual(flow.of_run(run)["stage"], "draft, not looked at yet")
        flow.say(run, None, "Three boats, the left mast is broken")
        info = flow.of_run(run)
        self.assertEqual((info["stage"], info["saw"]), ("draft, looked at", "Three boats, the left mast is broken"))

    def test_only_the_variant_that_was_looked_at_counts(self):
        run = record(self.folder, [drawn(MADE["sdxl"], id=name) for name in ("one", "two")])
        flow.say(run, "one", "good")
        self.assertIn("not looked at yet: two", flow.of_run(run)["stage"])

    def test_the_text_leaves_the_steps_and_never_changes_them(self):
        step = drawn(MADE["sdxl"])
        doc = flow.take({"steps": [{**step, "saw": " soft eyes "}]})
        self.assertEqual((doc["steps"], doc["saw"]), ([step], {"asset": "soft eyes"}))
        for bad in ("", 3, "x" * (flow.SAID + 1)):
            with self.assertRaises(ValueError):
                flow.take({"steps": [{**step, "saw": bad}]})

    def test_a_later_job_writes_it_into_the_run_of_the_picture(self):
        run = record(self.folder, [drawn(MADE["sdxl"])])
        doc = steer.expand({"goal": "second_pass", "input": f"@{RUN}:asset", "scale": 1.5, "denoise": 0.3, "saw": "Good pose, soft face"})
        self.assertNotIn("saw", str(doc["steps"]))
        flow.carry(doc, "later", lambda name: run)
        row, = flow.read(run.folder)
        self.assertEqual((row["step"], row["saw"], row["went_on_in"]), ("asset", "Good pose, soft face", "later"))

    def test_a_line_cut_off_by_a_crash_is_skipped(self):
        run = record(self.folder, [drawn(MADE["sdxl"])])
        flow.say(run, None, "fine")
        with (run.folder / flow.LOOKS).open("ab") as stream:
            stream.write(b'{"step":"asset","saw":"' + bytes([0xc3]))
        flow.say(run, None, "another look")
        self.assertEqual([row["saw"] for row in flow.read(run.folder)], ["fine", "another look"])


class TheStages(unittest.TestCase):
    """Each stage works on a picture of an earlier run and takes everything unnamed from its record."""

    ASKED = {"second_pass": {"scale": 1.5, "denoise": 0.3}, "enlarge": {"scale": 2, "denoise": 0.2}, "detail": {"part": "face", "denoise": 0.4}}
    run_of = own.OnRecord.run_of

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(repaint, "_installed_unet", return_value=True))
        self.enterContext(mock.patch.object(repaint, "_installed_controlnet", return_value=True))
        self.count = 0

    def source(self, made):
        self.count += 1
        name = f"20270101T000000Z-{self.count:08x}"
        path = self.root / self.run_of(made, name)
        manifest = self.root / f"output/artpipe/{name}/manifest.json"
        doc = json.loads(manifest.read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        doc["steps"][0].update(result={"path": str(path.relative_to(self.root)), "sha256": digest}, files={path.name: digest})
        manifest.write_text(json.dumps(doc))
        return f"@{name}:asset"

    def ready(self, goal, made, **more):
        source = self.source(made)
        answer, doc, _ = settle(steer.expand({"goal": goal, "input": source, **self.ASKED[goal], **more}), self.root)
        self.assertIsNone(answer, answer)
        for step in doc["steps"]:
            self.assertLessEqual(set(step), {"id", "kind", "seed", *contract.FIELDS[step["kind"]].split()})
        return doc["steps"][-1]

    def test_carried_picture_commands_check_the_original_bytes(self):
        source = self.source(MADE["sdxl"])
        source_id, name = source[1:].split(":")
        original = main.Run(self.root, source_id, self.root)
        recovery_id = "20270101T000001Z-1a1b1c1d"
        manifest = Path("output/artpipe") / recovery_id / "manifest.json"
        (self.root / manifest).parent.mkdir()
        (self.root / manifest).write_text(json.dumps({
            "id": recovery_id, "manifest": manifest.as_posix(), "state": "failed",
            "job": {"steps": [{"id": "other", "kind": "upscale"}], "carried": {name: original.pin(name)}},
            "steps": [],
        }))
        picture = f"{recovery_id}/{name}"
        with mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe"):
            with mock.patch.object(sys, "argv", ["art", "next", picture]):
                self.assertEqual(main.main()["input"], source)
            original.output_path(name).write_bytes(b"replaced pixels")
            for command in (["next", picture], ["saw", picture, "Clean edges"]):
                with mock.patch.object(sys, "argv", ["art", *command]):
                    with self.assertRaisesRegex(ValueError, "Missing digest or changed output"):
                        main.main()
        self.assertEqual(flow.read(original.folder), [])

    def test_model_loras_words_and_settings_reach_the_graph(self):
        for goal in flow.GOALS:
            for name in ("sdxl", "animagine", "anime", "chroma", "flux1"):
                if flow.refused(goal, name):
                    continue
                with self.subTest(goal=goal, model=name):
                    made = MADE[name]
                    step = self.ready(goal, made)
                    self.assertEqual(step["prompt"], WORDS)
                    graph = nodes(step)
                    files = profiles.metadata(name)["files"]
                    self.assertIn(files.get("checkpoint") or files["denoiser"], str(graph))
                    self.assertEqual(LORA["file"] in str(graph), "loras" in made)
                    sampler = graph["KSampler"][0]
                    self.assertEqual([sampler[key] for key in ("steps", "sampler_name", "scheduler", "denoise")],
                                     [*(made[key] for key in ("steps", "sampler", "scheduler")), self.ASKED[goal]["denoise"]])

    def test_naming_the_source_engine_keeps_its_checkpoint_and_loras(self):
        weights = "mix/custom.safetensors"
        adapters = [LORA, {"file": "paper.safetensors", "weight": 0.35, "clip_weight": 0.2}]
        made = {**MADE["sdxl"], "checkpoint": weights, "loras": adapters}
        step = self.ready("second_pass", made, engine="sdxl", cfg=4)
        self.assertEqual((step["checkpoint"], step["loras"], step["steps"], step["sampler"], step["prompt"], step["cfg"]),
                         (weights, adapters, 31, "euler_ancestral", WORDS, 4))
        self.assertIn(weights, str(nodes(step)))

    def test_detail_keeps_a_custom_sdxl_checkpoint_without_loras(self):
        made = {key: value for key, value in MADE["sdxl"].items() if key != "loras"}
        step = self.ready("detail", {**made, "checkpoint": "mix/custom.safetensors"}, engine="sdxl")
        graph = nodes(step)
        self.assertEqual(graph["CheckpointLoaderSimple"][0]["ckpt_name"], "mix/custom.safetensors")
        self.assertNotIn("UNETLoader", graph)

    def test_detail_uses_the_named_replacement_checkpoint(self):
        step = self.ready("detail", MADE["sdxl"], model="animagine", steps=24, cfg=5,
                          sampler="euler", scheduler="normal")
        graph = nodes(step)
        self.assertEqual(graph["CheckpointLoaderSimple"][0]["ckpt_name"], profiles.metadata("animagine")["files"]["checkpoint"])
        self.assertNotIn("UNETLoader", graph)

    def test_a_different_model_keeps_words_and_asks_only_for_missing_sampling(self):
        source = self.source(MADE["sdxl"])
        brief = {"goal": "second_pass", "input": source, **self.ASKED["second_pass"], "engine": "flux1", "steps": 22}
        answer, _, _ = settle(brief, self.root)
        self.assertEqual(answer["code"], "choose_settings")
        self.assertEqual(set(answer["set"]) - {"engine"}, {"guidance", "sampler", "scheduler"})
        self.assertIn("loras", answer["not_transferred"])
        self.assertNotIn("prompt", answer["not_transferred"])
        answer, doc, lines = settle({**brief, "guidance": 2.7, "sampler": "euler", "scheduler": "beta"}, self.root)
        self.assertIsNone(answer)
        step = doc["steps"][-1]
        self.assertEqual(step["prompt"], WORDS)
        self.assertNotIn("loras", step)
        self.assertIn("loras", lines[step["id"]])

    def test_next_names_a_missing_output_and_reads_old_existing_outputs(self):
        source = self.source(MADE["sdxl"])
        name = source[1:].split(":")[0]
        manifest = self.root / "output/artpipe" / name / "manifest.json"
        document = json.loads(manifest.read_text())
        row = document["steps"][0]
        row["result"].pop("sha256")
        row.pop("files")
        manifest.write_text(json.dumps(document))
        run = main.Run(self.root, name, self.root)
        output = self.root / row["result"]["path"]
        self.assertEqual(flow.full(run)["picture"], run.store.openable(output))
        output.unlink()
        with self.assertRaisesRegex(ValueError, output.name):
            flow.full(run)

    def test_next_gives_an_openable_picture_path_from_a_separate_checkout(self):
        source = self.source(MADE["sdxl"])
        name = source[1:].split(":")[0]
        checkout = self.root / "other checkout"
        checkout.mkdir()
        run = main.Run(checkout, name, self.root)
        self.assertEqual(Path(flow.full(run)["picture"]), run.output_path("asset"))

    def test_next_and_saw_follow_carried_pictures_to_their_original_run(self):
        source = self.source(MADE["sdxl"])
        source_id, name = source[1:].split(":")
        original = main.Run(self.root, source_id, self.root)
        recovery_id = "20270101T000001Z-1a1b1c1d"
        manifest = Path("output/artpipe") / recovery_id / "manifest.json"
        (self.root / manifest).parent.mkdir()
        (self.root / manifest).write_text(json.dumps({
            "id": recovery_id, "manifest": manifest.as_posix(), "state": "failed",
            "job": {"steps": [{"id": "other", "kind": "upscale"}], "carried": {name: original.pin(name)}},
            "steps": [],
        }))
        with mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe"):
            picture = f"{recovery_id}/{name}"
            with mock.patch.object(sys, "argv", ["art", "next", picture]):
                self.assertEqual(main.main()["input"], source)
            with mock.patch.object(sys, "argv", ["art", "saw", picture, "Clean edges"]):
                self.assertEqual(main.main()["run"], source_id)
        self.assertEqual(flow.read(original.folder)[0]["saw"], "Clean edges")

    def test_a_named_field_wins(self):
        step = self.ready("second_pass", MADE["sdxl"], steps=12, prompt="The same harbour, calm water")
        self.assertEqual((step["steps"], step["prompt"], step["cfg"]), (12, "The same harbour, calm water", 5.5))

    def test_enlarging_works_in_tiles_and_a_second_pass_does_not(self):
        self.assertEqual(self.ready("enlarge", MADE["sdxl"])["tile_size"], flow.TILES["tile_size"])
        self.assertNotIn("tile_size", self.ready("second_pass", MADE["sdxl"]))

    def test_a_strength_nobody_named_is_asked_for_with_ranges(self):
        source = self.source(MADE["animagine"])
        for goal, fields in self.ASKED.items():
            with self.subTest(goal=goal):
                answer = settle({"goal": goal, "input": source}, self.root)[0]
                self.assertEqual((answer["code"], answer["model"]), ("choose_settings", "animagine"))
                self.assertEqual({key: answer["set"][key] for key in fields}, dict.fromkeys(fields, "?"))
                self.assertIn("denoise", answer["ranges"])

    def test_words_for_tiles_do_not_become_the_words_of_the_picture(self):
        doc = {"steps": [drawn(MADE["sdxl"]), {"id": "big", "kind": "img2img", "seed": 1, "input": "@asset", "denoise": 0.2, "tile_size": 1024,
                                                 "prompt": "linen, wood grain"}, {"id": "fix", "kind": "img2img", "seed": 1, "input": "@big"}]}
        _, doc, _ = settle(doc, self.root)
        self.assertEqual([step["prompt"] for step in doc["steps"]], [WORDS, "linen, wood grain", WORDS])

    def test_the_time_after_a_second_pass_counts_from_its_own_size(self):
        step = {"id": "asset", "kind": "img2img", "seed": 1, "input": "@x", **MADE["sdxl"]}
        run = record(self.root, [step], {"asset": {"graphs": [{"seconds": 40}], "result": {"path": "a.png", "size": [1536, 1536]}}})
        with mock.patch.object(flow, "_took", return_value=40):
            self.assertIn("about 96 s", flow.of_run(run)["next"]["second_pass"]["time"])

    def test_a_question_mark_left_in_an_example_counts_as_not_named(self):
        source = self.source(MADE["animagine"])
        answer = settle({"goal": "second_pass", "input": source, "scale": 1.5, "denoise": "?", "saw": "?"}, self.root)[0]
        self.assertIn("still to set: denoise", answer["error"])
        self.assertEqual(flow.unfilled({"goal": "textblock", "text": "?", "prompt": "?"}), {"goal": "textblock", "text": "?", "prompt": "?"})

    def test_a_model_that_draws_a_part_anew_is_not_asked_for_denoise(self):
        source = self.source(MADE["klein"])
        self.assertIn("still to set: part.", settle({"goal": "detail", "input": source}, self.root)[0]["error"])
        answer, doc, _ = settle({"goal": "detail", "input": source, "part": "sign", "prompt": "A blank wooden sign"}, self.root)
        self.assertIsNone(answer)
        self.assertEqual(doc["steps"][-1]["engine"], "klein")
        self.assertNotIn("strength", doc["steps"][-1])

    def test_long_stage_ids_keep_the_resize_separate_from_the_redraw(self):
        name = "x" * 63
        answer, doc, _ = settle(steer.expand({"goal": "second_pass", "id": name, "input": self.source(MADE["sdxl"]),
                                             **self.ASKED["second_pass"]}), self.root)
        self.assertIsNone(answer)
        resize, redraw = doc["steps"]
        self.assertEqual(redraw["id"], name)
        self.assertNotEqual(resize["id"], name)
        self.assertEqual(redraw["input"], "@" + resize["id"])

    def test_a_stage_makes_its_own_step_and_nothing_after_it(self):
        kinds = {"second_pass": ["upscale", "img2img"], "enlarge": ["upscale", "img2img"], "detail": ["repaint"]}
        for goal, expected in kinds.items():
            steps = steer.expand({"goal": goal, "input": f"@{RUN}:asset", **self.ASKED[goal]})["steps"]
            self.assertEqual([step["kind"] for step in steps], expected)


class TheWayIn(unittest.TestCase):
    def test_picture_guide_and_stage_help_call_model_work_generation(self):
        guide = (ROOT / flow.PATH).read_text()
        descriptions = json.dumps(flow.route("picture"))
        for text in (guide, descriptions):
            self.assertNotRegex(text.lower(), r"\b(?:redraw\w*|redrawn|draws anew)\b")
            self.assertIn("generat", text.lower())

    def test_a_wish_leads_to_the_guide_and_the_goals(self):
        self.assertTrue((ROOT / flow.PATH).is_file())
        for wish in ("picture", "photo", "drawing", "art"):
            self.assertIn(wish, flow.WISHES)
            info = flow.route(wish)
            self.assertEqual((info["read_first"], list(info["then"])), (flow.PATH, list(flow.STAGES)))
            self.assertIn("image", info["drafts"])

    def test_describe_leads_with_the_guide_for_picture_kinds_and_goals(self):
        for kind in ("image", "detail", "finish"):
            with self.subTest(kind=kind):
                with mock.patch.object(sys, "argv", ["art", "describe", kind]):
                    result = main.main()
                    view = result.get("step_fields", result.get("goals"))[kind]
                    self.assertEqual(view["guide"], flow.PATH)
                with mock.patch.object(sys, "argv", ["art", "describe", kind, "--full"]):
                    self.assertEqual(main.main()["read_first"], flow.PATH)

    def test_a_drawn_picture_ends_with_itself(self):
        for goal in ("image", "illustration"):
            brief = {"goal": goal, "prompt": WORDS, "size": [1024, 1024], "seed": 3, **MADE["animagine"]}
            self.assertEqual([step["kind"] for step in steer.expand(brief)["steps"]], [goal])

    def test_the_example_of_a_stage_has_no_number_to_copy(self):
        for goal in flow.STAGES:
            brief = flow.opened(goal, {"brief": {"goal": goal, "engine": "sdxl", "denoise": 0.45}})["brief"]
            self.assertEqual(set(brief.values()) - {goal, "@RUN:STEP"}, {"?"})

    def test_batch_top_level_goal_applies_to_assets_without_one(self):
        batch = {
            "goal": "fx",
            "assets": [
                {"id": "a", "preset": "burst", "seed": 1},
                {"id": "b", "goal": "fx", "preset": "burst", "seed": 2},
                {"id": "c", "goal": "audio", "prompt": "gentle rain", "seed": 3},
            ],
        }
        expanded = steer.expand(batch)
        kinds = {s["id"]: s["kind"] for s in expanded["steps"]}
        self.assertEqual(kinds["a"], "particles")
        self.assertEqual(kinds["b"], "particles")
        self.assertEqual(kinds["c"], "audio")
        self.assertEqual({key: brief["goal"] for key, brief in expanded["briefs"].items() if key in "abc"}, {"a": "fx", "b": "fx", "c": "audio"})
        main.validate(expanded)

    def test_describe_second_pass_notes_zimage_cfg_and_negative_limits(self):
        with mock.patch.object(sys, "argv", ["art", "describe", "second_pass", "--full"]):
            result = main.main()
        text = json.dumps(result)
        self.assertIn("zimage", text)
        self.assertIn("cfg", text)
        self.assertIn("negative", text)
        self.assertIn("refuses cfg other than 1 and negative", text)

    def test_saw_offers_next_only_when_next_accepts_the_step(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        tex_run = record(folder, [drawn(MADE["sdxl"], kind="texture", id="cobbles")])
        tex_said = flow.say(tex_run, "cobbles", "clean repeating stones")
        self.assertNotIn("next", tex_said)
        with self.assertRaisesRegex(ValueError, "is no picture made with a picture model"):
            flow.full(tex_run, "cobbles")
        img_run = record(folder, [drawn(MADE["sdxl"], kind="image", id="hero")])
        img_said = flow.say(img_run, "hero", "clean silhouette")
        self.assertEqual(img_said["next"], f"./art next {img_run.folder.name}/hero")
        self.assertTrue(flow.full(img_run, "hero")["ok"])


if __name__ == "__main__":
    unittest.main()
