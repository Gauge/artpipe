"""Offline checks for planned workflow routes and review scoring."""
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe/acceptance")]
import chain_recipes
import chains_trial
import check_chains
import held
import main
from picture_choice import SAMPLING


class WorkflowRecipes(unittest.TestCase):
    def test_named_goal_plans_with_step_overrides(self):
        goal = "chain_picture"
        route = main.routes_for_host([goal])
        self.assertEqual(route["steps"], ["image", "upscale", "webimage"])
        job = main.validate({"goal": goal, "seed": 52, "overrides": {"picture": {"prompt": "A red kite"}}})
        self.assertEqual(job["steps"][0]["prompt"], "A red kite")
        self.assertEqual(job["steps"][0]["seed"], 52)
        self.assertEqual(job["steps"][1]["input"], "@picture")
        with self.assertRaisesRegex(ValueError, "without id or kind"):
            main.validate({"goal": goal, "overrides": {"picture": {"kind": "sfx"}}})

    def test_discovery_names_the_video_and_words_only_character_starts(self):
        moving = main.routes_for_host(["chain_moving_picture"])
        self.assertIn("MP4", moving["delivery"])
        self.assertIn("drift", moving["brief"]["overrides"])
        self.assertIn("./art run take", moving["start"])
        character = main.routes_for_host(["chain_3d_character"])
        self.assertIn("from words", character["start"])
        job = main.validate(character["brief"])
        self.assertEqual(job["steps"][0]["kind"], "image")
        self.assertNotIn("input", job["steps"][0])
        self.assertIn("chain_moving_picture", main.routes_for_host([])["workflows"])

    def test_flat_character_is_drawn_for_its_walk(self):
        route = main.routes_for_host(["chain_2d_character"])
        text = json.dumps(route)
        for words in ("Exact side view", "wide walking stride", "Only when the brief asks for a front view", "overrides.split.body"):
            self.assertIn(words, text)

    def test_the_character_film_is_large_and_shows_three_sides(self):
        steps = {s["id"]: s for s in main.validate({"goal": "chain_3d_character"})["steps"]}
        views = [steps[c.split("/")[0][1:]] for c in steps["preview"]["clips"]]
        self.assertEqual(sorted(v["angle"] for v in views), [0, 45, 90])
        for view in views:
            size = view["size"]
            self.assertGreaterEqual(min(size) if isinstance(size, list) else size, 768)
            self.assertEqual((view["fps"], view["input"]), (24, "@walk"))
            self.assertNotIn("frames", view)

    def test_plan_lists_workflow_review_and_preserves_capability_warnings(self):
        with patch("user_extensions.job_requirements", return_value=[]):     # a machine without the vision model asks first
            info = main.plan(main.validate({"goal": "chain_picture", "seed": 52, "overrides": {"picture": SAMPLING}}))
        self.assertEqual(info["workflow_review"], chain_recipes.REVIEW)
        self.assertEqual(main.routes_for_host(["chain_picture"])["review"], chain_recipes.REVIEW)
        for spec in main.registry.PLUGINS.values():
            if "untested" in spec:
                self.assertIn(f"**Untested:** {spec['untested']}", main.registry.markdown(spec))
                self.assertEqual(main.registry.compact(spec)["untested"], spec["untested"])

    def test_released_recipe_file_handoffs(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as scratch:
            for goal in held.offered(list(chain_recipes.RECIPES)):
                with self.subTest(goal=goal):
                    route = chain_recipes.route(goal, main.ROUTE.keys())
                    if route["missing_kinds"]:
                        with self.assertRaisesRegex(ValueError, "integration branch"):
                            chain_recipes.expand({"goal": goal}, main.ROUTE.keys())
                    else:
                        result = check_chains.check(goal, Path(scratch) / goal)
                        self.assertEqual(result["state"], "stand-in pass")
                        self.assertTrue(result["edges"])

    def test_score_counts_a_recovered_attempt_separately(self):
        key = "chain_picture"
        checks = dict.fromkeys(chains_trial.STORIES[key][1], True)
        row = dict(case=key, model=chains_trial.MODEL, evidence=[__file__], checks=checks)
        self.assertEqual(chains_trial.score(row), "finished alone")
        self.assertEqual(chains_trial.score(dict(row, hint="One route hint.")), "finished with a hint")
        checks[next(iter(checks))] = False
        with self.assertRaisesRegex(ValueError, "explain"):
            chains_trial.score(row)
        self.assertEqual(chains_trial.score(dict(row, notes="Gate rejected the first render.")), "failed")

    def test_thin_scratch_mask_warns_before_render(self):
        from PIL import Image, ImageFilter

        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            chains_trial.repair_inputs(folder)
            step = {"input": "print.png", "mask": "scratch.png"}
            resolve = lambda name: folder / name
            self.assertIn("mask rim", chain_recipes.repair_mask_warning(step, resolve))
            with Image.open(resolve("scratch.png")) as mask:
                mask.filter(ImageFilter.MaxFilter(9)).save(folder / "grown.png")
            self.assertIsNone(chain_recipes.repair_mask_warning({**step, "mask": "grown.png"}, resolve))

    def test_talking_recipe_leaves_the_mouth_to_the_block(self):
        recipe = chain_recipes.read("chain_talking_character")
        speech = next(step for step in recipe["steps"] if step["kind"] == "lipsync")
        self.assertEqual(speech["preview_max_edge"], 768)
        self.assertNotIn("mouth_box", speech)
        self.assertFalse([step for step in recipe["steps"] if step["kind"] == "transform"], "a fixed crop fits one picture only")

    def test_game_pack_offers_explicit_filtered_wind_or_room(self):
        goal = "chain_game_pack"
        route = chain_recipes.route(goal, main.ROUTE.keys())
        self.assertIn("airnoise", route["optional"])
        self.assertIn("room", route["start"])
        self.assertIn("overrides.ambience.seconds", route["start"])
        self.assertIn("omit overrides.ambience.prompt", route["start"])
        words = "One  bright clack, then silence."
        for sound in ("wind", "room"):
            job = main.validate(dict(goal=goal, airnoise=sound, overrides={"effect": {"prompt": words}}))
            steps = {s["id"]: s for s in job["steps"]}
            self.assertEqual(steps["effect"]["prompt"], words)
            self.assertFalse({"bed", "loop1", "loop2", "loop3", "loop4"} & steps.keys())
            self.assertEqual(steps["ambience"]["kind"], "airnoise")
            self.assertEqual(steps["ambience"]["sound"], sound)
            self.assertIn("@ambience", steps["mix_raw"]["music"])
        for overrides in ({"bed": {"prompt": "wind"}}, {"ambience": {"prompt": "wind"}},
                          {"ambience": {"sound": "room"}}):
            with self.assertRaisesRegex(ValueError, "airnoise"):
                main.validate(dict(goal=goal, airnoise="wind", overrides=overrides))
        with self.assertRaisesRegex(ValueError, "airnoise"):
            main.validate(dict(goal=goal, airnoise="forest"))
        by_id = {s["id"]: s for s in main.validate(dict(goal=goal, overrides={"bed": {"prompt": words}}))["steps"]}
        self.assertEqual(by_id["bed"]["prompt"], words)
        self.assertEqual(by_id["ambience"]["kind"], "soundpick")
        with patch("user_extensions.job_requirements", return_value=[]):
            room_plan = main.plan(main.validate(dict(goal=goal, overrides={"prop": SAMPLING, "bed": {"prompt": "Quiet room tone in a hall"}})))
            wind_plan = main.plan(main.validate(dict(goal=goal, overrides={"prop": SAMPLING, "bed": {"prompt": "Steady quiet wind across hills"}})))
            air_plan = main.plan(main.validate(dict(goal=goal, airnoise="wind", overrides={"prop": SAMPLING})))
        self.assertTrue(any('airnoise="room"' in w for w in room_plan.get("warnings", ())))
        self.assertTrue(any('airnoise="wind"' in w for w in wind_plan.get("warnings", ())))
        self.assertFalse(any("airnoise" in w for w in air_plan.get("warnings", ())))
        for words, warned in (("Water drips in a cave, no wind.", False), ("Rain on the roof of an empty room", False),
                              ("Steady wind, no birds or voices.", True), ("Quiet forest birds", False)):
            notes = chain_recipes.game_pack_airnoise_notes([{"id": "bed", "kind": "sfx", "prompt": words}])
            self.assertEqual(bool(notes), warned, words)

    def test_game_pack_recipe_keeps_long_ambience_and_balanced_loudness_hierarchy(self):
        recipe = chain_recipes.read("chain_game_pack")
        by_id = {step["id"]: step for step in recipe["steps"]}
        self.assertGreaterEqual(by_id["bed"]["seconds"], 30)
        takes = [by_id[ref[1:]] for ref in by_id["ambience"]["takes"]]
        self.assertEqual(len({take["input"] for take in takes}), by_id["bed"]["batch_size"])
        self.assertEqual(by_id["ambience"]["prompt"], by_id["bed"]["prompt"])
        for take in takes:
            self.assertGreaterEqual(take["seconds"], 20)
            self.assertTrue(take["overlap"])
            self.assertEqual(take["highpass_hz"], "auto")
            self.assertLessEqual(take["target_lufs"], -24.0)
        self.assertLessEqual(by_id["music"]["target_lufs"], -20.0)
        self.assertLessEqual(by_id["mix"]["target_lufs"], -21.0)
        self.assertTrue(by_id["mix_raw"]["limiter"])

    def test_moving_picture_recipe_keeps_quiet_full_length_ambience_bed(self):
        recipe = chain_recipes.read("chain_moving_picture")
        by_id = {step["id"]: step for step in recipe["steps"]}
        film_seconds = by_id["drift"]["frames"] / by_id["drift"]["fps"]
        self.assertGreaterEqual(by_id["bed"]["seconds"], film_seconds)
        self.assertLessEqual(by_id["ambience"]["target_lufs"], -24.0)
        route = main.routes_for_host(["chain_moving_picture"])
        self.assertIn("soft words", route["start"])

    def test_moving_picture_plan_matches_ambience_to_the_delivered_frames(self):
        brief = {"goal": "chain_moving_picture", "seed": 7}
        picture = {"engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "normal"}
        cases = [({"drift": {"frames": 97, "fps": 16}}, 97 / 16),
                 ({"drift": {"frames": 97, "fps": 16, "loop": True}, "movie": {"fps": 24}}, 4),
                 ({"drift": {"frames": 97}, "ambience": {"seconds": 2}}, 2)]
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                result = main.plan({**brief, "overrides": {"picture": picture, "bed": {"seconds": 8}, **overrides}})
                self.assertTrue(result["ok"], result)
                self.assertEqual(next(step["seconds"] for step in result["steps"] if step["id"] == "ambience"),
                                 expected)

    def test_trial_sends_one_line_from_the_project_with_the_requested_model(self):
        for model, resumed in (("model-a", False), ("model-b", True)):
            with self.subTest(model=model, resumed=resumed):
                self.check_trial_command(resumed, model)

    def check_trial_command(self, resumed, model):
        import json
        import paths
        import setup_settings

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            out = root / "review"
            project = root / "project"
            project.mkdir()
            for path in ("AGENTS.md", "art", "art.py", "docs/artpipe/workflows/chains.md",
                         "workflows/artpipe/chains/chain_picture.json"):
                leaf = project / path
                leaf.parent.mkdir(parents=True, exist_ok=True)
                leaf.symlink_to(ROOT / path)
            chains_trial.prepare("chain_picture", project, out, model)
            shared = root / "data/artpipe/setup.json"
            shared.parent.mkdir(parents=True)
            shared.write_text('{"answers":{"model_storage_gb":{"value":1000,"by":"user"}}}')
            with (patch.object(chains_trial, "router_ready") as ready,
                  patch.object(chains_trial, "find_session", return_value=[]),
                  patch.object(chains_trial, "drive", return_value=(b"", b"", 0, .1)) as run):
                self.assertEqual(chains_trial.run_trial(project, out, root, 5, None, resumed), 0)
            ready.assert_called_once_with(chains_trial.ROUTER, model)
            argv, cwd, env, timeout = run.call_args.args
            self.assertIsInstance(run.call_args.kwargs["work_clock"], chains_trial.WorkClock)
            self.assertEqual(cwd, project)
            self.assertEqual(timeout, 5)
            self.assertEqual(argv[-2:], ["-p", chains_trial.STORIES["chain_picture"][0]])
            self.assertEqual(argv[:5], ["qwen", "--auth-type", "openai", "--model", model])
            self.assertIn(f"run_shell_command(cd {project})", argv)
            self.assertEqual("--continue" in argv, resumed)
            self.assertEqual(json.loads((out / "driver.json").read_text()).get("resumed_after_interruption", False), resumed)
            self.assertFalse((out / "hint.txt").exists())
            self.assertEqual(env["OPENAI_MODEL"], model)
            self.assertEqual(env["OPENAI_BASE_URL"], chains_trial.ROUTER + "/v1")
            trial = Path(env["ARTPIPE_SETUP_FILE"])
            self.assertTrue(trial.is_relative_to(project))
            self.assertEqual(trial.read_bytes(), shared.read_bytes())
            with patch.dict("os.environ", env), patch.object(paths, "code_root", project):
                setup_settings.store(["model_storage_gb=123"], by="user")
            self.assertEqual(chains_trial.trial_setup(project, root), trial)
            self.assertEqual(json.loads(trial.read_text())["answers"]["model_storage_gb"]["value"], 123)
            self.assertEqual(json.loads(shared.read_text())["answers"]["model_storage_gb"]["value"], 1000)

    def test_prepare_refuses_a_partial_checkout_before_writing_request(self):
        with tempfile.TemporaryDirectory() as scratch:
            project = Path(scratch)
            (project / "AGENTS.md").touch()
            with self.assertRaisesRegex(ValueError, "restore AGENTS.md"):
                chains_trial.prepare("chain_moving_picture", project, project / "out")
            self.assertFalse((project / "out").exists())


if __name__ == "__main__":
    unittest.main()
