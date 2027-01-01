"""A picture from words has no default: the caller names the model and its settings, from the ranges of liked pictures."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import choice  # noqa: E402
import held  # noqa: E402
import main  # noqa: E402
import model_profiles as profiles  # noqa: E402
import steer  # noqa: E402

PROMPT = "A small copper kettle on a wooden table"
FULL = {"engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "simple", "size": [1024, 1024]}


def judge(step):
    """Every model runs, nothing to download."""
    return "now", SimpleNamespace(download=0, licences=[], items=[])


def ask(doc, **options):
    with mock.patch.object(choice, "rows", return_value=([{"set": {"engine": "x"}}], "")):
        return choice.needed(doc, lambda: judge, **options)


class NamedOrAsked(unittest.TestCase):
    def test_a_brief_without_a_model_is_asked_and_a_named_one_is_not(self):
        for goal in ("image", "sprite", "portrait"):
            with self.subTest(goal=goal):
                self.assertEqual(ask({"goal": goal, "prompt": PROMPT})["code"], "choose_model")
        self.assertIsNone(ask({"goal": "image", "prompt": PROMPT, **FULL}))

    def test_a_named_model_with_open_settings_gets_its_ranges_and_fields(self):
        answer = ask({"goal": "image", "prompt": PROMPT, "engine": "sdxl", "steps": 28})
        self.assertEqual(answer["code"], "choose_settings")
        self.assertEqual(answer["set"], {"engine": "sdxl", "cfg": "?", "sampler": "?", "scheduler": "?", "size": "?"})
        self.assertIn("cfg", answer["liked"])

    def test_the_picture_of_a_chain_and_of_a_film_is_asked_at_its_own_place(self):
        for doc, place in (({"goal": "chain_2d_character"}, "overrides"),
                           ({"goal": "video", "prompt": PROMPT, "start": "picture"}, "picture")):
            with self.subTest(goal=doc["goal"]):
                with mock.patch.object(choice, "rows", return_value=([], "")) as told:
                    self.assertEqual(choice.needed(doc, lambda: judge)["code"], "choose_model")
                self.assertEqual(told.call_args.kwargs["at"][0], place)

    def test_a_job_of_explicit_steps_gets_the_same_settings_question_as_a_goal(self):
        job = {"version": 1, "id": "old", "steps": [{"id": "a", "kind": "image", "prompt": PROMPT, "engine": "klein", "seed": 3}]}
        ans = ask(job)
        self.assertEqual(ans["code"], "choose_settings")
        self.assertIn("steps", ans["liked"])
        self.assertEqual(ans["set"], {"engine": "klein", "steps": "?", "sampler": "?", "scheduler": "?", "size": "?"})
        # Providing full settings lets it pass; removing engine asks choose_model.
        full_job = {"version": 1, "id": "old", "steps": [{"id": "a", "kind": "image", "prompt": PROMPT, **FULL, "seed": 3}]}
        self.assertIsNone(ask(full_job))
        del job["steps"][0]["engine"]
        self.assertEqual(ask(job)["code"], "choose_model")

    def test_questions_stop_at_the_one_open_choice(self):
        edit = {"id": "edit", "kind": "edit", "input": "piece.png", "prompt": "消して", "keep_unchanged": True,
                "box": [0, 0, 10, 10], **FULL}
        without_op = ask({"steps": [edit]})
        self.assertEqual((without_op["code"], without_op["field"]), ("choose_operation", "operation"))
        self.assertIn("old", without_op["choices"]["remove"])
        self.assertIsNone(ask({"steps": [{**edit, "operation": "remove"}]}))

        selection = {"id": "repair", "kind": "repaint", "input": "piece.png", "prompt": "สีใหม่",
                     "box": [0, 0, 10, 10]}
        self.assertEqual(ask({"steps": [selection]})["code"], "choose_method")
        repair = {**selection, "engine": "sdxl", "method": "fill", "steps": 22, "cfg": 5, "strength": .6,
                  "sampler": "euler", "scheduler": "normal"}
        self.assertIsNone(ask({"steps": [repair]}))
        del repair["scheduler"]
        self.assertEqual(ask({"steps": [repair]})["set"], {"engine": "sdxl", "scheduler": "?"})

    def test_pixel_stops_at_prop_with_next_steps_and_tile_redraw_asks_settings(self):
        plan = main.plan({"goal": "pixel", "prompt": PROMPT, **FULL, "seed": 17}, brief=True)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["steps"], 1)
        self.assertEqual([s["goal"] for s in plan["next_steps"]], ["cutout", "pixelize"])
        self.assertEqual(plan["next_steps"][0]["brief"]["engine"], "?")
        # tile(redraw=True) must ask for model and liked-range settings instead of silent defaults.
        missing = ask({"goal": "tile", "input": "a.png", "redraw": True, "prompt": "pebbles", "seed": 17})
        self.assertEqual(missing["code"], "choose_model")
        # The word belongs to removals. The plan refuses it here, so no model is asked for first.
        self.assertIsNone(ask({"goal": "tile", "input": "a.png", "redraw": "failed", "prompt": "pebbles", "seed": 17}))
        missing_s = ask({"goal": "tile", "input": "a.png", "redraw": True, "prompt": "pebbles",
                         "edit_engine": "klein", "seed": 17})
        self.assertEqual(missing_s["code"], "choose_settings")
        ready = ask({"goal": "tile", "input": "a.png", "redraw": True, "prompt": "pebbles",
                     "edit_engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "normal", "seed": 17})
        self.assertIsNone(ready)

    def test_steps_that_work_on_a_picture_or_make_sound_are_not_asked(self):
        for doc in ({"goal": "edit", "input": "a.png", "prompt": "make it night"}, {"goal": "cutout", "input": "a.png"},
                    {"goal": "sfx", "prompt": "a door closes"}):
            with self.subTest(goal=doc["goal"]):
                self.assertIsNone(ask(doc))

    def test_a_carried_step_of_a_resumed_run_is_not_asked(self):
        job = {"version": 1, "id": "old", "carried": {}, "steps": [{"id": "a", "kind": "image", "prompt": PROMPT, "seed": 3}]}
        self.assertEqual(main.chosen(job), job)

    def test_every_example_brief_names_what_it_generates_with(self):
        for goal in held.offered(list(steer.FLOWS)):
            example = steer.route(goal, main.KINDS, main.ROUTE).get("example")
            if isinstance(example, dict) and "goal" in example:
                with self.subTest(goal=goal):
                    self.assertIsNone(ask(example))

    def test_every_example_file_names_what_it_generates_with(self):
        for path in main.examples():
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and {"goal", "steps", "assets"} & doc.keys():
                with self.subTest(path=path.name):
                    self.assertIsNone(ask(doc))


class Ranges(unittest.TestCase):
    def test_a_value_outside_is_told_in_one_line_and_inside_is_silent(self):
        step = {"id": "a", "kind": "image", "prompt": PROMPT, **FULL}
        row = choice.entry("klein")
        low, _, high = choice._span(row, "steps")
        pair = choice._pairs(row, True)[0]
        width, height = choice._sizes(row)[0]
        inside = {**step, "steps": round((low + high) / 2), "sampler": pair[0], "scheduler": pair[1], "size": [width, height]}
        self.assertIsNone(choice.outside(inside))
        line = choice.outside({**inside, "steps": int(high) + 40})
        self.assertIn(f"steps {int(high) + 40}", line)
        self.assertIn("runs all the same", line)
        self.assertNotIn("\n", line)
        # Ordinary formats around 1 MP do not warn on klein; size-only warnings never append contradictory sampler text.
        for size in ([1536, 864], [1280, 720], [896, 1120], [864, 1152], [1280, 960]):
            self.assertIsNone(choice.outside({**inside, "size": size}), size)
        huge = choice.outside({**inside, "size": [2048, 2048]})
        self.assertIn("2048x2048", huge)
        self.assertNotIn("Our own tests used", huge)

    def test_videosprite_plan_reports_picked_defaults(self):
        plan = main.plan({"goal": "videosprite", "prompt": "Wave", "seed": 17}, brief=True)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["steps"], 1)      # the frames are cut in a step of their own
        for word in ("engine=ti2v", "frames=17", "fps=24"):
            self.assertIn(word, plan["picked"]["asset"])

    def test_a_row_of_the_exact_checkpoint_goes_before_its_family(self):
        own = {"artpipe_models": ["sdxl"], "survey_n": 7}
        doc = {"by_artpipe_model": {"sdxl": "family"}, "families": {"family": {"artpipe_models": ["sdxl", "other"]}, "one_checkpoint": own}}
        self.assertIs(choice.entry("sdxl", "sdxl", doc), own)

    def test_told_samplers_and_sizes_are_ones_a_step_takes(self):
        for name, row in profiles.load_civitai_defaults()["families"].items():
            with self.subTest(name=name):
                self.assertTrue(all(a in choice.SAMPLERS for a, _, _ in choice._pairs(row, True)))
                self.assertTrue(all(w % 16 == h % 16 == 0 for w, h in choice._sizes(row)))

    def test_a_distilled_model_is_not_asked_for_cfg(self):
        self.assertNotIn("cfg", choice.takes({"kind": "image", "engine": "klein"}))
        self.assertIn("cfg", choice.takes({"kind": "image", "engine": "sdxl"}))


class Answers(unittest.TestCase):
    def test_the_answer_of_plan_is_short_and_puts_models_for_the_asked_style_first(self):
        answer = main.plan({"goal": "image", "style": "cel_anime", "prompt": PROMPT})
        self.assertFalse(answer["ok"])
        self.assertEqual(answer["code"], "choose_model")
        self.assertEqual(answer["style"], "anime")
        # Prompt prose in any language never changes asked_style; the explicit style field always decides.
        for prompt in ("Watercolour painting of a harbour", "Aquarell eines Hafens", "港の水彩画"):
            self.assertIsNone(choice.asked_style({"prompt": prompt}))
            self.assertEqual(choice.asked_style({"prompt": prompt, "style": "painterly"}), "painting")
        told = [next(iter(way["set"].values())) for way in answer["ways"]]
        leading = {name for name, note in choice._notes().items() if note.get("recommended") and "anime" in note["styles"]}
        self.assertEqual(set(told[:len(leading)]), leading)
        self.assertLessEqual(len(told), max(choice.SHOWN, len(leading)))
        self.assertLess(len(json.dumps(answer)), 5500)
        for way in answer["ways"]:
            self.assertLessEqual({"set", "liked", "tested", "quality", "commercial", "verdict", "cost"}, way.keys())

    def test_route_has_no_default_for_a_picture_from_words(self):
        for goal in ("image", "sprite", "portrait", "pose"):
            with self.subTest(goal=goal):
                self.assertNotIn('"default_engine"', json.dumps(steer.route(goal, main.KINDS, main.ROUTE)))


class ConstructionNumbers(unittest.TestCase):
    def test_single_data_file_carries_verified_numbers_licences_caveat_and_unmeasured(self):
        data = choice.construction()
        self.assertTrue(data["date"])
        self.assertTrue(data["source"])
        for phrase in ("eight wishes", "beauty", "SDXL", "LoRAs", "no set default"):
            self.assertIn(phrase, data["caveat"])
        expected = {
            "krea2": (85, 16), "qwen-image-2.1": (77, 8), "zimage": (67, 16),
            "flux1": (63, 16), "klein": (51, 16), "klein-base-4b": (49, 16),
            "chroma": (39, 16), "juggernaut-xl-ragnarok": (30, 16), "sdxl": (22, 16),
        }
        self.assertEqual({k: (v["facts_pct"], v["pictures"]) for k, v in data["models"].items()}, expected)
        self.assertIn("$1M", data["models"]["krea2"]["licence"])
        self.assertIn("content filter", data["models"]["krea2"]["licence"])
        self.assertIn("research", data["models"]["qwen-image-2.1"]["licence"].lower())
        for row in (data["models"]["flux1"], data["not_measured_yet"]["klein-9b"]):
            self.assertIn("may not be run for commercial work", row["licence"])
        for name, row in data["models"].items():
            with self.subTest(model=name):      # two pictures per wish carry no percentage
                self.assertNotRegex(row["good"] + row["weak"], r"\d")
        for part in ("models", "not_measured_yet"):
            self.assertEqual(list(data[part]), sorted(data[part]))      # no order from best to worst
        self.assertEqual(set(data["not_measured_yet"]), {"flux3-klein", "klein-9b", "hidream-o1", "fibo-2.0"})
        for name, row in data["not_measured_yet"].items():
            with self.subTest(model=name):
                self.assertEqual(row["status"], "not measured yet")
                self.assertIn("GiB", row["memory"])
                self.assertTrue(row["licence"])

    def test_route_and_describe_surface_construction_report_and_licences(self):
        import contract
        route = main.routes_for_host(["image"], full=False)
        desc = main.compact_description("image", contract.describe(deprecations={"image"})["image"])
        self.assertEqual(route["hard_construction"], desc["hard_construction"])
        hc = route["hard_construction"]
        self.assertIn("85 % (16 pictures)", hc["measured"]["krea2"]["facts_right"])
        self.assertIn("77 % (8 pictures)", hc["measured"]["qwen-image-2.1"]["facts_right"])
        self.assertEqual(set(hc["not_measured_yet"]), {"flux3-klein", "klein-9b", "hidream-o1", "fibo-2.0"})
        self.assertIn("content filter", route["also_possible"])
        self.assertIn("content filter", desc["prompt_facts"]["krea2"])
        klein_way = next(w for w in route["ways"] if w["set"].get("engine") == "klein")
        self.assertIn("51 %", klein_way["good"])
        self.assertIn("16 pictures", klein_way["good"])
        self.assertIn("Apache-2.0", klein_way["licence"])

    def test_updating_the_single_data_file_updates_route_and_describe(self):
        import contract
        import tempfile
        data = choice.construction()
        data["models"]["klein"]["facts_pct"] = 99
        data["models"]["klein"]["pictures"] = 42
        with tempfile.TemporaryDirectory() as folder:
            custom = Path(folder) / "picture_construction.json"
            custom.write_text(json.dumps(data), encoding="utf-8")
            with mock.patch.object(choice, "CONSTRUCTION_PATH", custom):
                route = main.routes_for_host(["image"], full=False)
                desc = main.compact_description("image", contract.describe(deprecations={"image"})["image"])
                self.assertEqual(route["hard_construction"]["measured"]["klein"]["facts_right"], "99 % (42 pictures)")
                self.assertEqual(desc["hard_construction"]["measured"]["klein"]["facts_right"], "99 % (42 pictures)")
                klein_way = next(w for w in route["ways"] if w["set"].get("engine") == "klein")
                self.assertIn("99 % of facts right (42 pictures)", klein_way["good"])

    def test_edit_variants_asks_for_edit_own_settings_not_picture_ranges(self):
        import tempfile
        from paths import runtime_path

        out_root = runtime_path("output")
        out_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out_root) as folder:
            sp = Path(folder) / "src.png"
            from PIL import Image
            Image.new("RGB", (128, 128), (120, 130, 140)).save(sp)
            ans = main.plan({
                "goal": "edit", "input": str(sp), "prompt": "change umbrella to blue",
                "keep_unchanged": True, "operation": "replace", "element": "umbrella",
                "new_element": "blue umbrella", "engine": "klein", "variants": 3, "seed": 17,
            }, brief=True)
            self.assertFalse(ans["ok"])
            self.assertEqual(ans["code"], "choose_settings")
            self.assertEqual(ans["liked"], {"steps": "4", "sampler + scheduler": "euler flux2"})
            # Passing edit's own distilled settings does not warn as outside liked ranges
            step_ok = {"id": "e1", "kind": "edit", "input": str(sp), "prompt": "p", "engine": "klein",
                       "steps": 4, "sampler": "euler", "scheduler": "flux2", "seed": 17}
            self.assertIsNone(choice.outside(step_ok))


if __name__ == "__main__":
    unittest.main()
