import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import first_order
import route_fields
import steer


class FirstOrderTest(unittest.TestCase):
    def cli_route(self, *args, **settings):
        return json.loads(subprocess.check_output(["./art", "route", *args], cwd=Path(__file__).resolve().parents[2],
                                                  env={**os.environ, **settings}))

    def test_unknown_sentence_gets_menu_without_an_assumed_brief(self):
        from main import ROUTE
        from held import names

        for words in ("Sketch a bridge over a frozen river",
                      "Render my teapot using the palette and linework in this other image",
                      "draw an image of a lighthouse and make a sound effect", "animate"):
            with self.subTest(words=words):
                self.assertIsNone(first_order.match(words, ROUTE, names()))
        menu = first_order.menu(ROUTE, frozenset())
        self.assertNotIn("brief", menu)
        self.assertIn("style_image words+ref>styled picture", menu["menu"])
        self.assertIn("mesh one image>GLB", menu["menu"])
        self.assertNotIn("mesh one image>GLB", first_order.menu(ROUTE, {"mesh"})["menu"])

    def test_registered_entry_appears_and_keeps_the_original_request(self):
        from unittest.mock import patch
        import registry

        spec = {"start": {"group": "Sound", "input": "mixed WAV", "output": "marks", "avoid": "music"}}
        with patch.dict(registry.PLUGINS, example_audio=spec):
            routes = {"example_audio": "capabilities.example_audio", "music": "capabilities.music"}
            menu = first_order.menu(routes, frozenset())
            row, = (line for line in menu["menu"].splitlines() if "example_audio " in line)
            number = row.split(". ", 1)[0]
            self.assertIn("example_audio mixed WAV>marks / music", row)
            self.assertEqual(first_order.menu_choice(f"Use {row}.", routes, frozenset()), "example_audio")
            self.assertEqual(first_order.menu_choice(number, routes, frozenset()), "example_audio")
            music_number, = (line.split(".", 1)[0] for line in menu["menu"].splitlines() if ". music " in line)
            question = first_order.menu_choice(f"{music_number}. example_audiomixed WAV>marks / music",
                                               routes, frozenset())
            self.assertEqual(question["choices"], [f"{music_number}. music", f"{number}. example_audio"])
            for available, hidden in (({}, frozenset()), (routes, {"example_audio"})):
                for selection in ("Use example_audio", "example_audiomixed WAV / music"):
                    question = first_order.menu_choice(selection, available, hidden)
                    self.assertIn("question", question)
                    self.assertNotIn("example_audio", " ".join(question["choices"]))
        template = first_order.unassigned({"ok": True, "brief": {"goal": "image"}}, "Include the shape and the reference")
        self.assertEqual(template["not_covered"], ["Include the shape and the reference"])
        self.assertIn("references", first_order.ORDERS["style_image"].brief())

    def test_offered_menu_row_variants(self):
        from main import ROUTE
        from held import NAMES

        for hidden in (frozenset(), NAMES):
            for _, entries in first_order.menu_groups(ROUTE, hidden):
                for entry in entries:
                    row = f"{entry.name} {entry.summary}"
                    for selection in (str(entry.number), entry.name, entry.label, entry.row, row,
                                      f"{entry.label} {entry.summary}", f"{row} / {entry.avoid}",
                                      f"{entry.name} {entry.source}", f"I pick {row} / {entry.avoid}",
                                      f"<answer>Pick {row}</answer>", f"Use {entry.name} {entry.source}",
                                      f"<response><answer>{entry.row}</answer></response>",
                                      f"<answer><answer>{entry.row}</answer></answer>"):
                        with self.subTest(hidden=bool(hidden), selection=selection):
                            self.assertEqual(first_order.menu_choice(selection, ROUTE, hidden), entry.name)

    def test_public_menu_selections_keep_the_original_wishes(self):
        menu = self.cli_route()["menu"].splitlines()
        row, = (line for line in menu if ". style_image " in line)
        number = row.split(". ", 1)[0]
        wishes = "Make a lighthouse image from the palette in the reference, then crop it."
        named = self.cli_route("style_image")
        for selection in (number, "style_image", row, "style_image words+ref>styled picture",
                          f"</think> I pick {row}", f"<answer>Choose #{number}, please.</answer>",
                          f'<answer class="choice">{row}</answer>',
                          f"<response><answer>{row}</answer></response>",
                          f"<answer><answer>{row}</answer></answer>",
                          "<answer><code>style_image</code></answer>",
                          f"<response><think>ok</think><answer>{row}</answer></response>",
                          "Please use `style_image`."):
            with self.subTest(selection=selection):
                result = self.cli_route(selection, "--for", wishes)
                self.assertEqual(result["brief"], named["brief"])
                self.assertIn("references", result["brief"])
                self.assertEqual(result["not_covered"], [wishes])

        cutout_row, = (line for line in menu if ". cutout " in line)
        cutout = self.cli_route(f"<answer>{cutout_row}</answer>", "--for", wishes)
        self.assertEqual(cutout["brief"]["goal"], "cutout")

        sfx_row, = (line for line in menu if ". sfx " in line)
        for selection in (f"<output><choice>{sfx_row}</choice></output>",
                          f"<answer><answer>{sfx_row}</answer></answer>"):
            with self.subTest(selection=selection):
                sfx = self.cli_route(selection, "--for", wishes)
                self.assertEqual(sfx["brief"]["goal"], "sfx")
                self.assertEqual(sfx["not_covered"], [wishes])

    def test_prose_cannot_hide_the_start_of_a_copied_row(self):
        wishes = "Make a picture of a compass."
        named = self.cli_route("image")
        for selection in ("I pick image words>picture / style ref",
                          "<answer>Pick image words>picture / style ref</answer>",
                          "Use image words>picture"):
            with self.subTest(selection=selection):
                reply = self.cli_route(selection, "--for", wishes)
                self.assertEqual(reply["brief"], named["brief"])
                self.assertEqual(reply["not_covered"], [wishes])

    def test_public_menu_questions_leave_the_step_unselected(self):
        wishes = "Preserve the label while preparing a transparent badge."
        row, = (line for line in self.cli_route()["menu"].splitlines() if ". style_image " in line)
        number = row.split(". ", 1)[0]
        for selection, expected in (("cutot", {"cutout"}), ("cutout or segment", {"cutout", "segment"}),
                                    ("meshone image>GLB / no image", {"mesh"}),
                                    (f"{number}. edit", {"style_image", "edit"})):
            with self.subTest(selection=selection):
                reply = self.cli_route(selection, "--for", wishes, ARTPIPE_THREE_D="1")
                self.assertEqual(reply["action"], "choose_first_step")
                self.assertIn("question", reply)
                self.assertNotIn("brief", reply)
                self.assertNotIn("goal", reply)
                choices = {label.split(". ", 1)[1] for label in reply["choices"]}
                self.assertTrue(expected <= choices)
                self.assertEqual(reply["not_covered"], [wishes])

        held = self.cli_route("I choose mesh", "--for", wishes, ARTPIPE_THREE_D="0")
        self.assertIn("question", held)
        self.assertNotIn("brief", held)
        self.assertNotIn("mesh", " ".join(held["choices"]))

        for request in ("Crop the picture to frame the lighthouse", "Include style_image in the final label"):
            with self.subTest(request=request):
                reply = self.cli_route(request)
                self.assertIn("menu", reply)
                self.assertNotIn("brief", reply)

    def test_menu_number_is_separate_from_the_named_numbered_way(self):
        menu = self.cli_route()["menu"].splitlines()
        row, = (line for line in menu if ". layerise " in line)
        number = row.split(". ", 1)[0]
        named = self.cli_route("layerise", "--way", "1")
        wishes = "Separate the lighthouse and sky after approval."
        selected = self.cli_route(number, "--for", wishes, "--way", "1")
        self.assertEqual(selected["way"], named["way"])
        self.assertEqual(selected["number"], 1)
        self.assertEqual(selected["not_covered"], [wishes])

    def test_malformed_copied_menu_rows_ask_about_the_row_and_any_competing_number(self):
        wishes = "Match the reference palette for a compass badge and crop it cleanly."
        rows = self.cli_route(ARTPIPE_THREE_D="1")["menu"].splitlines()
        style_row, = (line for line in rows if ". style_image " in line)
        style_number = style_row.split(".", 1)[0]
        sfx_number, = (line.split(".", 1)[0] for line in rows if ". sfx " in line)
        for selection, choices in (
            ("meshone image>GLB", {"mesh"}),
            ("segmnt image+names>masks", {"segment"}),
            ("photoscn overlap photos>mesh", {"photoscan"}),
            ("sfxwords>effect / music", {"sfx"}),
            ("upscaleimage>enlargement / crop", {"upscale"}),
            (f"{style_number}. meshone image>GLB / no image", {"style_image", "mesh"}),
            (f"{style_number}. image>transparent PNG / mask only", {"style_image", "cutout"}),
            (f"<answer>{style_number}. segmnt image+names>masks</answer>", {"style_image", "segment"}),
            (f"{sfx_number}. sfxwords>effect / music", {"sfx"}),
            (">effect / music", {"sfx"}),
            (">changed image", {"edit"}),
            (f"{style_number}. sfxwords>", {"style_image", "sfx"}),
            ("segmnt image+names", {"segment", "layerfind"}),
            ("upscal image", {"upscale"}),
            ("sfxwords / music", {"sfx"}),
            (f"{style_number}. sfxwords", {"style_image", "sfx"}),
            (f"<answer {sfx_number}. sfx words>effect / music", {"sfx"}),
            (f"{style_number}. Use images words", {"style_image", "image"}),
            (f"{style_number}. Use image words>picture", {"style_image", "image"}),
            ("<answervideospritestill>moving sprite", {"videosprite"}),
            ("<answer:videospritestill>moving sprite", {"videosprite"}),
            ("<answerlatheprofile>turned mesh", {"lathe"}),
            ("<answermeshprepGLB>clean mesh", {"meshprep"}),
            (f"{style_number}. <answersfxwords>effect", {"style_image", "sfx"}),
            ("<words>changed image", {"edit"}),
            ("<still>moving sprite", {"videosprite"}),
            ("<profile>turned mesh", {"lathe"}),
            (f"{style_number}. <words>effect", {"style_image", "sfx"}),
            ("<cutout> image", {"cutout", "image"}),
            ("<upscale> image", {"upscale", "image"}),
            (f"<response><answer>{style_row}</answer>", {"style_image"}),
            (f"<answer><answer>{style_number}. style_image</answer>", {"style_image"}),
            (f"<answer>{style_number}. style_image</answer></response>", {"style_image"}),
            (f"<response><answer>{style_row}</response></answer>", {"style_image"}),
            (f"<response><answer>{style_number}. sfx</response></answer>", {"style_image", "sfx"}),
        ):
            with self.subTest(selection=selection):
                reply = self.cli_route(selection, "--for", wishes, ARTPIPE_THREE_D="1")
                self.assertEqual(reply.get("action"), "choose_first_step", f"Routed to {reply.get('goal')}")
                self.assertEqual(reply["question"], "Which first step should I use?")
                self.assertNotIn("brief", reply)
                self.assertNotIn("goal", reply)
                self.assertEqual({label.split(". ", 1)[1] for label in reply["choices"]}, choices)
                self.assertEqual(reply["not_covered"], [wishes])

        for selection in ("meshone image>GLB", "meshone image>", "meshone image"):
            with self.subTest(held=selection):
                reply = self.cli_route(selection, "--for", wishes, ARTPIPE_THREE_D="0")
                self.assertIn("question", reply)
                self.assertNotIn("brief", reply)
                self.assertNotIn("mesh", " ".join(reply["choices"]))
                self.assertEqual(reply["not_covered"], [wishes])

    def test_full_word_route_preserves_the_same_first_order(self):
        def route(*flags):
            return json.loads(subprocess.check_output(["./art", "route", "a short video from words", *flags],
                                                      cwd=Path(__file__).resolve().parents[2]))

        short, full = route(), route("--full")
        self.assertEqual(short["brief"], full["brief"])
        self.assertEqual(short["review"], full["review"])
        self.assertEqual(short["brief"]["start"], "words")
        self.assertNotIn("input", short["brief"])

    def public_route(self, request, *flags, three_d=True, exit_code=0):
        result = subprocess.run(["./art", "route", request, *flags], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[2],
                                env={**os.environ, "ARTPIPE_THREE_D": str(int(three_d))})
        self.assertEqual(result.returncode, exit_code, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def test_free_words_offer_both_photo_uses_without_guessing(self):
        for request in ("Sketch the turbine model from the reference photograph",
                        "Create a charcoal drawing of a 3D model assembled from photographs",
                        "Reconstruct a mesh from a single photograph of a handle",
                        "Rebuild a 3D model using just one photograph of a chair",
                        "Finish the cabinet GLB and sketch a handle",
                        "Illustrate the handle and bake the cabinet mesh",
                        "A charcoal drawing of the cabinet and a finished GLB"):
            for flags in ((), ("--full",)):
                with self.subTest(request=request, flags=flags):
                    result = self.public_route(request, *flags)
                    self.assertEqual(result["action"], "choose_first_step")
                    self.assertIn("photo_drawing photo+words>2D drawing", result["menu"])
                    self.assertIn("3D rebuild from one photo", result["menu"])
                    self.assertIn("./art route FIRST SECOND --for GOAL", result["menu"])
                    self.assertNotIn("goal", result)
                    self.assertNotIn("brief", result)

    def test_photo_selections_keep_the_input_and_distinguish_outputs(self):
        request = "Use the studio photo of this folding stool."
        for flags in ((), ("--full",)):
            draw = self.public_route("photo_drawing", "--for", request, *flags)
            self.assertEqual(draw["brief"]["goal"], "image")
            self.assertTrue(draw["brief"]["references"])
            self.assertNotIn("front", draw["brief"])
            rebuild = self.public_route("mesh", "--for", request, *flags)
            self.assertEqual(rebuild["brief"], {"goal": "mesh", "input": "<reference picture>", "seed": 17})
            self.assertIn("Unseen sides are inferred", rebuild["hint"])
            hidden = self.public_route(request, *flags, three_d=False)
            self.assertNotIn(". mesh ", hidden["menu"])
            self.assertIn(". photo_drawing ", hidden["menu"])

    def test_ordered_selections_are_explicit_and_atomic(self):
        request = "Finish the lamp GLB and draw its shade from the photo."
        row, = (line for line in self.public_route(request)["menu"].splitlines() if ". photo_drawing " in line)
        for flags in ((), ("--full",)):
            for choices, goals in ((("finish3d", f"<answer>{row}</answer>"), ["finish3d", "image"]),
                                   ((row, "finish3d"), ["image", "finish3d"]),
                                   (("style_image", row), ["image", "image"])):
                result = self.public_route(*choices, "--for", request, *flags)
                self.assertEqual([job["brief"]["goal"] for job in result["jobs"]], goals)
                self.assertEqual(result["not_covered"], [request])
                self.assertIn("references", result["jobs"][goals.index("image")]["brief"])
        for second, visible in (("finish3d or mesh", True), ("finish3d", False)):
            question = self.public_route(row, second, "--for", request, three_d=visible)
            self.assertIn("question", question)
            self.assertEqual(question["position"], 2)
            self.assertNotIn("jobs", question)

    def test_exact_3d_names_and_selected_ways_stay_direct(self):
        for name in ("mesh", "photosheet", "finish3d", "partedit"):
            for flags in ((), ("--full",)):
                result = self.public_route(name, *flags)
                self.assertEqual(result["brief"]["goal"], name)
                self.assertNotIn("menu", result)
                hidden = self.public_route(name, *flags, three_d=False, exit_code=1)
                self.assertEqual(hidden["code"], "not_in_release")
        full = self.public_route("mesh", "--full")
        self.assertEqual(self.public_route("mesh", "--way", "1")["way"], full["ways"][0])
        bad_way = self.public_route("mesh", "--way", "two", exit_code=1)
        self.assertEqual(bad_way["code"], "invalid_request")
        self.assertEqual(bad_way["fix_cmd"], "./art route mesh")
        for name in ("mesh", "finish3d"):
            for way in ("two", "1"):
                held_way = self.public_route(name, "--way", way, three_d=False, exit_code=1)
                self.assertEqual(held_way["code"], "not_in_release")
                self.assertEqual(held_way["fix_cmd"], "./art config --set three_d=true")
                self.assertEqual(held_way["next"], "./art config --set three_d=true")
        non_held_bad_way = self.public_route("image", "--way", "two", three_d=False, exit_code=1)
        self.assertEqual(non_held_bad_way["code"], "invalid_request")
        self.assertEqual(non_held_bad_way["fix_cmd"], "./art route image")

    def test_order_choices_in_case_variants_or_whitespace_report_canonical_keys(self):
        wishes = "Draw the brass lamp from the source photo."
        canonical_image = self.public_route("image", "--for", wishes)
        canonical_photo = self.public_route("photo_drawing", "--for", wishes)
        for variant in ("IMAGE", " image ", "\tImage\n"):
            with self.subTest(variant=variant):
                reply = self.public_route(variant, "--for", wishes)
                self.assertEqual(reply["choice"], "image")
                self.assertEqual(reply["brief"], canonical_image["brief"])
                self.assertNotIn("references", reply["brief"])
        for variant in ("PHOTO_DRAWING", " photo_drawing ", " Photo_Drawing "):
            with self.subTest(variant=variant):
                reply = self.public_route(variant, "--for", wishes)
                self.assertEqual(reply["choice"], "photo_drawing")
                self.assertEqual(reply["brief"], canonical_photo["brief"])
                self.assertEqual(reply["brief"]["goal"], "image")
                self.assertTrue(reply["brief"]["references"])
                direct = self.public_route(variant)
                self.assertEqual(direct["choice"], "photo_drawing")
                self.assertEqual(direct["brief"], canonical_photo["brief"])
        for variant, expected in (("STYLE_IMAGE", "style_image"), (" style_image ", "style_image"),
                                  ("STILL_VIDEO", "still_video"), (" crop ", "crop"),
                                  ("HAND_REPAIR", "hand_repair")):
            with self.subTest(variant=variant):
                reply = self.public_route(variant, "--for", wishes)
                self.assertEqual(reply["choice"], expected)
        direct_image = self.public_route("IMAGE")
        self.assertEqual(direct_image["goal"], "image")
        self.assertNotIn("choice", direct_image)
        ordered = self.public_route("FINISH3D", " PHOTO_DRAWING ", "--for", wishes)
        self.assertEqual([job["choice"] for job in ordered["jobs"]], ["finish3d", "photo_drawing"])
        self.assertEqual([job["brief"]["goal"] for job in ordered["jobs"]], ["finish3d", "image"])
        pair = self.public_route("IMAGE", " PHOTO_DRAWING ", "--for", wishes)
        self.assertEqual([job["choice"] for job in pair["jobs"]], ["image", "photo_drawing"])
        self.assertNotIn("references", pair["jobs"][0]["brief"])
        self.assertTrue(pair["jobs"][1]["brief"]["references"])

    def test_cutout_and_paste_keeps_the_linked_example(self):
        result = subprocess.run(["./art", "route", "--full", "Cut out the badge and paste it onto the label"],
                                cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
        reply = json.loads(result.stdout)
        self.assertEqual(reply["goals"], ["cutout", "compose"])
        steps = reply["example"]["steps"]
        self.assertEqual([step["kind"] for step in steps], ["cutout", "compose"])
        self.assertIn("@" + steps[0]["id"], json.dumps(steps[1]))

    def test_model_choice_preserves_download_size_and_terms(self):
        row = {"set": {"engine": "anime"}, "liked": {"steps": "12 to 24"},
               "verdict": "here: download 5 GiB with ./art install anime",
               "commercial": "no", "licences": ["Non-commercial"], "download_bytes": 5 << 30}
        answer, = first_order.compact_choices([row])
        self.assertEqual(answer["licences"], row["licences"])
        self.assertEqual(answer["download_bytes"], row["download_bytes"])
        self.assertEqual(answer["fit"], "get 5 GiB")

    def test_crop_does_not_publish_a_resize(self):
        order = first_order.ORDERS["crop"]
        self.assertEqual(order.brief()["ops"][0]["op"], "crop")

    def test_motion_added_to_a_still_requires_the_picture(self):
        brief = first_order.ORDERS["still_video"].brief()
        self.assertIn("input", brief)
        self.assertNotIn("start", brief)

    def test_plain_goals_start_with_one_stage(self):
        from main import ROUTE

        goals = {
            "a picture from words": "image",
            "a picture in the style of another": "image",
            "repair a hand": "edit",
            "change one thing in a picture": "edit",
            "cut out an object": "cutout",
            "split a picture into layers": "layerfind",
            "a character from several sides": "refset",
            "a sprite set": "prop",
            "a seamless texture": "texture",
            "tile": "tile",
            "a sound effect": "sfx",
            "a short moving picture": "video",
            "a film with sound": "video",
        }
        for words, kind in goals.items():
            with self.subTest(words=words):
                order = first_order.match(words, ROUTE, frozenset())
                steps = steer.expand(order.brief())["steps"]
                self.assertEqual([step["kind"] for step in steps], [kind])
                self.assertNotIn("engine", order.fields)
                self.assertTrue(order.review)

    def test_exact_film_category_names_what_the_first_order_leaves_for_later(self):
        from main import ROUTE

        request = "a film with sound"
        order = first_order.match(request, ROUTE, frozenset())
        self.assertEqual(order.kind, "video")
        self.assertIn("sound", first_order.DEFERRED[request][0])

    def test_nongenerative_route_does_not_need_a_model_judge(self):
        judge = Mock(side_effect=AssertionError("model judge called"))
        order = first_order.route(first_order.ORDERS["atlaspack"], judge)
        self.assertEqual(order["brief"], {"goal": "atlaspack", "input": "<folder of sprite frames>"})
        self.assertNotIn("models", order)

    def test_video_description_starts_from_a_picture(self):
        reply = route_fields.quick_description(
            "video", {}, {"brief": {"goal": "video", "picture": {"engine": "klein"}}, "steps": ["image", "video"],
                          "examples": {"from existing picture": {"goal": "video", "input": "$still"}}})
        self.assertEqual(reply["steps"], ["video"])
        self.assertIn('"input":"$still"', reply["plan"])

    def test_short_picture_description_keeps_the_example_settings_open(self):
        reply = route_fields.quick_description("image", {}, {"brief": {
            "goal": "image", "prompt": "A glass paperweight", "engine": "klein", "steps": 12,
            "sampler": "euler", "scheduler": "normal", "size": [1024, 1024]}})
        self.assertIn('"engine":"?"', reply["plan"])
        self.assertIn('"steps":"?"', reply["plan"])
        self.assertIn("./art route image", reply["choose"])

    def test_saved_receipt_keeps_verdicts_and_warnings(self):
        answer = {"ok": True, "saved": True, "job": "data/artpipe/jobs/view.json", "steps": 1,
                  "runnability": [{"id": "asset", "verdict": "here", "reason": "fit is unverified"}],
                  "next": "./art doctor --job view", "warnings": ["Check the source."]}
        receipt = first_order.receipt(answer)
        self.assertEqual(receipt["fit"], {"asset": "here"})
        self.assertEqual(receipt["warnings"], answer["warnings"])
        self.assertEqual(receipt["details"], "./art plan view")
        self.assertNotIn("runnability", receipt)


if __name__ == "__main__":
    unittest.main()
