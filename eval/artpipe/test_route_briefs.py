"""Every route publishes a brief that can reach the ordinary planner."""
import copy
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import art_config
import flow
import held
import main
import registry
import steer


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def input_fixtures(folder):
    """Headers and sidecars sufficient for planning, without producing or playing any media."""
    from PIL import Image
    image = folder / "image.png"
    Image.new("RGB", (512, 512), "gray").save(image)
    frames = folder / "frames"
    frames.mkdir()
    for index in range(2):
        shutil.copyfile(image, frames / f"{index:04}.png")
    audio = folder / "audio.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(2 * 48000))

    glb = folder / "mesh.glb"
    encoded = json.dumps({"asset": {"version": "2.0"}, "animations": [{"name": "walk"}],
                          "skins": [{}]}).encode()
    encoded += b" " * (-len(encoded) % 4)
    glb.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(encoded), len(encoded), b"JSON") + encoded)
    video = folder / "clip.mp4"
    video.write_bytes(struct.pack(">I4s4sI4s", 20, b"ftyp", b"isom", 0, b"isom"))
    splat = folder / "scan.splat"
    splat.write_bytes(bytes(32))
    font = folder / "face.ttf"
    font.write_bytes(b"\x00\x01\x00\x00")

    atlas = folder / "atlas.json"
    write_json(atlas, {"meta": {"image": image.name, "size": {"w": 512, "h": 512}},
                       "frames": [{"filename": f"{i}.png", "frame": {"x": i * 64, "y": 0, "w": 64, "h": 64},
                                   "duration": 100, "pivot": {"x": 0.5, "y": 0.5}} for i in range(4)]})
    # dress_stack plans only a character.json beside its finished stages.
    for stage in ("1-sheet", "2-layers", "3-base", "4-model", "5-rig"):
        (folder / stage).mkdir()
    graph = folder / "character.json"
    write_json(graph, {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "A cup"}},
                       "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "fixture"}}})
    sidecars = ("cues", "layerset", "layerelements", "dataset", "dirsprite")
    for kind in sidecars:
        write_json(folder / f"{kind}.json", {"layers": []} if kind == "layerset" else {})
    write_json(folder / "dataset.json", {"splits": {"train": {"index": "train.jsonl"}}})
    write_json(folder / "train.jsonl", {"file_name": image.name, "text": "A gray square"})
    files = {"image": image, "audio": audio, "glb": glb, "video": video, "atlas": atlas,
             "directory": frames, "json": graph, "font": font, "splat": splat,
             **{kind: folder / f"{kind}.json" for kind in sidecars}}
    return {kind: path.relative_to(ROOT).as_posix() for kind, path in files.items()}


def bind_example(brief, files):
    slots = {}
    main.validate(brief, slots=slots)
    inputs = {name: next(path for kind, path in files.items() if kind in accepted)
              for name, accepted in slots.items()}
    return main.bind_inputs(brief, json.dumps(inputs) if inputs else None)


def stdlib_walk(files):
    """Exercise the empty-home planning path in one interpreter without site packages."""
    import contract
    import host_info

    hardware = dict(devices=[], ram_mib=8192, ram_available_mib=6144,
                    device_resolution=host_info.resolve_device([]))
    with (mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
          mock.patch.object(main, "api", side_effect=ConnectionRefusedError)):
        contract.describe()
        for goal in held.offered(sorted(main.ROUTE.keys() | steer.FLOWS.keys() | steer.chain_recipes.RECIPES.keys())):
            try:
                brief = steer.route(goal, main.KINDS, main.ROUTE)["brief"]
                job = bind_example(brief, files)
                result = main.plan(job, brief=True)
                if not result["ok"] and not result.get("needs_config"):
                    raise AssertionError(result)
                doctor = main.compact_doctor(main.doctor(False, main.validate(job, slots={})["steps"]))
                if not (doctor["ok"] or doctor.get("fix_cmd") or doctor.get("setup_fix_cmd") or doctor.get("needs_config")):
                    raise AssertionError(doctor)
            except Exception as exc:
                raise AssertionError(goal) from exc


def stdlib_verdicts(files):
    """On a machine with a card but without any installed part, plan, doctor and the warnings must agree."""
    import host_info
    import installation

    card = [{"id": "cuda:0", "type": "cuda", "vendor": "nvidia", "name": "card", "vram_mib": 16303, "free_mib": 15800}]
    hardware = dict(devices=card, ram_mib=96000, ram_available_mib=90000, device_resolution=host_info.resolve_device(card))
    wrong = []
    with (mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
          mock.patch.object(main, "api", side_effect=ConnectionRefusedError)):
        for goal in held.offered(sorted(main.ROUTE.keys() | steer.FLOWS.keys() | steer.chain_recipes.RECIPES.keys())):
            job = bind_example(steer.route(goal, main.KINDS, main.ROUTE)["brief"], files)
            result = main.plan(job, brief=True)
            if "runnability" not in result:      # a service the caller has to name first
                assert result.get("needs_config"), (goal, result)
                continue
            steps = main.validate(job, slots={})["steps"]
            planned = {row["id"]: row for row in result["runnability"]}
            notes = result.get("warnings", ())
            for row in main.doctor(False, steps)["runnability"]:
                if planned[row["id"]]["verdict"] != row["verdict"]:
                    wrong.append(f"{goal}: plan {planned[row['id']]} but doctor {row}")
            for step in steps:
                own = [note for note in notes if note.startswith(step["id"] + ": ") and "cannot run here: it is not installed" in note]
                if own and planned[step["id"]]["verdict"] == "now":
                    wrong.append(f"{goal}: {step['id']} is now but {own[0]}")
                lacks = installation.Plan(main.runtime_home, main.model_registry.Registry(main.locks()), [step],
                                          main.missing_packages).problems
                if not lacks and own:
                    wrong.append(f"{goal}: {step['id']} lacks nothing but {own[0]}")
        rig = () if "rig" in held.names() else main.plan(bind_example({"goal": "rig", "input": "$source"}, files), brief=True).get("warnings", ())
        if "rig" not in held.names() and ("Installed ways" in " ".join(rig) or "--stage unirig-cuda and ./art install rig" not in " ".join(rig)):
            wrong.append(f"rig: {rig}")
        pose = {"goal": "pose", "prompt": "a knight", "pose": "walk", "model": "sdxl", "steps": 28, "cfg": 5, "sampler": "dpmpp_2m",
                "scheduler": "karras", "size": [832, 1216]}
        steps = main.validate(pose, slots={})["steps"]
        dry = installation.dry_run(installation.Plan(main.runtime_home, main.model_registry.Registry(main.locks()), steps,
                                                     main.missing_packages))
        for name, notes in (("plan", main.plan(pose, brief=True).get("warnings", ())), ("doctor", main.doctor(False, steps).get("warnings", ())),
                            ("install", dry.get("warnings", ()))):
            if not any("pose finder" in note and "not compared with the asked pose" in note
                       and "./art install --component dwpose and ./art setup --tools --stage comfy" in note for note in notes):
                wrong.append(f"pose: {name} says {notes}")
        from pose_check import finder
        if "./art install --component dwpose" not in finder()[1]:
            wrong.append(f"pose: after the run {finder()[1]}")
    if wrong:
        raise AssertionError("\n".join(wrong))


class RouteBriefTests(unittest.TestCase):
    def test_jointed_props_use_separately_named_meshes_and_rigid_bones(self):
        for goal in ("lathe", "mesh", "rig", "gameprop"):
            with self.subTest(goal=goal):
                info = steer.route(goal, main.KINDS, main.ROUTE)
                self.assertIn("moving_parts", main.SHORT_ROUTE)
                self.assertIn("rigid_parts", info["moving_parts"])
                self.assertIn("template", info["moving_parts"])

    def test_video_chain_keeps_extra_default_tracks_out_of_removal(self):
        brief = {"goal": "chain_video", "overrides": {
            "track": {"parts": {"ball": "red ball", "shadow": "ball shadow", "cat": "black cat"}},
        }}
        plan = main.plan(brief, brief=True)
        notes = " ".join(plan["warnings"])
        self.assertIn('Removes tracked parts ["ball", "shadow"]', notes)
        self.assertIn('Tracks ["cat"] are followed but stay in the clip', notes)
        self.assertIn("overrides.fill.parts", notes)
        stages = {step["id"]: step for step in main.validate(brief)["steps"]}
        self.assertEqual(stages["fill"]["parts"], ["ball", "shadow"])
        self.assertEqual(stages["track"]["parts"]["cat"], "black cat")

    def test_video_chain_selects_the_only_renamed_subject_and_its_shadow(self):
        brief = {"goal": "chain_video", "overrides": {"track": {"parts": {"parcel": "cloth parcel"}}}}
        job = steer.chain_recipes.expand(brief, main.ROUTE.keys())
        stages = {step["id"]: step for step in job["steps"]}
        self.assertEqual(set(stages["track"]["parts"]), {"parcel", "shadow"})
        self.assertEqual(stages["fill"]["parts"], ["parcel", "shadow"])
        self.assertEqual(stages["large"]["input"], "@fill/frames.json")
        self.assertNotIn("shadow", brief["overrides"]["track"]["parts"])
        self.assertIn('Removes tracked parts ["parcel", "shadow"]',
                      " ".join(main.plan(brief, brief=True)["warnings"]))

    def test_video_chain_requires_a_choice_among_renamed_subjects(self):
        brief = {"goal": "chain_video", "overrides": {
            "track": {"parts": {"parcel": "cloth parcel", "strap": "loose strap"}},
        }}
        with self.assertRaisesRegex(ValueError, r'parcel.*strap.*overrides\.fill\.parts.*"parts": \["parcel", "shadow"\]'):
            main.plan(brief, brief=True)
        brief["overrides"]["fill"] = {"parts": ["parcel", "strap", "shadow"]}
        brief["overrides"]["replace"] = {"prompt": "A wooden block."}
        with self.assertRaisesRegex(ValueError, r'parcel.*strap.*overrides\.replace\.part'):
            main.plan(brief, brief=True)
        brief["overrides"]["replace"]["part"] = "strap"
        stages = {step["id"]: step for step in main.validate(brief)["steps"]}
        self.assertEqual(stages["fill"]["parts"], ["parcel", "strap", "shadow"])
        self.assertEqual(stages["replace"]["part"], "strap")

    def test_video_chain_respects_the_explicit_single_part_and_uses_it_for_placement(self):
        brief = {"goal": "chain_video", "overrides": {
            "track": {"parts": {"ball": "orange ball", "cat": "black cat"}},
            "fill": {"part": "cat"},
            "replace": {"prompt": "A wooden block."},
        }}
        stages = {step["id"]: step for step in main.validate(brief)["steps"]}
        self.assertEqual(stages["fill"]["part"], "cat")
        self.assertNotIn("parts", stages["fill"])
        self.assertEqual(stages["replace"]["part"], "cat")

    def test_video_chain_can_add_an_object_after_the_background_is_clean(self):
        brief = {"goal": "chain_video", "overrides": {
            "track": {"parts": {"parcel": "cloth parcel", "strap": "loose strap"}},
            "fill": {"parts": ["parcel", "shadow"]},
            "replace": {"prompt": "A wooden block with a soft contact shadow."},
        }}
        steps = main.validate(brief)["steps"]
        stages = {step["id"]: step for step in steps}
        self.assertTrue(stages["fill"]["reuse_background"])
        self.assertFalse(stages["replace"]["reuse_background"])
        self.assertEqual(stages["replace"]["input"], "@fill/frames.json")
        self.assertEqual(stages["replace"]["part"], "parcel")
        self.assertEqual(stages["large"]["input"], "@replace/frames.json")
        self.assertLess(list(stages).index("fill"), list(stages).index("replace"))
        brief["overrides"]["replace"]["reuse_background"] = True
        with self.assertRaisesRegex(ValueError, "replace generates a new object"):
            main.validate(brief)

    def test_video_removal_route_offers_existing_clip_and_background_reuse(self):
        for phrase in ("remove an object from a video", "Erase a cup in this locked-off clip",
                       "Take the sign out of this footage"):
            with self.subTest(phrase=phrase):
                route = steer.route(phrase, main.KINDS, main.ROUTE)
                self.assertEqual(route["goal"], "videofill")
                self.assertTrue(route["brief"]["reuse_background"])
                self.assertEqual(route["brief"]["input"], "$clip")
                self.assertEqual(route["brief"]["mask_input"], "$mask")
        for phrase in ("remove the audio from the video", "erase a scratch from an image and make a video"):
            self.assertEqual(steer.goal_name(phrase), phrase)
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            job = bind_example(route["brief"], input_fixtures(Path(tmp)))
            plan = main.plan(job, brief=True)
            default = main.plan(dict(job, steps=[dict(job["steps"][0], reuse_background=False)]), brief=True)
        self.assertTrue(plan["ok"])
        self.assertTrue(any("follow a moving shadow" in row for row in plan["warnings"]))
        self.assertTrue(any("set reuse_background=true" in row for row in default["warnings"]))

    def bare(self, walk):
        """Run one walk of this file in an empty home on a Python without site packages."""
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="café ") as tmp:
            home = Path(tmp)
            inputs = home / "output/artpipe/test inputs"
            inputs.mkdir(parents=True)
            files = {kind: (ROOT / name).relative_to(home).as_posix()
                     for kind, name in input_fixtures(inputs).items()}
            subprocess.run([sys.executable, "-I", "-S", "-B", "-c",
                            "import runpy, sys, json; runpy.run_path(sys.argv[1])[sys.argv[2]](json.load(sys.stdin))",
                            str(Path(__file__).resolve()), walk], input=json.dumps(files), text=True, check=True,
                           env=dict(os.environ, ARTPIPE_HOME=tmp, HOME=tmp, PATH=tmp))

    def test_every_brief_without_site_packages(self):
        self.bare("stdlib_walk")

    def test_plan_doctor_and_warnings_agree_without_site_packages(self):
        self.bare("stdlib_verdicts")

    def test_short_routes_keep_the_plannable_brief_and_explain_placeholders(self):
        blocks = main.routes_for_host([])["blocks"]
        goals = [name for area in blocks.values() for name in area]
        hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192, "device_resolution": {}}
        with (mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
              mock.patch.object(main, "card_load", return_value=None),
              mock.patch.object(main, "comfy_cache", return_value=None)):
            routes = main.routes_for_host(goals)["routes"]
        for goal in goals:
            with self.subTest(goal=goal):
                route = routes[goal]
                ready, slots = steer.route(goal, main.KINDS, main.ROUTE)["brief"], {}
                if goal in flow.STAGES:
                    self.assertLessEqual({"goal", "input"}, set(route["brief"]))
                else:       # the same brief, with the model and its settings left for the caller
                    self.assertEqual({key: ready[key] if value == "?" else value for key, value in route["brief"].items()}, ready)
                main.validate(ready, slots=slots)
                for name in slots if goal not in flow.STAGES else ():     # they name an earlier picture themselves
                    self.assertIn("$" + name, route.get("input_hint", ""))

    def test_route_and_describe_say_which_blocks_are_limited(self):
        limited = ["machine", "charfit", "livesplash", "basemesh", "cutoutrig", "wardrobe", "undress", "garmentextract",
                  "objectfit", "dress_stack", "dresslook", "openends", "greybody", "clothbake", "refsheet",
                  "machine_read", "diorama", "litsprite"]     # the last two are built in, the others have a manifest
        hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192, "device_resolution": {}}
        goals = held.offered([*limited, "charlook", "relight"])
        with (mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
              mock.patch.object(main, "card_load", return_value=None),
              mock.patch.object(main, "comfy_cache", return_value=None)):
            views = [main.routes_for_host(goals, full=full)["routes"] for full in (False, True)]
        schemas = main.contract.describe()
        views += [{goal: main.compact_description(goal, schemas[goal]) for goal in goals},
                  {goal: steer.describe(goal, schemas[goal]) for goal in goals}]
        for number, view in enumerate(views):
            for goal in goals:
                with self.subTest(goal=goal, view=number):
                    if goal in limited:
                        self.assertRegex(view[goal]["limitations"], "before you use it")
                    else:
                        self.assertNotIn("limitations", view[goal])
        for kind in limited[:-2]:
            self.assertIn(registry.PLUGINS[kind]["limitations"], registry.markdown(registry.PLUGINS[kind]))
        for kind in limited[-2:]:
            self.assertIn(getattr(main.contract, kind).LIMITATIONS, (ROOT / f"docs/artpipe/kinds/{kind}.md").read_text(encoding="utf-8"))

    def test_short_route_explains_first_fields_and_keeps_the_full_contract(self):
        hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192, "device_resolution": {}}
        goals = ["repaint", "videofill", "videocut", "music", "video", "chain_talking_character"]
        with (mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
              mock.patch.object(main, "card_load", return_value=None),
              mock.patch.object(main, "comfy_cache", return_value=None)):
            short = main.routes_for_host(goals)["routes"]
            full = main.routes_for_host(goals, full=True)["routes"]
        self.assertEqual(short["videofill"]["optional"]["pad"], "[left, top, right, bottom] px")
        self.assertIn("clip?: int", short["videocut"]["optional"]["cuts"])
        self.assertFalse(short["videocut"]["optional"]["cuts"].endswith(" s"))
        self.assertEqual(short["videocut"]["optional"]["start"], "num s (>= 0)")
        self.assertEqual(short["music"]["optional"]["ending"], "auto | cut")
        self.assertIn("one of prompt, tags or style", short["music"]["required"])
        self.assertIn("negative", full["repaint"]["optional"])
        self.assertNotIn("negative", short["repaint"]["optional"])
        self.assertEqual(short["video"]["more"], "./art route video --full")
        self.assertIn("input", short["video"]["examples"]["from existing picture"])
        chain = short["chain_talking_character"]
        self.assertEqual(chain["brief"], full["chain_talking_character"]["brief"])
        self.assertIn("text", chain["override_examples"]["voice"])

    def test_alternate_route_briefs_validate(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            files = input_fixtures(Path(tmp))
            for goal in held.offered([*steer.ROUTE_EXAMPLES, "dialogue"]):
                for use, brief in steer.route(goal, main.KINDS, main.ROUTE)["examples"].items():
                    with self.subTest(goal=goal, use=use):
                        job = bind_example(brief, files)
                        self.assertTrue(main.validate(job, slots={})["steps"])

    def test_cut_error_does_not_assign_seconds_to_a_list_of_objects(self):
        with self.assertRaises(ValueError) as raised:
            registry.validate({"kind": "videocut", "clips": ["clip.mp4"], "cuts": [{"end": "two"}]})
        self.assertIn("cuts[0].end", str(raised.exception))
        self.assertNotIn("] s for cuts", str(raised.exception))

    def test_planner_and_short_hints_agree_on_shape_and_units(self):
        import route_fields

        relight = registry.PLUGINS["relight"]
        hint = route_fields.field("relight", "lights", registry.detail(relight))
        self.assertIn('[{"direction":', hint)
        self.assertFalse(hint.endswith(" px"))
        with self.assertRaisesRegex(ValueError, r"lights\[0\] must be an object"):
            registry.validate({"kind": "relight", "input": "picture.png", "lights": [1, 1, 1]})
        registry.validate({"kind": "relight", "input": "picture.png", "lights": [{"direction": [1, 1, 1]}]})
        meshdetail = registry.PLUGINS["meshdetail"]
        self.assertEqual(route_fields.field("meshdetail", "resolution", registry.detail(meshdetail)),
                         '"1024" | "512"')
        branching = registry.PLUGINS["branching"]
        self.assertIn("> 0", route_fields.field("branching", "height", registry.detail(branching)))
        with self.assertRaisesRegex(ValueError, "height outside allowed range"):
            registry.validate({"kind": "branching", "height": 0})
        registry.validate({"kind": "branching", "height": 1})

    def test_layerise_rejects_recipe_and_fill_before_licence_selection(self):
        for fields, note in (({"recipe": [512, 512]}, "recipe must be an object"),
                             ({"fill": "wrong"}, "fill must be one of"),
                             ({"recipe": {"engine": "wrong"}}, "recipe.engine must be one of")):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, note):
                main.plan({"goal": "layerise", "input": "$picture", **fields}, brief=True)

    def test_rejected_field_suggests_the_order_of_numbers(self):
        with self.assertRaisesRegex(ValueError, r"pad must be list.*left, top, right, bottom.*px"):
            registry.validate({"kind": "videofill", "pad": {"left": 32, "right": 32}})
        with self.assertRaisesRegex(ValueError, "existing opening frame, use input at the top level"):
            steer.expand({"goal": "video", "picture": "opening.png", "prompt": "A boat moves."})

    def test_every_route_brief_validates_and_plans(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            home = Path(tmp)
            files = input_fixtures(home)
            three_d = {"ARTPIPE_THREE_D": "1"}       # the held goals must keep planning too
            config = art_config.load(home, env=three_d)
            art_config.store(["roles.vision=eye", "endpoints.eye.type=openai",
                              f"endpoints.eye.url={config.endpoint('comfy')['url']}",
                              "endpoints.eye.model=picture-reader", "endpoints.eye.metered=false"],
                             home=home, env={})
            vision = art_config.load(home, env=three_d)
            adapter = home / "data/artpipe/extensions/adapters/example"
            adapter.mkdir(parents=True)
            write_json(adapter / "manifest.json", {"schema": "artpipe.adapter/1", "executable": "example",
                                                  "roles": ["generate"], "blocks": {"image": {"support": "native"}}})
            script = adapter / "example"
            script.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            script.chmod(0o700)
            art_config.store(["endpoints.example.type=adapter:example", "endpoints.example.location=local",
                              "roles.generate=example"], home=home, env={})
            provider = art_config.load(home, env=three_d)
            configs = {"machine_read": vision, "provider": provider}
            hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192, "device_resolution": {}}
            goals = sorted(main.ROUTE.keys() | steer.FLOWS.keys() | steer.chain_recipes.RECIPES.keys())
            with (mock.patch.multiple(main, runtime_home=home, OUT=home / "output/artpipe"),
                  mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
                  mock.patch("segment.find_model_dir", return_value=home)):
                for goal in goals:
                    with self.subTest(goal=goal), mock.patch.object(
                            art_config, "load", return_value=configs.get(goal, config)):
                        brief = steer.route(goal, main.KINDS, main.ROUTE)["brief"]
                        self.assertEqual(brief["goal"], goal)
                        bound = bind_example(brief, files)
                        result = main.plan(bound, brief=True)
                        self.assertTrue(result["ok"], result)

    def test_binding_and_editing_a_brief_leaves_its_source_alone(self):
        def edit(value):
            """Change every list and object, the innermost first."""
            for item in list(value.values() if isinstance(value, dict) else value):
                if isinstance(item, (dict, list)):
                    edit(item)
            if isinstance(value, dict):
                value["edited"] = True
            else:
                value.append("edited")

        sources = {"soundpick": lambda: registry.PLUGINS["soundpick"]["example"],       # a block's manifest
                   "pixel": lambda: steer.EXAMPLES["pixel"],                             # a flow
                   "chain_moving_picture": lambda: steer.chain_recipes.read("chain_moving_picture")}    # a recipe
        for goal, source in sources.items():
            with self.subTest(goal=goal):
                before = copy.deepcopy(source())
                info = steer.route(goal, main.KINDS, main.ROUTE)
                answer = copy.deepcopy(info["brief"])
                slots = {}
                main.validate(info["brief"], slots=slots)
                bound = main.bind_inputs(info["brief"], json.dumps({name: "input/take.wav" for name in slots}))
                self.assertEqual("input/take.wav" in json.dumps(bound), bool(slots))
                self.assertEqual(source(), before)
                job = copy.deepcopy(info.get("job"))
                edit(info["brief"])
                self.assertEqual(info.get("job"), job, "the brief and the job of one answer are separate")
                edit(info.get("job") or {})
                self.assertEqual(source(), before)
                self.assertEqual(steer.route(goal, main.KINDS, main.ROUTE)["brief"], answer)
