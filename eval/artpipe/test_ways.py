"""The ways to a goal: facts for each choice, doctor's verdict, and what a caller is told when a way cannot run."""
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract  # noqa: E402
import host_info  # noqa: E402
import job_fit  # noqa: E402
import held  # noqa: E402
import main  # noqa: E402
from picture_choice import KLEIN  # noqa: E402
import model_registry  # noqa: E402
import registry  # noqa: E402
import steer  # noqa: E402
import ways  # noqa: E402
from capabilities.videodepth import plan as videodepth  # noqa: E402


def machine(vram_mib, ram_mib=64000):
    devices = [{"id": "cuda:0", "type": "cuda", "vendor": "nvidia", "name": "card", "vram_mib": vram_mib,
                "free_mib": 100}] if vram_mib else []
    return {"os": "linux", "arch": "x86_64", "devices": devices, "ram_mib": ram_mib, "ram_available_mib": ram_mib,
            "device_resolution": host_info.resolve_device(devices)}


def judge(vram_mib, ram_mib=64000, missing=lambda names: []):
    pinned = main.locks()
    return ways.Judge(main.runtime_home, machine(vram_mib, ram_mib), pinned, model_registry.Registry(pinned), missing, idle=True)


def verdict(kind, vram_mib, ram_mib=64000, **fields):
    row, _ = judge(vram_mib, ram_mib)({**steer.example(kind), **fields})
    return row


class Files(unittest.TestCase):
    def test_material_ways_judge_the_texture_producer(self):
        import installation

        steps = installation.defaults(["material"])
        main_step = steps[ways.main_step("material", steps)]
        self.assertEqual(main_step["kind"], "texture")
        self.assertEqual(main_step["id"], "asset")

    def test_every_way_names_a_real_field_and_says_what_it_is_good_for(self):
        for path in sorted(ways.FOLDER.glob("*.json")):
            rows = json.loads(path.read_text(encoding="utf-8"))
            for row in rows:
                if "aim" in row:
                    self.assertLessEqual(row.get("when", {}).keys(), set(contract.FIELDS[path.stem].split()), path.name)
                    self.assertIn(row["aim"], contract.FIELDS)
            if not (rows := ways.table(path.stem)):
                continue
            self.assertIn("set", rows[0], path.name)
            for row in rows:
                with self.subTest(kind=path.stem, way=row.get("set") or row.get("goal")):
                    self.assertTrue(row["good"])
                    self.assertLessEqual(row.keys(), {"set", "goal", "good", "weak", "quality", "time", "also", "brief"})
                    if "goal" in row:
                        self.assertIn(row["goal"], contract.FIELDS)
                    else:
                        self.assertLessEqual(row["set"].keys(), set(contract.FIELDS[path.stem].split()))

    def test_the_first_way_is_the_default(self):
        for path in sorted(p for p in ways.FOLDER.glob("*.json") if ways.table(p.stem)):
            # Its first way is the first of its aim, or the picture it works on names the model.
            if ways.aims(path.stem) or path.stem in ways.REPAIRS:
                continue
            schema = contract.describe()[path.stem]
            defaults = {"engine": schema.get("default_engine"), **{k: v for k, v in schema.get("defaults", {}).items() if v is not None}}
            for key, value in ways.table(path.stem)[0]["set"].items():
                step = steer.example(path.stem)
                option = registry.PLUGINS.get(path.stem, {}).get("options", {}).get(key, {}).get("default")
                used = next((v for v in (defaults.get(key), option, UNSET.get((path.stem, key)), step.get(key)) if v is not None),
                            job_fit.declarations(step, steer.backend(step))[0])
                with self.subTest(kind=path.stem, field=key):
                    self.assertEqual(used if isinstance(value, bool) else str(used).split(' for ')[0], value)       # a default that depends says so after its first way


# What a way needs besides its setting. The answer says so in `also`.
EXTRA = {("cutout", "engine=backdrop"): {"subject": "wooden chair"},
         ("cutout", "engine=named"): {"things": ["lantern", "hanging chain"]},
         ("layershadow", "engine=difference"): {"clean_plate": "$clean"},
         ("layershadow", "engine=joined_edit"): {"plain_plate": "$plain", "clean_plate": "$clean", "elements": "$elements", "removed_caster": "caster", "caster_matte": "$matte"},
         ("litsprite", "method=photometric"): {"input": ["$a", "$b", "$c"], "lights": [[-1, 0, 1], [1, 0, 1], [0, 1, 1]]},
         ("pixelicon", "engine=pixelize"): {"input": "$image", "prompt": None},
         ("segment", "engine=sam2"): {"parts": {"lamp": {"box": [0, 0, 64, 64]}}},
         ("voice", "engine=qwen"): {"voice": "Ryan"}}
UNSET = {("isolate", "engine"): "deepfilternet3", ("layershadow", "engine"): "sam3", ("refset", "engine"): "klein", ("repaint", "method"): "paint", ("tile", "redraw"): False}      # what a step takes that leaves the field out


# Kinds whose facts another branch brings. Remove a name when its file is here.
PENDING = {"layeredge", "light_split", "layerfill"}
SAME_ENGINE = {"sfx_moss", "loratrain", "layerfind", "partsplit", "audioupscale"}      # one engine, so nothing to choose


class Complete(unittest.TestCase):
    """A kind that offers a choice of engine or method lists every one of them with its facts."""

    def offered(self, kind):
        import model_profiles
        found = {}
        for field in ("engine", "method"):
            if field in contract.FIELDS[kind].split():
                spec = registry.PLUGINS.get(kind, {}).get("options", {}).get(field)
                schema = contract.describe()[kind]
                values = (spec or {}).get("enum") or schema.get(field + "s") or schema.get(field)
                if field == "engine" and not spec:
                    values = schema.get("engine") if kind == "video" else {
                        {"music": "stable_audio", "sfx": "stable_audio"}.get(name, name)
                        for name in model_profiles.FAMILIES.get(kind, ())}
                if isinstance(values, dict):
                    values = ()
                taken = {v for v in values or () if not ways.refused({**steer.example(kind), field: v})}
                if len(taken) > 1:
                    found[field] = taken - {(spec or {}).get("default"), UNSET.get((kind, field))}
        return found

    def test_every_choice_has_facts(self):
        for kind in contract.FIELDS:
            if not (offered := self.offered(kind)) or kind in PENDING | SAME_ENGINE and not ways.table(kind):
                continue
            aims = {kind, *(row["aim"] for row in ways._file(kind) if "aim" in row)}
            listed = {(field, value) for aim in aims for row in ways.table(aim) for field, value in row.get("set", {}).items()}
            for field, values in offered.items():
                with self.subTest(kind=kind, field=field):
                    self.assertEqual(set(), {v for v in values if (field, v) not in listed} - {"auto"})


class Planned(unittest.TestCase):
    """Every way of every file, and every aim, has to pass the plan. A way that the plan refuses is not a way."""

    def plan(self, step):
        main.validate({"steps": [{**{k: v for k, v in step.items() if v is not None}, "id": "asset"}]}, slots={})

    def test_every_way_can_be_planned(self):
        for path in sorted(ways.FOLDER.glob("*.json")):
            if path.stem in held.names():
                continue
            for row in ways.table(path.stem):
                with self.subTest(kind=path.stem, way=ways.label(row)):
                    self.plan({**ways.switched(steer.example(path.stem), row), **EXTRA.get((path.stem, ways.label(row)), {})})
                    if (path.stem, ways.label(row)) in EXTRA:
                        self.assertIn("also", row)

    def test_every_aim_leads_to_ways_that_its_kind_takes(self):
        given = {"pad": [0, 0, 64, 0]}
        for path in sorted(ways.FOLDER.glob("*.json")):
            for row in (r for r in json.loads(path.read_text(encoding="utf-8")) if "aim" in r):
                for field, values in row.get("when", {}).items():
                    step = {**steer.example(path.stem), field: given[field] if values is True else values[0]}
                    if field == "pad":
                        step = {k: v for k, v in step.items() if k not in ("mask", "box", "element")}
                    with self.subTest(kind=path.stem, field=field):
                        self.assertEqual(row["aim"], ways.goal_of(step))
                        self.assertTrue(ways.table(row["aim"]))


class Places(unittest.TestCase):
    """What the answer shows changes the step that the answer names, for every goal."""

    def steps(self, goal, settings):
        import chain_recipes
        brief = {"goal": goal, **settings} if goal in chain_recipes.RECIPES or goal in steer.FLOWS or goal == "video" else None
        if brief is None:
            return [{**steer.example(goal), **settings, "id": "asset"}]
        example = steer.route(goal, main.KINDS, main.ROUTE)["brief"]
        merged = {**example}
        for key, value in settings.items():
            merged[key] = self.merge(merged.get(key), value)
        return steer.expand({**merged, "goal": goal})["steps"]

    def merge(self, old, new):
        return {**old, **{k: self.merge(old.get(k), v) for k, v in new.items()}} if isinstance(old, dict) and isinstance(new, dict) else new

    def leaf(self, settings, step):
        """The bare fields behind their place in the brief."""
        while len(settings) == 1 and isinstance(value := next(iter(settings.values())), dict) and next(iter(settings)) in (
                step["kind"], step["id"], "overrides", "picture"):
            settings = value
        return settings

    def test_every_setting_reaches_the_step_it_is_shown_for(self):
        import chain_recipes
        cheap = lambda step: ({"id": step.get("id", "asset"), "verdict": "now", "reason": "", "vram_mib": 0}, FakeInventory())  # noqa: E731
        goals = held.offered(sorted({*contract.FIELDS, *steer.FLOWS, *chain_recipes.RECIPES}))
        self.assertGreater(len(goals), 200 if held.on() else 140)
        for goal in goals:
            plain = self.steps(goal, {})
            shown = []
            if goal not in chain_recipes.RECIPES:
                main_id = plain[ways.main_step(goal, plain)]["id"]
                shown = [(main_id, row["set"]) for row in ways.rows(goal, plain, cheap, full=True)[0] if "set" in row]
            shown += [(row["step"], row["default"]) for row in ways.choices(goal, plain) if "default" in row]
            for name, settings in shown:
                with self.subTest(goal=goal, step=name, set=settings):
                    changed = {step["id"]: step for step in self.steps(goal, settings)}
                    fields = self.leaf(settings, changed[name])
                    self.assertEqual({key: changed[name].get(key) for key in fields}, fields)

    def test_the_main_step_makes_what_was_asked_for(self):
        for goal, kind in (("video", "video"), ("gameprop", "mesh"), ("model", "mesh"), ("sprite", "prop"), ("score", "music"),
                           ("dialogue", "voice"), ("reconstruct", "mesh"), ("pixel", "prop"), ("videosprite", "video"), ("image", "image")):
            if goal in held.names():
                continue
            steps = self.steps(goal, {})
            self.assertEqual(steps[ways.main_step(goal, steps)]["kind"], kind, goal)
        steps = self.steps("video", {})
        choice, = ways.choices("video", steps)
        self.assertEqual((choice["step"], choice["ways"]), ("asset_picture", "./art route image"))
        self.assertIn("model and its settings", choice["choose"]["picture"])

    def test_memory_shortfall_points_to_the_steps_route(self):
        host = machine(512, ram_mib=2048)
        step = {"id": "asset", "kind": "meshdetail", "input": "$mesh"}
        row, = job_fit.rows([step], host, [], steer.backend)
        self.assertEqual(row["verdict"], "never")
        self.assertIn("exceeds installed RAM", row["reason"])
        self.assertEqual(row["next"], "./art route meshdetail")

    def test_the_hardest_step_decides_for_the_whole_goal(self):
        steps = self.steps("gameprop", {})
        hard = lambda step: ({"id": step["id"], "verdict": "never" if step["kind"] == "mesh" else "now",  # noqa: E731
                              "reason": "too large", "vram_mib": 0}, FakeInventory())
        self.assertEqual(ways.whole(steps, hard)["verdict"], "never: asset_mesh: too large")

    def test_the_commercial_answer_names_the_step_and_the_part_that_decide(self):
        def inventory(use, licence):
            item = SimpleNamespace(row={"path": "models/x/part.bin"}, info={"commercial_use": use, "license": licence})
            return SimpleNamespace(required=[item], models=None)
        one, two = {"id": "picture", "kind": "image"}, {"id": "layers", "kind": "layerise"}
        yes = inventory("yes", "MIT")
        self.assertTrue(ways.commercial([inventory("unknown", "Apache-2.0")], [one]).startswith("unknown"))
        self.assertEqual(ways.commercial([yes, inventory("unknown", "House licence")], [one, two]),
                         "unknown: layers: part.bin, licence House licence")
        self.assertEqual(ways.commercial([inventory("no", "x"), yes], [one, two]), "no: picture")
        self.assertEqual(ways.commercial([inventory("no", "x")], [one]), "no")

    def test_a_warning_names_the_setting_where_the_brief_takes_it(self):
        step = {"id": "asset_picture", "kind": "image", "prompt": "x", "engine": "klein"}
        found, = ways.warnings([step], judge(0), {"asset_picture": {"goal": "video"}})
        self.assertIn("picture.engine=klein cannot run here", found)


class FakeInventory:
    problems, required, download = [], [], 0


class Told(unittest.TestCase):
    def test_a_step_finds_its_way(self):
        self.assertEqual(ways.chosen({"kind": "cutout"})["set"], {"engine": "feynobg"})
        self.assertEqual(ways.chosen({"kind": "cutout", "engine": "flat"})["set"], {"engine": "flat"})
        self.assertEqual(ways.chosen({"kind": "audio", "mode": "music"})["set"], {"engine": "acestep_base"})
        self.assertIsNone(ways.chosen({"kind": "sprite"}))

    def test_unlisted_engine_keeps_its_name_and_offers_the_default(self):
        step = {"kind": "layershadow", "id": "shadow", "engine": "sam3"}
        self.assertIn("sam3", registry.PLUGINS["layershadow"]["options"]["engine"]["enum"])
        with mock.patch.object(ways, "to_install", return_value=None), mock.patch.object(ways, "refused", return_value=False):
            note = ways.message(step, "no GPU detected", at=("overrides", "shadow"))
        self.assertIn("overrides.shadow.engine=sam3 cannot run here", note)
        self.assertIn("overrides.shadow.engine=auto (good for", note)

    def test_stop_names_the_setting_and_the_loss_of_every_other_way(self):
        with self.assertRaises(ways.CannotRun) as caught:
            ways.stop({"kind": "cutout", "id": "cut", "engine": "birefnet"}, "no GPU detected", "./art install cutout")
        text = str(caught.exception)
        self.assertIn("cut: engine=birefnet cannot run here: no GPU detected.", text)
        for engine in ("feynobg", "pixelmatte", "flat", "alpha", "lucida"):
            self.assertIn(f"engine={engine} (good for", text)
        self.assertIn("loses: photos and busy backdrops", text)
        self.assertLess(text.index("Installed ways you can name instead: "), text.index("engine=flat"))
        self.assertTrue(text.endswith("To install engine=birefnet: ./art install cutout"))

    def test_a_mode_or_a_field_can_give_a_step_another_aim(self):
        rows = [{"aim": "outpaint", "when": {"pad": True, "mode": ["outpaint"]}}, {"set": {"method": "paint"}, "good": "x"}]
        with mock.patch.object(ways, "_file", lambda kind: rows):
            self.assertEqual("outpaint", ways.goal_of({"kind": "repaint", "pad": [0, 0, 64, 0]}))
            self.assertEqual("outpaint", ways.goal_of({"kind": "repair", "mode": "outpaint"}))
            self.assertEqual("repaint", ways.goal_of({"kind": "repaint", "mask": "m.png"}))
        self.assertEqual("music", ways.goal_of({"kind": "audio", "mode": "stems"}))
        self.assertEqual("sfx", ways.goal_of({"kind": "audio"}))

    def test_what_is_installed_comes_first_and_the_rest_names_its_command(self):
        lacks = {"feynobg": "./art install --component FeyNobg", "ben2": ""}
        with mock.patch.object(ways, "to_install", lambda step: lacks.get(step.get("engine"))):
            text = ways.message({"kind": "cutout", "id": "cut", "input": "$image", "engine": "birefnet"}, "it is not installed")
        ready, later = text.split("Ways to install first: ")
        self.assertIn("engine=flat (good for", ready)
        self.assertNotIn("engine=feynobg", ready)
        self.assertRegex(later, r"engine=feynobg \(good for .*?\), with ./art install --component FeyNobg")
        self.assertRegex(later, r"engine=ben2 \(good for .*?\), with files your user has to supply")

    def test_plan_warns_with_the_ways_that_do_fit(self):
        step = {"kind": "music", "id": "cue", "prompt": "Piano", "engine": "acestep_xl", "seed": 1}
        note, = ways.warnings([step], judge(8192, 22000))
        self.assertIn("engine=acestep_xl cannot run here", note)
        self.assertIn("engine=acestep_base (good for", note)
        self.assertEqual(step["engine"], "acestep_xl")      # it only tells

    def test_a_missing_package_names_the_python_that_lacks_it(self):
        step = {"kind": "cutout", "id": "cut", "input": "$image", "engine": "feynobg"}
        note, = ways.warnings([step], judge(24576, missing=lambda names: [n for n in names if n == "torch"]))
        self.assertIn(f"it is not installed: the Python looked at, {sys.executable}, has no torch (ARTPIPE_PYTHON names another).", note)

    def test_packages_that_comfyui_has_are_not_told_as_missing(self):
        step = {"kind": "cutout", "id": "cut", "input": "$image", "engine": "feynobg"}
        with tempfile.TemporaryDirectory() as folder:
            venv = Path(folder) / "comfyui/.venv"
            (venv / "lib/python3.13/site-packages/torch").mkdir(parents=True)
            (venv / "bin").mkdir()
            (venv / "bin/python").touch()
            judged = judge(24576, missing=lambda names: [n for n in names if n in lacks])
            for lacks, found in (({"torch"}, True), ({"torch", "transformers"}, False)):
                with self.subTest(lacks=lacks), mock.patch.object(judged, "home", Path(folder)):
                    row, inventory = judged(step)
                    self.assertEqual(inventory.other_python(), venv / "bin/python" if found else None)
                    self.assertEqual(f"{venv / 'bin/python'} has. Plan, doctor and run all use" in inventory.packages_note(), found)

    def test_a_way_that_refuses_a_field_of_the_step_is_not_offered(self):
        step = {**steer.example("music"), "id": "cue", "engine": "acestep_xl", "bpm": 90}
        other = next(row for row in ways.table("music") if row.get("set") == {"engine": "stable_audio"})
        ask = judge(24576)
        self.assertEqual(ways.UNFIT, ask.word(step, other))
        self.assertIn("Not possible for this step here: engine=stable_audio", ways.message(step, "it is not installed"))
        step.pop("bpm")
        self.assertNotEqual(ways.UNFIT, ask.word(step, other))

    def test_another_engine_does_not_keep_the_model_of_the_first(self):
        step = {**steer.example("image"), "id": "hero", "engine": "sdxl", "model": "animagine"}
        for row in ways.others(step):
            if "engine" in row.get("set", {}):
                self.assertNotIn("model", ways.switched(step, row))
        with mock.patch.object(ways, "to_install", side_effect=lambda other: str(other.get("model"))):
            self.assertNotIn("animagine", ways.message(step, "it is not installed"))

    def test_a_fault_in_the_verdict_is_not_read_as_never(self):
        step = {**steer.example("cutout"), "id": "cut"}
        for fault in (KeyError("vram_mib"), ValueError("broken record")):
            with self.subTest(fault=fault), mock.patch.object(job_fit, "rows", side_effect=fault):
                with self.assertRaises(type(fault)):
                    judge(16303).word(step, ways.others(step)[0])

    def test_a_way_that_fits_gives_no_note(self):
        self.assertEqual([], ways.warnings([{"kind": "cutout", "id": "c", "input": "$image", "engine": "flat"}], judge(0)))

    def test_run_stops_with_the_other_ways_when_files_are_missing(self):
        import installation
        step = {**steer.example("cutout"), "id": "cut", "engine": "feynobg"}
        pinned = main.locks()
        with mock.patch.object(installation, "target", lambda home, name: (Path("/nonexistent") / name, False)):
            plan = installation.Plan(main.runtime_home, model_registry.Registry(pinned), [step], lambda names: [])
            with self.assertRaisesRegex(RuntimeError, "engine=feynobg cannot run here.*engine=birefnet"):
                plan.require()


class RouteAgreement(unittest.TestCase):
    def test_shared_weights_are_downloaded_once_even_for_a_chain(self):
        import installation
        ask = judge(8192)
        steps = [dict(steer.example("symbolic"), id=key) for key in ("one", "two")]
        inventory = installation.Plan(main.runtime_home, ask.models, steps, ask.packages)
        expected = installation.dry_run(inventory)["download_bytes"]
        answer = ways.whole(steps, ask)
        self.assertEqual(answer["download_bytes"], expected)
        if expected:
            self.assertNotIn("download 0 GB", answer["verdict"])
            self.assertIn("MB", answer["verdict"])

    def test_downloads_count_in_thousands_and_memory_in_its_own_unit(self):
        self.assertEqual([ways.download_size(n) for n in (400, 337_431_732, 10_025_368_944)], ["1 KB", "337 MB", "10.0 GB"])
        self.assertEqual([ways.size(n) for n in (512, 16384, 16303)], ["512 MiB", "16 GiB", "15.9 GiB"])

    def test_download_bytes_are_visible_without_parsing_verdict_text(self):
        import installation
        steps = installation.defaults(["music"])
        ask = judge(0)
        answer = ways.rows("music", steps, ask)[0][0]
        expected = installation.dry_run(ask(steps[0])[1])["download_bytes"]
        with mock.patch.object(main, "diagnostic_hardware", return_value=machine(0)):
            plan = main.plan({"steps": steps})
        self.assertEqual(answer["download_bytes"], expected)
        self.assertEqual(plan["download_bytes"], expected)
        self.assertEqual(main.compact_doctor({"install_plan": {"download_bytes": expected}})["download_bytes"], expected)

    def test_repaint_brief_uses_the_tested_fill_default(self):
        with mock.patch.object(main, "diagnostic_hardware", return_value=machine(0)), \
                mock.patch.object(main, "card_load", return_value=None):
            route = main.routes_for_host(["repaint"])
        step, = main.validate(route["brief"], slots={})["steps"]
        first = route["ways"][0]
        self.assertNotIn("default", first)      # a repair takes the model of its picture
        self.assertIn("Leave engine out", route["model"])
        self.assertEqual(first["set"], {"engine": "klein", "method": "fill"})
        self.assertEqual({key: step.get(key) for key in first["set"]}, first["set"])

    def test_example_marks_fill_instead_of_the_less_specific_engine(self):
        with mock.patch.object(main, "diagnostic_hardware", return_value=machine(0)), \
                mock.patch.object(main, "card_load", return_value=None):
            for goal in ("repaint", "inpaint"):
                for full in (False, True):
                    with self.subTest(goal=goal, full=full):
                        route = main.routes_for_host([goal], full=full)
                        self.assertEqual([row["set"] for row in route["ways"] if row.get("example")],
                                         [{"engine": "klein", "method": "fill"}])
                        self.assertEqual(route["download_bytes"], route["ways"][0]["download_bytes"])

    def test_example_can_name_a_different_way_from_the_default(self):
        with mock.patch.object(main, "diagnostic_hardware", return_value=machine(0)), \
                mock.patch.object(main, "card_load", return_value=None):
            route = main.routes_for_host(["pixelicon"])
            full = main.routes_for_host(["pixelicon"], full=True)
        default, example = route["ways"]
        self.assertTrue(default["default"])
        self.assertEqual(default["set"], {"engine": "pixelize"})
        self.assertEqual(example["set"]["engine"], route["brief"]["engine"])
        self.assertNotIn("job", route)
        self.assertEqual(full["job"]["steps"][0]["engine"], route["brief"]["engine"])
        self.assertTrue(example["example"])
        self.assertEqual(route["download_bytes"], example["download_bytes"])

    def test_pictures_walk_mends_routes_rights_backends_and_hints(self):
        import job_timing
        # Tile redraw uses comfy/klein and retries up to 4 times; CPU tile stays cpu.
        self.assertEqual(steer.backend({"kind": "tile", "input": "$a", "redraw": True}), "comfy/klein")
        self.assertEqual(steer.backend({"kind": "tile", "input": "$a"}), "cpu")
        self.assertEqual(job_timing.own_tries({"kind": "tile", "input": "$a", "redraw": True}), 4)
        # Neural cutout and segment declare cuda group unless device=cpu; cutout(pixelmatte) checks RAM.
        self.assertEqual(steer.backend({"kind": "cutout", "input": "$a", "engine": "feynobg"}), "cuda")
        self.assertEqual(steer.backend({"kind": "cutout", "input": "$a", "engine": "feynobg", "device": "cpu"}), "cpu")
        self.assertEqual(steer.backend({"kind": "segment", "input": "$a", "parts": {"x": "cat"}}), "cuda")
        self.assertEqual(steer.backend({"kind": "segment", "input": "$a", "parts": {"x": "cat"}, "device": "cpu"}), "cpu")
        tracked = {"kind": "segment", "input": "$a", "track": True, "parts": {"x": {"box": [0, 0, 64, 64]}}}
        self.assertEqual(steer.backend(tracked), "cpu")
        self.assertEqual(job_fit.declarations(tracked, "cpu")[1], 0)
        self.assertIn("pixelmatte needs", job_fit.pixelmatte_need({"kind": "cutout", "engine": "pixelmatte"}, {"ram_mib": 32000, "ram_available_mib": 4000}))
        # Unknown rights stay unknown (never promoted to yes); pixelize time drops drawing time.
        with mock.patch.object(main, "diagnostic_hardware", return_value=machine(16384)), \
                mock.patch.object(main, "card_load", return_value=None):
            pix = main.routes_for_host(["pixelicon"])
            kp = main.routes_for_host(["keypoints"])
            cut = main.routes_for_host(["cutout"])
        by_eng = {w["set"]["engine"]: w for w in pix["ways"]}
        self.assertTrue(by_eng["nyx"]["commercial"].startswith("unknown"))
        self.assertEqual(ways.table("pixelicon")[0]["time"]["cpu"], "0.2 s")
        rights = {w["set"]["engine"]: w["commercial"] for w in kp["ways"]}
        self.assertTrue(rights["dwpose"].startswith("unknown") and rights["auto"].startswith("unknown"), rights)
        # ben2 (glass) and lucida (busy backdrops) are surfaced in default route cutout.
        cut_engines = {w["set"]["engine"] for w in cut["ways"]}
        self.assertTrue({"ben2", "lucida"} <= cut_engines)
        # vfx3d says Blender step, not CPU step.
        row, = job_fit.rows([{"id": "v", "kind": "vfx3d", "effect": "smoke"}], machine(0), (), steer.backend)
        self.assertEqual(row["reason"], "Blender step")
        # chain_2d_character bad override lists valid step IDs; singular reference on image suggests references.
        with self.assertRaisesRegex(ValueError, "sheet"):
            steer.expand({"goal": "chain_2d_character", "overrides": {"nope": {}}})
        with self.assertRaisesRegex(ValueError, "references"):
            main.validate({"steps": [{"id": "a", "kind": "image", "prompt": "x", "engine": "klein", "reference": "a.png", "seed": 1}]}, slots={})

    def test_dialoguebank_example_can_take_either_offered_engine(self):
        for engine in ("kokoro", "qwen"):
            step = {**steer.example("dialoguebank"), "engine": engine}
            main.validate({"steps": [step]}, slots={})

    def test_refset_default_follows_the_style_in_the_example(self):
        import refset
        step = steer.example("refset")
        ask = judge(8192)
        answer = ways.rows("refset", [step], ask, full=True)[0][0]
        self.assertEqual(answer["set"]["engine"], refset.load_style(step["style"])["engine"])
        self.assertEqual(answer["doctor"][0]["vram_mib"], ask(step)[0]["vram_mib"])

    def test_every_short_chain_keeps_the_missing_kinds_list(self):
        goals = held.offered(sorted(steer.chain_recipes.RECIPES))
        with (mock.patch.object(main, "diagnostic_hardware", return_value=machine(0)),
              mock.patch.object(main, "card_load", return_value=None),
              mock.patch.object(main, "comfy_cache", return_value=None)):
            routes = main.routes_for_host(goals)["routes"]
        for goal in goals:
            with self.subTest(goal=goal):
                self.assertEqual(routes[goal]["missing_kinds"], [])

    def test_chain_uses_the_same_mend_engine_as_validation(self):
        with mock.patch.object(main, "diagnostic_hardware", return_value=machine(0)), \
                mock.patch.object(main, "card_load", return_value=None), mock.patch.object(main, "comfy_cache", return_value=None):
            route = main.routes_for_host(["chain_repair"])
        steps = main.validate(route["brief"], slots={})["steps"]
        self.assertEqual(steps[0]["method"], "mend")
        self.assertEqual(route["other_choices"][0]["default"]["overrides"]["picture"]["method"], "mend")
        self.assertEqual(route["download_bytes"], ways.whole(steps, judge(0))["download_bytes"])

    def test_repair_without_an_engine_uses_paint(self):
        step = steer.example("repair")
        self.assertEqual(ways.chosen(step)["set"], {"engine": "sdxl"})
        self.assertEqual(ways.rows("repair", [step], judge(0))[0][0]["set"], {"engine": "sdxl"})

    def test_route_uses_the_same_local_peak_as_the_plan(self):
        import installation
        import step_measure

        steps = installation.defaults(["music"])
        key, = step_measure.identities(steps, steer.backend, main.runtime_home)
        history = {key: [(False, 1, 10, 10, 1, 3500, None)]}
        with mock.patch.object(step_measure, "history", return_value=history), \
                mock.patch.object(main, "diagnostic_hardware", return_value=machine(8192)):
            plan = main.plan({"steps": steps})
            route = ways.rows("music", steps, judge(8192), full=True)[0][0]
        row = plan["runnability"][0]
        self.assertEqual(row["memory_source"], "local measured peak plus margin")
        self.assertEqual(route["doctor"][0]["vram_mib"], row["vram_mib"])

    def test_a_time_is_measured_on_this_machine_or_said_to_be_missing(self):
        import step_measure
        step, way = steer.example("character"), {"time": {"16": "42 s"}}
        self.enterContext(mock.patch.object(step_measure, "typical", return_value=None))
        text = ways.cost(step, {"vram_mib": 4000}, way, home=main.runtime_home)
        self.assertRegex(text, "; time not measured here$")
        self.assertIn("42 s", ways.reference_times(step, way).values())
        seen = {"warm": 3.21, "first": 40, "runs": 5, "alike": False}
        with mock.patch.object(step_measure, "typical", return_value=seen):
            text = ways.cost(step, {"vram_mib": 4000}, way, home=main.runtime_home)
        self.assertRegex(text, r"; 3\.2 s on this card, 40 s with loading \(5 runs with other settings\)$")

    def test_typical_takes_the_runs_with_these_settings_first(self):
        import sqlite3
        import tempfile
        from pathlib import Path

        import gpu_cards
        import step_measure
        step = steer.example("character")
        (kind, model, config, size), = step_measure.identities([step], steer.backend, main.runtime_home)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(gpu_cards, "folder", lambda _: Path(folder)):
            self.assertIsNone(step_measure.typical(folder, step, steer.backend))
            with sqlite3.connect(Path(folder) / "broker.sqlite3") as db:
                db.execute("CREATE TABLE step_observations (scope,kind,model,config,input_class,warm,seconds,peak,fault)")
                db.executemany("INSERT INTO step_observations VALUES (?,?,?,?,?,?,?,NULL,?)",
                               [("a", kind, model, "other", size, 1, 90, None), ("b", kind, model, "other", size, 0, 100, None),
                                ("c", kind, "else", config, size, 1, 1, None), ("d", kind, model, config, size, 1, 5, "stopped")])
            db.close()
            with mock.patch.object(step_measure, "identities", return_value=[(kind, model, config, size)]):
                self.assertEqual(step_measure.typical(folder, step, steer.backend),
                                 {"warm": 90, "first": 100, "runs": 2, "alike": False})
                with sqlite3.connect(Path(folder) / "broker.sqlite3") as db:
                    db.execute("INSERT INTO step_observations VALUES ('e',?,?,?,?,1,4,NULL,NULL)", (kind, model, config, size))
                db.close()
                self.assertEqual(step_measure.typical(folder, step, steer.backend), {"warm": 4, "runs": 1, "alike": True})

    def test_a_time_of_the_processor_elsewhere_is_told_only_where_the_step_runs_there(self):
        step, way = steer.example("videodepth"), ways.table("videodepth")[0]
        processor = way["time"]["cpu"]
        self.enterContext(mock.patch.object(videodepth, "hidden", return_value=False))
        for room, told in ((24000, False), (100, True)):
            with self.subTest(room=room), mock.patch.object(videodepth, "card_room", return_value=room):
                text = ways.cost(step, {"vram_mib": videodepth.vram_mib(step)}, way)
                self.assertIn("not measured here", text)
                self.assertEqual(processor in text, told)

    def test_only_blocks_that_can_say_where_they_run_have_times_of_both_places(self):
        for path in ways.FOLDER.glob("*.json"):
            for way in ways._file(path.stem):
                if "cpu" in way.get("time", {}) and len(way["time"]) > 1:
                    self.assertTrue(registry.hook(path.stem, "place"), path.stem)

    def test_cost_quotes_this_cards_estimate_alongside_other_measurements(self):
        ask = judge(8192)
        answer = ways.rows("sfx", [steer.example("sfx")], ask, full=True)[0][0]
        self.assertIn(ways.size(answer["doctor"][0]["vram_mib"]) + " GPU memory", answer["cost"])


class Doctor(unittest.TestCase):
    def test_doctor_only_probes_consumed_endpoints_with_terms(self):
        import art_config as cfg
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            config = cfg.load(folder, env={})
            config.values.update({"roles.vision": "eye", "endpoints.eye.type": "openai",
                                  "endpoints.eye.model": "model", "endpoints.eye.url": "https://example.invalid",
                                  "endpoints.eye.location": "third-party", "roles.judge": "bad-name",
                                  "endpoints.comfy.url": "https://drawing.invalid",
                                  "endpoints.comfy.location": "third-party"})
            config.origin.update(dict.fromkeys(config.values, "test"))
            sound = [{"id": "s", "kind": "wavcheck", "input": "source.wav"}]
            draw = [{"id": "d", "kind": "character", "seed": 42, "prompt": "a knight"}]
            with (mock.patch.object(cfg, "load", return_value=config),
                  mock.patch.object(main, "diagnostic_hardware", return_value=machine(16384)),
                  mock.patch.object(main, "api") as api, mock.patch.object(cfg, "probe") as probe,
                  mock.patch.object(main, "missing_packages", return_value=[])):
                info = main.doctor(False, sound)
                self.assertNotIn("config_problems", info)
                self.assertNotIn("configuration problems (see config_problems)", info.get("not_ok", []))
                self.assertIn("terms_unrecorded", str(main.doctor(False, draw)["config_problems"]))
                facts = main.doctor(False)
                self.assertIn("terms_unrecorded", str(facts["config_problems"]))
                self.assertNotIn("configuration problems (see config_problems)", facts.get("not_ok", []))
                probe.assert_not_called()
                api.assert_not_called()

    def test_without_a_card_the_verdict_is_clear(self):
        self.assertEqual(("never", "no GPU detected"), (lambda r: (r["verdict"], r["reason"]))(verdict("mesh", 0)))
        self.assertEqual("never", verdict("music", 0, engine="stable_audio")["verdict"])
        row = verdict("cutout", 0, engine="birefnet")
        self.assertEqual("here", row["verdict"])
        self.assertIn("device=cpu", row["reason"])

    def test_cpu_workers_do_not_need_a_card_or_suggest_cpu_again(self):
        for kind, engine in (("segment", "sam3"), ("cutout", "lucida"), ("cutout", "birefnet")):
            for size in (0, 4096):
                with self.subTest(kind=kind, size=size):
                    row = verdict(kind, size, engine=engine, device="cpu")
                    self.assertEqual(row["vram_mib"], 0)
                    self.assertNotEqual(row["verdict"], "never")
                    self.assertNotIn("GPU", row["reason"])

    def test_small_card_is_not_sent_to_another_oversized_segment_engine(self):
        import os
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            row = verdict("segment", 4096, engine="grounded_sam2")
        self.assertNotIn("engine=sam3", row["reason"])
        self.assertIn("device=cpu", row["reason"])

    def test_textblock_charges_only_a_gpu_reader_for_card_memory(self):
        for engine, need in (("qwen3_vl", 9600), ("florence2", 3200)):
            for options in ({}, {"device": "cpu"}):
                with self.subTest(engine=engine, options=options):
                    row = verdict("textblock", 8192, engine=engine, **options)
                    self.assertEqual(row["vram_mib"], 0)
                    self.assertNotEqual(row["verdict"], "never")
            self.assertEqual(verdict("textblock", 8192, engine=engine, device="cuda")["vram_mib"], need)

    def test_no_card_uses_the_same_cpu_path_as_local_workers(self):
        import os
        for kind, options in (("light_split", {"engine": "marigold"}), ("partsplit", {}), ("segment", {}),
                              ("layerorder", {}), ("layerfind", {}), ("layeredge", {}), ("relight", {}),
                              ("layershadow", {"ground": "rebuild"}), ("cutout", {"engine": "lucida"}),
                              ("voicefill", {"device": "cpu"}), ("textmotion", {"device": "cpu"})):
            step = {**steer.example(kind), **options}
            with self.subTest(kind=kind), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
                row, = job_fit.rows([step], machine(0), (), steer.backend)
                self.assertEqual((row["verdict"], row["vram_mib"]), ("now", 0))
                ways.require_card([step], machine(0), ())
        for kind, fields in (("relight", {"engine": "redraw"}), ("segment", {"device": "cuda"}), ("meshdetail", {})):
            step = {**steer.example(kind), **fields}
            with self.subTest(kind=kind):
                row, = job_fit.rows([step], machine(0), (), steer.backend)
                self.assertIn("no GPU detected", row["reason"])

    def test_hidden_cards_do_not_require_a_gpu_choice_for_marigold(self):
        import os
        import installation
        step = {**steer.example("light_split"), "engine": "marigold"}
        host = machine(8192)
        host["devices"].append(dict(host["devices"][0], id="cuda:1"))
        host["device_resolution"] = host_info.resolve_device(host["devices"])
        ready = SimpleNamespace(problems=[], model_needs=[], models=model_registry.Registry(), fix=lambda: None,
                                req=steer.dependencies([step], main.locks()), report=lambda: {},
                                storage_error=lambda storage: None, download=0)
        with (mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}),
              mock.patch.object(main, "diagnostic_hardware", return_value=host),
              mock.patch.object(installation, "Plan", return_value=ready),
              mock.patch.object(main.art_config, "problems", return_value=[])):
            report = main.doctor(False, [step])
        self.assertTrue(report["ok"], (report.get("not_ok"), report.get("fix_cmd")))
        self.assertNotIn("device_error", report)
        self.assertEqual(report["runnability"][0]["vram_mib"], 0)

    def test_sixty_second_score_uses_the_resolved_engine_memory(self):
        steps = main.validate({"goal": "score", "prompt": "Quiet instrumentation",
                               "bpm": 80, "bars": 20})["steps"]
        self.assertEqual(steps[0]["seconds"], 60)
        for card, expected in ((8192, "here"), (16384, "now")):
            with self.subTest(card=card):
                host = ways.idle_host(machine(card))
                row = job_fit.rows(steps, host, [], steer.backend)[0]
                self.assertEqual(row["vram_mib"], 10040)
                self.assertEqual(row["verdict"], expected)
                self.assertIn("peak measured", row["memory_source"])
        short = job_fit.rows([{**steps[0], "seconds": 24}], ways.idle_host(machine(8192)), [], steer.backend)[0]
        self.assertEqual(short["vram_mib"], 7256)

    def test_the_fast_music_engine_uses_the_memory_on_record(self):
        import acestep
        row = verdict("music", 16303, engine="acestep")
        self.assertEqual(acestep.ENGINE_CHOICES["acestep"]["vram_mib"], row["vram_mib"])
        self.assertNotIn("unavailable", row["reason"])

    def test_a_worker_of_its_own_cannot_offload(self):
        row = verdict("cutout", 8192, engine="lucida")
        self.assertEqual("never", row["verdict"])
        self.assertIn("12500", row["reason"])

    def test_a_reason_names_the_field_to_set(self):
        self.assertEqual("offload=cpu_vae", job_fit.setting({"method": "cpu_vae", "vram_mib": 1}))
        self.assertEqual("engine=sam3", job_fit.setting({"engine": "sam3", "vram_mib": 1}))

    def test_a_busy_card_does_not_change_the_verdict(self):
        self.assertEqual("now" if verdict("cutout", 16303).get("missing") is None else "here", verdict("cutout", 16303)["verdict"])

    def test_sound_ways_resolve_qwen_gpu_need_and_moss_capability(self):
        self.assertEqual(6144, verdict("voice", 16303, engine="qwen", voice="Ryan")["vram_mib"])
        self.assertEqual(0, verdict("voice", 16303, engine="qwen", voice="Ryan", device="cpu")["vram_mib"])
        lines = {"speakers": {}, "lines": [{"id": "a", "speaker": "s", "text": "Hello."}]}
        for kind, fields in (("voice", {"voice": "Ryan"}), ("dialoguebank", lines)):
            alone = verdict(kind, 0, engine="qwen", **fields)      # without a card, auto takes the processor
            self.assertEqual(0, alone["vram_mib"], kind)
            self.assertNotIn("GPU", alone["reason"], kind)
        small = verdict("voice", 4096, engine="qwen", voice="Ryan")
        self.assertEqual("here", small["verdict"])
        self.assertIn("set device=cpu", small["reason"])
        moss_8gb = verdict("sfx", 8192, engine="moss")
        self.assertEqual("never", moss_8gb["verdict"])
        self.assertIn("12000", moss_8gb["reason"])
        sfx_rows, _ = ways.rows("sfx", [steer.example("sfx")], judge(16303))
        moss_way = next(r for r in sfx_rows if r.get("set") == {"engine": "moss"})
        self.assertIn("11.7 GiB GPU memory", moss_way["cost"])
        # The pinned MOSS package and weights are Apache-2.0 / MIT.
        self.assertEqual("yes", moss_way["commercial"])
        self.assertEqual(7600, verdict("music", 8192, engine="acestep")["vram_mib"])

    def test_same_licence_label_does_not_approve_another_model(self):
        def item(path, use):
            return SimpleNamespace(row={"path": path}, info={"license": "custom", "commercial_use": use})
        inventory = SimpleNamespace(required=[item("unknown.bin", "unknown"), item("reviewed.bin", "yes")])
        result = ways.commercial([inventory], [{"kind": "image"}])
        self.assertIn("unknown.bin", result)
        self.assertTrue(result.startswith("unknown"))

    def test_reviewed_output_terms_can_limit_permissible_weight_use(self):
        item = SimpleNamespace(row={"path": "models/part.bin"},
                               info={"license": "Apache-2.0", "commercial_use": "yes",
                                     "commercial_outputs": "unknown"})
        inventory = SimpleNamespace(required=[item], models=SimpleNamespace(term=lambda row: {"license": "Apache-2.0"}))
        self.assertEqual(ways.commercial([inventory], [{"kind": "image"}]),
                         "unknown: part.bin, licence Apache-2.0")

    def test_plugin_licence_is_limited_to_its_pinned_files(self):
        item = SimpleNamespace(row={"path": "unknown.bin"}, info={"license": "NVIDIA Open Model License",
                                                                  "commercial_use": "unknown"})
        result = ways.commercial([SimpleNamespace(required=[item])], [steer.example("textmotion")])
        self.assertIn("unknown.bin", result)

    def test_split_engines_report_their_own_pins(self):
        with mock.patch.object(main, "diagnostic_hardware", return_value=machine(0)), \
                mock.patch.object(main, "card_load", return_value=None):
            for kind, engine in (("music", "acestep_xl"), ("video", "vace")):
                step = dict(steer.example(kind), engine=engine)
                steps = [step]
                if kind == "video":
                    step["input"] = "@drawing"
                    steps.insert(0, dict(steer.example("image"), id="drawing"))
                plan = main.plan({"steps": steps})
                self.assertFalse({"wan", "acestep"} & plan.get("engine_licenses", {}).keys())
                self.assertIn(engine, {entry["engine"] for entry in plan["step_licenses"][step["id"]].values()})

    def test_route_and_plan_share_textmotion_and_mesh_licence_facts(self):
        tm_rows, _ = ways.rows("textmotion", [steer.example("textmotion")], judge(16303))
        self.assertEqual(tm_rows[0]["commercial"], "yes, say 'Built with Meta Llama 3'")
        tm_route = main.routes_for_host(["textmotion"])
        self.assertEqual(tm_route["commercial"], "yes, say 'Built with Meta Llama 3'")
        mesh_plan = main.plan({"goal": "model", "prompt": "An ergonomic desk chair", "seed": 17, **KLEIN})
        self.assertIn("mesh", mesh_plan["engine_licenses"])
        self.assertEqual(mesh_plan["engine_licenses"]["mesh"]["commercial_use"], "conditional")
        self.assertIn("military", mesh_plan["engine_licenses"]["mesh"]["notice"])

    def test_a_computer_with_a_card_or_a_remote_server_keeps_its_advice(self):
        import comfy_server
        step = {"kind": "cutout", "id": "cut", "engine": "birefnet"}
        inventory = mock.Mock(problems=["x"], fixes=lambda: ["./art install cutout"])
        for reason, kept in (("needs 9000 MiB of GPU memory, the card has 8192", True), ("no GPU detected", False)):
            judge = mock.Mock(return_value=({"verdict": ways.UNFIT, "reason": reason}, inventory), word=lambda *_: ways.UNFIT, home=None)
            with mock.patch.object(ways, "message", side_effect=lambda step, why, install, *_: str(install)):
                self.assertEqual(ways.warnings([step], judge), ["./art install cutout" if kept else "None"])
        row = [{"reason": "no GPU detected", "verdict": "never"}]
        for local in (True, False):
            with mock.patch("job_fit.rows", return_value=row), mock.patch.object(comfy_server, "LOCAL", local), \
                    self.assertRaises(ways.CannotRun) as stopped:
                ways.require_card([step], {"devices": []}, ())
            self.assertEqual("no NVIDIA GPU" in str(stopped.exception), local)

    def test_no_gpu_doctor_and_run_never_advise_comfy_or_weights_and_name_cpu_tools(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            doc = main.chosen({"goal": "image", "prompt": "A ceramic cup", "seed": 17, **KLEIN}, brief=True)
            steps = main.validate(doc, slots={})["steps"]
            host = machine(0)
            with (mock.patch.object(main, "runtime_home", home),
                  mock.patch.object(main, "OUT", home / "output/artpipe"),
                  mock.patch.object(main, "diagnostic_hardware", return_value=host),
                  mock.patch.object(main, "api", side_effect=OSError("offline")),
                  mock.patch.object(main.art_config, "problems", return_value=[])):
                report = main.compact_doctor(main.doctor(False, steps))
                self.assertFalse(report["ok"])
                self.assertNotIn("setup_fix_cmd", report)
                self.assertNotIn("start_cmd", report)
                self.assertEqual(report.get("fix_cmd"), "./art route")
                blob = json.dumps(report)
                self.assertNotIn("./art setup --tools --stage comfy", blob)
                self.assertNotIn("./art install image", blob)
                self.assertTrue(any("no NVIDIA GPU" in line and "fx" in line and "voice" in line
                                    for line in report["not_ok"]), report["not_ok"])
                with self.assertRaises(ways.CannotRun) as caught:
                    main.run(doc)
                err = str(caught.exception)
                self.assertIn("no GPU detected", err)
                self.assertIn("fx", err)
                self.assertIn("voice", err)
                self.assertNotIn("./art setup --tools --stage comfy", err)
                self.assertNotIn("./art install", err)
                self.assertEqual(getattr(caught.exception, "fix_cmd", None), "./art route")


if __name__ == "__main__":
    unittest.main()
