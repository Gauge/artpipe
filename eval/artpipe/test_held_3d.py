"""Capability groups, release copy and the optional 3D visibility setting."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/dev")]
from PIL import Image
import art_config
import block_jobs
import chain_recipes
import areas
import held
import installation
import main
import model_registry
import registry
import samples_inputs
import six_run
import six_steps as six
import steer
import ways


class AreasAnd3DTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=main.runtime_home)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        inputs_temp = tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp")
        self.addCleanup(inputs_temp.cleanup)
        self.inputs_dir = Path(inputs_temp.name)
        env = mock.patch.dict(os.environ, {"ARTPIPE_SETUP_FILE": str(self.folder / "setup.json")})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("ARTPIPE_THREE_D", None)      # the test runner sets it
        self.set({})

    def set(self, settings):
        (self.folder / "setup.json").write_text(json.dumps({"schema": art_config.SCHEMA, "answers": {}, "settings": settings}))

    def cli(self, *args):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(out):
            main.cli()
        return json.loads(out.getvalue())

    def refused(self, *args):
        answer = self.cli(*args)
        self.assertFalse(answer["ok"], args)
        self.assertEqual((answer["error"], answer["code"]), (held.SAID, "not_in_release"), args)

    def test_hidden_workbench_requests_cannot_route_or_plan_by_alias(self):
        self.set({"three_d": False})
        for request in ("split this 3D model into named parts", "fill a hole in this mesh"):
            menu = self.cli("route", request)
            self.assertEqual(menu["action"], "choose_first_step")
            self.assertNotIn(". separate3d ", menu["menu"])
            self.assertNotIn(". complete3d ", menu["menu"])
            self.assertNotIn(". mesh ", menu["menu"])
            self.refused("plan", json.dumps({"goal": request}))

    def test_every_kind_goal_and_chain_is_classified_once(self):
        self.assertEqual(areas.problems(main.ROUTE, steer.FLOWS, chain_recipes.RECIPES), {})
        # Adding an unclassified kind must fail the check.
        bad = areas.problems([*main.ROUTE, "unclassified_new_kind"], steer.FLOWS, chain_recipes.RECIPES)
        self.assertIn("area kind unclassified_new_kind", bad)
        self.assertLessEqual({"layerise", "image"}, areas.KIND_GROUPS["2d"])
        self.assertLessEqual({"pixel", "material"}, areas.GOAL_GROUPS["2d"])
        self.assertIn("chain_2d_character", areas.CHAIN_GROUPS["2d"])
        self.assertIn("uisound", areas.KIND_GROUPS["sound"])
        self.assertIn("guidedvideo", areas.KIND_GROUPS["video"])
        self.assertIn("qacheck", areas.KIND_GROUPS["shared"])
        # Held 3D sets match the 3D area.
        self.assertEqual(held.KINDS, areas.THREE_D)
        self.assertEqual(held.GOALS, areas.THREE_D_GOALS)
        self.assertEqual(held.CHAINS, areas.THREE_D_CHAINS)
        models = model_registry.Registry(main.locks())
        self.assertLessEqual(held.MODELS, models.groups.keys() | set(main.profiles._profile_names()))
        self.assertIn(held.SHARED, {row["path"] for row in models.rows})
        self.assertLessEqual(held.STAGES, json.loads((ROOT / "setup.lock.json").read_text())["stage_space_mib"].keys())

    def test_3d_is_offered_by_default(self):
        self.assertTrue(held.on())
        self.assertEqual(held.names(), frozenset())
        route, listed = self.cli("route", "--full"), self.cli("list")
        self.assertLessEqual({"3d models", "3d motion", "3d scenes"}, route["blocks"].keys())
        self.assertLessEqual(held.CHAINS, set(route["workflows"].split()))
        self.assertLessEqual(held.KINDS, {kind for kinds in listed["kinds"].values() for kind in kinds})
        self.assertIn("workflows/artpipe/space-mesh.json", listed["examples"])      # short, also where the home lies elsewhere
        self.assertLessEqual(held.KINDS, self.cli("describe", "--all")["step_fields"].keys())
        self.assertEqual(six.made(), six.STEPS)
        self.assertIn("chain_3d_character", json.dumps(self.cli("setup")["start"]))

    def test_guides_manifests_and_cli_have_no_release_label(self):
        label = "experi" "mental"
        publisher = f"The text model is the small 4 bit version, which its publisher calls {label}. Fine wording may get lost."

        def check(text, source):
            match = re.search(rf".{{0,35}}{label}.{{0,35}}", text, re.I)
            self.assertIsNone(match, f"{source}: {match.group() if match else ''}")

        for kind in sorted(main.ROUTE):
            guide = steer.guide(kind)
            path, _, anchor = guide.partition("#")
            text = (ROOT / path).read_text(encoding="utf-8")
            if anchor:
                heading = rf"^#+ {anchor.replace('-', ' ')}$"
                self.assertRegex(text, re.compile(heading, re.I | re.M), guide)
        for path in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"),
                     *registry.BASE.glob("*/README.md"), *registry.BASE.glob("*/manifest.json")]:
            text = path.read_text(encoding="utf-8")
            if path in {registry.BASE / "textmotion" / name for name in ("README.md", "manifest.json")}:
                text = text.replace(publisher, "", 1)
            with self.subTest(path=path.relative_to(ROOT)):
                check(text, path)

        for args in (("list",), ("route",), ("route", "outpaint", "--full"), ("route", "edit"), ("describe",), ("setup",)):
            answer = self.cli(*args)
            self.assertTrue(answer["ok"], answer)
            check(json.dumps(answer), args)
        for name in ("mesh", "rig", "video", "guidedvideo", "music", "sfx", "voice", "wavcheck",
                     "model", "dialogue", "foley", "chain_3d_character", "chain_video", "chain_moving_picture",
                     "chain_repair", "layers", "layerise", "livesplash", "pixel", "material", "detail",
                     "identity", "chain_2d_character", "image", "edit", "cutout", "particles", "litsprite",
                     "qacheck", "sprite", "fx", "backdrop", "chain_picture"):
            with self.subTest(route=name):
                answer = steer.route(name, main.KINDS, main.ROUTE)
                self.assertTrue(answer["ok"], answer)
                check(json.dumps(answer), name)
        for kind in ("mesh", "voice", "video", "depth", "layerise", "identity", "image", "cutout",
                     "particles", "qacheck", "chain_moving_picture", "chain_2d_character"):
            for flags in ((), ("--full",)):
                with self.subTest(describe=kind, flags=flags):
                    answer = self.cli("describe", kind, *flags)
                    self.assertTrue(answer["ok"], answer)
                    if priors := answer.pop("community_priors", None):
                        # Preserve the publishers' names when reporting Civitai measurements.
                        quoted_names = (
                            f"ArtiVisionXL ({label.title()}) — ArtiVisionXL_mixV1",
                            f"not HL's styles - [WAI/NoobAI] - [{label} garbage] (Style 002 - NAIXL)",
                            f"not HL's styles - [WAI/NoobAI] - [{label} garbage] (Style 001 - WAI)",
                        )
                        text = json.dumps(priors, ensure_ascii=False)
                        for title in quoted_names:
                            text = text.replace(title, "", 1)
                        check(text, f"{kind} community priors")
                    check(json.dumps(answer), kind)
        self.assertIn("effects", self.cli("route", "fx", "--full")["vfx3d"])
        self.assertEqual(
            self.cli("describe", "chain_2d_character")["goals"]["chain_2d_character"]["steps"].count("cutoutrig"), 2)
        for brief in ({"goal": "fx", "seed": 17}, steer.example_brief("pixel"), {"steps": [
                {"id": "s1", "kind": "uisound", "seed": 1},
                {"id": "s2", "kind": "uisound", "seed": 2},
        ]}, {"steps": [
                {"id": "fx", "kind": "particles", "effect": "burst", "seed": 1},
                {"id": "boom", "kind": "uisound", "seed": 2},
        ]}):
            with self.subTest(plan=brief):
                answer = self.cli("plan", json.dumps(brief), "--brief")
                self.assertTrue(answer["ok"], answer)
                check(json.dumps(answer), brief)

    def test_setup_and_2d_install_do_not_pull_unrequested_weights(self):
        # Bare setup only returns questions and never downloads.
        with mock.patch.object(installation, "install", side_effect=AssertionError("unexpected download")):
            status = self.cli("setup")
            self.assertTrue(status["ok"])
        # 2D install dry-run pulls no 3D, sound or video weights.
        exp_groups = held.MODELS | {"video", "vace", "vace14", "a14b", "rife", "acestep", "acestep_base", "acestep_xl",
                                    "stable_audio", "music", "sfx", "moss", "voice", "kokoro", "qwen_tts", "audioqa"}
        for kind in ("cutout", "upscale", "particles"):
            dry = self.cli("install", "--dry-run", kind)
            self.assertTrue(dry["ok"], kind)
            groups = {row.get("group") for row in dry.get("models", ())}
            self.assertFalse(groups & exp_groups, (kind, groups))

    def test_setting_hides_3d_and_old_stored_values_carry_over(self):
        # Default is on (True).
        self.assertTrue(held.on())
        # Stored false hides 3D; stored true keeps it on.
        self.set({"three_d": False})
        self.assertFalse(held.on())
        self.set({"three_d": True})
        self.assertTrue(held.on())
        # CLI config --set flips it.
        art_config.store(["three_d=false"])
        self.assertFalse(held.on())
        art_config.store(["three_d=true"])
        self.assertTrue(held.on())
        # Env overrides stored value.
        with mock.patch.dict(os.environ, {"ARTPIPE_THREE_D": "0"}):
            self.assertFalse(held.on())
        self.set({"three_d": False})
        with mock.patch.dict(os.environ, {"ARTPIPE_THREE_D": "1"}):
            self.assertTrue(held.on())
        # Config exposes three_d with default True.
        self.set({})
        cfg_full = self.cli("config", "--full", "--offline")
        self.assertTrue(cfg_full["settings"]["three_d"]["value"])

    def test_when_three_d_is_false_3d_is_refused_and_hidden(self):
        self.set({"three_d": False})
        nothing = AssertionError("a hidden 3D step got this far")
        with mock.patch.object(installation, "Plan", side_effect=nothing), mock.patch.object(installation, "install", side_effect=nothing), \
             mock.patch.object(main, "Run", side_effect=nothing), mock.patch.object(main, "Broker", side_effect=nothing):
            for kind in sorted(held.KINDS):
                job = json.dumps({"steps": [{"id": "a", "kind": "image", "prompt": "a jug"}, {"id": "b", "kind": kind, "input": "@a"}]})
                for args in (("plan", job), ("run", job), ("doctor", "--job", job), ("install", "--job", job), ("setup", "--job", job),
                             ("install", kind), ("setup", kind), ("models", "--plan", kind), ("describe", kind), ("make", kind, "{}")):
                    with self.subTest(args=args):
                        self.refused(*args)
            for name in sorted(held.NAMES):
                with self.subTest(name=name):
                    self.refused("route", name)
                    self.refused("run", json.dumps({"goal": name, "seed": 3}))
                    self.refused("plan", json.dumps({"assets": [{"goal": "image", "prompt": "a jug"}, {"goal": name}]}))
            for group in sorted(held.MODELS):
                with self.subTest(group=group):
                    self.refused("install", "--component", group)
                    self.refused("models", group)
            for stage in sorted(held.STAGES):
                self.refused("setup", "--tools", "--stage", stage)
            self.refused("motions", "fetch", "walk")

        # Shared 2D checks file and manifold stage stay offered even when 3D is hidden.
        row = next(r for r in model_registry.Registry(main.locks()).rows if r["path"] == held.SHARED)
        ident = next(k for k, r in model_registry.Registry(main.locks()).by_id.items() if r["path"] == held.SHARED)
        self.assertNotEqual(self.cli("install", "--dry-run", "--component", ident).get("code"), "not_in_release")

        route = self.cli("route", "--full")
        self.assertFalse([area for area in route["blocks"] if "3d" in area])
        listed = self.cli("list")
        self.assertFalse({kind for kinds in listed["kinds"].values() for kind in kinds} & held.NAMES)
        for path in listed["examples"]:
            self.assertFalse(held.NAMES & set(held.named(json.loads((ROOT / path).read_text()))), path)
        self.assertFalse(self.cli("describe", "--all")["step_fields"].keys() & held.NAMES)
        self.assertFalse(self.cli("describe")["examples"].keys() & held.NAMES)
        models = self.cli("models")
        self.assertFalse(held.MODELS & {*models["base"], *models["profiles"], *models["groups"], *models["licenses"]})
        self.assertNotIn("3D", json.dumps(self.cli("setup")["start"]))

    def test_manifold_stage_is_offered_for_2d_contours_when_3d_is_hidden(self):
        import setup_runtime
        from capabilities.fracture import plan as fracture_plan

        self.set({"three_d": False})
        self.assertNotIn("manifold", held.STAGES)
        icon = self.inputs_dir / "icon.png"
        Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(icon)
        missing_so = self.folder / "packages/manifold3d-3.2.1/manifold3d.cpython-312-x86_64-linux-gnu.so"
        with mock.patch.object(fracture_plan, "runtime_path", return_value=missing_so), \
             mock.patch.object(setup_runtime, "command", side_effect=lambda stages, *a, **kw: {"ok": True, "stages": list(stages)}) as run_setup:
            direct = self.cli("setup", "--tools", "--stage", "manifold")
            self.assertTrue(direct["ok"], direct)
            self.assertEqual(direct["stages"], ["manifold"])
            for kind, extra in (("trace", {}), ("vectorise", {"mode": "silhouette"})):
                job = json.dumps({"steps": [{"id": "a", "kind": kind, "input": str(icon), "contours": {"offset_px": 1}, **extra}]})
                with self.subTest(kind=kind):
                    doc = self.cli("doctor", "--job", job)
                    self.assertEqual(doc["runnability"][0]["verdict"], "here", doc)
                    self.assertIn("--stage manifold", doc.get("setup_fix_cmd", ""))
                    dry = self.cli("install", "--dry-run", "--job", job)
                    self.assertTrue(dry["ok"], dry)
                    self.assertIn("--stage manifold", dry.get("setup_fix_cmd", ""))
                    ran = self.cli("setup", "--tools", "--job", job)
                    self.assertTrue(ran["ok"], ran)
                    self.assertIn("manifold", ran["stages"])
            self.assertEqual(run_setup.call_count, 3)

    def test_listed_input_types_hide_3d_kinds_only_when_three_d_is_false(self):
        self.assertIn("dirsprite", self.cli("describe", "tpjson")["step_fields"]["tpjson"]["types"]["input"])
        self.assertIn("dirsprite", self.cli("describe", "animexport")["step_fields"]["animexport"]["types"]["input"])
        self.set({"three_d": False})
        all_fields = self.cli("describe", "--all")["step_fields"]
        for kind, info in sorted(all_fields.items()):
            for field, label in (info.get("types") or {}).items():
                if isinstance(label, str):
                    tokens = {t.rstrip("[]") for t in label.split("=")[0].split("|")}
                    self.assertFalse(tokens & held.KINDS, f"describe {kind}.{field}={label}")
        self.assertEqual(self.cli("describe", "animexport")["step_fields"]["animexport"]["types"]["input"], "atlas|flipbook")

    def test_describe_reads_config_once_per_description(self):
        orig = art_config.load
        for args in (("describe", "--all"), ("describe", "--full"), ("describe", "tpjson")):
            with self.subTest(args=args):
                with mock.patch.object(art_config, "load", wraps=orig) as loads:
                    answer = self.cli(*args)
                self.assertTrue(answer["ok"])
                self.assertEqual(loads.call_count, 3)
        for full in (False, True):
            with self.subTest(direct_detail_full=full):
                with mock.patch.object(art_config, "load", wraps=orig) as loads:
                    registry.detail(registry.PLUGINS["animmeta"], full=full)
                self.assertEqual(loads.call_count, 1)

    def test_greybody_runs_inside_character_and_stops_character_at_3_base_when_3d_hidden(self):
        self.set({"three_d": False})
        self.assertEqual(six.made(), six.STEPS[:3])
        job = json.loads((ROOT / "workflows/artpipe/six/2-layers.json").read_text())
        self.assertIn("greybody", {step["kind"] for step in job["steps"]})
        held.refuse(held.named(job))
        answer = self.cli("route", "greybody")
        self.assertFalse(answer["ok"])
        self.assertEqual(answer["error"], held.INNER["greybody"])
        root = self.folder / "someone"
        root.mkdir()
        six.write(root / "character.json", dict(schema="artpipe.character/1", id="T", words="A grown baker.", style="flat", age=40, trunk="own", seed=7))
        with mock.patch.object(six, "check", lambda root, step: {"step": step, "verdict": "pass", "reason": "seen"}), \
             mock.patch.object(six_run, "code_root", self.folder), \
             mock.patch.object(six_run, "art", side_effect=AssertionError("a run was started")):
            done = six_run.go(root)
        self.assertEqual(done["passed"], ["1-sheet", "2-layers", "3-base"])
        self.assertTrue(done["ok"])
        self.assertIn(f"The character ends here: {held.SAID}.", done["say"])
        for args in (("--again", "4-model"), ("--take", "5-rig", "better knees"), ("--review", "6-objects", "pass", "me", "fine"),
                     ("--again", "4-model", "--keep-body"), ("--finish-shapes",)):
            self.refused("character", str(root), *args)

    def test_flat_examples_and_shadowproxy_work_with_3d_hidden(self):
        self.set({"three_d": False})
        listed = self.cli("list")["examples"]
        for kind in ("animexport", "dircheck", "damage", "inkpaint"):
            path = f"workflows/artpipe/{kind}.json"
            self.assertIn(path, listed)
            plan = self.cli("plan", path)
            self.assertTrue(plan["ok"], plan)
        self.assertEqual(self.cli("route", "--full")["blocks"]["game sprites"]["shadowproxy"], "flat shadow under a cut-out")
        self.assertIn("workflows/artpipe/flat-shadow.json", listed)
        for kind in ("compose", "layers"):
            recipe = json.loads((ROOT / f"eval/artpipe/samples/{kind}.json").read_text())
            steps = samples_inputs.expand(recipe["steps"], samples_inputs.Brief(kind), kind, recipe["inputs"])
            text = json.dumps({"seed": 5, "steps": steps})
            for name, spec in recipe["inputs"].items():
                file = self.inputs_dir / f"{name}.png"
                picture = Image.new("RGBA", tuple(spec["size"]), (0, 0, 0, 0) if spec.get("background") == "none" else "#c9b79a")
                picture.paste("#334455", (40, 40, spec["size"][0] - 40, spec["size"][1] - 10))
                picture.save(file)
                text = text.replace(f'"${name}"', json.dumps(str(file)))
            plan = self.cli("plan", text)
            self.assertTrue(plan["ok"], plan)

    def test_release_notes_describe_each_area(self):
        notes = (ROOT / "docs/artpipe/RELEASE-1.0.md").read_text(encoding="utf-8")
        for heading in ("2D pictures, sprites and UI", "Sound", "Video", "3D"):
            self.assertIn(f"## {heading}\n", notes)
        for page in ("README.md", "docs/artpipe/README.md", "docs/artpipe/DECISIONS.md", "docs/dev/HELD-3D.md"):
            text = (ROOT / page).read_text(encoding="utf-8")
            self.assertNotIn("3D is not part of 1.0", text, page)

    def test_the_offline_check_opens_hidden_3d(self):
        self.set({"three_d": False})
        with held.opened():
            self.assertTrue(held.on())
        self.assertFalse(held.on())

    def test_new_user_guidance_offers_3d_and_documents_wav2arkit_install(self):
        start = self.cli("setup")["start"]
        char_label = next(k for k, v in start.items() if "chain_3d_character" in v)
        self.assertEqual(char_label, "original 3D character from words")

        explained = self.cli("config", "--explain", "three_d")
        self.assertNotIn("docs/dev/", explained["help"])
        self.assertIn("RELEASE-1.0.md", explained["help"])

        self.set({"three_d": False})
        refused = self.cli("route", "clothbake")
        self.assertFalse(refused["ok"])
        self.assertEqual(refused.get("fix_cmd"), "./art config --set three_d=true")

        for name in ("mesh", "finish3d"):
            refused_way = self.cli("route", name, "--way", "two")
            self.assertFalse(refused_way["ok"])
            self.assertEqual((refused_way["error"], refused_way["code"]), (held.SAID, "not_in_release"))
            self.assertEqual(refused_way.get("fix_cmd"), "./art config --set three_d=true")
            self.assertEqual(refused_way.get("next"), "./art config --set three_d=true")

        readme = (ROOT / "tools/artpipe/capabilities/faceanim/README.md").read_text(encoding="utf-8")
        self.assertIn("./art setup --tools --stage cli", readme)
        self.assertIn("./art install --component wav2arkit", readme)


if __name__ == "__main__":
    unittest.main()
