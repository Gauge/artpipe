"""Agent CLI contract. Tiny synthetic runs, no models or renderers."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import held
import main
import runs
from picture_choice import KLEIN  # noqa: E402
import steer


class AgentUXTests(unittest.TestCase):
    def cli(self, *args, exit_code=0, limit=None):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(out):
            self.assertEqual(main.cli(), exit_code, out.getvalue()[:300])
        if limit:
            self.assertLessEqual(len(out.getvalue().encode()), limit)
        return json.loads(out.getvalue())

    def catalogue(self, *request, limit, full=False):
        from workbench_jobs import GUIDES

        flags = ("--full",) if full else ()
        result = self.cli("route", *request, *flags, exit_code=int(bool(request)))
        old_entries = {**result,
                       "blocks": {area: {kind: description for kind, description in entries.items() if kind not in GUIDES}
                                  for area, entries in result["blocks"].items()},
                       "tools": {group: " ".join(kind for kind in kinds.split() if kind not in GUIDES)
                                 for group, kinds in result["tools"].items()}}
        old_size = len(json.dumps(old_entries, ensure_ascii=False, separators=(",", ":")).encode())
        total = len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode())
        self.assertLessEqual(old_size + 1, limit)
        self.assertLessEqual(total - old_size, 512)
        return result

    def test_parked_kinds_report_migration_before_binding(self):
        self.assertFalse(steer.PARKED.intersection(main.ROUTE))
        for kind in steer.PARKED:
            for doc in ({"goal": kind}, {"kind": kind}, {"steps": [
                    {"id": "source", "kind": "cutout", "input": "missing.png"},
                    {"id": "old", "kind": kind}]}):
                with self.subTest(kind=kind, doc=doc):
                    error = self.cli("plan", json.dumps(doc), exit_code=1)["error"]
                    self.assertEqual(error, f"{kind} is not part of this release. ./art route lists what can be made")

    def test_suggestions(self):
        for phrase, best in [
            ("nine-slice", "uikit"), ("UI", "uikit"), ("9 patch panel", "uikit"),
            ("looping particle flipbook", "fx"), ("PARALAX", "parallax"), ("glb-check", "glbcheck"),
            ("dialogeu", "dialogue"), ("sprite sheet", "spritesheet"), ("normal map", "normalmap"),
            ("a locked palette", "pixelize"), ("Kokoro WAV with subtitles", "dialogue"),
            ("parallax\n$(echo invalid)", "parallax"),
        ]:
            if best in held.names():
                continue
            with self.subTest(phrase=phrase):
                err = self.cli("plan", json.dumps({"goal": phrase}), exit_code=1)
                self.assertEqual(err["code"], "unknown_goal")
                self.assertEqual(err["fix_cmd"], "./art route " + best)
                for key, names in [("goals", steer.FLOWS), ("kinds", main.ROUTE)]:
                    self.assertTrue(set(err["valid"][key]) <= set(names))
                    self.assertIn(len(err["valid"][key]), [1, 2])
                self.assertEqual(self.cli("route", best)["goal"], best)
        for typo, goal in (("PARALAX", "parallax"), ("glb-check", "glbcheck"), ("dialogeu", "dialogue")):
            if goal in held.names():
                continue
            err = steer.unknown_goal(typo)
            self.assertEqual(err.code, "unknown_goal")
            self.assertEqual(err.fix_cmd, f"./art route {goal}")
            self.assertTrue(err.valid)
            self.assertEqual(self.cli("route", typo)["action"], "choose_first_step")
        for goal in ("", None, [], "!" * 9999):
            err = self.cli("plan", json.dumps({"goal": goal}), exit_code=1, limit=600)
            self.assertEqual(err["fix_cmd"], "./art route")
        bare = self.cli("plan", '{"kind":"particles"}', exit_code=1)
        self.assertEqual(bare["code"], "missing_steps")
        self.assertTrue(self.cli(*shlex.split(bare["fix_cmd"])[1:])["ok"])

    def test_route_repairs_a_misspelled_goal_before_a_malformed_way(self):
        reply = self.cli("route", "vidoe", "--way", "two", exit_code=1, limit=600)
        self.assertEqual((reply["code"], reply["field"]), ("unknown_goal", "goal"))
        self.assertEqual(reply["next"], "./art route video")
        self.assertEqual(reply["fix_cmd"], reply["next"])
        self.assertTrue({"brief", "job", "ways"}.isdisjoint(reply))

    def test_unknown_route_links_to_the_full_catalogue(self):
        catalogue = self.catalogue(limit=5791, full=True)
        for request in ("a poster of an animated SVG in a gallery", "something wholly unknown"):
            for flags in ((), ("--full",)):
                reply = self.cli("route", request, *flags, limit=2600)
                self.assertEqual(reply["action"], "choose_first_step")
                self.assertNotIn("goal", reply)
                self.assertNotIn("blocks", reply)
                self.assertEqual(self.cli(*shlex.split(reply["more"])[1:]), catalogue)

    def test_route_linked_requests_use_the_chaining_guide(self):
        examples = {
            "Cut out the sunflower and paste it onto another photograph": ["cutout", "compose"],
            "Remove the background, then render a little icon": ["cutout", "pixelicon"],
            "Mend this tear and make a bigger version": ["repair", "upscale"],
            "Repaint the orange jug, then isolate it": ["repaint", "cutout"],
            "Draw a paper lantern and animate it": ["image", "video"],
            "Record a spoken line, then lay it over the footage": ["voice", "videoexport"],
            "Join the two videos and upscale the result": ["videocut", "videoupscale"],
            "Refinish the model and render views all around it": ["retexture", "dirsprite"],
            "Split my drawing into layers and make a living picture in the browser": ["layerise", "livesplash"],
            "Draw a wooden toy, cut it out, and paste it onto a meadow background": ["image", "cutout", "compose"],
        }
        guide = steer.multi_route.examples()
        self.assertTrue(guide)
        for kinds, job in guide.items():
            if held.names().intersection(kinds):
                continue
            with self.subTest(guide_example=kinds):
                for producer, consumer in zip(job["steps"], job["steps"][1:]):
                    self.assertIn("@" + producer["id"], json.dumps(consumer))
                self.assertEqual(tuple(step["kind"] for step in main.validate(job, slots={})["steps"]), kinds)
        for request, pair in examples.items():
            if held.names().intersection(pair):
                continue
            with self.subTest(request=request):
                wanted = guide.get(tuple(pair))
                if wanted is None:
                    reply = steer.route(request, main.KINDS, main.ROUTE)
                    self.assertNotIn(steer.multi_route.GUIDE, reply.get("guides", []))
                    continue
                reply = self.cli("route", request, "--full")
                self.assertEqual(reply["action"], "choose_first_step")
                self.assertEqual(reply["goals"], pair)
                self.assertEqual(reply["guides"], [steer.multi_route.GUIDE])
                self.assertEqual(reply["example"], wanted)
                self.assertNotIn("blocks", reply)

    def test_route_linked_requests_leave_single_or_ambiguous_requests_alone(self):
        for request in ("Draw a page about animating a map and turning a model",
                        "Draw a dog, then see what you think",
                        "a picture of a sound engineer cutting a film"):
            with self.subTest(request=request):
                reply = self.cli("route", request)
                self.assertEqual(reply["action"], "choose_first_step")
                self.assertNotIn("brief", reply)
                self.assertNotIn("goals", reply)
        for request in ("Draw a lantern, animate it, and then repair a stain and upscale it",
                        "living picture", "Remove the cyclist from the video"):
            mixed = self.cli("route", request, "--full")
            self.assertEqual(mixed["action"], "choose_first_step")
            self.assertNotIn("example", mixed)

    def test_unknown_field_points_to_the_steps_schema(self):
        result = self.cli("plan", '{"goal":"image","prompt":"A cup","widht":512}', exit_code=1)
        self.assertIn("widht", result["error"])
        self.assertEqual(result["fix_cmd"], "./art describe image")
        self.assertTrue(self.cli(*shlex.split(result["fix_cmd"])[1:])["ok"])

    def test_saved_job_has_normal_permissions_even_without_hard_links(self):
        import errno
        import os
        import stat

        job = json.dumps({"steps": [{"id": "a", "kind": "airnoise", "sound": "wind", "seconds": 6, "seed": 1}]})
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main, "OUT", Path(folder) / "output/artpipe"):
            ordinary = Path(folder) / "ordinary"
            ordinary.write_text("test")
            for name, denied in (("ordinary_save_413", False), ("share_save_413", True)):
                with self.subTest(name=name), mock.patch.object(os, "link", wraps=os.link,
                        side_effect=PermissionError(errno.EPERM, "unsupported") if denied else None):
                    path = Path(folder) / self.cli("plan", job, "--save", name)["job"]
                    self.assertEqual(json.loads(path.read_text()), json.loads(job))
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), stat.S_IMODE(ordinary.stat().st_mode))

    def test_failed_save_leaves_the_name_free_and_a_concurrent_winner_intact(self):
        job = json.dumps({"steps": [{"id": "a", "kind": "airnoise", "sound": "wind", "seconds": 6, "seed": 1}]})
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main, "OUT", Path(folder) / "output/artpipe"):
            target = Path(folder) / main.JOB_DIRECTORY / "save_race_413.json"
            def full(doc, stream, **kwargs):
                stream.write("{")
                raise OSError(28, "No space left on device")

            with mock.patch.object(json, "dump", full):
                self.assertRegex(self.cli("plan", job, "--save", target.stem, exit_code=1)["error"], "No space.*bytes")
            self.assertFalse(target.exists())
            dump = json.dump

            def race(doc, stream, **kwargs):
                target.write_text("winner")
                dump(doc, stream, **kwargs)

            with mock.patch.object(json, "dump", race):
                late = self.cli("plan", job, "--save", target.stem)
            self.assertEqual(target.read_text(), "winner")
            self.assertEqual((late["saved_as"], late["next"]), ("save_race_413-2", "./art doctor --job save_race_413-2"))
            self.assertEqual(json.loads((Path(folder) / late["job"]).read_text()), json.loads(job))

    def test_storage_cap_refusal_leaves_saved_names_alone(self):
        import installation

        job = {"steps": [{"id": "a", "kind": "airnoise", "sound": "wind", "seconds": 6, "seed": 1}]}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main, "OUT", Path(folder) / "output/artpipe"):
            path = Path(folder) / main.JOB_DIRECTORY / "capped.json"
            with mock.patch.object(installation.Plan, "storage_error",
                                   return_value={"cap_set_by": "user", "detail": "Over the user storage cap"}):
                result = main.plan(job, brief=True, save="capped")
                self.assertFalse(result["ok"])
                self.assertFalse(path.exists())
                self.assertFalse(result["saved"])
                self.assertNotIn("job", result)
                path.parent.mkdir(parents=True)
                path.write_text("existing job")
                result = main.plan(job, brief=True, save="capped")
                self.assertFalse(result["saved"])
                self.assertEqual(path.read_text(), "existing job")

    def test_save_still_works_when_a_job_needs_installed_models(self):
        job = {"goal": "image", "prompt": "A cup", "finish": False, **KLEIN}
        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(
                main, OUT=Path(folder) / "output/artpipe", runtime_home=Path(folder)):
            result = main.plan(job, brief=True, save="need_models")
            self.assertTrue(result["ok"], result)
            self.assertTrue(result["saved"])
            self.assertEqual(result["next"], "./art doctor --job need_models")
            self.assertTrue((Path(folder) / result["job"]).is_file())
            self.assertTrue(any(row["verdict"] == "here" for row in result["runnability"]))

    def test_missing_saved_job_explains_how_to_create_it(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.object(main, "local", lambda name: Path(home) / name):
            result = self.cli("doctor", "--job", "docwalk-missing-job", exit_code=1)
        self.assertIn("docwalk-missing-job", result["error"])
        self.assertEqual(result["next"], "./art plan - --save docwalk-missing-job")

    def test_catalog_bundle_ids_and_files(self):
        for goal in held.offered([*steer.FLOWS, *main.ROUTE]):
            with self.subTest(goal=goal):
                route = steer.route(goal, main.KINDS, main.ROUTE)
                doc = route.get("job") or steer.expand(route["brief"])
                for step in doc["steps"]:
                    kind = step["kind"]
                    if kind in main.registry.PLUGINS:
                        declared = [leaf for leaf, row in main.registry.outputs(step).items() if row["deliver"]]
                        self.assertCountEqual(route["bundle"].get(step["id"], []), declared)
                        eligible = bool(declared)
                    else:
                        eligible = kind not in runs.NO_DELIVERY
                    self.assertEqual(step["id"] in route["bundle"], eligible)
                    if not eligible or kind in main.registry.PLUGINS:
                        continue
                    leaves = route["bundle"][step["id"]]
                    self.assertTrue(leaves)
                    if kind == "diorama":
                        self.assertIn("preview.webp", leaves)
                    else:
                        self.assertFalse(set(leaves) & {"preview.png", "preview.webp", "repeat-check.png"})
        for goal, leaves in [
            ("parallax", ["scene.glb", "scene.json"]), ("glbcheck", []),
            ("voice", ["voice.wav", "audio.json", "cues.json"]), ("sfx", ["sfx.wav", "audio.json"]),
            ("pixelize", ["pixel.png", "pixelize.json"]), ("meshprep", ["prop.glb"]),
            ("tile", ["albedo.png"]), ("vid2sheet", ["frames.json", "frames/*.png"]),
            ("subtitles", ["subtitles.vtt"]), ("cutout", ["pass-01.png", "25d.json"]),
        ]:
            if goal in held.names():
                continue
            with self.subTest(goal=goal):
                self.assertCountEqual(self.cli("route", goal, "--full")["bundle"].get("asset", []), leaves)
        job = {"goal": "fx", "id": "spark", "variants": 2}
        brief = main.plan(job, brief=True)
        self.assertEqual(brief["bundle"], main.plan(job)["bundle"])
        for name in ("spark_01", "spark_02"):
            self.assertEqual(brief["bundle"][name + "_flipbook"], ["flipbook.json", "atlas.png"])
        self.assertEqual(main.plan({"goal": "dialogue", "text": "Hello.", "subtitles": {"format": "srt"}})
                         ["bundle"]["asset_subtitles"], ["subtitles.srt"])

    def test_dynamic_and_optional_delivery(self):
        for kind, options, included, omitted in [
            ("video", {}, "frames/*.png", "preview.webp"),
            ("interpolate", {}, "frames.json", "video.mp4"),
            ("diorama", {"mode": "projection"}, "layers/*.png", "depth.png"),
            ("dirsprite", {"passes": ["color", "normal"]}, "normal.png", "preview.webp"),
            ("voxstack", {"export_vox": True}, "model.vox", "preview.png"),
            ("tile3d", {}, "tileset.glb", "preview.webp"),
            ("shadowproxy", {"lit_card": False}, "proxy.glb", "card.glb"),
            ("litsprite", {"input": "frames.json"}, "normal/*.png", "sprite.tres"),
            ("animexport", {}, "animexport.json", "animation.gd"),
        ]:
            with self.subTest(kind=kind):
                leaves = runs.bundle_files([{"kind": kind, "id": "art", **options}])["art"]
                self.assertIn(included, leaves)
                self.assertNotIn(omitted, leaves)
        packed = runs.bundle_files([{"kind": "atlaspack", "id": "packed"},
                                    {"kind": "flipbook", "id": "timeline", "input": "@packed/atlas.json"}])
        for leaves in packed.values():
            self.assertIn("atlas*.png", leaves)

    @contextlib.contextmanager
    def manifest(self, state="ok", warning=""):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as base:
            root = Path(base)
            out = root / "output/artpipe"
            folder = out / "take"
            (folder / "scene").mkdir(parents=True)
            glb = folder / "scene/scene.glb"
            glb.write_bytes(b"glb")
            meta = folder / "scene/scene.json"
            meta.write_text("{}")
            steps = [{"kind": "parallax", "id": "scene", "seed": 3},
                     {"kind": "glbcheck", "id": "report", "seed": 3}]
            data = {"id": "take", "manifest": "output/artpipe/take/manifest.json", "state": state,
                    "job": {"steps": steps}, "steps": [
                        {"id": "scene", "state": "ok", "files": {"scene.json": runs.sha(meta)},
                         "checks": [{"ok": True}, {"ok": True, "skipped": True}],
                         "result": {"path": "output/artpipe/take/scene/scene.glb", "sha256": runs.sha(glb),
                                    "warnings": [warning] if warning else []}},
                        {"id": "report", "state": state, "graphs": [{"prompt_id": "p1"}],
                         "checks": [{"ok": state != "failed"}],
                         "result": {"path": "output/artpipe/take/report/check.json"}}]}
            if state == "failed":
                data["error"] = "check failed " + warning
            (folder / "manifest.json").write_text(json.dumps(data))
            with mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", out):
                yield data

    def test_status_commands_quote_paths_and_avoid_a_taken_retry_name(self):
        with self.manifest("interrupted") as state:
            record = runs.Run(main.ROOT, "take", main.ROOT)
            record.manifest = "output/artpipe/Bär's take/manifest.json"
            record.current["graphs"] = []
            jobs = main.ROOT / main.JOB_DIRECTORY
            jobs.mkdir(parents=True)
            (jobs / "retry1.json").write_text("keep")
            with mock.patch.object(main, "Run", return_value=record):
                result = self.cli("status", "take", exit_code=1)
            command = shlex.split(result["next"])
            self.assertEqual(command[:-1], ["./art", "recover", record.manifest, "--save"])
            self.assertNotEqual(command[-1], "retry1")
            self.assertEqual(shlex.split(result["after_recover"]), ["./art", "run", command[-1]])
            self.assertEqual(shlex.split(main.status_command(record.manifest)),
                             ["./art", "status", "Bär's take", "--wait"])

    def test_status_reserves_the_next_command_before_details(self):
        with self.manifest("failed", warning="failed " * 600):
            with mock.patch.object(main.comfy_triage, "status_probe", return_value=({"cause": "fixture"}, {})):
                failure = self.cli("status", "take", "--max-bytes", "256", exit_code=1, limit=256)
            self.assertEqual(shlex.split(failure["next"])[:2], ["./art", "recover"])
            self.assertTrue(failure["truncated"])
        with self.manifest():
            done = self.cli("status", "take", "--max-bytes", "256", limit=256)
            self.assertEqual(done["next"], "./art status take --outputs")

    def test_status_names_a_new_plan_when_recovery_source_changed(self):
        with self.manifest("failed") as data:
            source = main.ROOT / "source.glb"
            source.write_bytes(b"original")
            data["job"]["steps"][1]["input"] = source.name
            data["sources"] = {source.name: runs.source_digest(source)}
            data["steps"][1]["graphs"] = []
            (main.ROOT / data["manifest"]).write_text(json.dumps(data))

            original = self.cli("status", "take", exit_code=1)
            self.assertIn("./art recover", original["next"])
            source.write_bytes(b"replacement")

            for flags in ((), ("--wait", "0", "--full")):
                status = self.cli("status", "take", *flags, exit_code=1)
                self.assertEqual(status["next"], "./art plan - --save retry1")
                self.assertIn(source.name, status["recovery_blocked"])
                self.assertNotIn("after_recover", status)
            error = self.cli("recover", "take", exit_code=1)
            self.assertIn("Use ./art plan", error["error"])

    def test_status_cap_full_manifest_and_exit(self):
        for state in ("ok", "failed", "running"):
            with (self.subTest(state=state), self.manifest(state),
                  mock.patch.object(main.comfy_server, "prompt_state", return_value=("unknown", None)),
                  mock.patch.object(main.comfy_server, "tail", return_value=[]),
                  mock.patch.object(main, "Run", return_value=runs.Run(main.ROOT, "take", main.ROOT)) as run):
                data = run.return_value.state
                for text in ("", 'quoted "note"\n', "🎞水\n\t" * 500):
                    data["steps"][0]["result"]["warnings"] = [text] if text else []
                    if state == "failed":
                        data["error"] = "check failed " + text
                    code = int(state == "failed")
                    short = self.cli("status", "take", exit_code=code, limit=runs.STATUS_BYTES)
                    self.assertEqual(short["state"], state)
                    self.assertEqual(short["bundle"], ["scene"])
                    self.assertIn("scene", short["results"])
                    self.assertEqual(short["checks"]["failed"], code)
                    self.assertEqual(short["checks"]["skipped"], 1)
                    self.assertNotIn("job", short)
                    if state == "failed":
                        self.assertTrue(short["error"].startswith("check failed"))
                        self.assertEqual(short["prompts"], ["p1"])
                        if not text:
                            self.assertEqual(shlex.split(short["next"]), [
                                "./art", "recover", data["manifest"], "--save", "retry1"])
                            self.assertEqual(short["after_recover"], "./art run retry1")
                            self.assertIn("fix", short["before_recover"])
                    if len(text) > runs.STATUS_BYTES // 2:
                        self.assertTrue(short["truncated"])
                        self.assertEqual(short["warning_steps"], 1)
                    for limit in (256, 401, 1024):
                        result = self.cli("status", "take", "--max-bytes", str(limit), exit_code=code, limit=limit)
                        self.assertEqual(result["ok"], not code)
                        self.assertEqual(result["state"], state)
                    expected = dict(data, ok=not code)
                    if state == "running":
                        expected["next"] = "./art status take --wait"
                    elif state == "failed":
                        expected["next"] = "./art status take"
                    else:
                        expected["next"] = "./art status take --outputs"
                    self.assertEqual(self.cli("status", "take", "--full", exit_code=code), expected)

    def test_explicit_default_status_byte_limit_includes_the_picture(self):
        picture = {"saw": "ñ" * 1100}
        with self.manifest(), mock.patch.object(main.flow, "of_run", return_value=picture):
            self.assertEqual(self.cli("status", "take")["picture"], picture)
            limited = self.cli("status", "take", "--max-bytes", "2048", limit=2048)
            self.assertEqual(limited["state"], "ok")
            self.assertNotIn("picture", limited)
            waited = self.cli("status", "take", "--wait", "0", "--max-bytes", "2048", limit=2048)
            self.assertEqual(waited, limited)

    def test_explicit_default_status_byte_limit_includes_layer_progress(self):
        stands = {"progress": "ñ" * 1100}
        with self.manifest():
            record = runs.Run(main.ROOT, "take", main.ROOT)
            record.steps[0]["kind"] = "layerise"
            with (mock.patch.object(main, "Run", return_value=record),
                  mock.patch.object(main.flow, "of_run", return_value=None),
                  mock.patch.object(main.layer_stops, "of_run", return_value=stands)):
                self.assertNotIn("stands", self.cli("status", "take", "--max-bytes", "2048", limit=2048))
                self.assertEqual(self.cli("status", "take")["stands"], stands)

    def test_bundle_explains_how_to_export_outside_the_home(self):
        with self.manifest() as data:
            for option in ("--out", "--dest"):
                error = self.cli("bundle", "take", "scene", option, "/external", exit_code=1)
                self.assertIn("output/review", error["error"])
                self.assertIn("copy", error["error"].lower())
            error = self.cli("bundle", "take", "scene", "/external", exit_code=1)
            self.assertIn("output/review", error["error"])
            self.assertEqual(error["fix_cmd"], "./art bundle " + data["manifest"] + " scene")

    def test_bundle_correction_stages_only_deliverables_with_full_warnings(self):
        with self.manifest(warning="warning" * 550) as data:
            preview = runs.bundle_files(data["job"]["steps"])
            self.assertEqual(preview, {"scene": ["scene.glb", "scene.json"]})
            for selection in [["scene", "report"], ["report"], ["scene", "scene"]]:
                err = self.cli("bundle", "take", *selection, exit_code=1)
                self.assertEqual(err["valid"], ["scene"])
                self.assertEqual(err["fix_cmd"], "./art bundle " + data["manifest"] + " scene")
            staged = self.cli(*shlex.split(err["fix_cmd"])[1:])
            review = json.loads((main.ROOT / staged["review"]).read_text())
            self.assertCountEqual(review["assets"][0]["files"], preview["scene"])
            self.assertEqual(review["warnings"]["scene"], data["steps"][0]["result"]["warnings"])


if __name__ == "__main__":
    unittest.main()
