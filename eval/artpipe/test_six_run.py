"""The one command goes through a character with made-up runs: start, wait, collect, failure, three tries, page."""
import json
import time
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import six_run
import six_steps as six
from test_six_steps import CAMERA, LAYERS, glb, picture

DRAWN_WELL = six_run.drawn_well
ART = six_run.art


class PortableLockTests(unittest.TestCase):
    def test_windows_locks_the_folder_and_its_character_id_until_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            folder = home / "fixture"
            other = home / "other"
            for path in (folder, other):
                path.mkdir()
                (path / "character.json").write_text('{"id":"one"}', encoding="utf-8")
            with (mock.patch.object(six_run, "code_root", home), mock.patch.object(six_run, "_is_windows", return_value=True, create=True),
                  mock.patch.dict(sys.modules, {"fcntl": None})):
                # Exercise cooperative file locks through the same seam Wine uses, without importing POSIX fcntl here.
                from contextlib import contextmanager
                import render_lock

                held = set()

                @contextmanager
                def lock(path, **_):
                    if path in held:
                        raise BlockingIOError("busy fixture")
                    held.add(path)
                    try:
                        yield
                    finally:
                        held.remove(path)

                with (mock.patch.object(render_lock, "file_lock", lock), six_run.alone(folder) as acquired):
                    self.assertTrue(acquired)
                    with six_run.alone(folder) as again:
                        self.assertFalse(again)
                    with six_run.alone(other) as same_id:
                        self.assertFalse(same_id)
                self.assertFalse(held)


class SixRun(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.root = self.home / "someone"
        self.root.mkdir()
        six.write(self.root / "character.json", dict(schema="artpipe.character/1", id="T <1>", words="A grown baker.", style="flat", age=40, trunk="own", seed=7, layers=LAYERS))
        (self.home / six_run.RECIPES).mkdir(parents=True)
        self.state, self.jobs, self.steps = "running", [], []
        for name, value in (("code_root", self.home), ("runtime_home", self.home), ("art", self.art), ("drawn_well", lambda *a: "")):
            patch = mock.patch.object(six_run, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.write("1-sheet", [{"id": "draw", "kind": "image", "prompt": "{words} {style}", "seed": "{seed}"}], [{"from": "@draw/all", "to": "."}])

    def write(self, step, steps, deliver):
        six.write(self.home / six_run.RECIPES / f"{step}.json", {"steps": steps, "deliver": deliver})

    def art(self, *args, text=None, card=True):
        if args[0] == "plan":
            self.jobs.append(json.loads(text)["steps"])
            six.write(self.home / "job.json", {})
            return {"ok": True}
        run = self.home / f"output/artpipe/r{len(self.jobs)}"
        if args[0] == "run":
            made = run / "draw/all"
            for a in six.ANGLES:
                picture(made / f"view_{a}.png")
                picture(made / f"cut_{a}.png", alpha=True)
            picture(made / "sheet.png")
            six.write(made / "camera.json", CAMERA)
            return {"ok": True, "manifest": f"output/artpipe/{run.name}/manifest.json"}
        six.write(run / "manifest.json", {"id": run.name, "state": self.state, "steps": [{"graphs": [{"seconds": 2, "device": "cuda:0 Card : x", "peak_vram_mib": 5000}]}, *self.steps]})
        return {"state": self.state, "ok": self.state == "ok"}

    def test_start_wait_collect_look_and_go_on(self):
        self.assertIn("has started", six_run.go(self.root)["say"])
        self.assertEqual(self.jobs[0][0]["prompt"], "A grown baker. flat")
        self.assertEqual(self.jobs[0][0]["seed"], 7)
        self.assertIn("still being made", six_run.go(self.root)["say"])
        self.state = "ok"
        answer = six_run.go(self.root)
        self.assertIn("nobody has looked", answer["say"])
        self.assertIn("--review 1-sheet pass", answer["next"])
        six.review(self.root, "1-sheet", "pass", "test", "good")
        answer = six_run.go(self.root)
        self.assertEqual(answer["passed"], ["1-sheet"])
        self.assertIn("2-layers.json is missing", answer["say"])
        page = (self.root / "page.html").read_text()
        self.assertIn(f"T &lt;1&gt; in {'six' if six_run.held.on() else 'three'} steps", page)
        self.assertIn("_page/1-sheet__view_000.jpg", page)
        self.assertIn("<td>5 GiB</td>", page)

    def test_a_run_that_was_killed_starts_again(self):
        """Its manifest says running for ever, only its status knows that nobody works on it."""
        six_run.go(self.root)
        with mock.patch.object(six_run, "look", return_value={"state": "interrupted", "error": "Owning runner exited before completion"}):
            six.write(self.home / "output/artpipe/r1/manifest.json", {"id": "r1", "state": "running", "steps": []})
            answer = six_run.go(self.root)
        self.assertIn("Owning runner exited", answer["say"])
        self.assertEqual(len(self.jobs), 2)

    def test_what_somebody_accepted_is_never_made_again_by_itself(self):
        """A check that did not know a new field once began to replace a model that had been looked at."""
        six_run.go(self.root)
        self.state = "ok"
        six_run.go(self.root)
        six.review(self.root, "1-sheet", "pass", "Kim", "good")
        with mock.patch.dict(six.CHECKS, {"1-sheet": mock.Mock(side_effect=six.Fault("the outline misses"))}):
            answer = six_run.go(self.root)
        self.assertIn("Kim looked at 1-sheet and let it pass, but it does not hold any more: the outline misses. It is not made again by itself.", answer["say"])
        self.assertIn("--again 1-sheet", answer["after_that"])
        self.assertEqual(len(self.jobs), 1)
        six_run.again(self.root, "1-sheet")
        self.assertIn("1-sheet has started", six_run.go(self.root)["say"])
        self.assertEqual(len(self.jobs), 2)
        self.assertEqual(six.read(self.root / "1-sheet/_review-before.json")["by"], "Kim")

    def test_a_repair_is_taken_over_only_when_no_run_uses_the_files(self):
        self.state = "ok"
        six_run.go(self.root)
        picture(self.root / "1-sheet/_new/view_000.png", wide=190)
        with self.assertRaisesRegex(ValueError, "1-sheet is being made from the present files"):
            six_run.take(self.root, "1-sheet", "a spot")
        six_run.go(self.root)
        six.review(self.root, "1-sheet", "pass", "Kim", "good")
        self.assertIn('--take 1-sheet "WHAT', six_run.go(self.root)["later"])
        args = mock.Mock(folder=str(self.root), take=["1-sheet", "a spot"], review=["1-sheet", "pass", "Kim", "spot gone"], again=None, keep_body=False, wait=0, no_shapes=True, rows=False, fix=None)
        answer = six_run.command(args)
        self.assertIn("the old version is in 1-sheet/_old-1", answer["say"])
        self.assertEqual(answer["passed"], ["1-sheet"])
        self.assertNotIn("_new", answer.get("later", ""))

    def test_a_step_without_a_seed_is_not_tried_twice(self):
        """Six minutes of the processor went into the same model with the same fault."""
        self.write("1-sheet", [{"id": "draw", "kind": "image"}], [{"from": "@draw/all", "to": "."}])
        self.state = "ok"
        six_run.go(self.root)
        with mock.patch.dict(six.CHECKS, {"1-sheet": mock.Mock(side_effect=six.Fault("the outline misses"))}):
            for _ in range(2):
                self.assertIn("the outline misses. 1-sheet takes no new seed", six_run.go(self.root)["say"])
            self.assertEqual(len(self.jobs), 1)
            six_run.again(self.root, "1-sheet")
            self.assertIn("has started", six_run.go(self.root)["say"])

    def test_two_folders_with_one_id_do_not_mix(self):
        six_run.go(self.root)
        twin = self.home / "twin"
        twin.mkdir()
        shutil.copyfile(self.root / "character.json", twin / "character.json")
        answer = six_run.go(twin)
        self.assertFalse(answer["ok"])
        self.assertIn("has the same id", answer["say"])
        self.assertEqual(len(self.jobs), 1)
        six.write(twin / "character.json", {**six.read(twin / "character.json"), "id": "other"})
        self.assertIn("has started", six_run.go(twin)["say"])

    def test_a_run_that_stands_still_is_named(self):
        six_run.go(self.root)
        self.assertNotIn("stands still", six_run.go(self.root)["say"])
        with mock.patch.object(six_run.time, "time", lambda now=time.time() + 1800: now):
            self.assertIn("no new file for 29 minutes", six_run.go(self.root)["say"].replace("for 30", "for 29"))

    def test_a_layer_recipe_repeats_and_reads_the_copied_sheet(self):
        self.test_start_wait_collect_look_and_go_on()
        self.write("2-layers", [{"id": "off-{layer}", "kind": "edit", "each": "layers", "input": "{root}/1-sheet/view_000.png", "prompt": "without the {name}", "seed": "{seed}"}], [])
        self.state = "running"
        self.assertIn("2-layers has started", six_run.go(self.root)["say"])
        self.assertEqual([(s["id"], s["prompt"], s["seed"]) for s in self.jobs[-1]], [("off-coat", "without the long coat", 7), ("off-hair", "without the hair", 8)])
        self.assertTrue((self.home / self.jobs[-1][0]["input"]).is_file())

    def test_lists_inside_a_step_repeat_per_layer(self):
        given = [{"shapes": [{"each": "layers", "value": "@shape-{layer}"}, "@last"], "rows": [{"each": "layers", "id": "{layer}", "on": "{under}"}]}]
        self.assertEqual(list(six_run.rows(given, {"seed": 1}, LAYERS)), [
            {"shapes": ["@shape-coat", "@shape-hair", "@last"], "rows": [{"id": "coat", "on": ["hair"]}, {"id": "hair", "on": ["base"]}]}])

    def test_again_makes_a_step_anew_that_nobody_has_looked_at(self):
        self.state = "ok"
        six_run.go(self.root)
        self.assertIn("nobody has looked", six_run.go(self.root)["say"])
        six_run.again(self.root, "1-sheet")
        self.assertIn("1-sheet has started", six_run.go(self.root)["say"])

    def test_only_again_forgets_the_list_of_what_is_worn(self):
        self.state = "ok"
        six_run.stage(self.root, "1-sheet")
        work = json.loads((Path(__file__).resolve().parents[2] / six_run.RECIPES / "2-layers.json").read_text())["steps"][0]["work"]      # where the step itself keeps it
        listed = Path(work.replace("{root}", str(self.home / "output/six" / six_run.place_of(self.root)))) / "list.json"
        listed.parent.mkdir(parents=True)
        listed.write_text("{}")
        six_run.go(self.root)
        six_run.again(self.root, "1-sheet")
        self.assertTrue(listed.is_file())
        six_run.again(self.root, "2-layers")
        self.assertEqual([p.name for p in listed.parent.iterdir()], ["list-before.json"])

    def test_again_checks_ownership_before_changing_the_character_or_its_copies(self):
        twin = self.home / "twin"
        shutil.copytree(self.root, twin)
        there = self.home / "output/six" / six_run.place_of(self.root)
        record = there / "_running/2-layers.json"
        listed = there / "_wardrobe/list.json"
        backup = listed.with_name("list-before.json")
        local = self.root / "2-layers/_run.json"
        for path in (listed, record, local):
            path.parent.mkdir(parents=True)
        for owner in (None, twin, self.root):
            with self.subTest(owner=owner):
                if owner:
                    (there / "_folder.txt").write_text(f"{owner}\n")
                six.write(local, {"collected": True})
                six.write(record, {"folder": str(twin), "manifest": "not-ours"})
                listed.write_text("new")
                backup.write_text("old")
                paths = (record, listed, backup, local)
                before = [p.read_bytes() for p in paths]
                args = mock.Mock(folder=str(self.root), again="2-layers", keep_body=False, take=None,
                                 review=None, wait=0, no_shapes=True, rows=False, fix=None)
                try:
                    answer = six_run.command(args)
                except six.Fault as error:
                    answer = {"ok": False, "say": str(error)}
                self.assertEqual([p.read_bytes() if p.exists() else None for p in paths], before)
                self.assertFalse(answer["ok"])
                self.assertTrue(answer["say"])
                self.assertFalse(self.jobs)

    def test_staging_is_never_a_character_home_even_under_another_id(self):
        self.state = "ok"
        six_run.go(self.root)
        six_run.go(self.root)
        there = self.home / "output/six" / six_run.place_of(self.root)
        nested = there / "_given/original"
        nested.mkdir(parents=True)
        six.write(nested / "character.json", {**six.read(self.root / "character.json"), "id": "Another"})
        picture(nested / "_given/front.png")
        inputs = [nested / "character.json", nested / "_given/front.png"]
        before = [p.read_bytes() for p in inputs]
        with self.subTest("start the nested character"):
            self.assertIn("Move the character folder", six_run.go(nested)["say"])
            self.assertEqual([p.read_bytes() for p in inputs], before)
            self.assertFalse((there.parent / "Another").exists())
        with self.subTest("refresh the outer character"):
            try:
                six_run.again(self.root, "1-sheet")
            except six.Fault:
                pass
            answer = six_run.go(self.root)
            self.assertTrue(all(p.is_file() for p in inputs))
            self.assertEqual([p.read_bytes() for p in inputs], before)
            self.assertFalse(answer["ok"])
            self.assertEqual(len(self.jobs), 1)

    def check_refresh_link(self, alias):
        self.test_start_wait_collect_look_and_go_on()
        self.write("2-layers", [{"id": "off", "kind": "edit", "input": "{root}/1-sheet/view_000.png"}], [])
        there = self.home / "output/six" / six_run.place_of(self.root)
        outside = self.home / alias
        outside.mkdir()
        original = outside / "view_000.png"
        picture(original, wide=90)
        before = original.read_bytes()
        step = there / "1-sheet"
        if alias == "folder":
            step.symlink_to(outside, target_is_directory=True)
        else:
            step.mkdir()
            if alias == "file":
                (step / "view_000.png").symlink_to(original)
            else:
                (step / ("step.json" if alias == "late" else "view_000.png")).hardlink_to(original)
        keep = step / "keep.txt"
        keep.write_text("unchanged")
        answer = six_run.go(self.root)
        self.assertTrue(keep.is_file())
        self.assertEqual(original.read_bytes(), before)
        self.assertFalse(answer["ok"])
        self.assertIn("link", answer["say"])
        self.assertEqual(len(self.jobs), 1)

    def test_refresh_refuses_a_linked_sheet_directory(self):
        self.check_refresh_link("folder")

    def test_refresh_refuses_a_symlinked_picture(self):
        self.check_refresh_link("file")

    def test_refresh_refuses_a_hardlinked_picture(self):
        self.check_refresh_link("hard")

    def test_refresh_checks_the_last_copy_before_the_first_deletion(self):
        self.check_refresh_link("late")

    def test_refresh_never_claims_unrecorded_or_edited_files(self):
        given = self.root / "_given"
        given.mkdir()
        (given / "old.txt").write_text("old")
        there = self.home / six_run.stage(self.root, "1-sheet")
        extra = there / "_given/original.txt"
        extra.write_text("keep")
        (given / "old.txt").rename(given / "new.txt")
        six_run.stage(self.root, "1-sheet")
        self.assertTrue(extra.is_file())
        self.assertEqual(extra.read_text(), "keep")
        edited = there / "_given/new.txt"
        edited.write_text("edited")
        with self.assertRaises(six.Fault):
            six_run.stage(self.root, "1-sheet")
        self.assertEqual(edited.read_text(), "edited")

    def test_repeat_preserves_previous_backups_and_unrelated_model_files(self):
        there = self.home / six_run.stage(self.root, "1-sheet")
        listed = there / "_wardrobe/list.json"
        listed.parent.mkdir()
        listed.write_text("new")
        old = listed.with_name("list-before.json")
        old.write_text("old")
        six_run.again(self.root, "2-layers")
        self.assertEqual(old.read_text(), "old")
        original = self.root / "_model/original"
        original.parent.mkdir()
        original.write_text("source")
        six_run.again(self.root, "4-model")
        self.assertTrue(any(p.read_text() == "source" for p in self.root.rglob("original")))

    def test_plate_trial_never_clears_an_existing_folder(self):
        folder = self.root / "6-objects/hat/_shape"
        keep = folder.with_name("_plate") / "original"
        keep.parent.mkdir(parents=True)
        keep.write_text("source")
        with mock.patch.object(six_run.subprocess, "run", return_value=mock.Mock(returncode=1)):
            self.assertFalse(six_run.plate(self.root, {"id": "hat", "kind": "hard", "views": "flat"}, folder, {}))
        self.assertTrue(keep.is_file())
        self.assertEqual(keep.read_text(), "source")

    def test_take_preserves_an_older_nonconsecutive_backup(self):
        self.state = "ok"
        six_run.go(self.root)
        six_run.go(self.root)
        folder = self.root / "1-sheet"
        picture(folder / "_new/view_000.png", wide=190)
        old = folder / "_old-2/view_000.png"
        old.parent.mkdir()
        old.write_bytes(b"previous take")
        six_run.take(self.root, "1-sheet", "spot")
        self.assertEqual(old.read_bytes(), b"previous take")

    def test_refresh_allows_generated_descriptions_in_private_work_only(self):
        there = self.home / six_run.stage(self.root, "1-sheet")
        cache = there / "_undress" / ("f" * 12)
        cache.mkdir(parents=True)
        (cache / ".artpipe-work").write_text("undress")
        six.write(cache / "character.json", six.read(self.root / "character.json"))
        six_run.stage(self.root, "1-sheet")
        (cache / ".artpipe-work").unlink()
        with self.assertRaises(six.Fault):
            six_run.stage(self.root, "1-sheet")

    def test_a_body_may_be_one_file_or_pictures(self):
        self.write("1-sheet", [{"id": "off", "kind": "undress", "body": "{body}"}], [])
        given = self.home / "output/six/x/_body"
        given.mkdir(parents=True)
        body = lambda: six_run.recipe(self.root, "1-sheet", 1, "output/six/x")["steps"][0]["body"]
        self.assertEqual(body(), "output/six/x/_body")
        (given / "body.npz").write_text("x")
        self.assertEqual(body(), "output/six/x/_body/body.npz")
        (given / "body_000.png").write_text("x")
        self.assertEqual(body(), "output/six/x/_body")

    def test_a_list_holds_only_the_pictures_that_are_there(self):
        given = {"steps": [{"id": "base", "left": [{"each": "layers", "value": {"if_there": "{layer}.png"}}], "right": [{"each": "layers", "value": {"if_there": "{layer}-r.png"}}],
                            "names": [{"each": "layers", "value": "{layer}"}]}]}
        (self.home / "hair.png").write_text("x")
        self.assertEqual(six_run.fill(given, {"seed": 1}, LAYERS), {"steps": [{"id": "base", "left": ["hair.png"], "names": ["coat", "hair"]}]})
        self.assertEqual(six_run.fill({"names": given["steps"][0]["names"]}, {"seed": 1}, []), {"names": []})

    def test_a_file_that_is_only_sometimes_made_may_be_missing(self):
        self.write("1-sheet", [{"id": "draw", "kind": "image"}], [{"from": "@draw/nothing.png", "to": "side.png", "if_made": True}])
        self.state = "ok"
        six_run.go(self.root)
        self.assertNotIn("names a wrong file", six_run.go(self.root)["say"])

    def test_retry_keeps_the_old_try_and_three_failures_stop(self):
        self.state = "ok"
        six_run.go(self.root)
        six_run.go(self.root)
        (self.root / "1-sheet/coat/_rejected").mkdir(parents=True)
        six.review(self.root, "1-sheet", "retry", "test", "another person at 90")
        self.assertIn("try 2 of 3", six_run.go(self.root)["say"])
        self.assertEqual(self.jobs[-1][0]["seed"], 1007)
        self.assertIn("nobody has looked", six_run.go(self.root)["say"])
        self.assertTrue((self.root / "1-sheet/_old-1/view_000.png").exists())
        self.assertTrue((self.root / "1-sheet/_old-1/coat/_rejected").is_dir() and not (self.root / "1-sheet/coat/_rejected").exists())
        six.review(self.root, "1-sheet", "retry", "test", "still another person")
        six_run.go(self.root)
        self.state = "failed"
        self.assertIn("A person must decide", six_run.go(self.root)["say"])
        self.assertIn("A person must decide", six_run.go(self.root)["say"])
        self.assertEqual(len(self.jobs), 3)
        self.assertEqual(six.cost(self.root / "1-sheet")["made"], 3)
        six_run.again(self.root, "1-sheet")
        self.assertIn("1-sheet has started.", six_run.go(self.root)["say"])

    def test_step_4_is_asked_for_build_and_age(self):
        rows = [{"step": x, "verdict": "pass", "reason": "good"} for x in six.STEPS[:3]]
        for step in ("3-base", "4-model"):
            (self.root / step).mkdir(exist_ok=True)
        look = [*rows, {"step": "4-model", "verdict": "retry", "need": "look", "reason": "nobody has looked"}]
        with mock.patch.object(six, "gather", return_value=look), mock.patch.object(six_run.six_page, "write"):
            c = six.read(self.root / "character.json")
            self.assertIn(f"fit the brief: {c['words']}, {c['age']} years old?", six_run.go(self.root)["ask"])

    def test_a_wrong_recipe_stops_at_once(self):
        self.write("1-sheet", [{"id": "draw", "kind": "image"}], [{"from": "@draw/nothing.png", "to": "sheet.png"}])
        self.state = "ok"
        six_run.go(self.root)
        self.assertIn("names a wrong file", six_run.go(self.root)["say"])
        self.assertEqual(len(self.jobs), 1)
        self.write("1-sheet", [{"id": "draw", "kind": "image"}], [{"from": "tools/artpipe/main.py", "to": "sheet.png"}])
        six_run.again(self.root, "1-sheet")
        six_run.go(self.root)
        self.assertIn("neither from its run", six_run.go(self.root)["say"])

    def test_raw_shapes_are_copied_for_their_own_step(self):
        self.test_start_wait_collect_look_and_go_on()
        (self.root / "2-layers/coat/_shape").mkdir(parents=True)
        (self.root / "2-layers/coat/_shape/surface.glb").write_text("x")
        self.write("2-layers", [{"id": "a", "kind": "edit", "input": "{root}/2-layers/coat/_shape/surface.glb"}], [])
        self.state = "running"
        six_run.go(self.root)
        self.assertTrue((self.home / self.jobs[-1][0]["input"]).is_file())

    def test_the_buckle_of_a_band_is_copied_and_counts_as_input(self):
        for step in six.STEPS[:-1]:
            (self.root / step).mkdir(exist_ok=True)
            six.write(self.root / step / "step.json", {})
        place = self.root / "6-objects/belt/_fitting"
        place.mkdir(parents=True)
        (place / "color.glb").write_text("x")
        there = self.home / six_run.stage(self.root, "6-objects") / "6-objects/belt/_fitting/color.glb"
        self.assertTrue(there.is_file())
        before = six_run.raw(self.root)
        self.assertEqual(list(before), ["belt fitting"])
        (place / "color.glb").write_text("y")
        self.assertNotEqual(six_run.raw(self.root), before)
        (place / "color.glb").unlink()
        place.rmdir()
        six_run.stage(self.root, "6-objects")
        self.assertFalse(there.exists())

    def shape_run(self):
        """Pictures of the coat and a recipe; the made-up run delivers a cube."""
        for a in six.ANGLES:
            picture(self.root / f"2-layers/coat/object_{a}.png", alpha=True)
        six.write(self.home / six_run.RECIPES / "6-shapes.json", {"steps": [
            {"id": "cut", "kind": "objectviews", "front": "{front}", "left": "{left}", "pair": "{pair}", "where": {"views": "four"}}, {"id": "two", "kind": "x", "where": {"views": "two"}}],
            "deliver": [{"from": "@draw/s.glb", "to": "surface.glb"}, {"from": "@draw/v.json", "to": "shape.json"}]})
        made = self.home / "output/artpipe/r1/draw"
        glb(made / "s.glb")
        six.write(made / "v.json", {"schema": "artpipe.objectviews/1"})

    def test_shapes_are_made_beside_the_first_steps(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        answer = six_run.go(self.root)
        self.assertIn("1-sheet.json is missing. Meanwhile: The 3D shape of coat has started.", answer["say"])
        self.assertTrue(answer["working"])
        self.assertEqual([s["id"] for s in self.jobs[0]], ["cut"])
        self.assertTrue((self.home / self.jobs[0][0]["left"]).is_file())
        self.assertIn("coat is being made", six_run.go(self.root)["say"])
        self.state = "ok"
        self.assertNotIn("Meanwhile", six_run.go(self.root)["say"])
        shape = six.read(self.root / "6-objects/coat/_shape/shape.json")
        self.assertEqual((shape["bounds"], shape["seed"], shape["run"]), ([[0, 0, 0], [1, 1, 1]], 7, "r1"))
        self.assertEqual(len(self.jobs), 1)
        self.assertNotIn("Meanwhile", six_run.go(self.root)["say"])
        picture(self.root / "2-layers/coat/object_090.png", alpha=True, wide=90)      # drawn anew
        self.state = "running"
        self.assertIn("coat has started", six_run.go(self.root)["say"])

    def test_rigid_shape_keeps_raw_and_replays_without_queue(self):
        self.shape_run()
        char = six.read(self.root / "character.json")
        char["layers"][0]["kind"] = "hard"
        six.write(self.root / "character.json", char)
        self.assertTrue(six_run.shapes(self.root)["working"])
        self.state = "ok"
        six_run.shapes(self.root)
        folder = self.root / "6-objects/coat/_shape"
        original = (folder / "_raw/surface.glb").read_bytes()
        self.assertEqual(original, (folder / "surface.glb").read_bytes())
        shape = six.read(folder / "shape.json")
        self.assertIn("Kept raw shape", shape["finish"]["open"][0])
        self.assertEqual(shape["seed"], 7)
        (folder / "surface.glb").write_bytes(b"previous finish")
        result = six_run.finish_existing(self.root)
        self.assertEqual(result["finished"]["coat"]["kind"], "raw")
        self.assertEqual((folder / "surface.glb").read_bytes(), original)
        self.assertEqual(len(self.jobs), 1)

    def test_the_fitting_starts_with_the_shapes_that_are_there(self):
        """a missing shape is named, holds nobody up, and nothing runs again before a new one comes"""
        self.shape_run()
        rig = self.root / "5-rig"
        for step in six.STEPS[:-1]:
            (self.root / step).mkdir(exist_ok=True)
            (self.root / step / "made.txt").write_text("x")
        (rig / "rig.glb").write_text("r")
        (self.root / "2-layers/coat/_straight").mkdir()
        (self.root / "2-layers/coat/_straight/000.png").write_text("s")
        (self.root / "2-layers/_work/00-dressed/labels/000").mkdir(parents=True)
        (self.root / "2-layers/_work/00-dressed/labels/000/coat.png").write_text("l")
        six.write(self.home / six_run.RECIPES / "6-objects.json", {"steps": [{"id": "on", "kind": "dress_stack", "folder": "{root}", "seed": "{seed}"}],
                                                                   "deliver": [{"from": "@on/objects", "to": "."}]})
        for step in six.STEPS[:-1]:
            if not (self.root / step / "step.json").exists():
                six.write(self.root / step / "step.json", {"layers": []})
        last = {"step": "6-objects", "verdict": "retry", "need": "make", "reason": "6-objects has no object.glb for coat (it did not come out: no shape)"}
        out = self.home / "output/artpipe/r1/on/objects"
        out.mkdir(parents=True)
        six.write(out / "step.json", {"open": {"coat": "no shape"}})
        (out / "dressed.glb").write_text("d")
        with mock.patch.object(six, "gather", return_value=[last]):
            self.state = "running"
            answer = six_run.go(self.root, False)
            self.assertIn("6-objects has started", answer["say"])
            folder = self.home / self.jobs[-1][0]["folder"]
            for name in ("2-layers/coat/_straight/000.png", "2-layers/_work/00-dressed/labels/000/coat.png"):
                self.assertTrue((folder / name).is_file(), name)
            self.state = "ok"
            answer = six_run.go(self.root, False)
            self.assertFalse(answer["ok"])
            self.assertIn("it did not come out: no shape", answer["say"])
            self.assertEqual(six.read(self.root / "6-objects/step.json")["open"], {"coat": "no shape"})
            jobs = len(self.jobs)
            six_run.go(self.root, False)
            self.assertEqual(len(self.jobs), jobs)
            (self.root / "6-objects/coat/_shape").mkdir(parents=True)
            glb(self.root / "6-objects/coat/_shape/surface.glb")
            six.write(self.root / "6-objects/coat/_shape/shape.json", {})
            self.state = "running"
            self.assertIn("6-objects has started", six_run.go(self.root, False)["say"])
            self.assertTrue((folder / "6-objects/coat/_shape/surface.glb").is_file())
            six_run.shutil.rmtree(self.root / "6-objects/coat/_shape")
            six_run.stage(self.root, "6-objects")
            self.assertFalse((folder / "6-objects/coat/_shape").exists())

    def test_a_hidden_side_is_left_out_of_the_shape(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        path = self.home / six_run.RECIPES / "6-shapes.json"
        recipe = six.read(path)
        recipe["steps"][0]["back"] = "{back}"
        six.write(path, recipe)
        own = self.root / "2-layers/coat"
        (own / "object_180.png").unlink()
        self.assertNotIn("coat has started", six_run.go(self.root)["say"])      # an unexplained gap
        six.write(own / "line.json", {"hidden": {"180": "the cape covers it"}})
        self.assertIn("coat has started", six_run.go(self.root)["say"])
        self.assertIn("left", self.jobs[0][0])
        self.assertNotIn("back", self.jobs[0][0])

    def test_a_shape_needs_front_and_side(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        (self.root / "2-layers/coat/object_090.png").unlink()
        six.write(self.root / "2-layers/coat/line.json", {"hidden": {"090": "the arm covers it"}})
        answer = six_run.go(self.root)
        self.assertIn("needs the front and the own left side; 090 is hidden", str(answer))

    def test_a_thin_supported_piece_is_built_without_a_job(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        c = six.read(self.root / "character.json")
        six.write(self.root / "character.json", {**c, "layers": [{**r, "kind": "hard", "seat_on": "body"} if r["id"] == "coat" else r for r in c["layers"]]})
        (self.root / "1-sheet").mkdir(exist_ok=True)
        six.write(self.root / "1-sheet/camera.json", {"distance_m": 5, "views": {"0": {"focal_pixels": 3000}}})
        for a in ("090", "270"):
            picture(self.root / f"2-layers/coat/object_{a}.png", alpha=True, wide=6)
        answer, there = six_run.go(self.root, False), self.root / "6-objects/coat/_shape"
        self.assertEqual(self.jobs, [])
        self.assertNotIn("wait", answer["say"])
        self.assertEqual(six.read(there / "shape.json")["method"], "plate")
        self.assertNotIn("finish", six.read(there / "shape.json"))
        first = six.digest(there / "surface.glb")
        six_run.go(self.root, False)
        self.assertFalse((there / "_old-1").exists())
        picture(self.root / "2-layers/coat/object_000.png", alpha=True, wide=150)      # drawn anew: built anew
        six_run.go(self.root, False)
        self.assertEqual(six.digest(there / "_old-1/surface.glb"), first)
        for a in ("090", "270"):
            picture(self.root / f"2-layers/coat/object_{a}.png", alpha=True)      # not thin any more
        self.assertIn("coat has started", six_run.go(self.root)["say"])
        self.assertEqual(len(self.jobs), 1)

    def test_no_new_shapes_in_quiet_hours(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        answer = six_run.go(self.root, False)
        self.assertEqual(self.jobs, [])
        self.assertFalse(answer["ok"])
        self.assertIn("Meanwhile: The 3D shapes of coat wait, because --no-shapes was given.", answer["say"])
        self.assertIn("coat has started", six_run.go(self.root)["say"])

    def test_bad_drawings_start_nothing_and_say_why(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        with mock.patch.object(six_run, "drawn_well", DRAWN_WELL):      # plain white boxes: no detail at all
            answer = six_run.go(self.root)
            self.assertIn("View 000 has insufficient native detail.", answer["later"])
            self.assertEqual(self.jobs, [])
            six_run.go(self.root)
        self.assertNotIn("coat", answer["say"])      # what is missing now comes alone
        self.assertIn("No 3D shape for coat", six_run.go(self.root)["later"])      # the same pictures are not tried again
        picture(self.root / "2-layers/coat/object_090.png", alpha=True, wide=90)
        self.assertIn("coat has started", six_run.go(self.root)["say"])

    def test_a_folder_in_the_place_of_the_copies_is_refused(self):
        there = self.home / "output/six" / six_run.place_of(self.root)
        there.mkdir(parents=True, exist_ok=True)
        (there / "character.json").write_text((self.root / "character.json").read_text())
        with self.assertRaisesRegex(six_run.six.Fault, "Move the character folder"):
            six_run.stage(there, "2-layers")

    def test_stage_never_removes_a_nested_character_even_in_its_own_copies(self):
        there = self.home / "output/six" / six_run.place_of(self.root)
        nested = there / "_given/original"
        shutil.copytree(self.root, nested)
        source = nested / "character.json"
        before = source.read_bytes()
        (there / "_folder.txt").write_text(f"{nested}\n")
        with self.subTest("refusal"), self.assertRaisesRegex(six.Fault, "Move the character folder"):
            six_run.stage(nested, "1-sheet")
        self.assertTrue(source.is_file())
        self.assertEqual(source.read_bytes(), before)
        self.assertFalse((there / "character.json").exists())

    def test_stage_refuses_to_claim_an_occupied_folder(self):
        there = self.home / "output/six" / six_run.place_of(self.root)
        original = there / "_model/source.txt"
        original.parent.mkdir(parents=True)
        original.write_text("original")
        with self.subTest("refusal"), self.assertRaisesRegex(six.Fault, "another id"):
            six_run.stage(self.root, "1-sheet")
        self.assertTrue(original.is_file())
        self.assertEqual(original.read_text(), "original")
        self.assertFalse((there / "_folder.txt").exists())
        self.assertFalse((there / "character.json").exists())

    def test_stage_refreshes_its_own_copies(self):
        given = self.root / "_given"
        given.mkdir()
        (given / "old.txt").write_text("old")
        there = self.home / six_run.stage(self.root, "1-sheet")
        self.assertEqual((there / "_given/old.txt").read_text(), "old")
        (given / "old.txt").rename(given / "new.txt")
        self.assertEqual(self.home / six_run.stage(self.root, "1-sheet"), there)
        self.assertFalse((there / "_given/old.txt").exists())
        self.assertEqual((there / "_given/new.txt").read_text(), "old")
        (there / "_folder.txt").unlink()
        (given / "new.txt").unlink()
        with self.assertRaisesRegex(six.Fault, "another id"):
            six_run.stage(self.root, "1-sheet")
        self.assertEqual((there / "_given/new.txt").read_text(), "old")

    def test_a_recipe_names_what_it_needs(self):
        path = self.home / six_run.RECIPES / "1-sheet.json"
        six.write(path, {**six.read(path), "needs": [{"file": "_body/body_000.png", "say": "Render the grey body first."}]})
        self.assertIn("1-sheet cannot start: _body/body_000.png is missing. Render the grey body first.", six_run.go(self.root)["say"])
        self.assertEqual(self.jobs, [])
        (self.root / "_body").mkdir()
        picture(self.root / "_body/body_000.png")
        self.assertIn("1-sheet has started", six_run.go(self.root)["say"])
        there = self.home / six_run.stage(self.root, "1-sheet")
        self.assertTrue((there / "_body/body_000.png").is_file())
        self.assertNotIn("steps", six.read(there / "character.json"))

    def test_step_2_makes_the_body_only_when_nobody_gave_one(self):
        self.write("2-layers", [{"id": "body", "unless_there": "{root}/_body", "kind": "greybody"}, {"id": "off", "kind": "undress", "body": "{body}"}],
                   [{"unless_there": "{root}/_body", "from": "@body/.", "to": "_body"}])
        self.sheet_passes()
        six_run.go(self.root)
        self.assertEqual([(s["id"], s.get("body")) for s in self.jobs[-1]], [("body", None), ("off", "@body/body.npz")])
        made = six_run.recipe(self.root, "2-layers", 7, six_run.stage(self.root, "2-layers"))
        self.assertEqual(made["deliver"], [{"from": "@body/.", "to": "_body"}])
        picture(self.root / "2-layers/_body/body_000.png")      # what step 2 made for itself: step 3 takes it, a new try of step 2 does not
        self.assertFalse((self.home / six_run.stage(self.root, "2-layers") / "_body").exists())
        six.write(self.root / "2-layers/step.json", {})
        there = self.home / six_run.stage(self.root, "3-base")
        self.assertTrue((there / "_body/body_000.png").is_file())
        self.assertFalse((there / "_given").exists())
        picture(self.root / "_body/body_000.png")
        made = six_run.recipe(self.root, "2-layers", 7, six_run.stage(self.root, "2-layers"))
        self.assertEqual(([s["id"] for s in made["steps"]], made["deliver"]), (["off"], []))
        self.assertTrue(made["steps"][0]["body"].endswith("/_body"))

    def sheet_passes(self):
        self.state = "ok"
        six_run.go(self.root)
        six_run.go(self.root)
        six.review(self.root, "1-sheet", "pass", "test", "good")

    def test_a_body_made_for_an_older_sheet_is_made_anew(self):
        self.write("2-layers", [{"id": "body", "unless_there": "{root}/_body", "kind": "greybody"}, {"id": "off", "kind": "undress", "body": "{body}"}], [])
        self.sheet_passes()
        steps = lambda: [s["id"] for s in six_run.recipe(self.root, "2-layers", 7, six_run.stage(self.root, "2-layers"))["steps"]]
        picture(self.root / "_body/body_000.png")
        os.utime(self.root / "_body/body_000.png", (1, 1))
        self.assertEqual(steps(), ["body", "off"])
        os.utime(self.root / "_body/body_000.png")
        self.assertEqual(steps(), ["off"])
        six.stamp(self.root, "1-sheet")      # the same pictures recorded again change nothing
        self.assertEqual(steps(), ["off"])
        picture(self.root / "1-sheet/view_090.png", wide=150)
        self.assertEqual(steps(), ["body", "off"])

    def test_a_body_that_is_left_aside_is_named(self):
        self.write("2-layers", [{"id": "off", "kind": "undress", "body": "{body}"}], [])
        self.sheet_passes()
        picture(self.root / "_body/body_000.png")
        os.utime(self.root / "_body/body_000.png", (1, 1))
        self.assertIn("belongs to an older sheet and is not used", six_run.start(self.root, "2-layers")["say"])
        os.utime(self.root / "_body/body_000.png")
        self.assertNotIn("older sheet", six_run.start(self.root, "2-layers")["say"])

    def test_without_a_list_and_without_a_model_no_try_is_spent(self):
        import vlm_client
        self.write("2-layers", [{"id": "off", "kind": "undress", "body": "{body}"}], [])
        self.sheet_passes()
        six.write(self.root / "character.json", {k: v for k, v in six.read(self.root / "character.json").items() if k != "layers"})
        before = len(self.jobs)
        with mock.patch.object(vlm_client, "configured", return_value=False):
            for _ in range(4):
                answer = six_run.start(self.root, "2-layers")
        self.assertIn("take_off with say, parts and under", answer["say"])
        self.assertEqual((len(self.jobs), (self.root / "2-layers/_run.json").exists()), (before, False))

    def test_the_first_step_takes_pictures_that_were_handed_in(self):
        shutil.copyfile(Path(six_run.__file__).parents[2] / six_run.RECIPES / "1-sheet.json", self.home / six_run.RECIPES / "1-sheet.json")
        (self.root / "_given").mkdir()      # an empty folder hands in nothing
        step, = six_run.recipe(self.root, "1-sheet", 7, six_run.stage(self.root, "1-sheet"))["steps"]
        self.assertEqual((step["kind"], step["seed"], "given" in step), ("refsheet", 7, False))
        picture(self.root / "_given/front.png")
        there = six_run.stage(self.root, "1-sheet")
        step, = six_run.recipe(self.root, "1-sheet", 7, there)["steps"]
        self.assertEqual(step["given"], f"{there}/_given")
        self.assertTrue((self.home / there / "_given/front.png").is_file())

    def test_the_sheet_asks_for_sampling_and_plans_with_the_answer(self):
        shutil.copyfile(Path(six_run.__file__).parents[2] / six_run.RECIPES / "1-sheet.json",
                        self.home / six_run.RECIPES / "1-sheet.json")
        path = self.root / "character.json"
        person = six.read(path)
        six.write(path, {**person, "sheet_sampling": {"steps": 4}})
        answer = six_run.go(self.root, new_shapes=False)
        self.assertEqual(answer["code"], "choose_settings")
        self.assertEqual(answer["set"], {"sheet_sampling": {"sampler": "?", "scheduler": "?"}})
        self.assertIn("sampler + scheduler", answer["liked"])
        self.assertEqual(self.jobs, [])
        self.assertFalse((self.root / "1-sheet/_run.json").exists())

        sampling = {"steps": 4, "sampler": "euler", "scheduler": "flux2", "cfg": 1}
        six.write(path, {**person, "sheet_sampling": sampling})
        self.assertTrue(six_run.go(self.root, new_shapes=False)["working"])
        step, = self.jobs[0]
        self.assertEqual({key: step[key] for key in sampling}, sampling)
        self.assertEqual((step["seed"], six.read(self.root / "1-sheet/_run.json")["tries"]), (7, 1))

    def test_a_broken_step_is_named_alone(self):
        """A small model once told its user to mend a later object before a missing picture."""
        self.shape_run()
        (self.root / "1-sheet").mkdir()
        six.write(self.root / "1-sheet/step.json", {"files": {"camera.json": "x"}})
        with mock.patch.object(six_run, "drawn_well", DRAWN_WELL):
            answer = six_run.go(self.root)
        self.assertNotIn("later", answer)
        self.assertIn("missing: 1-sheet/camera.json", answer["say"])
        self.assertNotIn("coat", answer["say"])

    def test_a_shape_made_by_hand_stays(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        (self.root / "6-objects/coat/_shape").mkdir(parents=True)
        six.write(self.root / "6-objects/coat/_shape/sources.json", {"front": "his"})
        self.assertNotIn("Meanwhile", six_run.go(self.root)["say"])
        self.assertEqual(self.jobs, [])

    def test_a_shape_finished_by_hand_after_a_refused_try_counts(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        with mock.patch.object(six_run, "drawn_well", DRAWN_WELL):
            self.assertIn("coat", six_run.go(self.root)["later"])
            by_hand = self.root / "6-objects/coat/_shape/shape.json"
            six.write(by_hand, {})
            os.utime(by_hand, (time.time() + 5,) * 2)
            self.assertNotIn("later", six_run.go(self.root))
        self.assertEqual(self.jobs, [])

    def test_a_failing_shape_names_itself_and_can_start_again(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        self.state = "failed"
        for _ in range(4):
            answer = six_run.go(self.root)
        self.assertIn("No 3D shape for coat: failed", answer["later"])
        self.assertEqual(len(self.jobs), 3)
        six_run.again(self.root, "6-objects")
        self.assertIn("coat has started", six_run.go(self.root)["say"])
        self.steps = [{"id": "cut", "state": "failed"}]
        self.assertIn("No 3D shape for coat", six_run.go(self.root)["later"])
        self.assertEqual(len(self.jobs), 4)

    def limb(self):
        """The coat as a piece on a limb: placed pictures and nothing straight yet."""
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        six.write(self.root / "character.json", {**six.read(self.root / "character.json"), "layers": [dict(LAYERS[0], form="limb"), dict(LAYERS[1], form="close")]})
        (self.root / "1-sheet").mkdir()
        six.write(self.root / "1-sheet/camera.json", CAMERA)

    def test_a_limb_piece_is_never_made_from_the_placed_pictures(self):
        self.limb()
        self.assertIn("No 3D shape for coat: coat/_straight lacks 000.png", six_run.go(self.root)["later"])
        self.assertEqual(self.jobs, [])
        for a in six.ANGLES:
            picture(self.root / f"2-layers/coat/_straight/{a}.png", alpha=True)
        place = {"openings": ["top", "bottom"], "wall_mm": 3, "views": {a: {"placed_rects_xywh": [[100, 100, 50, 200]], "turn_back_clockwise_deg": 9} for a in six.ANGLES}}
        six.write(self.root / "2-layers/coat/_straight/placement.json", {**place, "openings": []})
        self.assertIn("openings must name top", six_run.go(self.root)["later"])
        six.write(self.root / "2-layers/coat/_straight/placement.json", place)
        self.assertIn("coat has started", six_run.go(self.root)["say"])
        self.assertEqual((self.home / self.jobs[0][0]["left"]).read_bytes(), (self.root / "2-layers/coat/_straight/090.png").read_bytes())
        self.state = "ok"
        six_run.go(self.root)
        self.assertEqual(six.read(self.root / "6-objects/coat/_shape/shape.json")["placement"], place)

    def test_what_lies_close_on_the_skin_gets_no_shape(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        for form in ("band", "hair", "close"):
            six.write(self.root / "character.json", {**six.read(self.root / "character.json"), "layers": [dict(LAYERS[0], form=form)]})
            self.assertNotIn("Meanwhile", six_run.go(self.root)["say"])
        self.assertEqual(self.jobs, [])
        self.assertIn("built from the surface of the body", (self.root / "page.html").read_text())

    def test_a_garment_grown_from_the_body_starts_no_shape_job(self):
        self.shape_run()
        (self.home / six_run.RECIPES / "1-sheet.json").unlink()
        person = six.read(self.root / "character.json")
        shirt = {k: v for k, v in LAYERS[0].items() if k != "hangs"} | {"name": "linen shirt"}
        six.write(self.root / "character.json", {**person, "layers": [shirt]})
        self.assertNotIn("Meanwhile", six_run.go(self.root)["say"])
        self.assertEqual((self.jobs, list(six_run.objects(self.root))), ([], []))
        with self.assertRaisesRegex(six.Fault, "gets no 3D shape job"):
            six_run.begin(self.root, shirt, {}, self.root / "6-objects/coat/_shape", {}, 1, None)
        self.assertEqual(six.way({"id": "shirt", "kind": "cloth", "name": "the cream shirt with its small collar"}), "wrap")
        ways = {"trousers": {}, "cape": {}, "robe": {}, "belt": {"form": "band"}, "sash_ends": {"with": "sash"}, "apron": {"kind": "hard"}, "boots": {"form": "limb"}, "veil": {"hangs": True}}
        self.assertEqual({n: six.way({"id": n, "kind": "cloth", "name": f"the red {n}", **r}) for n, r in ways.items()},
                         {"trousers": "wrap", "cape": "shape", "robe": "wrap", "belt": "figure", "sash_ends": "shape", "apron": "shape", "boots": "shape", "veil": "shape"})
        opens = {"a": ["neck", "front"], "b": ["neck", "hem"], "c": ["neck", "arm_left", "arm_right", "hem"], "d": ["neck", "waist", "back"], "e": ["waist", "hem"], "f": ["neck", "hem", "back"]}
        self.assertEqual({n: six.way({"id": n, "kind": "cloth", "name": "the red cape", "openings": o}) for n, o in opens.items()},      # the openings decide, whatever the name says
                         {"a": "shape", "b": "shape", "c": "wrap", "d": "wrap", "e": "wrap", "f": "wrap"})
        cloth = {"id": "a", "kind": "cloth", "name": "a thing", "openings": ["neck", "hem", "side_left"]}
        band = {"id": "b", "form": "band", "openings": ["waist"], "over": ["a"]}
        cases = {"held": [band, cloth], "under it": [cloth, band], "over another": [{**band, "over": ["c"]}, cloth], "no ring": [{**band, "openings": []}, cloth], "alone": [cloth]}
        self.assertEqual({n: six.way(cloth, rows) for n, rows in cases.items()}, {"held": "wrap", "under it": "shape", "over another": "shape", "no ring": "shape", "alone": "shape"})
        self.assertEqual(six.way({**cloth, "openings": ["neck"]}, [band, cloth]), "shape")      # a collar under a band ends above it

    def test_the_page_names_what_is_open(self):
        said = six_run.six_page.left_open({"open": {"coat": {"000": ["a <rest>"]}}})
        self.assertIn("coat: 000: a &lt;rest&gt;", said)
        self.assertIn("View 090 needs review", six_run.six_page.left_open({"open": ["View 090 needs review for tilt."]}))
        self.assertEqual(six_run.six_page.left_open({}), "")

    def test_a_beard_nobody_makes_is_named(self):
        (self.root / "2-layers").mkdir()
        six.write(self.root / "2-layers/step.json", {"layers": [{**LAYERS[0]}, {**LAYERS[1], "id": "beard", "form": "beard"}]})
        answer = six_run.go(self.root)
        self.assertIn("6-objects still has no object for beard, and nothing makes them by itself.", answer["later"])
        self.assertNotIn("coat", answer["later"])
        page = (self.root / "page.html").read_text()
        self.assertIn("beard: no object yet, and nothing makes the form beard by itself.", page)
        self.assertIn("coat: no object yet, its raw shape starts by itself.", page)

    def test_the_corrected_camera_holds_from_step_5_on(self):
        shutil.copyfile(Path(six_run.__file__).parents[2] / six_run.RECIPES / "5-rig.json", self.home / six_run.RECIPES / "5-rig.json")
        for d in ("2-layers", "3-base", "4-model"):
            (self.root / d).mkdir()
        six.write(self.root / "2-layers/step.json", {"layers": LAYERS})
        camera = lambda: six_run.recipe(self.root, "5-rig", 7, "output/six/x")["steps"][0]["camera"]
        self.assertEqual(camera(), "output/six/x/1-sheet/camera.json")
        moved = json.loads(json.dumps(CAMERA))
        moved["views"]["180"]["middle_row"] += 20
        six.write(self.root / "3-base/camera.json", CAMERA)
        six.write(self.root / "4-model/camera.json", moved)
        self.assertEqual(camera(), "output/six/x/4-model/camera.json")
        self.assertEqual([x[:58] for x in six_run.six_page.corrected(self.root)], ["The camera of view 180 was corrected: middle_row 608 to 62"])
        six.write(self.root / "4-model/step.json", {"left_out": ["270"]})
        self.assertIn("View 270: draw again.", six_run.six_page.corrected(self.root)[0])

    def test_two_calls_at_once_start_one_run(self):
        with six_run.alone(self.root) as mine:
            self.assertTrue(mine)
            answer = six_run.go(self.root)
        self.assertIn("Another call is just looking", answer["say"])
        self.assertIn("--wait 25", answer["next"])      # many callers end a command after 30 seconds
        self.assertEqual(self.jobs, [])
        self.assertIn("has started", six_run.go(self.root)["say"])      # the lock went with its holder

    def test_a_run_on_the_other_card_is_still_found(self):
        seen = []
        def run(args, **words):
            seen.append(words["env"])
            return mock.Mock(stdout='{"ok": true, "state": "ok"}', stderr="")
        named = {"ARTPIPE_GPU_DEVICE": "cuda:1", "ARTPIPE_CARD_UUID": "GPU-b", "CUDA_VISIBLE_DEVICES": "GPU-b"}
        with mock.patch.dict(os.environ, named), mock.patch.object(six_run, "art", ART), mock.patch.object(six_run.subprocess, "run", run):
            six_run.look({"manifest": "output/artpipe/r1/manifest.json"})
            six_run.art("run", "job")
        self.assertFalse(named.keys() & seen[0].keys())
        self.assertEqual({k: seen[1][k] for k in named}, named)

    def test_a_deleted_lock_lets_nobody_in(self):
        with six_run.alone(self.root) as mine:
            self.assertTrue(mine)
            self.assertEqual(list(self.root.glob("_lock*")), [])      # nothing in the character's folder to tidy up
            locks = list((self.home / "output/six/_locks").glob("*.lock"))
            self.assertEqual([p.name for p in locks], ["T__1_.lock"])
            locks[0].unlink()
            self.assertIn("Another call", six_run.go(self.root)["say"])
        self.assertEqual(self.jobs, [])

    def say(self):
        answer = six_run.go(self.root)
        self.assertTrue(answer["working"])
        self.assertIn("only wait, do not start it again", answer["say"])
        return answer["say"]

    def test_the_answer_says_how_far_a_sheet_is(self):
        six_run.go(self.root)
        self.assertIn("view 1 of 8", self.say())
        book = self.home / "output/six/T__1_/_sheet/abc/progress.json"
        book.parent.mkdir(parents=True)
        for done, told in ((2, "view 3 of 8"), (8, "all 8 views are drawn")):
            six.write(book, {"seeds": {str(k): 1 for k in range(done)}})
            self.assertIn(told, self.say())
        old = time.time() - 400
        os.utime(book, (old, old))
        self.assertIn("view 1 of 8", self.say())      # the book of an earlier run
        for p in (self.home / "output").rglob("*"):
            os.utime(p, (old, old))
        with mock.patch.object(six_run, "look", return_value={"state": "running"}):
            self.assertIn("the last new file came 6 minutes ago", self.say())
        self.state = "queued"
        self.assertIn("waits for its turn", self.say())

    def test_the_answer_says_how_far_the_layers_are(self):
        six_run.go(self.root)
        work, run = self.home / "output/six/T__1_", {"manifest": "output/artpipe/r1/manifest.json"}
        manifest = lambda now: six.write(self.home / run["manifest"], {"steps": [{"id": n, "state": "ok" if n < now else "running"} for n in ("body", "list", "off")]})
        manifest("list")
        self.assertEqual(six_run.part(self.root, "2-layers", run), "the list of clothes")
        manifest("off")
        self.assertEqual(six_run.part(self.root, "2-layers", run), "the layers are being prepared")
        (work / "_undress/x").mkdir(parents=True)
        six.write(work / "_undress/x/figure.json", {"layers": [{"id": "belt"}, {"id": "coat"}]})
        for a in six.ANGLES:
            picture(work / f"_undress/x/2-layers/belt/without_{a}.png")
        for a in ("000", "090"):
            picture(work / f"_undress/x/2-layers/coat/without_{a}.png")
        self.assertEqual(six_run.part(self.root, "2-layers", run), "layer 2 of 2, view 180")
        self.assertEqual(six_run.part(self.root, "5-rig", run), "part 3 of 3")
        (self.home / run["manifest"]).write_text("{")      # just being written
        self.assertEqual(six_run.part(self.root, "2-layers", run), "")

    def test_waiting_ends_with_an_answer_in_time(self):
        clock = [0.]
        def slow(*a):
            clock[0] += 4
            return {"ok": True, "working": True, "say": f"seen at {clock[0]:.0f}"}
        args = mock.Mock(folder=str(self.root), take=None, review=None, again=None, keep_body=False, wait=25, no_shapes=True, rows=False, fix=None)
        with mock.patch.object(six_run, "go", slow), mock.patch.object(six_run.time, "monotonic", lambda: clock[0]), mock.patch.object(six_run.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)):
            answer = six_run.command(args)
        self.assertLessEqual(clock[0], 25)
        self.assertGreater(clock[0], 20)
        self.assertEqual(answer["say"], f"seen at {clock[0]:.0f}")

    def test_a_working_run_is_taken_up_again_when_its_note_was_deleted(self):
        """A small model deleted _run.json and _lock after two minutes and started the step a second time."""
        six_run.go(self.root)
        note = self.root / "1-sheet/_run.json"
        before = six.read(note)
        for gone in (lambda: note.unlink(), lambda: shutil.rmtree(self.root / "1-sheet")):
            gone()
            answer = six_run.go(self.root)
            self.assertIn("was found and taken up again. 1-sheet is still being made", answer["say"])
            self.assertEqual((len(self.jobs), six.read(note)), (1, before))
        note.unlink()
        with self.assertRaisesRegex(ValueError, "still being made"):
            six_run.again(self.root, "1-sheet")
        with self.assertRaisesRegex(ValueError, "is being made from the present files"):
            six_run.take(self.root, "1-sheet", "a spot")
        note.unlink()
        self.state = "ok"
        self.assertIn("nobody has looked", six_run.go(self.root)["say"])      # it finished meanwhile: collected, not made twice
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(list((self.home / "output/six").glob("*/_running/*")), [])

    def test_a_dead_run_whose_note_was_deleted_is_made_again(self):
        six_run.go(self.root)
        (self.root / "1-sheet/_run.json").unlink()
        self.state = "interrupted"
        self.assertIn("1-sheet has started.", six_run.go(self.root)["say"])
        self.assertEqual(len(self.jobs), 2)

    def test_a_start_that_was_cut_off_is_found_by_its_job(self):
        """The caller's shell ended the command between the start of the run and its note."""
        def cut(*args, text=None):
            answer = self.art(*args, text=text)
            if args[0] == "run":
                six.write(self.home / "output/artpipe/r1/manifest.json", {"job_name": args[1], "state": "running", "steps": []})
                raise KeyboardInterrupt
            return answer
        with mock.patch.object(six_run, "art", cut), self.assertRaises(KeyboardInterrupt):
            six_run.go(self.root)
        self.assertFalse((self.root / "1-sheet/_run.json").exists())
        self.assertIn("taken up again", six_run.go(self.root)["say"])
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(six.read(self.root / "1-sheet/_run.json")["manifest"], "output/artpipe/r1/manifest.json")

    def test_a_shape_that_works_is_taken_up_again(self):
        self.write("6-shapes", [{"id": "shape", "kind": "mesh"}], [])
        for a in six.ANGLES:
            picture(self.root / f"2-layers/coat/object_{a}.png")
        self.assertIn("shape of coat has started", six_run.shapes(self.root)["say"])
        shutil.rmtree(self.root / "6-objects")
        self.assertIn("shape of coat is being made", six_run.shapes(self.root)["say"])
        self.assertEqual(len(self.jobs), 1)

    def test_the_body_of_a_model_can_stay(self):
        with self.assertRaisesRegex(ValueError, "needs the model.glb"):
            six_run.again(self.root, "4-model", True)
        for k in ("glb", "npz"):
            (self.root / "4-model").mkdir(exist_ok=True)
            (self.root / f"4-model/model.{k}").write_text(k)
        with self.assertRaisesRegex(ValueError, "belongs to --again 4-model"):
            six_run.again(self.root, "3-base", True)
        six_run.again(self.root, "4-model", True)
        place = self.home / six_run.stage(self.root, "1-sheet")
        self.assertEqual((place / "_model/model.npz").read_text(), "npz")
        shutil.rmtree(self.root / "4-model")                         # the repeat was stopped halfway
        six_run.again(self.root, "4-model", True)
        self.assertEqual((self.root / "_model/model.npz").read_text(), "npz")
        six_run.again(self.root, "4-model")                          # a plain repeat fits the body again
        six_run.stage(self.root, "1-sheet")
        self.assertFalse((self.root / "_model").exists() or (place / "_model").exists())

    def test_an_unreadable_state_is_not_a_failed_try(self):
        six_run.go(self.root)
        six.write(self.home / "output/artpipe/r1/manifest.json", {})
        with mock.patch.object(six_run, "art", lambda *a, **k: {"ok": False, "error": "registry"}), self.assertRaisesRegex(ValueError, "could not be read: registry"):
            six_run.go(self.root)
        self.assertFalse(six.read(self.root / "1-sheet/_run.json")["collected"])

    def test_files_somebody_else_is_making_are_left_alone(self):
        picture(self.root / "1-sheet/view_000.png")
        self.assertIn("somebody is still working", six_run.go(self.root)["say"])
        self.assertEqual(self.jobs, [])


if __name__ == "__main__":
    unittest.main()
