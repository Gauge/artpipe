"""Offline publication and retry cases. Only synthetic files in a private directory."""
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))


def picture(path, colour="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 48), colour).save(path)
    return path


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


class Publication(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.out = self.root / "job"
        self.out.mkdir()
        self.enterContext(redirect_stdout(io.StringIO()))

    def refused(self, function, *args, **kwargs):
        before = snapshot(self.root)
        try:
            with self.assertRaises(ValueError):
                function(*args, **kwargs)
        finally:
            self.assertEqual(snapshot(self.root), before)

    def peel(self, source, *args):
        import peel
        layers = self.out / "2-layers"
        coat = layers / "coat"
        dressed = layers / "_work/00-dressed"
        picture(coat / "without_000.png")
        Image.new("RGBA", (32, 48)).save(coat / "seen_000.png")
        picture(dressed / "000.png")
        mask = dressed / "labels/000/figure.png"
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (32, 48), 255).save(mask)
        view = picture(self.out / source)
        fig = self.root / "figure.json"
        fig.write_text(json.dumps(dict(figure="fixture", who="man", work=str(self.out.relative_to(self.root)),
                                       views={"000": str(view.relative_to(self.root))},
                                       layers=[dict(id="coat", say="coat", parts={"coat": "coat"}, under="shirt")])))
        self.enterContext(patch.object(sys, "argv", ["peel.py", str(fig), *args]))
        self.enterContext(patch.object(peel.cv2, "setNumThreads"))
        return peel.main

    def test_whole_never_unlinks_declared_input(self):
        self.refused(self.peel("2-layers/coat/inside_000.png", "--whole", "coat"))

    def visible_coat(self):
        import numpy as np
        import peel
        run = self.peel("original.png", "--whole", "coat")
        coat = self.out / "2-layers/coat"
        visible = np.zeros((48, 32, 4), dtype="uint8")
        visible[8:38, 5:27] = (190, 60, 50, 255)
        Image.fromarray(visible).save(coat / "seen_000.png")
        self.enterContext(patch.object(peel, "label", return_value={"000": {"arm": np.zeros((48, 32), "uint8")}}))
        self.enterContext(patch.object(peel, "art", side_effect=AssertionError("unexpected drawing")))
        self.enterContext(patch.object(peel.layer_matte, "cut_marked", return_value=[visible]))
        return run, coat

    def test_public_whole_preflights_unowned_made_before_other_writes(self):
        run, coat = self.visible_coat()
        picture(coat / "made_000.png", "blue")
        self.refused(run)

    def test_public_whole_preflights_all_other_outputs(self):
        for name in ("opening", "whole", "worn", "alone"):
            with self.subTest(name=name):
                self.out = self.root / name
                run, coat = self.visible_coat()
                picture(coat / f"{name}_000.png", "blue")
                self.refused(run)

    def test_public_whole_checks_later_views_before_first_view(self):
        run, coat = self.visible_coat()
        path = self.root / "figure.json"
        figure = json.loads(path.read_text())
        figure["views"]["180"] = figure["views"]["000"]
        path.write_text(json.dumps(figure))
        dressed = self.out / "2-layers/_work/00-dressed"
        picture(dressed / "180.png")
        (dressed / "labels/180").mkdir()
        Image.new("L", (32, 48), 255).save(dressed / "labels/180/figure.png")
        Image.new("RGBA", (32, 48)).save(coat / "seen_180.png")
        picture(coat / "made_180.png", "blue")
        self.refused(run)

    def test_public_whole_retry_then_edit(self):
        run, coat = self.visible_coat()
        run()
        run()
        for name in ("opening", "whole", "made", "worn", "alone"):
            self.assertTrue((coat / f"{name}_000.png").is_file())
        picture(coat / "made_000.png", "green")
        self.refused(run)

    def test_public_whole_protects_matte_work_before_render(self):
        run, coat = self.visible_coat()
        picture(coat / "cut/000_000.png", "blue")
        self.refused(run)

    def test_transparent_whole_never_changes_unowned_made(self):
        run = self.peel("original.png", "--whole", "coat")
        picture(self.out / "2-layers/coat/made_000.png", "blue")
        self.refused(run)

    def test_peel_save_checks_each_image_and_retry(self):
        import numpy as np
        import peel
        target = self.out / "work.png"
        pixels = np.zeros((48, 32), "uint8")
        peel.save(pixels, target)
        peel.save(pixels + 1, target)
        picture(target, "blue")
        self.refused(peel.save, pixels, target)

    def test_peel_preflights_all_job_files_before_dispatch(self):
        import peel
        with (patch.object(peel, "ROOT", self.root),
              patch("paths.cli_command", return_value=["offline"]),
              patch.object(peel.subprocess, "run", return_value=SimpleNamespace(
                  returncode=0, stdout='{"ok":true,"results":{"first":"result"}}')) as render):
            for suffix in (".json", ".out.json", ".log"):
                with self.subTest(suffix=suffix):
                    work = self.root / ("job" + suffix)
                    occupied = work / "2-layers/_work/jobs" / ("example" + suffix)
                    occupied.parent.mkdir(parents=True)
                    occupied.write_text('{"ok":false,"original":true}')
                    self.refused(peel.art, {"work": work, "figure": "fixture"}, "example", [{"id": "first"}])
                    render.assert_not_called()

    def test_peel_job_failed_retry_then_reuse_and_edited_outcome(self):
        import peel
        f = {"work": self.out, "figure": "fixture"}
        failed = SimpleNamespace(returncode=1, stdout="")
        ok = SimpleNamespace(returncode=0, stdout='{"ok":true,"results":{"first":"result"}}')
        with (patch.object(peel, "ROOT", self.root),
              patch("paths.cli_command", return_value=["offline"]),
              patch.object(peel.subprocess, "run", side_effect=[failed, failed, ok, ok]) as render):
            args = (f, "example", [{"id": "first"}])
            with self.assertRaises(SystemExit):
                peel.art(*args)
            self.assertEqual(peel.art(*args), peel.art(*args))
            self.assertEqual(render.call_count, 3)
            (self.out / "2-layers/_work/jobs/example.out.json").write_text('{"ok":false}')
            self.refused(peel.art, *args)
            self.assertEqual(render.call_count, 3)

    def test_peel_book_and_layer_summary_reject_unowned_and_edited_files(self):
        import peel
        for name in ("peel.json", "layers.json"):
            with self.subTest(name=name):
                self.out = self.root / name
                self.peel("original.png", "--sheet")
                f = peel.load(self.root / "figure.json")
                engine = peel.Peel(f)
                self.addCleanup(engine.side.shutdown)
                save = engine.write if name == "peel.json" else lambda: engine.note(0)
                target = peel.scratch(f) / name
                target.write_text('{"original":true}')
                with self.subTest("unowned"):
                    self.refused(save)
                target.unlink()
                save()
                save()
                target.write_text('{"original":true}')
                self.refused(save)

    def test_peel_base_cannot_replace_foreign_camera(self):
        import peel
        for stage in ("1-sheet", "3-base"):
            folder = self.out / stage
            folder.mkdir()
            (folder / "camera.json").write_text(json.dumps({"stage": stage}))
        engine = peel.Peel(dict(work=self.out, views={}, layers=[], body={}, figure="fixture", who="man"))
        self.addCleanup(engine.side.shutdown)
        with patch.object(engine, "middle_skin", return_value=(None, [])):
            self.refused(engine.base)

    def test_peel_label_preflight_includes_worker_outputs(self):
        import peel
        view = picture(self.root / "source.png")
        with (patch.object(peel.callers, "environment", return_value={}),
              patch.object(peel.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="ok")) as worker):
            for name in ("ask.json", "log.txt", "runtime.json", "000/coat.png", "done"):
                with self.subTest(name=name):
                    work = self.root / Path(name).stem
                    target = work / "2-layers/_work/found/test" / name
                    target.parent.mkdir(parents=True)
                    if target.suffix == ".png":
                        picture(target)
                    else:
                        target.write_bytes(b"original")
                    self.refused(peel.label, {"work": work}, "test", {"000": view}, {"coat": "coat"})
                    worker.assert_not_called()

    def test_peel_label_retry_preserves_worker_files_and_reuses_done(self):
        import peel
        view = picture(self.root / "source.png")

        def fake_segment(items, **kwargs):
            picture(Path(items[0]["out"]) / "coat.png", "white")
            return [], {"count": 1}

        def run(command, **kwargs):
            peel.label_now(command[-1])
            return SimpleNamespace(returncode=0, stdout="ok")

        with (patch.dict(sys.modules, gpu_cards=SimpleNamespace(bind=lambda: None),
                         segment=SimpleNamespace(segment_batch=fake_segment)),
              patch.object(peel.callers, "environment", return_value={}),
              patch.object(peel.subprocess, "run", side_effect=run) as worker):
            args = ({"work": self.out}, "test", {"000": view}, {"coat": "coat"})
            self.assertEqual(peel.label(*args)["000"]["coat"].min(), 255)
            folder = peel.scratch(args[0]) / "found/test"
            (folder / "done").unlink()
            peel.label(*args)
            peel.label(*args)
            self.assertEqual(worker.call_count, 2)
            for name in ("000/coat.png", "done"):
                with self.subTest(edited=name):
                    target = folder / name
                    original = target.read_bytes()
                    try:
                        if name == "done":
                            target.write_text("edited")
                        else:
                            picture(target, "black")
                        self.refused(peel.label, *args)
                        self.assertEqual(worker.call_count, 2)
                    finally:
                        target.write_bytes(original)
            self.assertEqual(peel.label(*args)["000"]["coat"].min(), 255)
            self.assertEqual(worker.call_count, 2)
            (folder / "runtime.json").write_text("edited")
            self.refused(peel.label_now, folder / "ask.json")

    def test_peel_draft_archive_and_preview_are_owned(self):
        import numpy as np
        import peel
        self.peel("original.png", "--sheet")
        engine = peel.Peel(peel.load(self.root / "figure.json"))
        self.addCleanup(engine.side.shutdown)
        pixels = np.zeros((48, 32, 3), "uint8")
        mask = pixels[..., 0] > 0
        trial = dict(seed=1, res=pixels, off=mask, allowed=mask, still=mask, pic="image", facts={}, notes=[], lbl={})
        archive = engine.offer(0, "000", 1)
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(b"unrelated")
        preview = picture(engine.at(0) / "drafts_000.png")
        with self.subTest("archive"):
            self.refused(engine.store, 0, "000", trial)
        with self.subTest("preview"):
            self.refused(peel.offers, pixels, [], mask, preview)

    def test_peel_retry_never_moves_a_foreign_stage_file(self):
        import peel
        self.peel("original.png", "--sheet")
        engine = peel.Peel(peel.load(self.root / "figure.json"))
        self.addCleanup(engine.side.shutdown)
        self.refused(engine.move_away, 0, "000", self.out / "aside")

    def test_whole_refuses_a_declared_without_alias(self):
        run = self.peel("original.png", "--whole", "coat")
        target = picture(self.out / "2-layers/coat/inside_000.png")
        (self.root / "alias.png").symlink_to(target)
        path = self.root / "figure.json"
        data = json.loads(path.read_text())
        data["layers"][0]["without"] = {"000": "alias.png"}
        path.write_text(json.dumps(data))
        self.refused(run)

    def test_peel_job_handoff_preserves_an_unrelated_file(self):
        import peel
        figure = {"work": self.out, "figure": "test"}
        old = self.root / "input/peel/test-example.json"
        old.parent.mkdir(parents=True)
        old.write_text("original")
        source = picture(self.root / "source.png")
        done = SimpleNamespace(returncode=0, stdout='{"ok":true,"results":{"first":"result"}}')
        with (patch.object(peel, "ROOT", self.root),
              patch("paths.cli_command", return_value=["offline"]),
              patch.object(peel.subprocess, "run", return_value=done)):
            peel.art(figure, "example", [{"id": "first", "input": str(source)}])
        self.assertEqual(old.read_text(), "original")
        copy = next(old.parent.glob("*.png"))
        self.assertEqual(copy.read_bytes(), source.read_bytes())

    def test_sheet_never_replaces_declared_input(self):
        self.refused(self.peel("2-layers/sheet.png", "--sheet"))

    def test_whole_refuses_unrecorded_stale_image(self):
        run = self.peel("original.png", "--whole", "coat")
        run()
        picture(self.out / "2-layers/coat/inside_000.png")
        self.refused(run)

    def test_peel_sheet_refresh_requires_unchanged_output(self):
        run = self.peel("original.png", "--sheet")
        run()
        run()
        picture(self.out / "2-layers/sheet.png", "blue")
        self.refused(run)

    def test_only_unchanged_optional_pictures_can_be_retired(self):
        import numpy as np
        import peel
        for name in ("inside_000.png", "shadow_000.png", "coat_000_mended.png"):
            path = self.out / name
            pixels = np.zeros((32, 48, 4), dtype="uint8")
            peel._optional(path, pixels)
            peel._optional(path)
            self.assertFalse(path.exists())
            peel._optional(path, pixels)
            picture(path)
            self.refused(peel._optional, path)

    def sweep(self):
        import liked_sweep
        self.enterContext(patch.object(liked_sweep, "IsolatedWorker"))
        for name in ("corpus.jsonl", "sweep_time.jsonl"):
            (self.root / name).touch()
        return lambda: liked_sweep.report(self.root, self.out, "fixture")

    def test_report_refuses_unowned_files(self):
        run = self.sweep()
        for name in ("results.jsonl", "flagged.html", "REPORT.md", "summary.json"):
            (self.out / name).write_text("original")
        self.refused(run)

    def test_report_preflights_last_link_before_first_write(self):
        run = self.sweep()
        note = self.root / "keep"
        note.write_text("original")
        (self.out / "summary.json").symlink_to(note)
        self.refused(run)

    def test_report_preflights_root_outputs_too(self):
        run = self.sweep()
        (self.root / "image_sources.jsonl").write_text("original")
        self.refused(run)

    def test_standalone_sample_page_preserves_foreign_html(self):
        import liked_sweep
        (self.out / "flagged.html").write_text("original")
        with patch.object(liked_sweep, "IsolatedWorker"):
            self.refused(liked_sweep.sample_page, self.root, self.out, [])

    def test_repeat_report_and_protect_edited_files(self):
        run = self.sweep()
        run()
        run()
        (self.out / "REPORT.md").write_text("edited")
        self.refused(run)

    def collision(self, ext):
        import set_registry as registry
        registry.init(self.out)
        recipe = self.root / "recipe.json"
        recipe.write_text('{"steps":[]}')
        registry.add_candidate(self.out, "item", image=picture(self.root / "a.png"), recipe_file=recipe)
        new = picture(self.root / "b.png", "blue")
        digest = registry.sha256_file(new)[:12]
        (self.out / f"candidates/item/0003-{digest}{ext}").write_text("occupied")
        self.refused(registry.add_candidate, self.out, "item", image=new, recipe_file=recipe)

    def test_candidate_image_collision_keeps_active_pair(self):
        self.collision(".png")

    def test_candidate_recipe_collision_keeps_active_pair(self):
        self.collision(".recipe.json")

    def test_candidate_cannot_retire_its_own_source(self):
        import set_registry as registry
        registry.init(self.out)
        result = registry.add_candidate(self.out, "item", image=picture(self.root / "a.png"))
        self.refused(registry.add_candidate, self.out, "item", image=self.out / result["candidate_image"])

    def test_three_imports_return_to_prior_extension(self):
        import set_registry as registry
        registry.init(self.out)
        for path, colour in (("a.png", "red"), ("b.jpg", "blue"), ("c.png", "green")):
            source = picture(self.root / path, colour)
            registry.import_slot(self.out, "item", image=source, not_rebuildable=True)
            entry = registry.load(self.out)[2]["slots"]["item"]
            self.assertEqual((self.out / entry["image"]).read_bytes(), source.read_bytes())
        self.assertEqual(len(entry["archive"]), 2)
        self.assertEqual((self.out / entry["archive"][0]["image"]).read_bytes(), (self.root / "a.png").read_bytes())

    def test_prior_extension_with_local_edits_is_not_replaceable(self):
        import set_registry as registry
        registry.init(self.out)
        for path in ("a.png", "b.jpg"):
            registry.import_slot(self.out, "item", image=picture(self.root / path), not_rebuildable=True)
        picture(self.out / "images/item.png", "green")
        self.refused(registry.import_slot, self.out, "item", image=picture(self.root / "c.png"), not_rebuildable=True)

    def test_preview_matching_personal_file_and_invalid_json_is_unowned(self):
        import sheet
        latest = picture(self.out / "latest.png")
        (self.out / "personal-photos.png").write_bytes(latest.read_bytes())
        (self.out / "personal-photos.json").write_text("invalid")
        layout = {"columns": ["one"], "rows": [{"cells": [""]}], "cell_height": 64}
        self.refused(sheet.build, layout, self.out, self.root, now=datetime(2024, 1, 2))

    def test_character_page_requires_ownership(self):
        import six_page
        (self.out / "character.json").write_text('{"id":"fixture"}')
        (self.out / "page.html").write_text("original")
        self.refused(six_page.write, self.out, [], "")

    def test_character_page_allows_rebuild_then_protects_edit(self):
        import six_page
        (self.out / "character.json").write_text('{"id":"fixture"}')
        page = six_page.write(self.out, [], "one")
        six_page.write(self.out, [], "two")
        self.assertIn("two", page.read_text())
        page.write_text("edited")
        self.refused(six_page.write, self.out, [], "three")

    def test_recovery_preserves_foreign_json_and_pose(self):
        from capabilities.dress_stack import restart
        (self.out / "captured.json").write_text('{"front":"pose"}')
        (self.out / "binding.json").write_text('{"camera":{}}')
        (self.out / "pose.npz").write_bytes(b"synthetic")
        recovered = self.out / "recovered"
        recovered.mkdir()
        for name in ("binding.json", "pose-graphics.json"):
            (recovered / name).write_text("original")
        with patch("capabilities.objectfit.run.render_proofs"):
            self.refused(restart.recover_pictures, self.out)

    def test_work_marker_alone_does_not_own_unrelated_cache_files(self):
        from capabilities.refsheet import run as refsheet
        char = self.root / "character.json"
        char.write_text('{"seed":42}')
        key = hashlib.sha256(char.read_bytes() + b"42").hexdigest()[:20]
        cache = self.root / "output/sheets" / key
        cache.mkdir(parents=True)
        (cache / ".artpipe-work").write_text("refsheet")
        (cache / "progress.json").write_text("original")

        def build(person, given, work, dest, *args, **kwargs):
            refsheet.save(work / "progress.json", {})
            picture(dest / "sheet.png")

        with patch.object(refsheet, "code_root", self.root), patch.object(refsheet, "build", side_effect=build):
            self.refused(refsheet.run, {"character": str(char), "work": "output/sheets"}, self.out, Path, None)

    def test_reentering_a_work_folder_does_not_adopt_added_files(self):
        import owned_paths
        cache = owned_paths.work_folder(self.root, "private", "refsheet")
        (cache / "progress.json").write_text("original")
        self.refused(owned_paths.work_folder, self.root, "private", "refsheet")

    def test_wardrobe_edits_and_retry_keep_the_work_checkpoint_valid(self):
        from owned_paths import managed_work
        import paths
        import six_rows
        import six_run
        (self.out / "character.json").write_text('{"id":"fixture"}')
        with patch.object(paths, "code_root", self.root), patch.object(six_run, "code_root", self.root):
            copies = self.root / six_run.stage(self.out, "1-sheet")
            with managed_work(copies, "_wardrobe", "wardrobe") as work:
                book = work / "list.json"
                book.write_text(json.dumps({"answer": [{"id": "coat"}], "grown": [], "like": {"coat": {}}}))
            six_rows.fix(self.out, "coat", "openings=neck")
            with managed_work(copies, "_wardrobe", "wardrobe"):
                self.assertEqual(json.loads(book.read_text())["like"]["coat"]["openings"], ["neck"])
            six_run.again(self.out, "2-layers")
            with managed_work(copies, "_wardrobe", "wardrobe"):
                self.assertTrue(book.with_name("list-before.json").is_file())
                self.assertFalse(book.exists())
