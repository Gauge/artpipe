"""Exercise reusable command outputs only in isolated synthetic folders."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))


class Outputs(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.work = self.home / "work"
        self.work.mkdir()

    def original(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")
        return path

    def untouched(self, path):
        self.assertTrue(path.is_file(), path)
        self.assertEqual(path.read_bytes(), b"keep")

    def release(self):
        release = self.home / "source"
        rel = Path("2-layers/coat/without_000.png")
        self.original(release / rel)
        (release / "character.json").write_text('{"layers":[{"id":"coat"}]}')
        return release, rel

    def test_stale_layer_input_through_directory_link(self):
        import item_stage
        release, rel = self.release()
        item_stage.stage(self.work, release)
        outside = self.home / "elsewhere"
        (self.work / rel.parent).rename(outside)
        (self.work / rel.parent).symlink_to(outside, target_is_directory=True)
        (release / rel).rename(release / rel.parent / "seen_000.png")
        with self.assertRaises(ValueError):
            item_stage.stage(self.work, release)
        self.untouched(outside / rel.name)
        self.assertFalse((outside / "seen_000.png").exists())

    def test_no_adoption_of_identical_unstaged_input(self):
        import item_stage
        release, rel = self.release()
        self.original(self.work / rel)
        with self.assertRaises(ValueError):
            item_stage.stage(self.work, release)
        self.untouched(self.work / rel)
        self.assertFalse((self.work / "character.json").exists())

    def test_release_manifest_cannot_select_arbitrary_stale_file(self):
        import item_stage
        release, _ = self.release()
        item_stage.stage(self.work, release)
        record = self.work / "2-layers/_work/released-input.json"
        doc = json.loads(record.read_text())
        original = self.original(self.work / "personal.txt")
        doc["files"][original.name] = item_stage.digest(original)
        record.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            item_stage.stage(self.work, release)
        self.untouched(original)

    def test_cache_miss_does_not_clear_a_foreign_folder(self):
        import layer_fill_model as layer
        step = {"id": "paint"}
        note = self.original(self.work / layer.step_key(step) / "note")
        payload = self.home / "render"
        payload.mkdir()
        run = layer.cached_runner(lambda *_: ({"paint": {"state": "ok"}}, {"paint": payload}), self.work)
        with self.assertRaises(ValueError):
            run([step], 7)
        self.untouched(note)

    def test_refcheck_never_claims_an_old_report(self):
        import refcheck
        note = self.original(self.work / "pass-0/report.json")
        with patch.object(refcheck, "check_all", side_effect=ValueError("stop")):
            with self.assertRaises(ValueError):
                refcheck.run({}, self.work)
        self.untouched(note)

    def test_damaged_registry_cannot_delete_another_slot_or_recipe(self):
        import set_registry as registry
        for i, route in enumerate(("alias", "parent", "other", "recipe")):
            with self.subTest(route=route):
                base = self.work / str(i)
                original = self.original(base / "candidates/other/0001-aaaaaaaaaaaa.png")
                folder = base / "candidates/one"
                folder.mkdir()
                link = folder / "0001-aaaaaaaaaaaa.png"
                if route == "alias":
                    link.symlink_to(original)
                    name = link.relative_to(base)
                elif route == "parent":
                    name = Path("candidates/one/../other") / original.name
                else:
                    name = original.relative_to(base)
                record = {"sha256": "a"*64, "image": name.as_posix()}
                if route == "recipe":
                    record = {"sha256": "a"*64, "recipe": {"file": name.as_posix()}}
                with self.assertRaises(ValueError):
                    registry._archive_record(base, "one", {}, record, reason="superseded", status="candidate")
                self.untouched(original)

    def test_sheet_preflights_sidecars_and_inputs(self):
        from PIL import Image
        import sheet
        picture = self.work / "source.png"
        Image.new("RGB", (6, 8)).save(picture)
        saved = picture.read_bytes()
        layout = {"columns": ["one"], "rows": [{"cells": [picture.name]}], "cell_height": 64}
        for name in ("source.png", "other.json", "latest.jpg"):
            with self.subTest(name=name):
                if name != "source.png":
                    self.original(self.work / name)
                out = {"source.png": picture, "other.json": self.work / "other.png", "latest.jpg": self.work}[name]
                with self.assertRaises(ValueError):
                    sheet.build(layout, out, self.work)
                self.assertEqual(picture.read_bytes(), saved)
                self.assertFalse((self.work / "other.png").exists())

    def test_inspection_never_overwrites_output_alias(self):
        import image_inspect
        source = self.original(self.work / "source")
        out = self.work / "report.json"
        out.hardlink_to(source)
        with patch.object(image_inspect, "list_checks", return_value={}):
            with self.assertRaises(ValueError):
                image_inspect.inspect(SimpleNamespace(list_checks=True, out=out))
        self.untouched(source)

    def test_auto_prepare_never_clears_unmarked_sandbox(self):
        import comfy_sandbox as sandbox
        base = sandbox._paths(self.work)[0]
        note = self.original(base / "personal")
        with (patch.object(sandbox.env, "_clean", return_value=({}, "")),
              patch.object(sandbox, "listening", return_value=False),
              patch.object(sandbox.env, "_checkout", side_effect=ValueError("stop"))):
            with self.assertRaises((KeyError, ValueError)):
                sandbox.prepare(self.work)
        self.untouched(note)

    def test_recovery_never_unlinks_a_foreign_pose(self):
        from capabilities.dress_stack import restart
        stack = self.work
        (stack / "captured.json").write_text('{"front":"pose"}')
        (stack / "binding.json").write_text('{"camera":{}}')
        (stack / "pose.npz").write_bytes(b"generated")
        note = self.original(stack / "recovered/pose.npz")
        with patch("capabilities.objectfit.run.render_proofs"):
            with self.assertRaises(ValueError):
                restart.recover_pictures(stack)
        self.untouched(note)

    def test_peel_refresh_preserves_unrelated_label_files(self):
        import peel
        import numpy as np
        data = dict(work=self.work, layers=[{"id":"coat"}], views={}, body={}, who="", figure="")
        engine = peel.Peel(data)
        self.addCleanup(engine.side.shutdown)
        note = self.original(self.work / "2-layers/coat/labels/000/private.txt")
        engine.keep(0, "000", np.zeros((2, 2, 3), np.uint8), {})
        self.untouched(note)

    def test_peel_rejects_layer_path_escape(self):
        import peel
        with self.assertRaises(ValueError):
            peel.Peel(dict(work=self.work, layers=[{"id":"../../outside"}], views={}, body={}, who="", figure=""))

    def test_corrupt_cache_index_cannot_unlink_an_unrelated_archive(self):
        import layer_saves
        note = self.original(self.work / "arrays/my.npz")
        with self.assertRaises(ValueError):
            layer_saves.Saves(self.work)._unpack({"$array": "../my"})
        self.untouched(note)

    def test_legacy_scratch_name_is_not_an_invitation_to_overwrite(self):
        import main
        import six_steps
        import os
        for writer, name in ((main.write, "state.tmp"), (six_steps.write, f"state.json.{os.getpid()}.part")):
            with self.subTest(writer=writer):
                keep = self.original(self.work / name)
                writer(self.work / "state.json", {"step": 2})
                self.untouched(keep)

    def test_krita_export_cannot_remove_the_source(self):
        import layer_import
        keep = self.original(self.work / "krita_reexport.ora")
        with patch.object(layer_import, "_run", return_value=(1, "")):
            with self.assertRaises((ValueError, RuntimeError)):
                layer_import.read_krita(keep, [], self.work)
        self.untouched(keep)

    def test_report_refresh_requires_all_its_own_files(self):
        import refbrief_check as rc
        note = self.original(self.work / "check.json")
        with (patch.object(rc.refbrief, "load", return_value={}),
              patch.object(rc.refbrief, "brief_path", return_value=self.home / "brief.json"),
              patch.object(rc, "plan", return_value={"hands": None, "style": None}),
              patch.object(rc, "ref_crops", return_value={}),
              patch.object(rc, "phrases", return_value={})):
            with self.assertRaises(ValueError):
                rc.check(self.home, [], out=self.work, masks_from={}, embed_fn=False)
        self.untouched(note)

    def test_recolour_cannot_replace_its_own_input(self):
        import refbrief_check as rc
        import numpy as np
        from PIL import Image
        image = self.work / "source.png"
        Image.new("RGBA", (8, 8), "red").save(image)
        before = image.read_bytes()
        with (patch.object(rc.refbrief, "load", return_value={}),
              patch.object(rc.refbrief, "brief_path", return_value=self.home / "brief.json"),
              patch.object(rc, "plan", return_value={}),
              patch.object(rc, "figure_mask", return_value=np.ones((8, 8), bool)),
              patch.object(rc, "recolour", return_value=(np.zeros((8, 8, 4), np.uint8), {}, []))):
            with self.assertRaises(ValueError):
                rc.fix_colours(self.home, image, image, masks_from={})
        self.assertEqual(image.read_bytes(), before)

    def test_disagreement_cannot_overwrite_either_view(self):
        import refset_rotation
        from PIL import Image
        image = self.work / "source.png"
        Image.new("RGB", (32, 32), "red").save(image)
        before = image.read_bytes()
        with patch.object(refset_rotation, "row_disagreement", return_value={"ok": True}):
            with self.assertRaises(ValueError):
                refset_rotation.main(["disagree", str(image), str(image), "--json", str(image)])
        self.assertEqual(image.read_bytes(), before)

    def test_mannequin_sidecar_is_checked_before_writing_an_image(self):
        import mannequin
        import numpy as np
        out = self.original(self.work / "keypoints.json")
        result = {name: np.zeros((4, 4), np.uint8) for name in mannequin.PASSES}
        result.update(panels=[], keypoints={}, scale=1., ground=1.)
        with self.assertRaises(ValueError):
            mannequin.save(result, self.work)
        self.untouched(out)
        self.assertFalse(list(self.work.glob("*.png")))

    def test_garment_export_cannot_replace_an_existing_target(self):
        import dress_weights
        out = self.original(self.work / "existing.blend")
        with patch.object(dress_weights, "run_blender", side_effect=AssertionError("would render")):
            with self.assertRaises(ValueError):
                dress_weights.run(self.work / "source.blend", out, "Body", ["Coat"])
        self.untouched(out)

    def test_dress_rebuild_keeps_old_cache_inputs(self):
        from capabilities.dress_stack import run
        root = self.work / "input"
        note = self.original(root / "2-layers/coat/drawing.png")
        with self.assertRaises(FileNotFoundError):
            run.prepare(root, self.work, [], self.home, self.work, "stub")
        self.assertTrue(any(p.read_bytes() == b"keep" for p in self.work.rglob(note.name)))

    def test_refsheet_never_writes_through_a_linked_work_component(self):
        import hashlib
        from capabilities.refsheet import run as refsheet
        char = self.home / "character.json"
        char.write_text('{"seed":42}')
        key = hashlib.sha256(char.read_bytes() + b"42").hexdigest()[:20]
        alias = self.home / "output/sheets" / key
        alias.parent.mkdir(parents=True)
        outside = self.home / "output/other"
        outside.mkdir()
        alias.symlink_to(outside, target_is_directory=True)
        note = self.original(outside / "given")
        with (patch.object(refsheet, "code_root", self.home),
              patch.object(refsheet, "build", side_effect=AssertionError("would write to another folder"))):
            with self.assertRaises(ValueError):
                refsheet.run({"character": str(char), "work": "output/sheets"}, self.work, Path, None)
        self.untouched(note)

    def test_piece_cache_alias_cannot_write_to_input(self):
        from capabilities.dress_stack import cache
        source = self.original(self.work / "drawing")
        target = self.original(self.work / "target")
        key = cache.signature({}, [source])
        slot = self.work / "pieces" / key
        slot.mkdir(parents=True)
        (slot / "0").hardlink_to(source)
        with self.assertRaises(ValueError):
            cache.cached(self.work, {}, [source], [target], lambda: target.write_bytes(b"would replace"))
        self.untouched(source)

    def test_unmarked_output_blocks_layer_check(self):
        import layer_check
        note = self.original(self.work / "numbers.json")
        with (patch.object(layer_check.lm, "read"),
              patch.object(layer_check, "numbers", side_effect=AssertionError("would measure"))):
            args = SimpleNamespace(layerset="", joints="", source="", out=self.work)
            with self.assertRaises(ValueError):
                layer_check.command(args)
        self.untouched(note)

    def test_source_input_cannot_be_replaced_by_a_registry_init(self):
        import set_registry
        from PIL import Image
        source = self.home / "other.png"
        Image.new("RGB", (10, 10)).save(source)
        note = self.original(self.work / "inputs/source.png")
        with self.assertRaises(ValueError):
            set_registry.init(self.work, source_image=source)
        self.untouched(note)

    def test_fresh_registration_accepts_repeated_generated_preview(self):
        import sheet
        from datetime import datetime
        layout = {"columns": ["one"], "rows": [{"cells": [""]}], "cell_height": 64}
        for day in (1, 2):
            sheet.build(layout, self.work, self.work, now=datetime(2024, 1, day))
        self.assertEqual((self.work / "latest.png").read_bytes(), (self.work / "20240102-000000.png").read_bytes())

    def test_locked_download_resume_rejects_linked_partials(self):
        import fetch
        import hashlib
        import qwen_env
        keep = self.original(self.work / "input")
        dest = self.work / "weights"
        dest.with_suffix(".partial").hardlink_to(keep)
        row = dict(path=dest.name, bytes=6, sha256=hashlib.sha256(b"abcdef").hexdigest(),
                   url="https://huggingface.co/example/fixture")
        with self.subTest("weights"), patch.multiple(fetch, ROOT=self.work, runtime_home=self.work,
                                                    runtime_path=lambda name: self.work / name):
            with patch.object(fetch.requests, "get", side_effect=AssertionError("would resume")):
                with self.assertRaises(ValueError):
                    fetch.download(row)
        with self.subTest("optional runtime"), patch.object(qwen_env.env, "_run", side_effect=AssertionError("would resume")), \
                patch.object(qwen_env.env, "environment", return_value={}):
            with self.assertRaises(ValueError):
                qwen_env._get(self.work, "https://example.invalid/archive", dest, row["sha256"])
        self.untouched(keep)

    def test_corpus_fetch_preserves_existing_redirected_extension(self):
        import io
        import gap_corpus
        keep = self.original(self.work / "images/12.webp")
        data = io.BytesIO(b"x" * 1200)
        data.headers = {"Content-Type": "image/webp"}
        with patch.object(gap_corpus.urllib.request, "urlopen", return_value=data):
            with self.assertRaises(ValueError):
                gap_corpus._download_one(self.work, {"id": 12, "url": "https://example.invalid/view.jpg"})
        self.untouched(keep)

    def test_corpus_id_cannot_select_an_output_outside_images(self):
        import gap_corpus
        with patch.object(gap_corpus.urllib.request, "urlopen", side_effect=AssertionError("would download")):
            with self.assertRaises(ValueError):
                gap_corpus._download_one(self.work, {"id": "../keep", "url": "https://example.invalid/view.jpg"})

    def test_cli_reports_cannot_target_the_reviewed_file(self):
        import hand_check
        import refset_poseagree
        import standard_reviewer
        from PIL import Image
        for name in ("hands", "angles", "reviewer"):
            with self.subTest(name=name):
                image = self.work / f"{name}.png"
                Image.new("RGB", (4, 4)).save(image)
                before = image.read_bytes()
                with (patch.object(hand_check, "measure", return_value={"ok": True}),
                      patch.object(refset_poseagree, "measure", return_value={}),
                      patch.object(refset_poseagree, "verdict", return_value={}),
                      patch.object(standard_reviewer, "ReviewerClient") as client):
                    client.return_value.review_view.return_value = {"ok": True}
                    with self.assertRaises(ValueError):
                        args = [str(image), "--out", str(image)]
                        if name == "hands":
                            hand_check.main(args)
                        elif name == "angles":
                            refset_poseagree.main([str(image), *args])
                        else:
                            standard_reviewer.main([*args, "--no-log"])
                self.assertEqual(image.read_bytes(), before)

    def test_embedding_output_accounts_for_the_automatic_suffix(self):
        import gap_embed
        import numpy as np
        source = self.original(self.work / "paths.npy")
        with (patch.object(gap_embed, "embed_images", return_value=np.ones((1, 2))),
              patch.object(sys, "argv", ["gap_embed", "embed-list", "--list", str(source),
                                         "--out", str(source.with_suffix(""))])):
            with self.assertRaises(ValueError):
                gap_embed.main()
        self.untouched(source)
