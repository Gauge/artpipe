"""Regression tests for second-review findings on merged Artpipe 1.0 edits."""
from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import contract  # noqa: E402
import edit_drafts  # noqa: E402
import layer_fill_shared  # noqa: E402
import main  # noqa: E402
import own_model  # noqa: E402
import removal_alike  # noqa: E402
import remove_shared  # noqa: E402
import runs  # noqa: E402
import visual  # noqa: E402
import whole_edit  # noqa: E402


def _offline_run_patches(root: Path):
    return [
        mock.patch.object(main, "ROOT", root),
        mock.patch.object(main, "OUT", root / "output" / "artpipe"),
        mock.patch("installation.Plan.require", lambda self: None),
        mock.patch("ways.require_card", lambda *a, **kw: None),
        mock.patch("ways.require_ram", lambda *a, **kw: None),
        mock.patch("comfy_graphs.preflight", lambda *a, **kw: {"ok": True}),
        mock.patch("main.diagnostic_hardware", lambda *a, **kw: {"devices": [{"type": "cuda", "vram_total": 24 * 2**30}]}),
        mock.patch("model_registry.Verifier.verify", lambda self, rows: ([], [])),
    ]


class TestEditReviewMends(unittest.TestCase):
    def test_edit_drafts_batch_size_runs_and_bundles_without_batch_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            src = tp / "src.png"
            src_arr = np.full((128, 128, 4), [110, 130, 150, 255], np.uint8)
            Image.fromarray(src_arr, "RGBA").save(src)
            dft_arr = src_arr.copy()
            dft_arr[20:40, 20:40, :3] = [220, 40, 40]
            dft_p = tp / "dft.png"
            Image.fromarray(dft_arr, "RGBA").save(dft_p)

            step = {
                "id": "add1", "kind": "edit", "operation": "add", "keep_unchanged": True,
                "edit_model": "klein-4b", "batch_size": 2,
                "input": "src.png", "prompt": "Add one red square on the left.", "seed": 17,
            }
            self.assertEqual(runs.bundle_files([step])["add1"], ["pass-01.png"])
            self.assertFalse(any("batch/0002" in k for k in contract.declaration(step, {})["outputs"]))

            def fake_draw(st, source, dest, resolve, priority):
                drawn = {}
                for i in (1, 2):
                    folder = dest / "drafts" / f"whole_{i}"
                    folder.mkdir(parents=True, exist_ok=True)
                    row = {"id": f"whole_{i}", "engine": "klein-4b", "prompt": st["prompt"], "seed": 16 + i, "own_words": True}
                    drawn[folder] = (row, dft_p)
                return drawn, []

            with contextlib.ExitStack() as stack:
                for p in _offline_run_patches(tp):
                    stack.enter_context(p)
                stack.enter_context(mock.patch.object(edit_drafts, "draw", side_effect=fake_draw))
                res = main.run({"steps": [step]})
            self.assertTrue(res["ok"], res)
            self.assertIn("add1", res["results"])

    def test_rejoin_pick_resolves_picked_draft_in_needs_finder_and_honours_box_choice(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            base = tp / "add1"
            (base / "drafts" / "whole_1").mkdir(parents=True)
            (base / "drafts" / "whole_2").mkdir(parents=True)
            src_arr = np.full((64, 64, 4), [100, 120, 140, 255], np.uint8)
            dft_arr = src_arr.copy()
            dft_arr[8:24, 8:24, :3] = [220, 50, 50]
            src_im = Image.fromarray(src_arr, "RGBA")
            src_p = tp / "src.png"
            src_im.save(src_p)
            src_im.save(base / "raw_edit.png")
            src_im.save(base / "drafts" / "whole_1" / "raw_edit.png")
            Image.fromarray(dft_arr, "RGBA").save(base / "drafts" / "whole_2" / "raw_edit.png")
            Image.new("L", (64, 64), 255).save(base / "draft_mask.png")
            Image.new("L", (64, 64), 255).save(base / "drafts" / "whole_1" / "draft_mask.png")
            m1 = np.zeros((64, 64), np.uint8)
            m1[8:24, 8:24] = 255
            Image.fromarray(m1, "L").save(base / "drafts" / "whole_2" / "m1.png")

            digest = remove_shared._source_digest(src_im)
            w1_doc = {"op": "add", "source_digest": digest, "draft_target": {"found": True, "label": "hat"}, "places": []}
            w2_doc = {
                "op": "add", "source_digest": digest,
                "draft_target": {
                    "found": False, "label": "hat", "multiple_instances": True,
                    "box_candidates": [{"number": 1, "box": [8, 8, 24, 24], "mask": "m1.png"}],
                },
                "needs_answer": "Nothing was joined.",
                "places": [{"mark": "P1", "number": 1, "box": [32, 32, 48, 48]}],
            }
            (base / "drafts" / "whole_1" / "changes.json").write_text(json.dumps(w1_doc))
            (base / "drafts" / "whole_2" / "changes.json").write_text(json.dumps(w2_doc))
            top_doc = {
                **w1_doc,
                "proposal": "whole_1",
                "candidates": [
                    {"id": "whole_1", "number": 1, "engine": "klein-4b", "seed": 17, "needs_answer": None},
                    {"id": "whole_2", "number": 2, "engine": "klein-4b", "seed": 18, "needs_answer": "Nothing was joined."},
                ],
            }
            (base / "changes.json").write_text(json.dumps(top_doc))

            step_p1 = {
                "id": "rj1", "kind": "edit", "operation": "add", "keep_unchanged": True,
                "rejoin": str(base / "changes.json"), "pick": 2, "goes_too": ["P1"],
            }
            self.assertFalse(remove_shared.needs_finder(step_p1))

            step_search = {
                "id": "rj2", "kind": "edit", "operation": "add", "keep_unchanged": True,
                "rejoin": str(base / "changes.json"), "pick": 2, "new_element": "hat",
            }
            self.assertTrue(remove_shared.needs_finder(step_search))

            step_choice = {
                "id": "rj3", "kind": "edit", "operation": "add", "keep_unchanged": True,
                "rejoin": str(base / "changes.json"), "pick": 2, "box_choice": 1,
            }
            self.assertFalse(remove_shared.needs_finder(step_choice))
            out_p = remove_shared.run(step_choice, tp / "out_b3", src_im, src_p, None, None, None)
            self.assertTrue(out_p.is_file())
            joined = np.asarray(Image.open(out_p).convert("RGB"))
            self.assertGreater(int(np.any(joined[8:24, 8:24] != src_arr[8:24, 8:24, :3], axis=2).sum()), 100)

    def test_add_difference_outline_persists_draft_mask_for_rejoin(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            h, w = 128, 128
            src = np.full((h, w, 4), [110, 130, 150, 255], np.uint8)
            dft = src.copy()
            dft[16:40, 16:40, :3] = [220, 40, 40]
            dft[80:92, 80:92, :3] = [60, 70, 80]
            src_im, dft_im = Image.fromarray(src, "RGBA"), Image.fromarray(dft, "RGBA")
            src_p, dft_p = tp / "src.png", tp / "dft.png"
            src_im.save(src_p)
            dft_im.save(dft_p)

            first_dir = tp / "first"
            first_dir.mkdir()
            digest = remove_shared._source_digest(src_im)
            whole_selection = (
                src_im, None, None, {"source": "none", "op": "add", "label": "added thing"},
                [], None, None, [], [], [], [], [], {"target": None, "stays": [], "goes_too": []}, digest,
            )
            step1 = {"id": "add1", "kind": "edit", "operation": "add", "keep_unchanged": True, "input": str(src_p), "seed": 17}
            visual._join_edit_drafts(step1, first_dir, Path, mock.Mock(priority=3), "auto", whole_selection, {first_dir: dft_p})
            self.assertTrue((first_dir / "draft_mask.png").is_file())

            rejoin_dir = tp / "rejoin"
            step2 = {
                "id": "rj", "kind": "edit", "operation": "add", "keep_unchanged": True,
                "input": str(src_p), "rejoin": str(first_dir / "changes.json"),
                "goes_too": [{"box": [78, 78, 94, 94], "box_mode": "box"}], "seed": 17,
            }
            self.assertFalse(remove_shared.needs_finder(step2))
            out_p = remove_shared.run(step2, rejoin_dir, src_im, src_p, None, None, None)
            rj_rgb = np.asarray(Image.open(out_p).convert("RGB"))
            obj_changed = int(np.any(rj_rgb[16:40, 16:40] != src[16:40, 16:40, :3], axis=2).sum())
            self.assertGreater(obj_changed, 400)

    def test_edit_drafts_records_model_seed_and_licences_across_publish_select_and_rejoin(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            src_arr = np.full((64, 64, 4), [100, 120, 140, 255], np.uint8)
            dft_arr = src_arr.copy()
            dft_arr[12:28, 12:28, :3] = [220, 60, 60]
            src_im = Image.fromarray(src_arr, "RGBA")
            src_p = tp / "src.png"
            src_im.save(src_p)
            digest = remove_shared._source_digest(src_im)

            pub_dir = tp / "pub"
            d1 = pub_dir / "drafts" / "whole_1"
            d1.mkdir(parents=True)
            Image.fromarray(dft_arr, "RGBA").save(d1 / "pass-01.png")
            Image.fromarray(dft_arr, "RGBA").save(d1 / "raw_edit.png")
            m1 = np.zeros((64, 64), np.uint8)
            m1[12:28, 12:28] = 255
            Image.fromarray(m1, "L").save(d1 / "draft_mask.png")
            (d1 / "changes.json").write_text(json.dumps({
                "op": "add", "source_digest": digest, "changed_share": 0.06, "warnings": [],
                "draft_target": {"found": True, "label": "dot"},
            }))
            drawn = {d1: ({"id": "whole_1", "engine": "flux3-klein", "prompt": "Add one red square.", "seed": 42, "own_words": True}, d1 / "raw_edit.png")}
            edit_drafts.publish(src_im, pub_dir, drawn, [])
            pub_doc = json.loads((pub_dir / "changes.json").read_text())
            self.assertEqual(pub_doc.get("edit_model"), "flux3-klein")
            self.assertEqual(pub_doc.get("seed"), 42)
            self.assertIn("flux3-klein", pub_doc.get("licences") or {})

            # Rejoin with answers (stays) must keep model, seed and licence on the new changes.json
            stay_m = np.zeros((64, 64), np.uint8)
            stay_m[40:56, 40:56] = 255
            stay_p = tp / "stay.png"
            Image.fromarray(stay_m, "L").save(stay_p)
            step = {
                "id": "rj", "kind": "edit", "operation": "add", "keep_unchanged": True,
                "input": str(src_p), "rejoin": str(pub_dir / "changes.json"), "pick": 1,
                "stays": [str(stay_p)],
            }
            remove_shared.run(step, tp / "rj", src_im, src_p, None, None, None)
            rj_doc = json.loads((tp / "rj" / "changes.json").read_text())
            self.assertEqual(rj_doc.get("edit_model"), "flux3-klein")
            self.assertEqual(rj_doc.get("seed"), 42)
            self.assertIn("flux3-klein", rj_doc.get("licences") or {})

    def test_removal_alike_clear_never_overwrites_adjacent_protected_pixels(self):
        src = np.full((64, 64, 3), 120, np.uint8)
        src[20:24, 20:24] = [240, 40, 40]
        src[20:24, 24:28] = [40, 240, 40]
        flecks = np.zeros((64, 64), bool)
        flecks[20:24, 20:24] = True
        protected = np.zeros((64, 64), bool)
        protected[20:24, 24:28] = True
        out, more = removal_alike.clear(src.copy(), src, flecks, keep=protected)
        np.testing.assert_array_equal(out[protected], src[protected])
        self.assertEqual(int((more & protected).sum()), 0)

    def test_edit_drafts_draw_keeps_references_after_own_model_default(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            src = tp / "src.png"
            ref = tp / "ref.png"
            Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(src)
            Image.new("RGBA", (64, 64), (200, 50, 50, 255)).save(ref)
            step = {
                "id": "add1", "kind": "edit", "operation": "add", "keep_unchanged": True,
                "input": str(src), "references": [str(ref)],
                "prompt": "Add one red hat on the left matching the reference.", "seed": 17,
            }

            def find(_p):
                return None, None

            find.resolve = Path
            own_model.apply([step], find)
            self.assertEqual(step.get("edit_model"), "klein-4b")
            captured = []

            def spy_runner(steps, seed, priority=3):
                captured.extend(steps)
                raise RuntimeError("stop")

            dest = tp / "d"
            dest.mkdir()
            with mock.patch.object(layer_fill_shared, "_default_runner", side_effect=spy_runner):
                with self.assertRaises(RuntimeError):
                    edit_drafts.draw(step, Image.open(src), dest, Path, 3)
            self.assertTrue(captured)
            for draft_step in captured:
                self.assertEqual(draft_step.get("references"), [str(ref)])

    def test_unanswered_edit_can_be_used_for_rejoin(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            src = tp / "src.png"
            src_arr = np.full((64, 64, 4), [110, 130, 150, 255], np.uint8)
            Image.fromarray(src_arr, "RGBA").save(src)
            dft_p = tp / "dft_same.png"
            Image.fromarray(src_arr, "RGBA").save(dft_p)

            def fake_draw(step, source, dest, resolve, priority):
                if step["id"] == "s1":
                    raise RuntimeError("boom on s1")
                folder = dest / "drafts" / "whole_1"
                folder.mkdir(parents=True, exist_ok=True)
                row = {"id": "whole_1", "engine": "klein-4b", "prompt": step["prompt"], "seed": 17, "own_words": True}
                return {folder: (row, dft_p)}, []

            doc = {
                "steps": [
                    {"id": "s1", "kind": "edit", "operation": "add", "keep_unchanged": True,
                     "edit_model": "klein-4b", "input": "src.png", "prompt": "Add one hat on the left.", "seed": 17},
                    {"id": "s2", "kind": "edit", "operation": "add", "keep_unchanged": True,
                     "edit_model": "klein-4b", "input": "src.png", "prompt": "Add one cap on the right.", "seed": 18},
                    {"id": "s3", "kind": "edit", "input": "src.png", "canvas": {"size": [64, 64]}, "seed": 19},
                ]
            }
            with contextlib.ExitStack() as stack:
                for p in _offline_run_patches(tp):
                    stack.enter_context(p)
                stack.enter_context(mock.patch.object(edit_drafts, "draw", side_effect=fake_draw))
                with self.assertRaises(RuntimeError) as ctx:
                    main.run(doc)
                single = main.run({"steps": [doc["steps"][1]]})
                self.assertFalse(single["ok"])
                single_run = runs.Run(tp, main.local(single["manifest"]), tp)
            manifest = Path(ctx.exception.manifest)
            record = runs.Run(tp, manifest, tp)
            summary = record.summary()
            self.assertIn("s2", summary.get("unanswered") or {})
            notes = []
            record.remaining(prompt_state=lambda _k: ("error", None), notes=notes)
            self.assertTrue(any("s2 waits for an answer" in n for n in notes), notes)

            with contextlib.ExitStack() as stack:
                for p in _offline_run_patches(tp):
                    stack.enter_context(p)
                for source in (record, single_run):
                    rejoin = f"@{source.folder.name}:s2/changes.json"
                    brief = {"goal": "edit", "input": "src.png", "operation": "add", "keep_unchanged": True,
                             "rejoin": rejoin, "pick": 1, "box": [8, 8, 24, 24], "seed": 18}
                    with self.subTest(source=source.folder.name):
                        plan = main.plan(brief)
                        self.assertTrue(plan["ok"], plan)
                        report = main.local(plan["steps"][0]["rejoin"])
                        self.assertEqual(report, source.folder / "s2/changes.json")
                        self.assertTrue(report.is_file())
                with self.assertRaisesRegex(ValueError, "not a completed step"):
                    main.validate({**brief, "rejoin": f"@{record.folder.name}:s1/changes.json"})
                with self.assertRaisesRegex(ValueError, "not a completed step"):
                    main.validate({**brief, "input": rejoin})

if __name__ == "__main__":
    unittest.main()
