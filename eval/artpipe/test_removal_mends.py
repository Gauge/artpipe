"""Focused unit tests for all 17 removal and shared-join mends (1-7, a-j)."""
from __future__ import annotations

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
import draft_join  # noqa: E402
import job_fit  # noqa: E402
import layer_fill_flat_pixel as lffp  # noqa: E402
import layer_fill_shared as lfs  # noqa: E402
import model_profiles as profiles  # noqa: E402
import paths as art_paths  # noqa: E402
import remove_shared  # noqa: E402
import segment  # noqa: E402
import steer  # noqa: E402
import whole_edit  # noqa: E402


def _striped(h=160, w=200):
    yy, xx = np.mgrid[:h, :w]
    bg = np.full((h, w, 3), (185, 195, 210), dtype=np.uint8)
    bg[(yy // 16) % 2 == 0] = (145, 165, 190)
    return bg


class TestRemovalMends(unittest.TestCase):
    def test_removal_outline_with_a_named_mask_does_not_need_sam(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            Image.new("RGB", (32, 24), (120, 160, 180)).save(root / "source.png")
            mask = Image.new("L", (32, 24))
            mask.paste(255, (8, 6, 24, 18))
            mask.save(root / "mask.png")
            step = {"id": "outline", "kind": "edit", "operation": "remove", "outline_only": True,
                    "input": "source.png", "remove_target": "mask.png", "element": "object"}
            with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"):
                plan = main.plan({"steps": [step]})
                self.assertTrue(plan["ok"], plan)
                self.assertEqual(plan["download_bytes"], 0)
                result = main.run(main.chosen({"steps": [step]}))
            self.assertTrue(result["ok"], result)
            with Image.open(root / result["results"]["outline"]) as image:
                self.assertEqual(image.size, (32, 24))

    def test_01_flat_vector_join_deleted_and_routes_to_general(self):
        self.assertFalse(hasattr(lffp, "flat_vector_join"))
        img = np.full((160, 160, 3), (30, 60, 120), dtype=np.uint8)
        img[:, 80:] = (230, 220, 200)
        info = lffp.detect_fill_style(img)
        self.assertEqual(info["style_mode"], "general")

    def test_02_box_slivers_not_ambiguous_no_pass01_on_multi_and_never_says_box(self):
        h, w = 160, 200
        y, x = np.ogrid[:h, :w]
        box = [30, 30, 150, 130]
        main_obj = (y >= 40) & (y < 120) & (x >= 40) & (x < 110)   # 5600 px
        sliver = (y >= 50) & (y < 58) & (x >= 120) & (x < 126)     # 48 px (< 1%)
        second_obj = (y >= 40) & (y < 110) & (x >= 115) & (x < 145)  # 2100 px (~27%)
        src = _striped(h, w)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            src_p = tp / "src.png"
            Image.fromarray(src).save(src_p)

            # 2a. Dominant piece + tiny sliver is NOT ambiguous, and label is 'marked thing', never 'box'
            def fake_sliver(image, dest, **kw):
                Image.fromarray((main_obj | sliver).astype(np.uint8) * 255).save(dest / "m.png")
                return {"parts": [{"id": "__target__", "found": True, "mask": "m.png"}]}

            with mock.patch.object(segment, "segment_image", side_effect=fake_sliver):
                _, meta = whole_edit.resolve_target_mask(src_p, (w, h), dest=tp / "s1", box=box, predictor=object())
            self.assertFalse(meta.get("multiple_in_box"))
            self.assertEqual(meta.get("minor_slivers_ignored"), 1)
            self.assertEqual(meta["label"], "marked thing")
            self.assertNotEqual(meta.get("label"), "box")

            # 2b. Truly multiple things in box -> outline-preview.png returned, NO pass-01.png written
            def fake_two(image, dest, **kw):
                Image.fromarray((main_obj | second_obj).astype(np.uint8) * 255).save(dest / "m.png")
                return {"parts": [{"id": "__target__", "found": True, "mask": "m.png"}]}

            out_dir = tp / "ambig"
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_two), \
                 mock.patch.object(lfs, "fill_behind", side_effect=AssertionError("must not draw")):
                ret = remove_shared.run(
                    {"kind": "edit", "operation": "remove", "keep_unchanged": True, "behind": "wall", "box": box},
                    out_dir, Image.fromarray(src).convert("RGBA"), src_p, None, None, None,
                )
            self.assertEqual(ret, out_dir / "outline-preview.png")
            self.assertTrue((out_dir / "outline-preview.png").is_file())
            self.assertFalse((out_dir / "pass-01.png").exists())

    def test_box_cannot_choose_a_missing_second_outline(self):
        mark = np.zeros((64, 64), dtype=np.uint8)
        mark[20:45, 25:45] = 255
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(mark).save(Path(tmp) / "mask.png")
            part = {"found": True, "mask": "mask.png"}
            with self.assertRaisesRegex(ValueError, "box_choice=2 is out of range"):
                whole_edit._extract_box_outline_from_part(
                    part, tmp, mark > 0, [25, 20, 45, 45], box_choice=2)

    def test_03_04_cpu_rejoin_needs_no_prompt_and_zero_gpu_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            src_p = tp / "src.png"
            m_p = tp / "stay.png"
            Image.fromarray(_striped(64, 64)).save(src_p)
            Image.new("L", (64, 64), 0).save(m_p)
            (tp / "removal.json").write_text("{}", encoding="utf-8")
            step = {
                "id": "rj", "kind": "edit", "keep_unchanged": True,
                "input": str(src_p), "rejoin": str(tp / "removal.json"),
                "stays": [{"name": "cup", "mask": str(m_p)}], "seed": 17,
            }
            contract.step(step, {}, lambda p: Path(p))
            self.assertEqual(steer.backend(step), "cpu")
            self.assertEqual(profiles.selected([step]), {})
            rows = job_fit.rows(
                [step],
                {"ram_mib": 32768, "ram_available_mib": 16384, "device_resolution": {}},
                [],
                steer.backend,
            )
            self.assertEqual(rows[0]["vram_mib"], 0)
            self.assertEqual(rows[0]["verdict"], "now")

    def test_05_09_audit_dropped_noisy_checks_and_note_count_plus_severity_rank(self):
        self.assertFalse(hasattr(lfs, "_same_outline"))
        self.assertFalse(hasattr(lfs, "_check_pattern_continues"))
        # Severity & count ordering: 0 notes < 1 advisory < 1 severe < 2 severe < 5 notes
        cands = [
            {"id": "five", "mode": "whole", "notes": ["leftover_piece", "changed_outside", "visible_band", "new_colours", "far_change_taken"], "composite": {"fits": True, "ring_mad": 0.1}},
            {"id": "two_sev", "mode": "whole", "notes": ["leftover_piece", "visible_band"], "composite": {"fits": True, "ring_mad": 0.1}},
            {"id": "one_sev", "mode": "whole", "notes": ["visible_band"], "composite": {"fits": True, "ring_mad": 0.2}},
            {"id": "one_adv", "mode": "whole", "notes": ["far_change_taken"], "composite": {"fits": True, "ring_mad": 0.5}},
        ]
        self.assertEqual(min(cands, key=lfs._candidate_sort_key)["id"], "one_adv")
        self.assertEqual(min(cands[:3], key=lfs._candidate_sort_key)["id"], "one_sev")
        self.assertEqual(min(cands[:2], key=lfs._candidate_sort_key)["id"], "two_sev")

    def test_06_describe_edit_has_no_default_engine(self):
        schema = contract.describe()["edit"]
        self.assertNotIn("default_engine", schema)
        self.assertIn("the picture's own model where it fits", schema["choose_model"])
        self.assertIn("fall back to Klein", schema["choose_model"])
        self.assertIn("named by you", schema["defaults"]["engine"])

    def test_07_outside_root_error_tells_user_to_copy_to_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            root.mkdir()
            store = art_paths.Store(root, root)
            with self.assertRaisesRegex(ValueError, r"copy it into input/"):
                store.local("/tmp/outside_picture.png")

    def test_a_outlines_from_reuses_fixed_numbers_without_second_sam3_and_works_for_replace(self):
        h, w = 128, 160
        src = _striped(h, w)
        tgt = np.zeros((h, w), dtype=bool)
        tgt[30:90, 20:60] = True
        nb = np.zeros((h, w), dtype=bool)
        nb[30:90, 90:130] = True

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            src_p = tp / "src.png"
            Image.fromarray(src).save(src_p)
            sam_calls = []

            def fake_sam(image, out_dir, *, parts=None, **kw):
                sam_calls.append(dict(parts or {}))
                od = Path(out_dir)
                od.mkdir(parents=True, exist_ok=True)
                out_parts = []
                for pid in (parts or ()):
                    m = tgt if pid == "__target__" else nb
                    Image.fromarray(m.astype(np.uint8) * 255).save(od / f"{pid}.png")
                    out_parts.append({"id": pid, "found": True, "mask": f"{pid}.png"})
                return {"parts": out_parts}

            pre_dir = tp / "step1"
            step1 = {
                "id": "pre", "kind": "edit", "keep_unchanged": True, "operation": "replace",
                "outline_only": True, "input": str(src_p), "element": "crate",
                "stays": [{"name": "barrel", "box": [85, 25, 135, 95]}], "seed": 17,
            }
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_sam):
                ret = remove_shared.run(step1, pre_dir, Image.fromarray(src).convert("RGBA"), src_p, None, None, None)
            self.assertEqual(len(sam_calls), 1)
            self.assertEqual(ret, pre_dir / "outline-preview.png")
            self.assertFalse((pre_dir / "pass-01.png").exists())
            facts1 = json.loads((pre_dir / "removal.json").read_text())
            self.assertEqual(len(facts1["outlines"]), 2)
            self.assertEqual(facts1["outlines"][0]["number"], 1)
            self.assertEqual(facts1["outlines"][1]["number"], 2)

            # Second call (operation='replace'!) takes outlines #1 and #2 via outlines_from with ZERO SAM 3 search!
            step2 = {
                "id": "rep", "kind": "edit", "keep_unchanged": True, "operation": "replace",
                "input": str(src_p), "outlines_from": str(pre_dir / "removal.json"),
                "element": "#1", "stays": [2], "seed": 17,
            }
            self.assertFalse(remove_shared.needs_finder(step2))
            with mock.patch.object(segment, "segment_image", side_effect=AssertionError("second SAM 3 call forbidden")):
                t2, tinfo2, stays2, _, _, _, _, _ = remove_shared.resolve_outlines(
                    step2, src_p, (w, h), tp / "step2",
                )
            self.assertEqual(tinfo2["op"], "replace")
            self.assertEqual(tinfo2["source"], "outlines_from")
            self.assertGreater(int(t2.sum()), 1000)
            self.assertEqual(len(stays2), 1)
            self.assertEqual(stays2[0]["name"], "barrel")

    def test_numbered_removal_plan_and_saved_box_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "source.png"
            Image.fromarray(_striped(64, 64)).save(source)
            mark = Image.new("L", (64, 64))
            mark.paste(255, (5, 5, 20, 25))
            mark.save(folder / "target.png")
            fact = folder / "removal.json"
            fact.write_text(json.dumps({"outlines": [
                {"number": 3, "name": "crate", "role": "target", "mask": "target.png"},
                {"number": 7, "name": "shadow", "role": "goes", "kind": "box", "box": [21, 21, 41, 41]},
            ]}))
            step = {"id": "rm", "kind": "edit", "keep_unchanged": True, "operation": "remove",
                    "input": str(source), "model": "klein-base-4b", "seed": 17, "behind": "a plain wall",
                    "element": 3, "outlines_from": str(fact), "goes_too": "shadow"}
            contract.step(step, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step))
            with mock.patch.object(segment, "segment_image", side_effect=AssertionError("unexpected finder")):
                target, _, _, goes, _, preview, _, _ = remove_shared.resolve_outlines(
                    step, source, mark.size, folder / "reuse")
            np.testing.assert_array_equal(target, np.asarray(mark) > 0)
            self.assertEqual(goes[0]["box"], [21, 21, 41, 41])
            self.assertEqual(preview[0]["kind"], "box")

    def test_named_engine_dispatches_removal_before_native_visual_route(self):
        import visual

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "source.png"
            Image.new("RGBA", (64, 64), (6, 31, 43, 100)).save(source)
            step = {"id": "rm", "kind": "edit", "keep_unchanged": True, "operation": "remove",
                    "input": str(source), "model": "klein-base-4b", "behind": "plain wall"}
            with mock.patch.object(remove_shared, "run", return_value=folder / "answer.png") as run:
                result = visual.visual(step, folder, Path, mock.Mock(side_effect=AssertionError("unexpected render")))
            self.assertEqual(result, folder / "answer.png")
            self.assertEqual(run.call_args.args[2].getpixel((0, 0)), (6, 31, 43, 100))

    def test_disconnected_marks_go_to_one_removal_fill(self):
        source = Image.fromarray(_striped()).convert("RGBA")
        marks = np.zeros((source.height, source.width), dtype=bool)
        marks[30:60, 20:50] = True
        marks[80:110, 140:170] = True
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source_path = folder / "source.png"
            source.save(source_path)
            mask_path = folder / "marked.png"
            Image.fromarray(marks.astype(np.uint8) * 255).save(mask_path)
            step = {"kind": "edit", "operation": "remove", "keep_unchanged": True,
                    "element": "two stickers", "remove_target": str(mask_path), "behind": "striped wall"}
            with mock.patch.object(lfs, "fill_behind", return_value={"candidates": [], "reason": "test draft"}) as fill:
                with self.assertRaisesRegex(RuntimeError, "test draft"):
                    remove_shared.run(step, folder / "result", source, source_path, None, None, None, resolve=Path)
            fill.assert_called_once()
            np.testing.assert_array_equal(fill.call_args.args[1], marks)
            self.assertEqual(fill.call_args.args[2], "two stickers")

    def test_b_c_d_per_part_goes_too_check_per_name_rejoin_and_box_vs_mask(self):
        h, w = 160, 200
        bg = _striped(h, w)
        src = bg.copy()
        tgt = np.zeros((h, w), dtype=bool)
        tgt[50:110, 40:90] = True
        src[tgt] = (210, 40, 40)
        shadow = np.zeros((h, w), dtype=bool)
        shadow[112:142, 40:120] = True
        src[shadow] = (45, 50, 60)
        stay_a = np.zeros((h, w), dtype=bool)
        stay_a[30:90, 140:185] = True
        src[stay_a] = (40, 170, 50)

        # Draft removes target, leaves shadow untouched, and erases stay_a!
        draft = bg.copy()
        draft[shadow] = src[shadow]

        # b: check_candidate names the specific goes_too part that stayed
        chk = lfs.check_candidate(
            src, draft, tgt, tgt.astype(np.uint8) * 255,
            label="crate", goes_too=shadow, goes_too_items=[("cast shadow", shadow)],
        )
        self.assertIn("cast shadow stayed", chk["issues"])
        self.assertFalse(chk["findings"]["goes_too_gone"][0]["gone"])

        # c & d: rejoin preserves per-name stays checks AND distinct goes_too boxes (box says where, mask says what)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            # Draft changes only left half of a goes_too box [10, 112, 130, 145]; right half matches src
            draft_b = src.copy()
            draft_b[tgt] = bg[tgt]
            draft_b[112:142, 40:80] = bg[112:142, 40:80]
            # Put an unrelated blue patch inside the right half of the box ONLY in draft? No, keep right half unchanged!
            # Verify box takes changed left half while NOT forcing unchanged right half
            j_im, _, j_w, _ = draft_join.join(
                Image.fromarray(src), Image.fromarray(draft_b),
                exclude=tgt, goes_too_boxes=[{"name": "shadow area", "box": [35, 110, 135, 145]}],
            )
            j_arr = np.asarray(j_im)[..., :3]
            self.assertLess(float(np.abs(j_arr[120:135, 50:75].astype(float) - bg[120:135, 50:75]).mean()), 6.0)
            # Unchanged pixels in right side of box stay exact source
            self.assertTrue(np.array_equal(j_arr[120:135, 95:115], src[120:135, 95:115]))

            def run_once(steps, seed):
                reps, dirs = {}, {}
                for st in steps:
                    if st["id"] != "whole_1":
                        continue
                    d = tp / "raw" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(draft).save(d / "pass-01.png")
                    reps[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reps, dirs

            res1 = lfs.fill_behind(
                src, tgt, "crate", behind="striped wall",
                stays=[{"name": "green post", "mask": stay_a}],
                goes_too=[{"name": "cast shadow", "mask": shadow}],
                runner=run_once, stage=tp / "f1", max_neighbour_retries=0,
            )
            # Rejoin without passing stays/goes_too again MUST retain per-name 'green post' loss AND 'cast shadow stayed',
            # while still returning the best draft image marked 'not looked at' with its notes.
            rj = lfs.rejoin_behind(res1, stage=tp / "r1", unattended=True)
            self.assertEqual(rj["status"], "not looked at")
            self.assertEqual(rj["proposal"], "whole_1")
            self.assertIsNotNone(rj["image"])
            self.assertEqual(rj["review_state"], "not looked at")
            self.assertIn("staying neighbour", rj.get("reason") or "")
            c0 = rj["candidates"][0]
            self.assertIn("green post was gone in the raw draft (kept from source)", c0["notes"])
            self.assertNotIn("green post is gone as well", c0["notes"])
            self.assertIn("cast shadow stayed", c0["notes"])

    def test_one_belonging_word_gives_each_found_stand_its_own_saved_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = Image.fromarray(_striped()).convert("RGBA")
            source_path = root / "source.png"
            source.save(source_path)
            target = np.zeros((160, 200), np.uint8)
            target[15:50, 12:50] = 255
            Image.fromarray(target).save(root / "target.png")

            centres = [(30, 58), (100, 90), (163, 120)]

            def three_stands(_image, out_dir, *, parts, **_kwargs):
                out_dir = Path(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                instances = []
                union = np.zeros_like(target)
                for i, (x, y) in enumerate(centres):
                    part = np.zeros_like(target)
                    part[y-5:y+5, x-5:x+5] = 255
                    name = f"stand-{i}.png"
                    Image.fromarray(part).save(out_dir / name)
                    instances.append({"mask": name})
                    union |= part
                Image.fromarray(union).save(out_dir / "stands.png")
                return {"parts": [{"id": next(iter(parts)), "found": True, "mask": "stands.png", "instances": instances}]}

            step = {"kind": "edit", "operation": "remove", "keep_unchanged": True, "outline_only": True,
                    "input": str(source_path), "remove_target": str(root / "target.png"),
                    "element": "green globe", "remove_belongs": ["silver stand"]}
            dest = root / "find"
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                 mock.patch.object(segment, "segment_image", side_effect=three_stands):
                remove_shared.run(step, dest, source, source_path, None, None, None)
            facts = json.loads((dest / "removal.json").read_text())
            rows = [row for row in facts["outlines"] if row["name"] == "silver stand"]
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({row["mask"] for row in rows}), 3)
            for row, centre in zip(rows, centres):
                with Image.open(dest / row["mask"]) as mask:
                    self.assertEqual(mask.getpixel(centre), 255)
                    self.assertTrue(all(mask.getpixel(p) == 0 for p in centres if p != centre))

    def test_goes_box_change_does_not_claim_removal(self):
        source = _striped(80, 100)
        target = np.zeros(source.shape[:2], dtype=bool)
        target[18:30, 21:34] = True
        edit = source.copy()
        edit[40:44, 57:65] = 25
        box = {"name": "reflection", "box": [50, 32, 70, 56]}
        result = lfs.check_candidate(source, edit, target, target.astype(np.uint8) * 255,
                                     goes_too_boxes=[box])
        check, = result["findings"]["goes_too_gone"]
        self.assertIsNone(check["gone"])
        self.assertTrue(check["changed"])
        self.assertEqual(check["changed_pixels"], 32)

    def test_e_spatial_words_choose_nothing_and_multi_instances_stop_numbered(self):
        self.assertFalse(hasattr(remove_shared, "_spatial_hints_from_phrase"))
        self.assertFalse(hasattr(whole_edit, "_filter_target_components"))
        h, w = 128, 192
        src = _striped(h, w)
        m_left = np.zeros((h, w), dtype=bool)
        m_left[30:90, 20:60] = True
        m_right = np.zeros((h, w), dtype=bool)
        m_right[30:90, 120:160] = True

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            src_p = tp / "src.png"
            Image.fromarray(src).save(src_p)

            def fake_two_insts(image, out_dir, *, parts=None, **kw):
                od = Path(out_dir)
                od.mkdir(parents=True, exist_ok=True)
                Image.fromarray((m_left | m_right).astype(np.uint8) * 255).save(od / "all.png")
                Image.fromarray(m_left.astype(np.uint8) * 255).save(od / "i1.png")
                Image.fromarray(m_right.astype(np.uint8) * 255).save(od / "i2.png")
                return {"parts": [{"id": "__target__", "found": True, "mask": "all.png",
                                   "instances": [{"mask": "i1.png"}, {"mask": "i2.png"}]}]}

            out_dir = tp / "multi_word"
            step = {
                "id": "rm", "kind": "edit", "keep_unchanged": True, "operation": "remove",
                "input": str(src_p), "element": "bollard on the left", "behind": "wall",
            }
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_two_insts), \
                 mock.patch.object(lfs, "fill_behind", side_effect=AssertionError("must not draw")):
                ret = remove_shared.run(step, out_dir, Image.fromarray(src).convert("RGBA"), src_p, None, None, None)
            self.assertEqual(ret, out_dir / "outline-preview.png")
            self.assertFalse((out_dir / "pass-01.png").exists())
            facts = json.loads((out_dir / "removal.json").read_text())
            self.assertEqual(facts["status"], "choose from outlines")
            self.assertEqual(len(facts["outlines"]), 2)

            asked = {}

            def fake_plain_only(image, out_dir, *, parts=None, **kw):
                asked.update(parts)
                found = fake_two_insts(image, out_dir)["parts"][0]
                return {"parts": [{"id": "__target__", "found": False}, {**found, "id": "__every__"}]}

            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_plain_only):
                remove_shared.run({**step, "element": "both bollards", "outline_only": True}, tp / "both", Image.fromarray(src).convert("RGBA"), src_p, None, None, None)
            self.assertEqual(asked["__every__"], {"prompt": "bollards"})
            facts = json.loads((tp / "both/removal.json").read_text())
            self.assertFalse(facts["needs_choice"])
            (outline,) = facts["outlines"]
            self.assertEqual(outline["role"], "target")
            with Image.open(tp / "both" / outline["mask"]) as mask:
                taken = np.asarray(mask.convert("L")) >= 128
            self.assertTrue(taken[m_left | m_right].all())

            # (element, finds for the words as written, finds for the plain name, whether they are taken together)
            for number, (element, whole, plain, together, says) in enumerate((
                    ("both bollards", 1, 2, True, "bollards"), ("both bollards", 2, 3, True, "bollards"), ("both bollards", 0, 3, False, "bollards"),
                    ("all the bollards", 0, 3, True, "bollards"), ("all black bollards", 3, None, False, None),
                    ("all terrain bollard", 1, None, False, None), ("both bollards", 1, 1, False, "bollards"))):
                with self.subTest(element=element, whole=whole, plain=plain):
                    asked.clear()

                    def counted(image, out_dir, *, parts=None, **kw):
                        asked.update(parts)
                        od, rows = Path(out_dir), []
                        od.mkdir(parents=True, exist_ok=True)
                        for i in range(3):
                            spot = np.zeros_like(m_left)
                            spot[30:90, 20 + 50 * i:40 + 50 * i] = True
                            Image.fromarray(spot.astype(np.uint8) * 255).save(od / f"s{i}.png")
                        for key, count in (("__target__", whole), ("__every__", plain)):
                            if key in parts:
                                rows.append({"id": key, "found": bool(count), "mask": "s0.png", "instances": [{"mask": f"s{i}.png"} for i in range(count)]})
                        return {"parts": rows}

                    with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                         mock.patch.object(segment, "segment_image", side_effect=counted):
                        remove_shared.run({**step, "element": element, "outline_only": True}, tp / f"m{number}", Image.fromarray(src).convert("RGBA"), src_p, None, None, None)
                    self.assertEqual(asked["__target__"]["prompt"], element)
                    self.assertEqual(asked.get("__every__", {}).get("prompt"), says)
                    facts = json.loads((tp / f"m{number}/removal.json").read_text())
                    many = max(whole, plain or 0) > 1
                    self.assertEqual(bool(facts["needs_choice"]), many and not together)

    def test_h_pixel_art_join_honors_goes_too_mask_and_box_and_keeps_whole_stay_cells(self):
        # 4x4 grid pixel art (128x160)
        gh, gw, s = 32, 40, 4
        bg_c = np.full((gh, gw, 3), (45, 55, 70), dtype=np.uint8)
        bg_c[16:, :] = (70, 85, 95)
        src_c = bg_c.copy()
        # Lamp at cols 4..9, rows 8..16; distant wall glow at cols 26..33, rows 6..12 (far past 0.45*span!)
        src_c[8:16, 4:9] = (230, 190, 40)
        src_c[6:12, 26:33] = (240, 220, 120)
        # Staying pillar at cols 10..13, rows 6..20
        src_c[6:20, 10:13] = (140, 60, 50)
        bg = np.repeat(np.repeat(bg_c, s, axis=0), s, axis=1)
        src = np.repeat(np.repeat(src_c, s, axis=0), s, axis=1)
        draft = bg.copy()  # removes lamp, glow, AND pillar
        thing = np.zeros(src.shape[:2], dtype=bool)
        thing[8 * s:16 * s, 4 * s:9 * s] = True
        glow = np.zeros(src.shape[:2], dtype=bool)
        glow[6 * s:12 * s, 26 * s:33 * s] = True
        # Half-cell staying mask: must protect the WHOLE grid cell, never splitting it
        stay = np.zeros(src.shape[:2], dtype=bool)
        stay[6 * s:20 * s, 10 * s:13 * s - 2] = True

        st = {"style_mode": "pixel_art", "grid_size": s, "grid_offset": [0, 0]}
        out, mk, _ = lffp.pixel_art_join(src, draft, thing, st, neighbours=stay, goes_too=glow)
        # Glow removed from draft!
        self.assertTrue(np.array_equal(out[glow], bg[glow]))
        # Whole pillar cells (including the rightmost 2 px of column 12!) kept exact from source!
        full_pillar = np.zeros(src.shape[:2], dtype=bool)
        full_pillar[6 * s:20 * s, 10 * s:13 * s] = True
        self.assertTrue(np.array_equal(out[full_pillar], src[full_pillar]))

        # Also works when glow is passed as goes_too_boxes (box says where)
        out_b, _, _ = lffp.pixel_art_join(
            src, draft, thing, st, neighbours=stay,
            goes_too_boxes=[{"name": "glow", "box": [25 * s, 5 * s, 34 * s, 13 * s]}],
        )
        self.assertTrue(np.array_equal(out_b[glow], bg[glow]))

    def test_j_binary_stay_edge_removes_dark_rim_over_new_paint(self):
        # Bright staying object over a dark removed object; exterior matches source (235, 225, 200)
        # Rough binary staying mask includes 1 px of dark rim from the removed object around the staying object.
        h, w = 160, 160
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        bg = np.full((h, w, 3), (235, 225, 200), dtype=np.uint8)
        thing = (yy >= 35) & (yy < 125) & (xx >= 35) & (xx < 125)
        src = bg.copy()
        src[thing] = (25, 25, 30)
        # Soft antialiased circle centered at (80, 80), radius 28, colour (230, 210, 175)
        dist = np.hypot(xx - 80.0, yy - 80.0)
        true_a = np.clip(28.5 - dist, 0.0, 1.0)
        fg_col = np.array([230.0, 210.0, 175.0], dtype=np.float32)
        src = np.clip(np.rint(true_a[..., None] * fg_col + (1.0 - true_a[..., None]) * src.astype(np.float32)), 0, 255).astype(np.uint8)

        draft = bg.copy()
        # Rough binary stay mask dilated by 1 px so it includes dark pixels from `thing` on its rim
        rough_stay = dist <= 29.5

        joined, _, _, _ = draft_join.join(
            Image.fromarray(src), Image.fromarray(draft),
            exclude=thing, neighbours=rough_stay, pixel_art=False,
        )
        j_rgb = np.asarray(joined)[..., :3]
        # Interior of staying object stays exact from source
        interior = dist <= 24.0
        self.assertTrue(np.array_equal(j_rgb[interior], src[interior]))
        # 1-px rim around radius 29.0 must NOT have dark (< 120) dotted rim on bright new paint!
        rim = (dist >= 28.6) & (dist <= 29.6)
        self.assertLess(float(src[rim].mean()), 60.0)
        self.assertGreater(float(j_rgb[rim].mean()), 195.0)

    def test_tight_join_only_proposed_when_every_connected_has_severe_fault_tight_lacks(self):
        # 1. Even with far_change_taken AND wide_change_taken (both non-severe scope notes),
        #    connected join still beats a clean tight join.
        cands_info = [
            {"id": "whole_1", "mode": "whole", "join_variant": "connected",
             "notes": ["far_change_taken", "wide_change_taken"],
             "composite": {"fits": True, "wide_change_taken": True, "far_change_taken": True, "ring_mad": 1.0}},
            {"id": "whole_1_tight_join", "mode": "whole", "join_variant": "tight",
             "notes": [], "composite": {"fits": True, "ring_mad": 0.5}},
        ]
        self.assertEqual(min(cands_info, key=lfs._candidate_sort_key)["id"], "whole_1")

        # 2. When connected and tight share the SAME severe fault, connected still wins.
        cands_same_sev = [
            {"id": "whole_1", "mode": "whole", "join_variant": "connected",
             "notes": ["leftover_piece", "far_change_taken"],
             "composite": {"fits": True, "ring_mad": 1.0}},
            {"id": "whole_1_tight_join", "mode": "whole", "join_variant": "tight",
             "notes": ["leftover_piece"], "composite": {"fits": True, "ring_mad": 0.5}},
        ]
        self.assertEqual(min(cands_same_sev, key=lfs._candidate_sort_key)["id"], "whole_1")

        # 3. When one connected has a severe fault and another connected is clean, the clean connected wins over tight.
        cands_one_clean_conn = [
            {"id": "whole_1", "mode": "whole", "join_variant": "connected",
             "notes": ["changed_outside", "far_change_taken"],
             "composite": {"fits": True, "ring_mad": 0.2}},
            {"id": "tight_2", "mode": "tight", "join_variant": "connected",
             "notes": ["far_change_taken"], "composite": {"fits": True, "ring_mad": 1.5}},
            {"id": "whole_1_tight_join", "mode": "whole", "join_variant": "tight",
             "notes": [], "composite": {"fits": True, "ring_mad": 0.1}},
        ]
        self.assertEqual(min(cands_one_clean_conn, key=lfs._candidate_sort_key)["id"], "tight_2")

        # 4. ONLY when EVERY connected one has a severe fault that the tight join does not have, tight wins.
        cands_all_conn_bad = [
            {"id": "whole_1", "mode": "whole", "join_variant": "connected",
             "notes": ["changed_outside", "far_change_taken"],
             "composite": {"fits": True, "ring_mad": 0.2}},
            {"id": "whole_2", "mode": "whole", "join_variant": "connected",
             "notes": ["visible_band", "far_change_taken"],
             "composite": {"fits": True, "ring_mad": 0.3}},
            {"id": "whole_1_tight_join", "mode": "whole", "join_variant": "tight",
             "notes": [], "composite": {"fits": True, "ring_mad": 1.0}},
        ]
        self.assertEqual(min(cands_all_conn_bad, key=lfs._candidate_sort_key)["id"], "whole_1_tight_join")

    def test_visible_band_catches_border_tone_cuts_and_ignores_real_scene_and_stay_edges(self):
        h, w = 240, 240
        yy, xx = np.mgrid[:h, :w].astype(np.float32)

        # Case 1: Textured ground (stdL > 4.0) with a hard curved tone cut along the join border (like shadow cut on pavement)
        rng = np.random.default_rng(7)
        grain = rng.normal(0.0, 7.0, size=(h, w, 1)).astype(np.float32)
        src_tex = np.clip(120.0 + grain, 0, 255).astype(np.uint8)
        src_tex = np.repeat(src_tex, 3, axis=-1)
        dist = np.hypot(xx - 120.0, yy - 120.0)
        soft_mk = np.clip(np.rint((65.0 - dist) / 8.0 * 255.0), 0, 255).astype(np.uint8)
        # Inside the join, tone is shifted +26 (like a shadow cut off along the join border)
        comp_cut = src_tex.copy()
        a = soft_mk.astype(np.float32) / 255.0
        comp_cut = np.clip(np.rint(src_tex.astype(np.float32) + a[..., None] * 26.0), 0, 255).astype(np.uint8)
        res_cut = lfs._check_smooth_band(src_tex, comp_cut, soft_mk)
        self.assertFalse(res_cut["ok"], f"Expected visible_band on textured border tone cut, got {res_cut}")

        # Case 2: Smooth sky with a moderate pale arc (~11 Lab DE) right up to the right edge
        src_sky = np.full((h, w, 3), (40, 145, 245), dtype=np.uint8)
        # Dark wooden wall on the left half (x < 120) so global-median checks would get confused
        src_sky[:, :120] = (90, 58, 36)
        soft_sky = np.clip(np.rint((120.0 - yy) / 6.0 * 255.0), 0, 255).astype(np.uint8)
        soft_sky[:, :60] = 0
        # Pale arc in sky only (+14 RGB lift inside soft_sky on right half)
        comp_arc = src_sky.copy()
        a2 = soft_sky.astype(np.float32) / 255.0
        sky_side = (xx >= 120)[..., None]
        comp_arc = np.where(
            sky_side,
            np.clip(np.rint(src_sky.astype(np.float32) + a2[..., None] * np.array([22.0, 16.0, 6.0])), 0, 255).astype(np.uint8),
            src_sky,
        )
        res_arc = lfs._check_smooth_band(src_sky, comp_arc, soft_sky)
        self.assertFalse(res_arc["ok"], f"Expected visible_band on smooth sky pale arc, got {res_arc}")

        # Case 3: Clean join whose border crosses a real dark-building-to-blue-sky edge (comp == src on building & sky)
        res_clean = lfs._check_smooth_band(src_sky, src_sky.copy(), soft_sky)
        self.assertTrue(res_clean["ok"], f"Unexpected visible_band on clean scene edge: {res_clean}")

        # Case 4: Staying foreground object (ignore_mask) bordering filled background must NOT trigger visible_band
        src_stay = np.full((h, w, 3), (220, 215, 200), dtype=np.uint8)
        stay_m = (xx < 120)
        src_stay[stay_m] = (35, 30, 40)
        soft_stay = np.clip(np.rint((xx - 120.0) / 4.0 * 255.0), 0, 255).astype(np.uint8)
        comp_stay = src_stay.copy()
        # Filled background behind removed thing on right has slightly different bright beige vs old dark thing
        src_with_obj = src_stay.copy()
        src_with_obj[:, 120:] = (110, 80, 70)
        res_stay = lfs._check_smooth_band(src_with_obj, comp_stay, soft_stay, ignore_mask=stay_m)
        self.assertTrue(res_stay["ok"], f"Unexpected visible_band along staying neighbour edge: {res_stay}")

    def test_outline_numbers_stay_unchanged_through_remove_and_rejoins_via_cli_commands(self):
        """Commands-only chain: 5 equal crates -> remove #2 -> rejoin stays #4 -> rejoin goes_too #3."""
        import contextlib
        import io
        import shutil
        import installation
        import main
        import model_registry

        h, w = 192, 320
        bg_arr = _striped(h, w)
        crate_col = (165, 52, 42)
        lamp_col = (52, 96, 155)
        # 5 equal crates spaced so #2 (target), #3 (goes_too), and #4 (stays) are distinct on the scene
        crate_boxes = [
            (16, 40, 40, 76),
            (72, 40, 96, 76),
            (128, 40, 152, 76),
            (184, 40, 208, 76),
            (240, 40, 264, 76),
        ]
        lamp_box = (28, 128, 56, 162)

        def paint_box(arr, box, col):
            x0, y0, x1, y1 = box
            arr[y0:y1, x0:x1] = col

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            fixtures = tp / "output/artpipe/fixtures"
            fixtures.mkdir(parents=True)
            src_arr = bg_arr.copy()
            for b in crate_boxes:
                paint_box(src_arr, b, crate_col)
            paint_box(src_arr, lamp_box, lamp_col)
            # Synthetic draft cleanly removes #2 and #3, and tints #4 slightly (so stays=[4] keeps #4 byte-exact!)
            draft_arr = src_arr.copy()
            for idx_erased in (1, 2):
                x0, y0, x1, y1 = crate_boxes[idx_erased]
                draft_arr[y0:y1, x0:x1] = bg_arr[y0:y1, x0:x1]
            x0, y0, x1, y1 = crate_boxes[3]
            draft_arr[y0:y1, x0:x1] = (182, 68, 56)
            src_p = fixtures / "source.png"
            draft_p = fixtures / "draft.png"
            Image.fromarray(src_arr).convert("RGBA").save(src_p)
            Image.fromarray(draft_arr).save(draft_p)

            sam_calls = []
            render_calls = []

            def fake_sam(image, out_dir, *, parts=None, **kw):
                sam_calls.append(dict(parts or {}))
                od = Path(out_dir)
                od.mkdir(parents=True, exist_ok=True)
                out_parts = []
                for pid, q in (parts or {}).items():
                    q = q if isinstance(q, dict) else {"prompt": q}
                    prompt = str(q.get("prompt") or "").strip().lower()
                    found = crate_boxes if prompt == "crate" else ([lamp_box] if prompt == "lamp" else [])
                    insts = []
                    union = Image.new("L", (w, h))
                    for i, b in enumerate(found):
                        fn = f"{pid}_{i}.png"
                        m_im = Image.new("L", (w, h))
                        m_im.paste(255, b)
                        m_im.save(od / fn)
                        union.paste(255, b)
                        insts.append({"mask": fn, "box": list(b), "score": 0.96})
                    ufn = f"{pid}.png"
                    union.save(od / ufn)
                    out_parts.append({"id": pid, "found": bool(found), "mask": ufn, "instances": insts})
                return {"parts": out_parts}

            def fake_render(steps, seed, **kw):
                render_calls.append([s["id"] for s in steps])
                reps, dirs = {}, {}
                for st in steps:
                    sid = st["id"]
                    d = tp / "fake_renders" / sid
                    d.mkdir(parents=True, exist_ok=True)
                    if sid.startswith("whole"):
                        shutil.copyfile(draft_p, d / "pass-01.png")
                        reps[sid] = {"state": "ok"}
                        dirs[sid] = d
                    else:
                        reps[sid] = {"state": "failed", "error": "whole draft only"}
                return reps, dirs

            def run_cli(*args):
                out = io.StringIO()
                with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(out):
                    rc = main.cli()
                self.assertEqual(rc, 0, f"art {' '.join(args)} failed: {out.getvalue()}")
                return json.loads(out.getvalue())

            common = {
                "kind": "edit", "keep_unchanged": True, "operation": "remove",
                "input": str(src_p), "model": "klein-base-4b", "behind": "plain warm wall",
                "pixel_art": False, "seed": 17,
            }
            job_doc = {
                "name": "numbers_stay_cli",
                "steps": [
                    dict(common, id="outline", element="crate", outline_only=True),
                    dict(common, id="rm", element=2, outlines_from="@outline/removal.json"),
                    dict(common, id="rejoin1", rejoin="@rm/removal.json", stays=[4]),
                    dict(common, id="rejoin2", rejoin="@rejoin1/removal.json", goes_too=[3]),
                    dict(common, id="rejoin3_new", rejoin="@rejoin2/removal.json", stays=["lamp"]),
                ],
            }
            job_file = tp / "numbers_stay.json"
            job_file.write_text(json.dumps(job_doc, indent=2), encoding="utf-8")

            import os

            with mock.patch.dict(os.environ, {"ARTPIPE_HOME": str(tp)}), \
                 mock.patch.object(main, "OUT", tp / "output/artpipe"), \
                 mock.patch.object(main, "runtime_home", tp), \
                 mock.patch.object(art_paths, "runtime_home", tp), \
                 mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_sam), \
                 mock.patch.object(lfs, "_default_runner", side_effect=fake_render), \
                 mock.patch.object(job_fit, "needs_card", return_value=False), \
                 mock.patch.object(steer, "backend", return_value="cpu"), \
                 mock.patch.object(installation.Plan, "require", return_value=None), \
                 mock.patch.object(main.capacity, "selections", return_value=[]), \
                 mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}), \
                 mock.patch.object(model_registry.Verifier, "verify", return_value=([], [])):
                planned = run_cli("plan", json.dumps(job_doc), "--save", "numbers_stay_saved")
                self.assertTrue(planned["ok"], planned)
                ran = run_cli("run", "numbers_stay_saved")
                self.assertTrue(ran["ok"], ran)

            run_dir = tp / Path(ran["manifest"]).parent
            # Only 2 SAM calls total: initial 5-crate outline search + new 'lamp' on rejoin3_new (0 for rm/rejoin1/rejoin2!)
            self.assertEqual(len(sam_calls), 2, sam_calls)
            # Only 1 draft render call (rm); all rejoins are CPU-only
            self.assertEqual(len(render_calls), 1, render_calls)

            out_doc = json.loads((run_dir / "outline/removal.json").read_text())
            rm_doc = json.loads((run_dir / "rm/removal.json").read_text())
            rj1_doc = json.loads((run_dir / "rejoin1/removal.json").read_text())
            rj2_doc = json.loads((run_dir / "rejoin2/removal.json").read_text())
            rj3_doc = json.loads((run_dir / "rejoin3_new/removal.json").read_text())

            # 1. Exact same 5 outline numbers, boxes, names, and masks across outline, rm, rejoin1, and rejoin2!
            def sig(doc, step_dir, count=5):
                rows = doc["outlines"][:count]
                out = []
                for r in rows:
                    mp = step_dir / r["mask"]
                    self.assertTrue(mp.is_file(), f"missing carried mask {mp}")
                    m_arr = np.asarray(Image.open(mp).convert("L"))
                    out.append((r["number"], r["name"], r["box"], r["pixels"], m_arr.tobytes()))
                return out

            base_sig = sig(out_doc, run_dir / "outline")
            self.assertEqual([r[0] for r in base_sig], [1, 2, 3, 4, 5])
            for name_s, doc_s in (("rm", rm_doc), ("rejoin1", rj1_doc), ("rejoin2", rj2_doc)):
                self.assertEqual(len(doc_s["outlines"]), 5, f"{name_s} outlines changed length: {doc_s['outlines']}")
                self.assertEqual(sig(doc_s, run_dir / name_s), base_sig, f"{name_s} outlines drifted")
                self.assertTrue((run_dir / name_s / "removal-sheet.png").is_file())
                self.assertTrue((run_dir / name_s / "outline-preview.png").is_file())

            # 2. New thing found later ('lamp' on rejoin3_new) gets next free number #6 without changing #1..#5!
            self.assertEqual(len(rj3_doc["outlines"]), 6)
            self.assertEqual(sig(rj3_doc, run_dir / "rejoin3_new", count=5), base_sig)
            self.assertEqual(rj3_doc["outlines"][5]["number"], 6)
            self.assertEqual(rj3_doc["outlines"][5]["name"], "lamp")
            self.assertTrue((run_dir / "rejoin3_new" / rj3_doc["outlines"][5]["mask"]).is_file())

            # 3. Active role usage stands apart from the outlines table and accumulates across rejoins!
            self.assertEqual(rm_doc["used_outlines"]["target"]["number"], 2)
            self.assertEqual(rm_doc["used_outlines"]["stays"], [])
            self.assertEqual(rm_doc["used_outlines"]["goes_too"], [])

            self.assertEqual(rj1_doc["used_outlines"]["target"]["number"], 2)
            self.assertEqual([x["number"] for x in rj1_doc["used_outlines"]["stays"]], [4])
            self.assertEqual(rj1_doc["used_outlines"]["goes_too"], [])

            self.assertEqual(rj2_doc["used_outlines"]["target"]["number"], 2)
            self.assertEqual([x["number"] for x in rj2_doc["used_outlines"]["stays"]], [4])
            self.assertEqual([x["number"] for x in rj2_doc["used_outlines"]["goes_too"]], [3])

            self.assertEqual(rj3_doc["used_outlines"]["target"]["number"], 2)
            # Rejoin with explicit stays replaces prior stays rather than accumulating them.
            self.assertEqual([x["number"] for x in rj3_doc["used_outlines"]["stays"]], [6])
            self.assertEqual([x["number"] for x in rj3_doc["used_outlines"]["goes_too"]], [3])

            # 4. Pixel proof on rendered pass-01.png:
            #    rejoin1 keeps #4 byte-exact; rejoin2 removes #2 and #3 while keeping #4 byte-exact!
            def box_diff(im_arr, ref_arr, box):
                x0, y0, x1, y1 = box
                return float(np.abs(im_arr[y0 + 3:y1 - 3, x0 + 3:x1 - 3].astype(float)
                                    - ref_arr[y0 + 3:y1 - 3, x0 + 3:x1 - 3]).mean())

            rj1_im = np.asarray(Image.open(run_dir / "rejoin1/pass-01.png").convert("RGB"))
            rj2_im = np.asarray(Image.open(run_dir / "rejoin2/pass-01.png").convert("RGB"))
            # Crate #2 gone in both
            self.assertLess(box_diff(rj1_im, bg_arr, crate_boxes[1]), 6.0)
            self.assertLess(box_diff(rj2_im, bg_arr, crate_boxes[1]), 6.0)
            # Crate #3 still present in rejoin1, then gone in rejoin2 (goes_too=[3])
            self.assertEqual(box_diff(rj1_im, src_arr, crate_boxes[2]), 0.0)
            self.assertLess(box_diff(rj2_im, bg_arr, crate_boxes[2]), 6.0)
            # Crate #4 kept byte-exact from source in both rejoin1 and rejoin2
            self.assertEqual(box_diff(rj1_im, src_arr, crate_boxes[3]), 0.0)
            self.assertEqual(box_diff(rj2_im, src_arr, crate_boxes[3]), 0.0)
            # Label preserved as 'crate' (never '2')
            self.assertEqual(rm_doc["label"], "crate")
            self.assertEqual(rj1_doc["label"], "crate")
            self.assertEqual(rj2_doc["label"], "crate")


if __name__ == "__main__":
    unittest.main()
