"""Unit tests for unifying `replace` and `add` onto the shared `draft_join`."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import contract  # noqa: E402
import draft_join  # noqa: E402
import edit_unnamed  # noqa: E402
import remove_shared  # noqa: E402
import whole_edit  # noqa: E402


def _textured_bg(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = np.clip(175 + 18 * np.sin(xx / 17.0) + 12 * np.cos(yy / 19.0), 0, 255).astype(np.uint8)
    bg[..., 1] = np.clip(165 + 14 * np.cos(xx / 23.0) + 15 * np.sin(yy / 13.0), 0, 255).astype(np.uint8)
    bg[..., 2] = np.clip(150 + 16 * np.sin((xx + yy) / 29.0), 0, 255).astype(np.uint8)
    return bg


class TestEditSharedJoin(unittest.TestCase):
    def test_add_with_transparency_runs_the_connected_join(self):
        source = Image.new("RGBA", (64, 64), (180, 170, 160, 255))
        source.paste((12, 30, 90, 0), (0, 0, 12, 64))
        draft = Image.new("RGBA", source.size, (180, 170, 160, 255))
        draft.paste((40, 110, 45, 255), (24, 22, 42, 48))
        marked = Image.new("L", source.size)
        marked.paste(255, (24, 22, 42, 48))

        result, mask, _ = whole_edit.join_edit(source, draft, draft_mask=marked, op="add", pixel_art=True)

        np.testing.assert_array_equal(np.asarray(result)[:, :12], np.asarray(source)[:, :12])
        np.testing.assert_array_equal(np.asarray(result)[..., 3], np.asarray(source)[..., 3])
        self.assertEqual(mask.getpixel((8, 22)), 0)
        self.assertEqual(result.getpixel((30, 30)), (40, 110, 45, 255))

    def test_old_extract_and_paste_is_removed(self):
        self.assertFalse(hasattr(whole_edit, "extract_and_paste"))
        self.assertTrue(callable(whole_edit.join_edit))

    def test_replace_larger_new_object_and_foreground_neighbour_stays_in_front(self):
        h, w = 256, 320
        bg = _textured_bg(h, w)
        src = bg.copy()
        # Old small object (green box)
        old_mask = np.zeros((h, w), bool)
        old_mask[110:170, 130:190] = True
        src[old_mask] = (45, 165, 65)
        # Foreground post standing in front of the right side of the replacement
        fg_post = np.zeros((h, w), bool)
        fg_post[90:220, 175:195] = True
        src[fg_post] = (140, 75, 40)

        # Draft replaces small green box with a LARGER red cabinet reaching x=100..230, y=80..190,
        # AND mistakenly paints over the foreground post!
        draft = bg.copy()
        new_mask = np.zeros((h, w), bool)
        new_mask[80:190, 100:230] = True
        draft[new_mask] = (195, 45, 40)
        # Plus a cast shadow extending right
        draft[175:200, 230:275] = np.clip(bg[175:200, 230:275].astype(np.int16) - 35, 0, 255).astype(np.uint8)

        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            target_mask=old_mask, draft_mask=new_mask,
            neighbours=fg_post, op="replace",
        )
        out_rgb = np.asarray(out)[..., :3]
        # Foreground post stays 100% byte-exact from source (stands in front of the cabinet!)
        np.testing.assert_array_equal(out_rgb[fg_post], src[fg_post])
        # Larger replacement outside the foreground post comes from draft
        self.assertLess(float(np.abs(out_rgb[90:105, 105:125].astype(float) - draft[90:105, 105:125]).mean()), 2.0)
        self.assertLess(float(np.abs(out_rgb[120:160, 205:225].astype(float) - draft[120:160, 205:225]).mean()), 2.0)
        # Cast shadow comes along too
        self.assertLess(float(np.abs(out_rgb[182:194, 240:265].astype(float) - draft[182:194, 240:265]).mean()), 8.0)
        self.assertEqual(rep["join"], "draft_join")
        self.assertGreater(rep["neighbours_pixels"], 0)

    def test_edit_tone_fit_keeps_attached_shadows_with_whole_canvas_drift(self):
        import draft_join

        target = np.zeros((256, 256), bool)
        target[94:144, 96:160] = True
        shadow = np.zeros_like(target)
        shadow[144:176, 89:173] = True
        olive_shadow = np.s_[152:168, 102:122]
        burgundy_shadow = np.s_[152:168, 134:154]

        for drift in ((20, 20), (25, -25)):
            for replace in (False, True):
                for paired_shadow in (False, True):
                    with self.subTest(drift=drift, replace=replace, paired_shadow=paired_shadow):
                        source = np.empty((256, 256, 3), np.uint8)
                        source[:, :128] = (155, 160, 102)
                        source[:, 128:] = (170, 100, 105)
                        if paired_shadow:
                            source[:60] -= 55
                        if replace:
                            source[target] = (35, 105, 190)
                        shift = np.repeat(drift, 128).reshape(1, 256, 1)
                        draft = (source.astype(np.int16) + shift).astype(np.uint8)
                        draft[target] = (220, 150, 40)
                        draft[shadow] -= 55

                        joined, matched, _, _ = draft_join.join(
                            Image.fromarray(source), Image.fromarray(draft),
                            exclude=target, old_target=target if replace else None,
                            follow_connected=True, allow_inventions=True, pixel_art=False,
                        )

                        for result in (joined, matched):
                            rgb = np.asarray(result)[..., :3]
                            for outer in (np.s_[32:45, 102:122], np.s_[32:45, 134:154]):
                                np.testing.assert_array_equal(rgb[outer], source[outer])
                            for place in (olive_shadow, burgundy_shadow):
                                expected = source[place] - 55 if paired_shadow else draft[place]
                                np.testing.assert_array_equal(rgb[place], expected)

    def test_add_with_goes_too_reflection_and_cpu_rejoin(self):
        h, w = 256, 256
        bg = _textured_bg(h, w)
        src = bg.copy()
        draft = bg.copy()
        added = np.zeros((h, w), bool)
        added[70:130, 95:160] = True
        draft[added] = (210, 155, 40)
        # Detached faint reflection lower down in water
        refl = np.zeros((h, w), bool)
        refl[170:215, 100:155] = True
        draft[refl] = np.clip(bg[refl].astype(np.int16) + np.array([30, 20, -15]), 0, 255).astype(np.uint8)
        # Unrelated distant noise on top-left
        draft[10:40, 10:40] = (30, 200, 220)

        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            draft_mask=added, goes_too=refl, op="add",
        )
        out_rgb = np.asarray(out)[..., :3]
        self.assertLess(float(np.abs(out_rgb[80:120, 105:150].astype(float) - draft[80:120, 105:150]).mean()), 2.0)
        self.assertLess(float(np.abs(out_rgb[180:205, 110:145].astype(float) - draft[180:205, 110:145]).mean()), 4.0)
        np.testing.assert_array_equal(out_rgb[10:40, 10:40], src[10:40, 10:40])
        self.assertGreater(rep["goes_too_pixels"], 0)

        # CPU rejoin of a saved replace/add folder carries masks forward without a card
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            prev = tp / "prev"
            prev.mkdir()
            sp = tp / "src.png"
            Image.fromarray(src).save(sp)
            Image.fromarray(draft).save(prev / "raw_edit.png")
            Image.fromarray(added.astype(np.uint8) * 255).save(prev / "draft_mask.png")
            protected = np.zeros((h, w), dtype=np.uint8)
            protected[87:97, 110:125] = 255
            Image.fromarray(protected).save(prev / "protect_mask.png")
            (prev / "changes.json").write_text(
                json.dumps({"op": "add", "pixel_art_requested": True, "spatial_hints": ["center"]}),
                encoding="utf-8",
            )
            rejoin_dir = tp / "rejoin"
            step = {
                "kind": "edit", "id": "rj", "keep_unchanged": True, "operation": "add",
                "input": str(sp), "rejoin": str(prev),
                "goes_too": [{"name": "refl", "box": [100, 170, 155, 215], "box_mode": "box"}], "seed": 7,
            }
            contract.step(step, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step))
            primary = remove_shared.run(step, rejoin_dir, Image.fromarray(src).convert("RGBA"), sp, None, None, None)
            self.assertTrue(primary.is_file())
            rj_rgb = np.asarray(Image.open(primary).convert("RGB"))
            self.assertLess(float(np.abs(rj_rgb[180:205, 110:145].astype(float) - draft[180:205, 110:145]).mean()), 4.0)

            np.testing.assert_array_equal(rj_rgb[protected > 0], src[protected > 0])
            self.assertEqual(json.loads((rejoin_dir / "changes.json").read_text())["spatial_hints"], ["center"])
            self.assertTrue(json.loads((rejoin_dir / "changes.json").read_text())["pixel_art_requested"])
            second_dir = tp / "second"
            second_step = {**step, "rejoin": str(rejoin_dir)}
            del second_step["goes_too"]
            second = remove_shared.run(second_step, second_dir, Image.fromarray(src).convert("RGBA"), sp, None, None, None)
            np.testing.assert_array_equal(np.asarray(Image.open(second).convert("RGB")), rj_rgb)
    def test_missing_replace_keeps_source_and_rejoins_from_a_draft_mask(self):
        h = w = 128
        original = _textured_bg(h, w)
        edited = original.copy()
        old = np.zeros((h, w), bool)
        new = np.zeros((h, w), bool)
        old[35:65, 40:65] = True
        new[30:75, 50:80] = True
        edited[new] = (210, 30, 45)
        source = Image.fromarray(original).convert("RGBA")
        draft = Image.fromarray(edited).convert("RGBA")
        out, mask, facts = whole_edit.join_edit(source, draft, target_mask=old, op="replace", new_thing_missing=True)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(source))
        self.assertIsNone(mask.getbbox())
        self.assertFalse(facts["new_thing_found"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source.save(root / "source.png")
            draft.save(root / "raw_edit.png")
            Image.fromarray(old.astype(np.uint8) * 255).save(root / "target_mask.png")
            Image.fromarray(new.astype(np.uint8) * 255).save(root / "new.png")
            (root / "changes.json").write_text(json.dumps({
                "op": "replace", "draft_target": {"found": False, "label": "lamp"},
                "neighbours_used": ["pot"], "target": {"label": "vase"},
            }))
            step = {"kind": "edit", "id": "join", "operation": "replace", "keep_unchanged": True,
                    "engine": "klein", "rejoin": str(root / "changes.json"), "input": str(root / "source.png"),
                    "new_element": "lamp", "draft_mask": str(root / "new.png")}
            contract.step(step, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step))
            dest = root / "rejoined"
            remove_shared.run(step, dest, source, root / "source.png", None, None, None)
            report = json.loads((dest / "changes.json").read_text())
            self.assertEqual(report["draft_target"]["source"], "caller_mask")
            self.assertEqual(report["neighbours_used"], ["pot"])
            self.assertEqual(report["target"]["label"], "vase")


    def test_missing_replace_uses_change_and_can_rejoin_from_a_draft_mask(self):
        h = w = 128
        original = _textured_bg(h, w)
        edited = original.copy()
        old = np.zeros((h, w), bool)
        new = np.zeros((h, w), bool)
        old[35:65, 40:65] = True
        new[30:75, 50:80] = True
        edited[new] = (210, 30, 45)
        source = Image.fromarray(original).convert("RGBA")
        draft = Image.fromarray(edited).convert("RGBA")
        out, mask, facts = whole_edit.join_edit(source, draft, target_mask=old, op="replace",
                                              new_thing_missing=True, draft_meta={"found": False})
        self.assertIsNotNone(mask.getbbox())
        np.testing.assert_array_equal(np.asarray(out)[45, 59, :3], edited[45, 59])
        self.assertNotIn("needs_answer", facts)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source.save(root / "source.png")
            draft.save(root / "raw_edit.png")
            Image.fromarray(old.astype(np.uint8) * 255).save(root / "target_mask.png")
            Image.fromarray(new.astype(np.uint8) * 255).save(root / "new.png")
            (root / "changes.json").write_text(json.dumps({
                "op": "replace", "draft_target": {"found": False, "label": "lamp"},
                "neighbours_used": ["pot"], "target": {"label": "vase"},
            }))
            step = {"kind": "edit", "id": "join", "operation": "replace", "keep_unchanged": True,
                    "engine": "klein", "rejoin": str(root / "changes.json"), "input": str(root / "source.png"),
                    "new_element": "lamp", "draft_mask": str(root / "new.png")}
            contract.step(step, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step))
            dest = root / "rejoined"
            remove_shared.run(step, dest, source, root / "source.png", None, None, None)
            boxed = {k: v for k, v in step.items() if k not in ("draft_mask", "new_element")}
            boxed.update(box=[50, 30, 80, 75], box_mode="rectangle")
            self.assertFalse(remove_shared.needs_finder(boxed))
            box_dir = root / "boxed"
            output = remove_shared.run(boxed, box_dir, source, root / "source.png", None, None, None)
            np.testing.assert_array_equal(np.asarray(Image.open(output))[45, 72, :3], edited[45, 72])
            self.assertEqual(json.loads((box_dir / "changes.json").read_text())["draft_target"]["source"], "box_rectangle")
            report = json.loads((dest / "changes.json").read_text())
            self.assertEqual(report["draft_target"]["source"], "caller_mask")
            self.assertEqual(report["neighbours_used"], ["pot"])
            self.assertEqual(report["target"]["label"], "vase")

    def test_draft_finder_requires_a_choice_between_two_instances(self):
        from unittest.mock import patch
        import segment

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw_edit.png"
            Image.new("RGB", (128, 100)).save(raw)

            def segment_batch(jobs, **kwargs):
                self.assertTrue(kwargs["instances"])
                folder = Path(jobs[0]["out"])
                both = np.zeros((100, 128), np.uint8)
                parts = []
                for i, x in enumerate((16, 85)):
                    one = np.zeros_like(both)
                    one[25:60, x:x+20] = 255
                    file = f"lamp_{i}.png"
                    Image.fromarray(one).save(folder / file)
                    both |= one
                    parts.append({"mask": file})
                Image.fromarray(both).save(folder / "lamps.png")
                return [{"parts": [{"id": "__new__", "found": True, "mask": "lamps.png", "instances": parts}]}]

            with patch.object(segment, "find_sam3_weights", return_value=Path("fake.safetensors")), \
                 patch.object(segment, "segment_batch", side_effect=segment_batch):
                found, meta, _ = whole_edit.resolve_draft_outlines([(root, raw)], (128, 100), draft_element="lamp")[0]
            self.assertIsNone(found)
            self.assertEqual(meta["source"], "ambiguous")
            self.assertEqual(len(meta["box_candidates"]), 2)

    def test_old_rim_cannot_override_a_fully_kept_pixel(self):
        import draft_join

        source = _textured_bg(128, 128)
        raw = source.copy()
        target = np.zeros(source.shape[:2], bool)
        stay = target.copy()
        target[40:80, 40:80] = True
        stay[51:72, 78:97] = True
        source[target] = (232, 54, 30)
        source[stay & ~target] = (22, 50, 205)
        raw[target | stay] = (21, 180, 100)
        # Use an alpha matte to exercise the old-rim rule independently of binary-edge rematting.
        alpha = stay.astype(np.float32)
        alpha[1, 1] = 0.5
        joined, _, _, _ = draft_join.join(Image.fromarray(source), Image.fromarray(raw),
                                         exclude=target, old_target=target, neighbours=alpha, allow_inventions=True)
        np.testing.assert_array_equal(np.asarray(joined)[stay, :3], source[stay])

    def test_new_element_requires_finder_and_contract_accepts_all_three_ops(self):
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "src.png"
            Image.new("RGB", (128, 128), (120, 120, 120)).save(sp)
            step = {
                "kind": "edit", "id": "rep1", "engine": "klein", "input": str(sp),
                "prompt": "Replace the vase with a brass lantern.", "keep_unchanged": True,
                "operation": "replace", "element": "vase", "new_element": "brass lantern",
                "neighbours": [0, 0, 30, 128], "goes_too": [40, 80, 120, 128], "seed": 17,
            }
            contract.step(step, {}, Path)
            self.assertTrue(remove_shared.needs_finder(step))

    def test_numbered_add_drafts_publish_and_pick_without_drawing(self):
        import edit_drafts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "source.png"
            source = Image.new("RGBA", (64, 64), "grey")
            source.save(source_path)
            dest = root / "job"
            drawn = {}
            for suffix, color in (("1", "red"), ("2", "blue")):
                name = f"whole_{suffix}"
                folder = dest / "drafts" / name
                folder.mkdir(parents=True)
                image = folder / "pass-01.png"
                Image.new("RGBA", source.size, color).save(image)
                (folder / "changes.json").write_text(json.dumps({
                    "op": "add", "source_digest": remove_shared._source_digest(source),
                    "changed_share": int(suffix) / 10,
                }))
                drawn[folder] = ({"id": name, "engine": "klein-4b", "prompt": "Add one light to the side."}, image)
            edit_drafts.publish(source, dest, drawn, [])
            step = {"kind": "edit", "operation": "add", "keep_unchanged": True, "pick": 2,
                    "input": str(source_path), "id": "pick", "rejoin": str(dest / "changes.json")}
            contract.step(step, {}, Path)
            picked = remove_shared.run(step, root / "picked", source, source_path, None, None, None)
            self.assertEqual(picked.read_bytes(), (dest / "candidates/whole_2.png").read_bytes())
            report = json.loads(picked.with_name("changes.json").read_text())
            self.assertEqual(report["proposal"], "whole_2")
            self.assertEqual(report["changed_share"], 0.2)
            self.assertEqual(report["review_state"], "looked at")
            self.assertTrue(picked.with_name("edit-sheet.png").is_file())

    def test_add_draft_asks_keep_model_load_order_and_sheet_order(self):
        from unittest.mock import patch
        import edit_drafts

        step = {
            "kind": "edit", "operation": "add", "keep_unchanged": True,
            "input": "source.png", "id": "add", "seed": 17,
            "drafts": [{"edit_model": "klein", "prompt": "Add one light to the side."},
                       {"edit_model": "qwenedit", "prompt": "Add one bulb inside the round socket.", "seeds": [29, 41]},
                       {"edit_model": "klein", "prompt": "Add one amber bulb behind the shade."}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = Image.new("RGBA", (64, 64))
            step["input"] = str(root / "source.png")
            source.save(step["input"])
            contract.step(step, {}, Path)

            def run(steps, seed, *, priority):
                self.assertEqual([x["seed"] for x in steps], [17, 18, 17, 18, 29, 41])
                self.assertEqual([x["engine"] for x in steps], ["klein"] * 4 + ["qwenedit"] * 2)
                folders = {}
                for one in steps:
                    run_folder = root / one["id"]
                    run_folder.mkdir()
                    source.save(run_folder / "pass-01.png")
                    folders[one["id"]] = run_folder
                return {name: {"state": "ok"} for name in folders}, folders

            with patch("layer_fill_shared._default_runner", side_effect=run):
                drawn, failed = edit_drafts.draw(step, source, root, Path, 2)
            self.assertFalse(failed)
            self.assertEqual([folder.name for folder in drawn],
                             ["whole_1", "whole_2", "whole_1_d2", "whole_2_d2", "whole_1_d3", "whole_2_d3"])

    def test_outline_driven_shared_join_keeps_touching_parts_and_notes_left_out(self):
        """Outline-driven shared join takes old+new outlines, touching parts & cast shadow via
        connected change, excludes disconnected unasked inventions and names their place in
        left_out / unasked_changes so rejoin can take them in with goes_too."""
        h, w = 256, 320
        bg = _textured_bg(h, w)
        src = bg.copy()
        old_mask = np.zeros((h, w), bool)
        old_mask[150:185, 80:150] = True
        src[old_mask] = (90, 55, 35)

        draft = bg.copy()
        # New red hull + mast + white sail touching the hull
        draft[150:185, 80:150] = (205, 45, 45)
        draft[75:152, 110:118] = (40, 30, 25)
        draft[80:145, 118:148] = (245, 245, 240)
        # Soft cast shadow touching right of hull
        draft[175:195, 150:185] = np.clip(draft[175:195, 150:185].astype(np.int16) - 42, 0, 255).astype(np.uint8)
        # Disconnected unasked figure near middle-right edge
        unasked_box = (95, 155, 275, 305)
        draft[unasked_box[0]:unasked_box[1], unasked_box[2]:unasked_box[3]] = (25, 30, 65)

        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            target_mask=old_mask, op="replace",
        )
        out_rgb = np.asarray(out)[..., :3]
        # 1. Tall mast & white sail touching the hull come in via shared connected change
        self.assertLess(float(np.abs(out_rgb[90:140, 120:144].astype(float) - draft[90:140, 120:144]).mean()), 5.0)
        # 2. Disconnected unasked figure at middle-right NEVER comes in and IS named in left_out + unasked_changes
        np.testing.assert_array_equal(
            out_rgb[unasked_box[0]:unasked_box[1], unasked_box[2]:unasked_box[3]],
            src[unasked_box[0]:unasked_box[1], unasked_box[2]:unasked_box[3]],
        )
        self.assertTrue(rep["left_out"])
        self.assertGreater(rep["left_out_pixels"], 0)
        self.assertTrue(rep["unasked_changes"], "expected disconnected unasked figure to be reported")
        self.assertTrue(any("right" in u["place"] for u in rep["unasked_changes"]))
        self.assertTrue(any("Left-out change" in w_s for w_s in rep["warnings"]))

    def test_plain_edit_keeps_every_separate_change(self):
        """Blocker 5: plain `operation: edit` with `keep_unchanged: true` and no named target
        must preserve EVERY separate changed region (e.g. two disconnected recoloured areas)."""
        h, w = 256, 320
        src = _textured_bg(h, w)
        draft = src.copy()
        draft[40:90, 30:85] = (220, 40, 45)
        draft[160:215, 220:280] = (35, 190, 210)

        out, _, rep = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="edit")
        out_rgb = np.asarray(out)[..., :3]
        self.assertLess(float(np.abs(out_rgb[50:80, 40:75].astype(float) - draft[50:80, 40:75]).mean()), 2.0)
        self.assertLess(float(np.abs(out_rgb[170:205, 230:270].astype(float) - draft[170:205, 230:270]).mean()), 2.0)
        # Unchanged middle stays byte-exact source
        np.testing.assert_array_equal(out_rgb[110:140, 120:180], src[110:140, 120:180])
        self.assertEqual(rep["join"], "draft_join")

    def test_plain_edit_does_not_take_a_recolour_for_drift(self):
        """A large dark thing in another colour, while the whole draft drifts a little: the colour stays the one of the draft."""
        h, w = 384, 320
        src = _textured_bg(h, w)
        coat = np.zeros((h, w), bool)
        coat[90:290, 110:230] = True
        shade = np.linspace(.6, 1.2, h)[:, None]
        src[coat] = np.clip(np.stack([92 * shade, 36 * shade, 42 * shade], -1) + np.zeros((h, w, 1)), 0, 255).astype(np.uint8)[coat]
        draft = np.clip(src.astype(np.int16) + (4, -3, 5), 0, 255).astype(np.uint8)
        draft[coat] = np.clip(np.stack([30 * shade, 96 * shade, 52 * shade], -1) + np.zeros((h, w, 1)), 0, 255).astype(np.uint8)[coat]
        out, _, rep = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="edit")
        inner = np.s_[100:280, 120:220]
        self.assertLess(float(np.abs(np.asarray(out)[..., :3][inner].astype(float) - draft[inner]).max(axis=-1).max()), 16)

    def test_plain_edit_gives_back_faint_marks_and_keeps_a_small_clear_one(self):
        h, w = 320, 320
        src = np.full((h, w, 3), (120, 130, 140), np.uint8)
        draft = src.copy()
        draft[40:180, 40:180] = (200, 60, 40)       # asked for
        draft[250:275, 40:65] = (40, 40, 44)        # a small thing that was asked for too
        draft[230:280, 230:280] = (134, 144, 154)   # drift of the redraw
        out, _, rep = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="edit")
        out = np.asarray(out)[..., :3]
        np.testing.assert_array_equal(out[200:310, 200:310], src[200:310, 200:310])
        self.assertLess(int(out[262, 52].max()), 70)
        self.assertEqual(len(rep["taken_changes"]), 2)
        self.assertEqual([(row["number"], row["place"]) for row in rep["unasked_changes"]], [(3, "bottom-right")])
        self.assertTrue(any("#3 at bottom-right" in text for text in rep["warnings"]))

    def test_tone_matching_leaves_no_specks_on_a_grainy_wall(self):
        """Two walls close in colour whose brightness moved apart in the redraw: the grain must not switch between both shifts."""
        rng = np.random.default_rng(5)
        grain = rng.normal(0, 2.2, (320, 480, 1))
        src = np.empty((320, 480, 3))
        src[:, :240], src[:, 240:] = (112, 96, 66), (84, 70, 40)
        draft = src.copy()
        draft[:, :240], draft[:, 240:] = (104, 104, 82), (98, 90, 68)
        src, draft = (np.clip(x + grain, 0, 255).astype(np.uint8) for x in (src, draft))
        reference = np.ones((320, 480), bool)
        args = (src, np.dstack([draft, np.full((320, 480), 255, np.uint8)]), np.zeros((320, 480), bool), reference,
                np.zeros((320, 480), bool), np.full((320, 480), 999.), False, False)
        def specks(calm):
            shift = draft_join._fit_join_tone(*args, calm=calm)[0][..., :3].astype(np.float32) - draft
            return float(np.abs(shift[:, 20:220] - np.median(shift[:, 20:220], axis=(0, 1))).max(axis=2).mean())
        self.assertLess(specks(True), .5 * specks(False))

    def test_pixel_art_keeps_the_cells_around_a_change(self):
        """The redraw made everything brighter: the stones beside the awning stay the ones of the source, the awning is new to its edge."""
        rng = np.random.default_rng(6)
        cells = np.array([[142, 141, 146], [120, 100, 90], [60, 60, 66]], np.uint8)[rng.integers(0, 3, (64, 64))]
        cells[20:40, 10:54] = (156, 112, 210)
        src = cells.repeat(4, 0).repeat(4, 1)
        draft = np.clip(src.astype(np.int16) + 24, 0, 255).astype(np.uint8)
        draft[80:160, 40:216] = (0, 224, 40)
        out, mask = src.copy(), np.zeros((256, 256), np.uint8)
        mask[68:168, 32:224] = 255
        out[mask > 0] = draft[mask > 0]
        edit_unnamed._peel_rim(out, mask, src, draft)
        awning = np.zeros((256, 256), bool)
        awning[80:160, 40:216] = True
        np.testing.assert_array_equal(out[~awning], src[~awning])
        np.testing.assert_array_equal(out[awning], draft[awning])

    def test_a_step_that_the_cut_made_fades_and_the_edge_of_a_change_stays(self):
        """The worktop of the draft is brighter beyond the border too. The sky is darker up to its own edge, however little."""
        src = np.full((300, 400, 3), (170, 166, 161), np.uint8)
        inside = np.s_[60:240, 80:320]
        mask = np.zeros((300, 400), np.uint8)
        mask[inside] = 255
        for everywhere in (True, False):
            draft = src.copy()
            draft[:] = (181, 178, 173) if everywhere else src
            draft[inside] = (181, 178, 173)
            draft[120:180, 160:240] = (60, 40, 40)      # something new, far from the border
            out = src.copy()
            out[inside] = draft[inside]
            edit_unnamed._level_border(out, mask, draft.astype(np.float32) - src, src, np.ones((300, 400), bool))
            np.testing.assert_array_equal(out[mask == 0], src[mask == 0])
            step = int(np.abs(np.diff(out[90, 60:200].astype(int), axis=0)).max())
            if everywhere:
                self.assertLessEqual(step, 3)
                self.assertGreater(int(np.abs(out[150, 200].astype(int) - src[150, 200]).max()), 90)
            else:
                np.testing.assert_array_equal(out[inside], draft[inside])

    def edited(self, src, draft, **more):
        out, _, report = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="edit", **more)
        return np.asarray(out)[..., :3], report

    def test_a_faint_wish_is_the_draft_and_the_rest_stays(self):
        """A sky a little darker, light snow, freckles away: nothing clear changed, so nothing is too faint."""
        rng = np.random.default_rng(1)
        meadow = np.full((192, 256, 3), (99, 139, 178), np.uint8)
        meadow[124:] = (103, 125, 72)
        sky = meadow.copy()
        sky[:124] -= 16
        snow = meadow.copy()
        for y, x in zip(rng.integers(4, 180, 36), rng.integers(4, 250, 36)):
            snow[y:y + 2, x:x + 2] = np.minimum(meadow[y:y + 2, x:x + 2].astype(int) + 40, 255)
        face = np.full((192, 256, 3), (222, 184, 160), np.uint8)
        freckles = face.copy()
        for y, x in zip(rng.integers(60, 120, 12), rng.integers(80, 170, 12)):
            freckles[y:y + 2, x:x + 2] = (190, 140, 115)
        for src, draft in ((meadow, sky), (meadow, snow), (freckles, face)):
            out, report = self.edited(src, draft)
            np.testing.assert_array_equal(out, draft)
            self.assertGreater(report["draft_taken_share"], 0)
            self.assertEqual(report["unasked_changes"], [])
        grain = rng.normal(0, 3, (192, 256, 1))
        src, draft = (np.clip(x + grain, 0, 255).astype(np.uint8) for x in (meadow, sky))
        draft[150:] = np.clip(draft[150:].astype(int) + 1, 0, 255)     # what nobody would see is no change
        out, _ = self.edited(src, draft)
        np.testing.assert_array_equal(out[:120], draft[:120])
        np.testing.assert_array_equal(out[140:], src[140:])

    def test_flakes_beside_a_white_roof_come_along_as_one_change(self):
        """The roof is the clear change, and the flakes over the plain road are far smaller. Many of them are the wish; two are not."""
        rng = np.random.default_rng(4)
        src = np.full((320, 480, 3), (92, 94, 100), np.uint8)
        src[:120] = (110, 70, 50)
        roof = src.copy()
        roof[20:110, 60:300] = (235, 238, 244)
        places = [(y, x) for y in range(150, 300, 24) for x in range(20, 460, 40)]
        for flakes in (places, places[:2]):
            draft = roof.copy()
            for y, x in flakes:
                draft[y:y + 4, x:x + 4] = (190, 192, 198)
            draft = np.clip(draft.astype(float) + rng.normal(0, 1, (320, 480, 1)), 0, 255).astype(np.uint8)
            out, report = self.edited(src, draft)
            kept = sum(int(out[y + 1, x + 1, 0]) > 170 for y, x in flakes)
            if flakes is places:
                self.assertEqual(kept, len(places))
                self.assertLess(len(report["taken_changes"]), 8)
                self.assertLess(int(np.abs(out[160:290, 30:50].astype(int) - src[160:290, 30:50]).max()), 8)
            else:
                self.assertTrue(kept == 2 or report["unasked_changes"])

    def test_a_raindrop_comes_whole_also_over_restless_ground(self):
        """The bright spot of a drop is far stronger than its dark side, and leaves behind the glass are not calm."""
        import edit_unnamed

        src = np.full((320, 480, 3), 120, np.uint8)
        src[:, 330:] = np.rint(122 + 50 * np.sin(np.arange(150) / 3))[None, :, None]
        paint = src.astype(np.float32)
        places = [(y, x) for y in range(20, 300, 24) for x in range(20, 460, 44)]
        for y, x in places:
            paint[y:y + 8, x:x + 5] -= 30
            paint[y + 8:y + 12, x:x + 5] = 250
        free = np.ones(src.shape[:2], bool)
        out, mask = src.copy(), np.zeros(src.shape[:2], np.uint8)
        edit_unnamed._take_marks(src, paint - src, out, mask, free)
        moved = np.abs(out[..., 0].astype(float) - src[..., 0])
        wished = np.abs(paint[..., 0] - src[..., 0])
        self.assertGreater(min(moved[y + 9, x + 2] / wished[y + 9, x + 2] for y, x in places), .9)
        dark = [moved[y + 5, x + 2] / wished[y + 5, x + 2] > .6 for y, x in places]
        self.assertGreater(sum(dark), .9 * len(places))

    def test_a_draft_that_changed_nearly_everywhere_is_taken_whole(self):
        src = _textured_bg(240, 320)
        draft = np.clip(src.astype(int) + 12, 0, 255).astype(np.uint8)
        draft[:180] = _textured_bg(180, 320)[::-1, ::-1] // 3
        out, report = self.edited(src, draft)
        self.assertTrue(report.get("whole_draft_taken"), report["warnings"])
        np.testing.assert_array_equal(out, draft)
        self.assertTrue(any("whole draft was taken" in text for text in report["warnings"]))

    def test_a_shift_of_the_whole_picture_is_the_wish_when_little_else_stands_out(self):
        """Light fog greys everything, and the darkest places a little more. Beside a new red thing the same grey is drift, and that is said."""
        src = _textured_bg(240, 320)
        src[150:200, 40:120] = (30, 34, 30)
        fog = np.rint(src + (np.array([190, 194, 198]) - src) * .16).astype(np.uint8)
        out, report = self.edited(src, fog)
        self.assertLess(float(np.abs(out.astype(int) - fog).mean()), 1)
        fog[40:120, 180:280] = (210, 30, 24)
        out, report = self.edited(src, fog)
        self.assertLess(float(np.abs(out[215:, :160].astype(int) - src[215:, :160]).mean()), 3)
        self.assertTrue(report.get("shift_taken_out"))

    def test_pixel_art_keeps_no_old_tiles_in_a_roof_of_nearly_the_same_brown(self):
        """The roof became a little redder, some tiles less than the others. Those went back as unchanged and stood as holes in the new roof."""
        import edit_unnamed

        src = np.full((96, 96, 3), (88, 160, 255), np.uint8)
        src[20:60, 10:86] = (125, 70, 45)
        paint = src.copy()
        paint[20:60, 10:86] = (158, 70, 45)
        paint[20:34, 40:60] = (143, 66, 45)
        out, mask = src.copy(), np.zeros(src.shape[:2], np.uint8)
        area = np.s_[16:64, 6:90]
        out[area], mask[area] = paint[area], 255
        edit_unnamed._peel_rim(out, mask, src, paint)
        self.assertTrue((out == paint).all())
        self.assertFalse(mask[16:20].any())

    def test_the_small_stars_come_with_the_large_ones(self):
        """Three large stars were taken, and four tiny ones went without a word. A dark disc a few levels off is the drift of the draft."""
        import edit_unnamed

        yy, xx = np.mgrid[:480, :640]
        src = np.full((480, 640, 3), (24, 51, 125), np.uint8)
        disc = (yy - 240) ** 2 + (xx - 140) ** 2 < 110 ** 2
        src[disc] = (3, 40, 104)
        paint = src.copy()
        paint[disc] += np.uint8(9)
        large, small = [(60, 380), (120, 500), (260, 420)], [(40, 560), (90, 310), (200, 600), (330, 520)]
        out, mask = src.copy(), np.zeros(src.shape[:2], np.uint8)
        out[disc], mask[disc] = paint[disc], 255
        for y, x in large + small:
            r = 7 if (y, x) in large else 1
            paint[y - r:y + r + 1, x - r:x + r + 1] = (250, 248, 220)
        for y, x in large:
            out[y - 9:y + 10, x - 9:x + 10], mask[y - 9:y + 10, x - 9:x + 10] = paint[y - 9:y + 10, x - 9:x + 10], 255
        every = np.ones(src.shape[:2], bool)
        rows, _, _ = edit_unnamed.settle(src, paint, paint.copy(), out, mask, visible=every, stays=~every, take=~every, pixel=False)
        self.assertTrue(all(out[y, x, 0] > 200 for y, x in large + small))
        self.assertTrue((out[disc] == src[disc]).all())
        self.assertEqual(len(rows), 1)

    def test_small_stains_go_without_the_tone_of_the_draft(self):
        """The shift of the whole draft is wider than a few small stains, and still the stains are the wish."""
        clean = _textured_bg(320, 400)
        src = clean.copy()
        spots = [(60, 60), (120, 300), (200, 90), (260, 240), (150, 180)]
        for y, x in spots:
            src[y:y + 7, x:x + 7] = (24, 22, 30)
        out, report = self.edited(src, np.clip(clean.astype(int) + (12, 4, -8), 0, 255).astype(np.uint8))
        self.assertLess(float(np.abs(out.astype(int) - src)[280:].mean()), 3)
        self.assertGreater(min(int(out[y + 3, x + 3].min()) for y, x in spots), 60)
        self.assertTrue(report.get("shift_taken_out"))

    def test_on_pixel_art_a_small_thing_in_a_colour_of_its_own_gets_no_specks(self):
        """A coat with many shades of blue took all the new colours, and the light blue tie in it became grey and strong blue in turn."""
        import layer_fill_flat_pixel as flat

        src = np.full((96, 96, 3), (216, 170, 110), np.uint8)
        src[::8] = (150, 104, 66)
        src[16:88, 16:80] = (40, 42, 74)
        src[20:32, 44:52] = (150, 160, 176)
        coat = np.zeros(src.shape[:2], bool)
        coat[16:88, 16:80] = True
        rng = np.random.default_rng(5)
        paint = src.copy()
        shade = np.linspace(0, 70, 64)[None, :, None] + rng.integers(-6, 7, (72, 64, 3))
        paint[16:88, 16:80] = np.clip(np.array([0, 90, 170]) + shade, 0, 255)
        paint[20:32, 44:52] = np.array([70, 190, 220]) + rng.integers(-8, 9, (12, 8, 3))
        out = flat.snap_painted_pixel_art(src, paint, coat, pixel_art=True, new_colours=True, near_colours=True)[0].astype(int)
        self.assertLess(np.abs(out[20:32, 44:52] - (70, 190, 220)).max(), 40)

    def test_pixel_art_changes_to_a_colour_close_to_the_old_one(self):
        rng = np.random.default_rng(1)
        cells = np.array([[90, 110, 96], [120, 140, 110]], np.uint8)[rng.integers(0, 2, (48, 64))]
        cells[12:21, 20:29] = (40, 52, 90)
        changed = cells.copy()
        changed[12:21, 20:29] = (44, 60, 112)
        src, draft = (x.repeat(4, 0).repeat(4, 1) for x in (cells, changed))
        out, _ = self.edited(src, draft, pixel_art=True)
        np.testing.assert_array_equal(out, draft)

    def test_what_changed_as_much_beside_the_change_comes_along(self):
        """The draft moved everywhere, so the join is careful. The sky low between two trees still is the new one."""
        src = _textured_bg(240, 320)
        src[:150] = (150, 190, 230)
        src[60:150, 100:130] = src[60:150, 180:210] = (40, 70, 40)
        draft = np.clip(src.astype(int) + (34, 31, 8), 0, 255).astype(np.uint8)
        draft[:150] = np.linspace((10, 20, 40), (70, 100, 130), 150)[:, None].astype(np.uint8)
        draft[60:150, 100:130] = draft[60:150, 180:210] = (30, 56, 32)
        out, _ = self.edited(src, draft)
        self.assertLess(int(np.abs(out[4:140, 140:170].astype(int) - draft[4:140, 140:170]).max()), 24)

    def test_a_faint_change_left_out_comes_back_by_its_number(self):
        src = np.full((192, 256, 3), (99, 139, 178), np.uint8)
        src[124:] = (103, 125, 72)
        draft = src.copy()
        draft[28:91, 35:114] = (215, 52, 33)
        for size in (8, 18, 24):
            patch = np.s_[140:140 + size, 169:169 + size]
            faint = draft.copy()
            faint[patch] += 16
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                Image.fromarray(src).save(folder / "src.png")
                Image.fromarray(faint).save(folder / "raw_edit.png")
                out, report = self.edited(src, faint)
                np.testing.assert_array_equal(out[patch], src[patch])
                whole_edit.persist_taken_changes(report, folder)
                self.assertEqual([row["number"] for row in report["unasked_changes"]], [2])
                (folder / "changes.json").write_text(json.dumps(report))
                step = {"kind": "edit", "id": "again", "keep_unchanged": True, "operation": "edit", "input": str(folder / "src.png"),
                        "rejoin": str(folder / "changes.json"), "goes_too": ["#2"], "seed": 7}
                contract.step(step, {}, Path)
                self.assertFalse(remove_shared.needs_finder(step))
                made = remove_shared.run(step, folder / "again", Image.fromarray(src).convert("RGBA"), folder / "src.png", None, None, None)
                again = np.asarray(Image.open(made).convert("RGB"))
                self.assertLessEqual(int(np.abs(again[patch].astype(int) - faint[patch]).max()), 1)
                np.testing.assert_array_equal(again[32:87, 39:110], draft[32:87, 39:110])       # and the main change is still there
                report = json.loads((folder / "again/changes.json").read_text())
                self.assertEqual(report["unasked_changes"], [])
                self.assertEqual([row["number"] for row in report["taken_changes"]], [1, 2])

    def test_pixel_art_takes_the_colour_that_was_asked_for(self):
        """A blue door made red has a red that no pixel of the source has. Few colours, whole cells."""
        rng = np.random.default_rng(3)
        cells = np.array([[96, 104, 118], [120, 128, 140], [70, 76, 90]], np.uint8)[rng.integers(0, 3, (48, 48))]
        cells[16:40, 14:30] = (40, 70, 190)
        cells[16:40, 14:30:4] = (24, 40, 120)
        src = cells.repeat(4, 0).repeat(4, 1)
        draft = src.copy()
        draft[64:160, 56:120] = np.where((src[64:160, 56:120, 2:] > 150), (196, 30, 34), (120, 14, 20))
        out, _, _ = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="edit", pixel_art=True)
        out = np.asarray(out)[..., :3]
        door = out[72:152, 64:112].reshape(-1, 3).astype(int)
        self.assertTrue((door[:, 0] > door[:, 2] + 60).mean() > .95)
        self.assertLessEqual(len(set(map(tuple, out.reshape(-1, 3))) - set(map(tuple, src.reshape(-1, 3)))), 8)
        np.testing.assert_array_equal(out[::4, ::4].repeat(4, 0).repeat(4, 1), out)

    def test_pixel_art_red_does_not_become_the_orange_of_the_fire(self):
        """The colour that was asked for lies near one of the source, but it is not that one."""
        rng = np.random.default_rng(4)
        cells = np.array([[80, 40, 26], [98, 66, 46], [50, 28, 20]], np.uint8)[rng.integers(0, 3, (48, 48))]
        cells[36:44, 4:12] = (186, 68, 19)
        cells[8:28, 20:40] = (44, 90, 40)
        src = cells.repeat(4, 0).repeat(4, 1)
        draft = src.copy()
        draft[32:112, 80:160] = (185, 0, 17)
        out, _, _ = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="edit", pixel_art=True)
        self.assertLess(int(np.median(np.asarray(out)[40:104, 88:152, 1])), 20)

    def test_add_missing_new_thing_never_guesses_and_shows_draft(self):
        """If the new thing is not found in the draft on add, leave source untouched, report
        new_thing_found=False, and point the caller to raw_edit.png for box/point/mask."""
        src = _textured_bg(192, 192)
        draft = src.copy()
        draft[60:120, 60:120] = (200, 140, 40)

        out, mask, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            op="add", new_thing_missing=True, new_thing_label="brass candlestick",
        )
        np.testing.assert_array_equal(np.asarray(out)[..., :3], src)
        self.assertEqual(int(np.asarray(mask).max()), 0)
        self.assertIs(rep["new_thing_found"], False)
        self.assertEqual(rep["raw_draft"], "raw_edit.png")
        self.assertIs(rep["fits"], False)
        self.assertTrue(any("brass candlestick" in w_s and "raw_edit.png" in w_s for w_s in rep["warnings"]))

    def test_add_without_outline_asks_when_neither_change_is_dominant(self):
        """Two equally strong unrelated edits without finder evidence need an answer."""
        src = _textured_bg(192, 192)
        draft = src.copy()
        draft[15:55, 15:55] = (200, 140, 40)
        draft[120:160, 120:160] = (200, 140, 40)

        out, mask, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            op="add", new_thing_missing=True, new_thing_label="brass candlestick",
        )
        np.testing.assert_array_equal(np.asarray(out)[..., :3], src)
        self.assertEqual(int(np.asarray(mask).max()), 0)
        self.assertIs(rep["new_thing_found"], False)
        self.assertEqual(rep["raw_draft"], "raw_edit.png")
        self.assertIs(rep["fits"], False)
        self.assertTrue(rep["needs_answer"].startswith("Nothing was joined."))
        self.assertTrue(any("brass candlestick" in w_s and "raw_edit.png" in w_s for w_s in rep["warnings"]))

    @staticmethod
    def _part(*box, size=300):
        mask = np.zeros((size, size), bool)
        mask[box[1]:box[3], box[0]:box[2]] = True
        return mask

    def _found(self, folder, *masks):
        rows = []
        for i, mask in enumerate(masks, 1):
            Image.fromarray(mask.astype(np.uint8) * 255).save(Path(folder) / f"{i}.png")
            rows.append({"number": i, "mask": f"{i}.png", "box": [0, 0, 9, 9]})
        return {"source": "ambiguous", "multiple_instances": True, "box_candidates": rows}

    def test_larger_replacement_arrives_whole_and_an_unpainted_surface_stays(self):
        src, old, wide = _textured_bg(300, 300), self._part(130, 130, 160, 160), self._part(90, 90, 200, 200)
        src[old] = (30, 30, 200)
        for painted, arrives in ((wide, True), (old, False)):
            draft = src.copy()
            draft[painted] = (200, 60, 30)
            out, _, _ = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), target_mask=old, draft_mask=wide,
                                             op="replace", draft_meta={"source": "sam3_element"})
            changed = np.any(np.asarray(out)[..., :3] != src, axis=2)
            self.assertGreater(changed[old].mean(), .9)
            self.assertEqual(changed[wide & ~old].mean() > .9, arrives)

    def test_a_partly_redrawn_old_instance_is_not_the_added_one(self):
        src, old, new = _textured_bg(300, 300), self._part(40, 40, 90, 90), self._part(190, 190, 240, 240)
        src[old] = (180, 150, 40)
        draft = src.copy()
        draft[40:90, 40:55] = (60, 50, 160)
        draft[new] = (180, 150, 40)
        with tempfile.TemporaryDirectory() as tmp:
            meta = self._found(tmp, old, new)
            out, _, _ = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="add", new_thing_missing=True,
                                             draft_meta=meta, draft_base_dir=tmp)
        self.assertEqual(meta["selected_by_change"], [2])
        np.testing.assert_array_equal(np.asarray(out)[..., :3][old], src[old])

    def test_a_neighbour_that_touches_the_old_thing_is_not_the_replacement(self):
        src, old, near = _textured_bg(300, 300), self._part(100, 100, 150, 150), self._part(149, 100, 199, 150)
        src[old] = (30, 30, 200)
        src[near] = (180, 150, 40)
        draft = src.copy()
        draft[old] = (180, 150, 40)
        draft[100:150, 160:199] = (90, 190, 90)
        with tempfile.TemporaryDirectory() as tmp:
            meta = self._found(tmp, old, near)
            whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), target_mask=old, op="replace", new_thing_missing=True,
                                 draft_meta=meta, draft_base_dir=tmp)
        self.assertEqual(meta["selected_by_change"], [1])

    def test_old_thing_fringe_trimmed_from_touching_neighbour(self):
        """Point b (04): a 2-px orange cow fringe overlapping a foreground stone-wall neighbour
        must be trimmed by source Lab affinity so zero orange fringe is pasted back."""
        h, w = 220, 260
        bg = _textured_bg(h, w)
        src = bg.copy()
        old_cow = np.zeros((h, w), bool)
        old_cow[60:142, 80:180] = True
        src[old_cow] = (225, 115, 30)  # bright orange cow
        wall = np.zeros((h, w), bool)
        wall[140:210, 40:220] = True
        src[wall & ~old_cow] = (120, 122, 126)  # grey stone wall, overlapping 2 px of cow at y=140..141!

        draft = bg.copy()
        draft[wall & ~old_cow] = (120, 122, 126)
        draft[60:142, 80:180] = (185, 185, 190)  # grey horse completely replaces orange cow

        out, _, _ = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            target_mask=old_cow, draft_mask=old_cow, neighbours=wall, op="replace",
        )
        out_rgb = np.asarray(out)[..., :3]
        # Zero orange pixels (R-B > 80) left behind along the wall edge!
        orange = (out_rgb[..., 0].astype(np.int16) - out_rgb[..., 2].astype(np.int16)) > 80
        self.assertEqual(int(orange.sum()), 0)
        # Pure wall below the fringe remains byte-exact source
        np.testing.assert_array_equal(out_rgb[145:205, 50:210], src[145:205, 50:210])

    def test_old_goes_too_shadow_ghost_flagged_while_new_reflection_passes(self):
        """Point b (05 vs 03): a paler purple ghost of an old shadow in goes_too is flagged with
        place and box, while a genuinely replaced red reflection passes cleanly."""
        h, w = 256, 320
        gravel = np.full((h, w, 3), (242, 222, 196), dtype=np.uint8)
        src = gravel.copy()
        go = np.zeros((h, w), bool)
        go[110:155, 120:290] = True
        src[go] = (32, 24, 84)  # dark purple old shadow

        # Case 05: raw draft still holds paler purple ghost wedge in right half of shadow
        raw_ghost = gravel.copy()
        raw_ghost[110:155, 180:290] = (135, 122, 148)
        chk_ghost = whole_edit.check_old_effect_gone(src, raw_ghost, go, np.ones((h, w), bool))
        self.assertIs(chk_ghost["gone"], False)
        self.assertIn("place", chk_ghost)
        self.assertIn("warning", chk_ghost)
        self.assertIn("right", chk_ghost["place"])

        # Case 03: blue reflection completely replaced by bright red reflection -> gone is True
        raw_new = gravel.copy()
        raw_new[go] = (205, 55, 45)
        chk_new = whole_edit.check_old_effect_gone(src, raw_new, go, np.ones((h, w), bool))
        self.assertIs(chk_new["gone"], True)

    def test_own_model_recipe_and_shared_light_pass(self):
        """Point c: replace/add own-model light pass resolves explicit own_model or saved recipe,
        and cleanly reports unknown when neither exists."""
        import layer_fill_shared as lfs

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "plain.png"
            Image.new("RGB", (64, 64), (120, 130, 140)).save(p)
            self.assertIsNone(lfs.resolve_own_recipe(p, None))
            self.assertIsNone(lfs.resolve_own_recipe(p, False))
            rec = lfs.resolve_own_recipe(p, "sdxl_custom.safetensors")
            self.assertEqual(rec["checkpoint"], "sdxl_custom.safetensors")
            self.assertEqual(rec["family"], "sdxl")

    def test_short_klein_base_warns_without_refusing(self):
        """Short base sampling warns, with an exception for caller-supplied LoRAs."""
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "src.png"
            Image.new("RGB", (128, 128), (120, 120, 120)).save(sp)
            bad = {
                "kind": "edit", "id": "b1", "engine": "klein", "model": "klein-base-4b",
                "input": str(sp), "prompt": "a horse", "steps": 4, "cfg": 5.0, "seed": 17,
            }
            contract.step(bad, {}, Path)
            self.assertIn("screen-door grid", contract.klein_step_notes([bad])[0])
            self.assertEqual(contract.klein_step_notes([{**bad, "loras": [{"file": "short.safetensors"}]}]), [])
            self.assertEqual(contract.klein_step_notes([{**bad, "steps": 28}]), [])
            # Proper 28 steps passes, and distilled klein at 4 steps passes
            contract.step({**bad, "steps": 28, "cfg": 4.0}, {}, Path)
            contract.step({
                "kind": "edit", "id": "d1", "engine": "klein",
                "input": str(sp), "prompt": "a horse", "steps": 4, "seed": 17,
            }, {}, Path)

    def test_wide_change_warning_directs_caller_to_tight_and_goes_too(self):
        """When wide: true (wide_change_taken) triggers, warn plainly to start from tight + goes_too."""
        h, w = 220, 260
        src = _textured_bg(h, w)
        draft = src.copy()
        target = np.zeros((h, w), dtype=bool)
        target[10:210, 12:248] = True
        # A change just beyond a large target can still alter most of its remaining exterior.
        draft[8:212, 3:257] = np.clip(src[8:212, 3:257].astype(np.int16) + np.array([55, -45, 40]), 0, 255).astype(np.uint8)
        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            target_mask=target, draft_mask=target, op="replace",
        )
        self.assertTrue(rep["wide_change_taken"])
        self.assertIn("_tight_image", rep)
        self.assertTrue(
            any("wide: true" in w_s and "tight_join.png" in w_s and "goes_too" in w_s for w_s in rep["warnings"]),
            f"Expected wide: true guidance warning, got: {rep['warnings']}",
        )


    def test_wide_connected_repaint_stays_out_and_is_numbered(self):
        h, w = 220, 260
        src = _textured_bg(h, w)
        draft = src.copy()
        target = np.zeros((h, w), dtype=bool)
        target[80:140, 80:140] = True
        # Large connected tone/colour change (~49% of canvas, <50% so global tone stays on background) attached to target
        draft[15:200, 35:190] = np.clip(src[15:200, 35:190].astype(np.int16) + np.array([55, -45, 40]), 0, 255).astype(np.uint8)
        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            target_mask=target, draft_mask=target, op="replace",
        )
        self.assertFalse(rep["wide_change_taken"])
        np.testing.assert_array_equal(np.asarray(out)[20:40, 45:70, :3], src[20:40, 45:70])
        self.assertTrue(rep["places"])
        self.assertEqual(rep["places"][0]["mark"], "P1")
        self.assertTrue(any('goes_too: ["P1"]' in note for note in rep["warnings"]))

    def test_replace_and_add_accept_stays_outlines_from_and_goes_too_box_mode(self):
        """Contract & rejoin support f2e89d7e1 stays, outlines_from, and goes_too box_mode='box' on replace/add."""
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            sp = tp / "src.png"
            src = _textured_bg(192, 192)
            Image.fromarray(src).save(sp)
            prev = tp / "prev"
            prev.mkdir()
            draft = src.copy()
            draft[60:110, 60:110] = (205, 50, 45)
            draft[125:155, 70:120] = np.clip(src[125:155, 70:120].astype(np.int16) - 45, 0, 255).astype(np.uint8)
            Image.fromarray(draft).save(prev / "raw_edit.png")
            dm = np.zeros((192, 192), dtype=np.uint8)
            dm[60:110, 60:110] = 255
            Image.fromarray(dm).save(prev / "draft_mask.png")
            (prev / "changes.json").write_text(json.dumps({"op": "add"}), encoding="utf-8")

            step = {
                "kind": "edit", "id": "rj_box", "keep_unchanged": True, "operation": "add",
                "input": str(sp), "rejoin": str(prev / "changes.json"),
                "stays": [{"name": "top_left", "mask": str(prev / "draft_mask.png")}],
                "goes_too": [{"name": "shadow_zone", "box": [65, 120, 125, 160], "box_mode": "box"}],
                "seed": 11,
            }
            contract.step(step, {}, Path)
            # Rejoin with box_mode='box' needs no SAM 3 and runs on CPU
            step_cpu = {**step}
            del step_cpu["stays"]
            self.assertFalse(remove_shared.needs_finder(step_cpu))
            out_dir = tp / "out"
            primary = remove_shared.run(step_cpu, out_dir, Image.fromarray(src).convert("RGBA"), sp, None, None, None)
            self.assertTrue(primary.is_file())
            rj_rgb = np.asarray(Image.open(primary).convert("RGB"))
            # Shadow inside goes_too box_mode='box' came in while unchanged corners stayed exact source
            self.assertLess(float(np.abs(rj_rgb[132:148, 78:112].astype(float) - draft[132:148, 78:112]).mean()), 6.0)
            np.testing.assert_array_equal(rj_rgb[5:35, 5:35], src[5:35, 5:35])

    def test_sheet_draws_found_draft_outline_and_notes_new_thing_in_changes_json(self):
        """Point 1: sheet shows found outline drawn on raw draft with the exact line below it and in changes.json."""
        h, w = 240, 320
        src = _textured_bg(h, w)
        draft = src.copy()
        dmask = np.zeros((h, w), dtype=bool)
        dmask[60:140, 100:190] = True
        draft[dmask] = (40, 110, 215)

        # Layout A: no tight/connected difference -> still emits 3-panel sheet with drawn outline on raw draft
        _, _, rep = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            draft_mask=dmask, new_thing_label="blue ceramic lamp", op="add",
        )
        pct = round(100.0 * float(dmask.mean()), 1)
        expected_line = (
            f"taken as the new thing: blue ceramic lamp, {pct:.1f} % of the picture; "
            "if this is not it, rejoin with draft_mask, box or points"
        )
        self.assertEqual(rep.get("new_thing_note"), expected_line)
        self.assertIn(expected_line, rep["warnings"])
        self.assertEqual(rep.get("sheet"), "sheet.png")
        sheet_a = rep.get("_sheet_image")
        self.assertIsNotNone(sheet_a)
        self.assertGreaterEqual(sheet_a.width, 3 * w)
        # Middle panel has the vivid magenta outline drawn on the raw draft
        sheet_arr = np.asarray(sheet_a)
        mid_panel = sheet_arr[:, w:2 * w + 10]
        magenta_px = (mid_panel[..., 0] > 220) & (mid_panel[..., 1] < 80) & (mid_panel[..., 2] > 180)
        self.assertGreater(int(magenta_px.sum()), 100)

        # Layout B: with connected/tight split -> emits two-row sheet including large Found on raw draft row
        draft_wide = draft.copy()
        draft_wide[138:215, 105:265] = np.clip(
            src[138:215, 105:265].astype(np.int16) - 45, 0, 255
        ).astype(np.uint8)
        _, _, rep_b = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft_wide),
            draft_mask=dmask, new_thing_label="blue ceramic lamp", op="add",
        )
        self.assertEqual(rep_b.get("new_thing_note"), expected_line)
        sheet_b = rep_b.get("_sheet_image")
        self.assertIsNotNone(sheet_b)
        self.assertGreater(sheet_b.height, h * 1.5)

    def test_targetless_edit_lists_numbered_taken_changes_and_cpu_rejoin_stays_removes_one(self):
        """Point 2: targetless operation: edit lists each taken change with number/box/place/share,
        keeps unasked_changes only for left-out changes, and lets CPU rejoin remove unwanted ones via stays."""
        h, w = 256, 320
        src = _textured_bg(h, w)
        draft = src.copy()
        # Three separate changes: top-left, center, bottom-right
        r1 = (slice(20, 75), slice(20, 80))
        r2 = (slice(100, 155), slice(130, 190))
        r3 = (slice(185, 238), slice(235, 295))
        draft[r1] = (220, 45, 45)
        draft[r2] = (45, 190, 90)
        draft[r3] = (45, 110, 225)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            sp = tp / "src.png"
            Image.fromarray(src).save(sp)
            prev = tp / "prev"
            prev.mkdir()
            Image.fromarray(draft).save(prev / "raw_edit.png")

            out_im, soft_m, rep = whole_edit.join_edit(Image.fromarray(src), Image.fromarray(draft), op="edit")
            whole_edit.persist_taken_changes(rep, prev)
            out_im.save(prev / "pass-01.png")
            soft_m.save(prev / "mask.png")
            (prev / "changes.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

            # unasked_changes stays only for left-out changes
            self.assertEqual(rep["unasked_changes"], [])
            self.assertEqual(len(rep["taken_changes"]), 3)
            self.assertEqual(
                rep["taken_changes_note"],
                "taken: 3 separate changes; name in stays what you did not ask for",
            )
            self.assertIn(rep["taken_changes_note"], rep["warnings"])
            for idx, row in enumerate(rep["taken_changes"], 1):
                self.assertEqual(row["number"], idx)
                self.assertEqual(len(row["box"]), 4)
                self.assertIsInstance(row["place"], str)
                self.assertGreater(row["share"], 0.0)
                self.assertTrue((prev / row["mask"]).is_file())
            self.assertEqual([o["number"] for o in rep["outlines"]], [1, 2, 3])

            # CPU rejoin with stays: ["#3"] removes the third change without a card
            rj1_dir = tp / "rj1"
            step1 = {
                "kind": "edit", "id": "rj1", "keep_unchanged": True, "operation": "edit",
                "input": str(sp), "rejoin": str(prev / "changes.json"),
                "stays": ["#3"], "seed": 7,
            }
            contract.step(step1, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step1))
            primary1 = remove_shared.run(step1, rj1_dir, Image.fromarray(src).convert("RGBA"), sp, None, None, None)
            rj1_rgb = np.asarray(Image.open(primary1).convert("RGB"))
            # #3 (bottom-right) is back to byte-exact source; #1 and #2 stay taken
            np.testing.assert_array_equal(rj1_rgb[r3], src[r3])
            self.assertLess(float(np.abs(rj1_rgb[r1].astype(float) - draft[r1]).mean()), 2.0)
            self.assertLess(float(np.abs(rj1_rgb[r2].astype(float) - draft[r2]).mean()), 2.0)

            ch1 = json.loads((rj1_dir / "changes.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ch1["taken_changes"]), 2)
            self.assertEqual([r["number"] for r in ch1["taken_changes"]], [1, 2])
            self.assertEqual(
                ch1["taken_changes_note"],
                "taken: 2 separate changes; name in stays what you did not ask for",
            )

            # Second chained CPU rejoin with stays: [1, 3] removes both #1 and #3, leaving only #2;
            # passing stays: [1] alone replaces #3 so #3 comes back.
            rj2_dir = tp / "rj2"
            step2 = {
                "kind": "edit", "id": "rj2", "keep_unchanged": True, "operation": "edit",
                "input": str(sp), "rejoin": str(rj1_dir / "changes.json"),
                "stays": [1, 3], "seed": 7,
            }
            contract.step(step2, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step2))
            primary2 = remove_shared.run(step2, rj2_dir, Image.fromarray(src).convert("RGBA"), sp, None, None, None)
            rj2_rgb = np.asarray(Image.open(primary2).convert("RGB"))
            np.testing.assert_array_equal(rj2_rgb[r1], src[r1])
            np.testing.assert_array_equal(rj2_rgb[r3], src[r3])
            self.assertLess(float(np.abs(rj2_rgb[r2].astype(float) - draft[r2]).mean()), 2.0)

            rj3_dir = tp / "rj3"
            step3 = {**step2, "id": "rj3", "stays": [1]}
            primary3 = remove_shared.run(step3, rj3_dir, Image.fromarray(src).convert("RGBA"), sp, None, None, None)
            rj3_rgb = np.asarray(Image.open(primary3).convert("RGB"))
            np.testing.assert_array_equal(rj3_rgb[r1], src[r1])
            self.assertLess(float(np.abs(rj3_rgb[r3].astype(float) - draft[r3]).mean()), 2.0)

    def test_outline_only_plans_and_runs_for_remove_replace_and_add(self):
        """Point 1: outline_only: true plans and runs for remove, replace, and add."""
        import main
        from paths import runtime_path

        out_root = runtime_path("output")
        out_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out_root) as tmp:
            tp = Path(tmp)
            sp = tp / "src.png"
            src = Image.fromarray(_textured_bg(96, 96)).convert("RGBA")
            src.save(sp)
            m = np.zeros((96, 96), dtype=np.uint8)
            m[20:50, 20:50] = 255
            mp = tp / "mask.png"
            Image.fromarray(m).save(mp)

            for op, plan_extra, run_extra in [
                ("remove", {"element": "lamp", "behind": "wall"}, {"remove_target": str(mp), "behind": "wall"}),
                ("replace", {"element": "lamp", "new_element": "vase", "prompt": "replace lamp"}, {"remove_target": str(mp)}),
                ("add", {"stays": ["person"], "prompt": "add a cat"}, {"stays": [str(mp)]}),
            ]:
                with self.subTest(op=op):
                    brief = {"goal": "edit", "input": str(sp), "keep_unchanged": True,
                             "operation": op, "outline_only": True, "seed": 17, **plan_extra}
                    planned = main.plan(brief, brief=True)
                    self.assertTrue(planned["ok"], planned)
                    dest = tp / f"oo_{op}"
                    dest.mkdir()
                    step = {"id": f"oo_{op}", "kind": "edit", "input": str(sp), "keep_unchanged": True,
                            "operation": op, "outline_only": True, "seed": 17, **run_extra}
                    primary = remove_shared.run(step, dest, src, sp, None, None, None)
                    self.assertEqual(primary.name, "outline-preview.png")
                    self.assertTrue((dest / "outline-preview.png").is_file())
                    self.assertTrue((dest / "removal.json").is_file())
                    self.assertTrue((dest / "changes.json").is_file())

    def test_ambiguous_numbered_draft_instances_can_be_rejoined_without_a_finder(self):
        """Two instances require a choice, even if both overlap in x like a reflection."""
        from unittest.mock import patch
        import segment
        import steer

        h, w = 160, 128
        src_arr = _textured_bg(h, w)
        draft_arr = src_arr.copy()
        top_box = (slice(20, 56), slice(40, 88))
        bot_box = (slice(104, 140), slice(38, 90))
        draft_arr[top_box] = (230, 40, 40)
        draft_arr[bot_box] = (170, 55, 65)
        src_im = Image.fromarray(src_arr).convert("RGBA")
        draft_im = Image.fromarray(draft_arr).convert("RGBA")

        def make_seg(jobs, **kwargs):
            folder = Path(jobs[0]["out"])
            both = np.zeros((h, w), np.uint8)
            parts = []
            for idx, sl in enumerate((bot_box, top_box), 1):
                one = np.zeros((h, w), np.uint8)
                one[sl] = 255
                fname = f"inst_{idx}.png"
                Image.fromarray(one).save(folder / fname)
                both |= one
                parts.append({"mask": fname})
            Image.fromarray(both).save(folder / "both.png")
            return [{"parts": [{"id": "__new__", "found": True, "mask": "both.png", "instances": parts}]}]

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            sp = tp / "src.png"
            src_im.save(sp)
            raw = tp / "raw_edit.png"
            draft_im.save(raw)

            d_num = tp / "num"
            d_num.mkdir()
            draft_im.save(d_num / "raw_edit.png")
            tmask = np.zeros((h, w), bool)
            tmask[top_box] = True
            tmask[bot_box] = True
            Image.fromarray(tmask.astype(np.uint8) * 255).save(d_num / "target_mask.png")
            with patch.object(segment, "find_sam3_weights", return_value=Path("fake")), \
                 patch.object(segment, "segment_batch", side_effect=make_seg):
                dm_n, meta_n, _ = whole_edit.resolve_draft_outlines(
                    [(d_num, d_num / "raw_edit.png")], (w, h), draft_element="red umbrella",
                    op="replace",
                )[0]
            self.assertIsNone(dm_n)
            self.assertFalse(meta_n["found"])
            self.assertEqual(len(meta_n["box_candidates"]), 2)
            out_n, _, rep_n = whole_edit.join_edit(
                src_im, draft_im, target_mask=tmask, draft_mask=dm_n, draft_meta=meta_n, draft_base_dir=d_num,
                new_thing_missing=True, new_thing_label="red umbrella", op="replace",
            )
            sh = rep_n.pop("_sheet_image", None)
            self.assertIsNotNone(sh)
            sh.save(d_num / "sheet.png")
            self.assertIn("Found 2 instances", rep_n["warnings"][0])
            self.assertIn("draft_choice", rep_n["warnings"][0])
            rep_n["draft_target"] = meta_n
            rep_n["target"] = {"label": "old umbrella"}
            (d_num / "changes.json").write_text(json.dumps(rep_n, indent=2), encoding="utf-8")

            # An intermediate rejoin must keep the numbered candidates usable.
            pending = tp / "pending"
            step = {
                "id": "rj_pending", "kind": "edit", "input": str(sp), "keep_unchanged": True,
                "operation": "replace", "element": "old umbrella", "rejoin": str(d_num / "changes.json"),
            }
            with patch.object(segment, "segment_image", side_effect=AssertionError("SAM3 called")), \
                 patch.object(segment, "segment_batch", side_effect=AssertionError("SAM3 called")), \
                 self.assertRaisesRegex(whole_edit.NeedsEditAnswer, "Found 2 instances"):
                remove_shared.run(step, pending, src_im, sp, None, None, None)

            # CPU rejoin with draft_choice=[1, 2] never invokes SAM 3
            rj_dir = tp / "rj"
            rj_dir.mkdir()
            step = {
                "id": "rj_dc", "kind": "edit", "input": str(sp), "keep_unchanged": True, "operation": "replace",
                "element": "old umbrella", "new_element": "red umbrella",
                "rejoin": str(pending / "changes.json"), "draft_choice": [1, 2], "seed": 17,
            }
            contract.step(step, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step))
            self.assertEqual(steer.backend(step), "cpu")
            legacy = dict(step, box_choice=1)
            del legacy["draft_choice"]
            self.assertFalse(remove_shared.needs_finder(legacy))
            unsaved = dict(step, prompt="Replace the umbrella.")
            del unsaved["rejoin"]
            with self.assertRaisesRegex(ValueError, "rejoining a saved"):
                contract.step(unsaved, {}, Path)
            with patch.object(segment, "segment_image", side_effect=AssertionError("SAM3 called")), \
                 patch.object(segment, "segment_batch", side_effect=AssertionError("SAM3 called")):
                primary = remove_shared.run(step, rj_dir, src_im, sp, None, None, None)
            self.assertTrue((rj_dir / "sheet.png").is_file())
            rj_rgb = np.asarray(Image.open(primary).convert("RGB"))
            self.assertLess(float(np.abs(rj_rgb[top_box].astype(float) - draft_arr[top_box]).mean()), 3.0)
            self.assertLess(float(np.abs(rj_rgb[bot_box].astype(float) - draft_arr[bot_box]).mean()), 3.0)


    def test_numbered_draft_instances_can_be_rejoined_without_a_finder(self):
        """The matching change is taken. The caller can still choose other numbered instances."""
        from unittest.mock import patch
        import segment
        import steer

        h, w = 160, 128
        src_arr = _textured_bg(h, w)
        draft_arr = src_arr.copy()
        top_box = (slice(20, 56), slice(40, 88))
        bot_box = (slice(104, 140), slice(38, 90))
        draft_arr[top_box] = (230, 40, 40)
        draft_arr[bot_box] = (170, 55, 65)
        src_im = Image.fromarray(src_arr).convert("RGBA")
        draft_im = Image.fromarray(draft_arr).convert("RGBA")

        def make_seg(jobs, **kwargs):
            folder = Path(jobs[0]["out"])
            both = np.zeros((h, w), np.uint8)
            parts = []
            for idx, sl in enumerate((bot_box, top_box), 1):
                one = np.zeros((h, w), np.uint8)
                one[sl] = 255
                fname = f"inst_{idx}.png"
                Image.fromarray(one).save(folder / fname)
                both |= one
                parts.append({"mask": fname})
            Image.fromarray(both).save(folder / "both.png")
            return [{"parts": [{"id": "__new__", "found": True, "mask": "both.png", "instances": parts}]}]

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            sp = tp / "src.png"
            src_im.save(sp)
            raw = tp / "raw_edit.png"
            draft_im.save(raw)

            d_num = tp / "num"
            d_num.mkdir()
            draft_im.save(d_num / "raw_edit.png")
            tmask = np.zeros((h, w), bool)
            tmask[top_box] = True
            Image.fromarray(tmask.astype(np.uint8) * 255).save(d_num / "target_mask.png")
            with patch.object(segment, "find_sam3_weights", return_value=Path("fake")), \
                 patch.object(segment, "segment_batch", side_effect=make_seg):
                dm_n, meta_n, _ = whole_edit.resolve_draft_outlines(
                    [(d_num, d_num / "raw_edit.png")], (w, h), draft_element="red umbrella",
                    op="replace",
                )[0]
            self.assertIsNone(dm_n)
            self.assertFalse(meta_n["found"])
            self.assertEqual(len(meta_n["box_candidates"]), 2)
            out_n, _, rep_n = whole_edit.join_edit(
                src_im, draft_im, target_mask=tmask, draft_mask=dm_n, draft_meta=meta_n, draft_base_dir=d_num,
                new_thing_missing=True, new_thing_label="red umbrella", op="replace",
            )
            sh = rep_n.pop("_sheet_image", None)
            self.assertIsNotNone(sh)
            sh.save(d_num / "sheet.png")
            self.assertEqual(len(meta_n["selected_by_change"]), 1)
            np.testing.assert_array_equal(np.asarray(out_n)[bot_box][..., :3], src_arr[bot_box])
            rep_n["draft_target"] = meta_n
            rep_n["target"] = {"label": "old umbrella"}
            (d_num / "changes.json").write_text(json.dumps(rep_n, indent=2), encoding="utf-8")

            # An intermediate rejoin must keep the numbered candidates usable.
            pending = tp / "pending"
            step = {
                "id": "rj_pending", "kind": "edit", "input": str(sp), "keep_unchanged": True,
                "operation": "replace", "element": "old umbrella", "rejoin": str(d_num / "changes.json"),
            }
            with patch.object(segment, "segment_image", side_effect=AssertionError("SAM3 called")), \
                 patch.object(segment, "segment_batch", side_effect=AssertionError("SAM3 called")):
                remove_shared.run(step, pending, src_im, sp, None, None, None)

            # CPU rejoin with draft_choice=[1, 2] never invokes SAM 3
            rj_dir = tp / "rj"
            rj_dir.mkdir()
            step = {
                "id": "rj_dc", "kind": "edit", "input": str(sp), "keep_unchanged": True, "operation": "replace",
                "element": "old umbrella", "new_element": "red umbrella",
                "rejoin": str(pending / "changes.json"), "draft_choice": [1, 2], "seed": 17,
            }
            contract.step(step, {}, Path)
            self.assertFalse(remove_shared.needs_finder(step))
            self.assertEqual(steer.backend(step), "cpu")
            legacy = dict(step, box_choice=1)
            del legacy["draft_choice"]
            self.assertFalse(remove_shared.needs_finder(legacy))
            unsaved = dict(step, prompt="Replace the umbrella.")
            del unsaved["rejoin"]
            with self.assertRaisesRegex(ValueError, "rejoining a saved"):
                contract.step(unsaved, {}, Path)
            with patch.object(segment, "segment_image", side_effect=AssertionError("SAM3 called")), \
                 patch.object(segment, "segment_batch", side_effect=AssertionError("SAM3 called")):
                primary = remove_shared.run(step, rj_dir, src_im, sp, None, None, None)
            self.assertTrue((rj_dir / "sheet.png").is_file())
            rj_rgb = np.asarray(Image.open(primary).convert("RGB"))
            self.assertLess(float(np.abs(rj_rgb[top_box].astype(float) - draft_arr[top_box]).mean()), 3.0)
            self.assertLess(float(np.abs(rj_rgb[bot_box].astype(float) - draft_arr[bot_box]).mean()), 3.0)

    def test_rejoin_with_draft_mask_never_runs_sam3_and_needed_search_declares_sam3(self):
        """Point 3: rejoin with draft_mask + repeated element + box_mode='box' stays CPU; needed search declares sam3."""
        from unittest.mock import patch
        import job_fit
        import segment
        import steer

        h, w = 128, 128
        src_arr = _textured_bg(h, w)
        draft_arr = src_arr.copy()
        draft_arr[40:80, 40:80] = (210, 40, 40)
        src_im = Image.fromarray(src_arr).convert("RGBA")
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            sp = tp / "src.png"
            src_im.save(sp)
            prev = tp / "prev"
            prev.mkdir()
            Image.fromarray(draft_arr).save(prev / "raw_edit.png")
            tm = np.zeros((h, w), np.uint8)
            tm[40:80, 40:80] = 255
            Image.fromarray(tm).save(prev / "target_mask.png")
            dm_path = tp / "new_mask.png"
            Image.fromarray(tm).save(dm_path)
            (prev / "changes.json").write_text(json.dumps({
                "op": "replace", "target": {"label": "red umbrella"},
                "draft_target": {"found": False, "label": "striped umbrella"},
            }), encoding="utf-8")

            step_cpu = {
                "id": "rj_cpu", "kind": "edit", "input": str(sp), "keep_unchanged": True, "operation": "replace",
                "element": "red umbrella", "new_element": "striped umbrella",
                "rejoin": str(prev / "changes.json"), "draft_mask": str(dm_path),
                "goes_too": [{"name": "reflection", "box": [30, 80, 90, 120], "box_mode": "box"}], "seed": 17,
            }
            self.assertFalse(remove_shared.needs_finder(step_cpu))
            self.assertEqual(steer.backend(step_cpu), "cpu")
            self.assertEqual(job_fit.declarations(step_cpu, "cpu"), ("cpu", 0, None))
            dest = tp / "out"
            dest.mkdir()
            with patch.object(segment, "segment_image", side_effect=AssertionError("SAM3 called")), \
                 patch.object(segment, "segment_batch", side_effect=AssertionError("SAM3 called")):
                remove_shared.run(step_cpu, dest, src_im, sp, None, None, None)

            step_sam3 = {**step_cpu, "goes_too": ["wet street reflection"]}
            self.assertTrue(remove_shared.needs_finder(step_sam3))
            self.assertEqual(steer.backend(step_sam3), "sam3")
            eng, vram, ram = job_fit.declarations(step_sam3, "sam3")
            self.assertEqual(eng, "sam3")
            self.assertEqual(vram, 6000)
            self.assertGreater(ram, 0)

    def test_pixel_art_edit_snaps_to_source_grid_and_palette_without_ground_drift_box(self):
        """Point 5: pixel_art: true snaps changed pixels to source grid & palette and avoids wall drift box."""
        h, w = 96, 128
        pal = np.array([
            [52, 56, 66], [76, 82, 94], [104, 112, 126],
            [122, 74, 38], [164, 108, 56], [30, 28, 34],
        ], dtype=np.uint8)
        src = np.zeros((h, w, 3), dtype=np.uint8)
        # 2x2 pixel-art brick wall with wooden door using exact 6-colour palette
        for y in range(0, h, 2):
            for x in range(0, w, 2):
                brick = ((y // 8) % 2) * 4
                is_mortar = (y % 8 == 0) or ((x + brick) % 16 == 0)
                col = pal[0] if is_mortar else (pal[1] if ((x // 16 + y // 8) % 2 == 0) else pal[2])
                src[y:y+2, x:x+2] = col
        src[24:88, 12:44] = pal[3]
        src[28:84, 16:40:4] = pal[4]
        src[24:88, 12:14] = pal[5]

        # Draft shifts global wall brightness by -14 (like Klein) and adds an anti-aliased off-palette barrel
        draft = np.clip(src.astype(np.int16) - 14, 0, 255).astype(np.uint8)
        barrel = np.zeros((h, w), dtype=bool)
        barrel[48:84, 78:106] = True
        draft[48:84, 78:106] = (142, 91, 47)  # off-palette midtone wood
        draft[48:50, 78:106] = (44, 36, 38)   # off-palette border

        out, _, _ = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft), draft_mask=barrel, op="add", pixel_art=True,
        )
        out_rgb = np.asarray(out)[..., :3]
        src_pal = set(map(tuple, src.reshape(-1, 3).tolist()))
        out_pal = set(map(tuple, out_rgb.reshape(-1, 3).tolist()))
        self.assertEqual(out_pal - src_pal, set(), "pixel_art join must stay strictly on source palette")
        # Wall away from barrel stays exact source (no darkened box around barrel!)
        np.testing.assert_array_equal(out_rgb[40:46, 72:112], src[40:46, 72:112])
        np.testing.assert_array_equal(out_rgb[48:84, 68:76], src[48:84, 68:76])
        # Barrel itself was actually added and snapped to wooden tones
        self.assertTrue(np.any(out_rgb[barrel] != src[barrel]))

    def test_route_segment_names_preview_png_not_labels(self):
        """Point 6: ./art route for segment directs caller to preview.png, not labels.png."""
        import main
        import steer

        overview = json.dumps(steer.route(None, main.KINDS, main.ROUTE))
        self.assertIn("look at preview.png", overview)
        self.assertNotIn("look at labels.png", overview)

    def test_tight_join_preserves_far_sky_during_contrast_drift(self):
        h, w = 240, 320
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        src = np.zeros((h, w, 3), dtype=np.uint8)
        # Bright sky top half (120..220), shaded dark roof top-right (60..90), bright floor bottom half (190..220)
        src[:120, :] = np.stack([115 + 15 * np.sin(xx[:120] / 30), 170 + 10 * np.cos(yy[:120] / 25), np.full((120, w), 225)], axis=-1).astype(np.uint8)
        src[:70, 200:] = (75, 85, 95)
        src[120:, :] = (205, 208, 198)
        src[170:, 190:] = (80, 92, 102)

        # Simulate Klein global contrast stretch (brights brighter, darks much darker!)
        draft = np.clip(np.rint(src.astype(np.float32) * 1.28 - 42.0), 0, 255).astype(np.uint8)
        target = np.zeros((h, w), dtype=bool)
        target[95:185, 175:240] = True
        draft[target] = (135, 92, 54)  # wooden booth
        go_shadow = np.zeros((h, w), dtype=bool)
        go_shadow[170:, 190:] = True

        out, _, _ = whole_edit.join_edit(
            Image.fromarray(src), Image.fromarray(draft),
            target_mask=target, draft_mask=target, goes_too=go_shadow, op="replace",
            follow_connected=False,
        )
        out_rgb = np.asarray(out)[..., :3]
        # Sky far left and top-right roof stay byte-exact source despite global contrast drift
        np.testing.assert_array_equal(out_rgb[:80, :140], src[:80, :140])
        np.testing.assert_array_equal(out_rgb[:50, 230:], src[:50, 230:])
        self.assertGreater(np.count_nonzero(np.any(out_rgb[go_shadow] != src[go_shadow], axis=1)), 0)


if __name__ == "__main__":
    unittest.main()
