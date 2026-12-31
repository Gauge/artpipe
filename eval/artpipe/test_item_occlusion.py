"""CPU contract tests for registered crossing assets, through the step 2 caller."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

from capabilities.undress import run as undress
import item_draw
import item_stage_folder
import six_run
import six_steps

setUpModule = item_stage_folder.away


class Crossings(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.row = dict(id="trim", name="trim", views="flat", kind="hard", form="object",
                        material="wood", seed=17, under=["base"])
        self.split_status = "confirmed"
        self.fill_status = "complete"
        self.back_split = "confirmed"
        self.back_fill = "complete"
        self.calls = []
        # Exercise the real drawing path with isolated split and fill contracts.
        self.enterContext(patch.dict(sys.modules, occlusion_split=SimpleNamespace(split_occlusion=self.split),
                                     occlusion_fill=SimpleNamespace(complete_occlusion=self.fill)))
        self.edit = self.enterContext(patch.object(item_draw, "edit", side_effect=ValueError("offline")))

    def stage(self, *, shape=(72, 108), crossing="cord", owner="trim", overlap=False, later=False, trial=""):
        self.work = self.root / trial / "work"
        self.folder = self.work / "2-layers/trim"
        self.labels = self.folder.parent / "_work/00-dressed/labels/000"
        self.view = self.work / "1-sheet/view_000.png"
        h, w = shape
        y, x = np.indices(shape)
        self.strip = (abs(y-h//2) < h//7) & (abs(x-w//2) < w*2//5)
        self.front = (abs(x-w//2) < max(2, w//30)) & (abs(y-h//2) < h//3)
        backing = (abs(x-w//3) < w//6) & ~self.front
        self.behind = backing & ~self.strip
        self.back_gap = backing & self.strip
        self.gap = self.strip & self.front
        self.visible = self.strip & ~self.front
        self.own = self.strip if overlap else self.visible
        self.crossing = self.front | self.behind
        tones = np.random.default_rng(17).integers(25, 230, (3, 3), dtype=np.uint8)
        self.truth = tones[(y >= h//2).astype(int)]
        self.sheet = np.zeros((*shape, 4), np.uint8)
        self.sheet[self.strip, :3] = self.truth[self.strip]
        self.sheet[self.crossing, :3] = tones[2]
        self.sheet[self.strip | self.crossing, 3] = 255
        self.sheet[(y == 0) & self.behind, 3] = 121
        self.sheet[(x == x[self.strip].min()) & self.visible, 3] = 171
        self.back_truth = np.zeros_like(self.sheet)
        self.back_truth[self.behind] = self.sheet[self.behind]
        self.back_truth[self.back_gap, :3] = tones[2]
        self.back_truth[self.back_gap, 3] = 255
        self.labels.mkdir(parents=True, exist_ok=True)
        self.view.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.sheet).save(self.view)
        for name, mark in ((owner, self.own), (crossing, self.crossing), ("figure", self.sheet[..., 3] > 0)):
            Image.fromarray(mark.astype(np.uint8)*255).save(self.labels / f"{name}.png")
        rows = [self.row]
        if later:
            rows.insert(0, dict(self.row, id="outer"))
        item_draw.write(self.work / "character.json", dict(layers=rows, seed=17))

    def split(self, rgb, object_mask, crossing_mask):
        self.calls.append("split")
        np.testing.assert_array_equal(rgb, self.sheet[..., :3])
        self.assertEqual((rgb.dtype, object_mask.dtype, crossing_mask.dtype), (np.uint8, bool, bool))
        if np.array_equal(object_mask, self.crossing):
            return dict(status="none", evidence={})
        if np.array_equal(object_mask, self.behind):
            np.testing.assert_array_equal(crossing_mask, self.visible)
            return dict(status=self.back_split, front=self.visible, behind=np.zeros_like(self.visible),
                        hidden=self.back_gap, evidence={"support": "reverse"})
        np.testing.assert_array_equal(object_mask, self.own)
        np.testing.assert_array_equal(crossing_mask, self.crossing)
        return dict(status=self.split_status, front=self.front, behind=self.behind, hidden=self.gap,
                    evidence={"support": "two banks"})

    def fill(self, rgb, visible, hidden):
        self.calls.append("fill")
        np.testing.assert_array_equal(rgb, self.sheet[..., :3])
        self.assertEqual((rgb.dtype, visible.dtype, hidden.dtype), (np.uint8, bool, bool))
        if np.array_equal(visible, self.behind):
            np.testing.assert_array_equal(hidden, self.back_gap)
            return dict(status=self.back_fill, generated=hidden.copy(), rgba=self.back_truth.copy(),
                        evidence={"method": "backing"})
        np.testing.assert_array_equal(visible, self.visible)
        np.testing.assert_array_equal(hidden, self.gap)
        rgba = np.zeros_like(self.sheet)
        rgba[self.strip, :3] = self.truth[self.strip]
        rgba[self.strip, 3] = 255
        generated = hidden.copy()
        if self.fill_status == "partial":
            generated.flat[np.flatnonzero(hidden)[0]] = False
        return dict(status="complete" if self.fill_status == "partial" else self.fill_status,
                    generated=generated, rgba=rgba, evidence={"method": "two tones"})

    def check_stack(self, layer, record):
        self.assertEqual(record["status"], "complete")
        path = layer / record["record"]
        data = json.loads(path.read_text())
        self.assertEqual(data["bottom_to_top"], ["behind.png", "object.png", "front.png"])
        # The exported order and masks are sufficient for a stock PNG reader.
        layers = [Image.open(path.parent / name).convert("RGBA") for name in data["bottom_to_top"]]
        back, piece, front = layers
        def reveal(count):
            result = Image.new("RGBA", back.size)
            for layer_image in layers[:count]:
                result = Image.alpha_composite(result, layer_image)
            return np.asarray(result)
        back_mask, mask = [np.asarray(Image.open(path.parent / data["generated_masks"][name])) > 0
                           for name in data["bottom_to_top"][:-1]]
        np.testing.assert_array_equal(mask, self.gap)
        np.testing.assert_array_equal(back_mask, self.back_gap)
        np.testing.assert_array_equal(reveal(1), self.back_truth)
        middle = self.back_truth.copy()
        middle[self.visible] = self.sheet[self.visible]
        middle[self.gap, :3] = self.truth[self.gap]
        middle[self.gap, 3] = 255
        np.testing.assert_array_equal(reveal(2), middle)
        np.testing.assert_array_equal(reveal(3), self.sheet)
        np.testing.assert_array_equal(np.asarray(back)[self.behind], self.sheet[self.behind])
        np.testing.assert_array_equal(np.asarray(front)[self.front], self.sheet[self.front])
        actual = np.asarray(piece)
        np.testing.assert_array_equal(actual[..., 3] > 0, self.strip)
        np.testing.assert_array_equal(actual[self.visible], self.sheet[self.visible])
        np.testing.assert_array_equal(actual[mask, :3], self.truth[mask])
        self.assertTrue((actual[mask, 3] == 255).all())
        # A bad patch can reassemble perfectly. Check the hidden truth independently.
        wrong = actual.copy()
        wrong[mask] = self.sheet[mask]
        covered = Image.alpha_composite(Image.alpha_composite(back, Image.fromarray(wrong)), front)
        np.testing.assert_array_equal(np.asarray(covered), self.sheet)
        self.assertTrue(np.all(np.any(wrong[mask, :3] != self.truth[mask], axis=1)))
        self.assertFalse(np.array_equal(np.asarray(Image.alpha_composite(covered, piece)), self.sheet))
        return data

    def test_registered_gap_later_row_replay_and_cache_integrity(self):
        self.stage(crossing="hair", later=True)
        original = self.view.read_bytes()
        answer = item_draw.draw(self.work, "trim")
        self.edit.assert_not_called()
        self.assertIn("occlusion", answer)
        record = answer["occlusion"]["000"]
        data = self.check_stack(self.folder, record)
        self.assertEqual(data["candidates"][0]["label"], "hair")
        self.assertEqual(data["fill"]["evidence"]["method"], "two tones")
        self.assertIn("preceding image missing", answer["view_evidence"]["000"]["source_fallback"])
        placed = np.asarray(Image.open(self.folder / "object_000.png"))
        np.testing.assert_array_equal(placed[self.gap, :3], self.truth[self.gap])
        self.assertTrue((placed[self.gap, 3] == 255).all())
        self.assertEqual(item_draw.draw(self.work, "trim"), answer)
        self.assertEqual(self.calls, ["split", "split", "fill", "split", "fill"])
        (self.folder / record["record"]).with_name("generated.png").unlink()
        self.assertEqual(item_draw.draw(self.work, "trim"), answer)
        self.assertEqual(self.calls, ["split", "split", "fill", "split", "fill"]*2)
        (self.labels / "hair.png").unlink()
        clean = item_draw.draw(self.work, "trim")
        self.assertNotIn("occlusion", clean)
        self.assertFalse(any(p.startswith("occlusion/") for p in clean["files"]))
        self.assertFalse((self.folder / record["record"]).exists())
        self.assertEqual(original, self.view.read_bytes())

    def test_fallback_cannot_publish_an_unproven_patch(self):
        for split, fill in (("none", "complete"), ("uncertain", "complete"),
                            ("confirmed", "uncertain"), ("confirmed", "partial")):
            with self.subTest(split=split, fill=fill):
                self.stage(overlap=True)
                self.split_status, self.fill_status = split, fill
                self.calls.clear()
                isolated = item_draw.isolated_frames(self.folder, self.folder, dict(
                    self.row, _before="_work/00-dressed", _layers=["trim", "cord"]))
                if (split, fill) == ("confirmed", "uncertain"):
                    # The marks overlap where the other part lies in front. That paint is not
                    # this layer's. Nothing can draw what is under it here, so the paint
                    # beside it goes on there and the answer says so.
                    self.assertEqual(isolated[2]["000"]["orders"][0]["front"], "cord")
                    self.assertFalse(isolated[0]["000"][self.gap, 3].any())
                    _, placed, _ = item_draw.save_isolated(self.folder, self.row, {}, isolated)
                    self.assertTrue((placed["000"][self.gap, 3] >= 128).all())
                    self.assertFalse((placed["000"][self.gap, 2::-1] == self.sheet[self.gap, :3]).all(1).any())
                    self.assertIn("only continued", isolated[2]["000"]["faults"][0])
                    continue
                _, placed, _ = item_draw.save_isolated(self.folder, self.row, {}, isolated)
                self.assertEqual("fill" in self.calls, split == "confirmed")
                if split == "none":
                    clean = placed["000"]
                    self.assertNotIn("occlusion", isolated[2]["000"])
                else:
                    record = isolated[2]["000"]["occlusion"]
                    self.assertEqual(record["status"], "uncertain")
                    data = json.loads((self.folder / record["record"]).read_text())
                    self.assertNotIn("generated_masks", data)
                    self.assertIn("support", data["candidates"][0]["evidence"])
                    if split == "uncertain":
                        np.testing.assert_array_equal(placed["000"], clean)
                    else:
                        # Only the softened rim beside the opening differs.
                        inside = ndimage.binary_erosion(self.visible, iterations=3)
                        np.testing.assert_array_equal(placed["000"][inside], clean[inside])

    def test_observed_frames_keep_the_sheet_alpha(self):
        self.stage()
        row = dict(self.row, _before="_work/00-dressed", _layers=["trim", "cord"])
        frames, _, _ = item_draw.isolated_frames(self.folder, self.folder, row)
        rim = self.visible & (self.sheet[..., 3] == 171)
        self.assertTrue(rim.any())
        np.testing.assert_array_equal(frames["000"][rim, 3], self.sheet[rim, 3])

    def test_a_small_thing_is_drawn_in_its_own_camera(self):
        self.stage(shape=(32, 48), crossing="strap")
        row = dict(self.row, _before="_work/00-dressed", _layers=["trim", "strap"])
        isolated = item_draw.isolated_frames(self.folder, self.folder, row)
        _, placed, study = item_draw.save_isolated(self.folder, row, {}, isolated)
        view = isolated[2]["000"]
        self.assertTrue(view["small"])
        self.assertEqual(view["drawing"], "continued")
        self.assertIn("000", study)
        np.testing.assert_array_equal(placed["000"][self.gap, 2::-1], self.truth[self.gap])
        self.assertTrue((self.folder / "_large/000.png").exists())
        self.check_stack(self.folder, view["occlusion"])

    def test_translucent_front_cannot_hide_an_opaque_patch(self):
        self.stage(overlap=True)
        self.sheet[self.gap, 3] = 175
        Image.fromarray(self.sheet).save(self.view)
        answer = item_draw.draw(self.work, "trim")
        self.assertEqual(self.calls, ["split", "split"])
        self.assertEqual(answer["occlusion"]["000"]["status"], "uncertain")
        self.assertFalse(any(name.endswith("generated.png") for name in answer["files"]))
        self.assertTrue(any("uncertain crossing" in note for note in answer["open"]))

    def test_uncertain_second_reveal_has_no_generated_backing(self):
        for split, fill in (("none", "complete"), ("uncertain", "complete"), ("confirmed", "uncertain")):
            with self.subTest(split=split, fill=fill):
                self.back_split, self.back_fill = split, fill
                self.stage(owner="edge", trial=split + fill)
                dest, row = self.hand_over()
                view = row["occlusion"]["000"]
                self.assertEqual((view["status"], view["backing"]), ("complete", "uncertain"))
                path = dest / "layers/trim" / view["record"]
                data = json.loads(path.read_text())
                back = data["bottom_to_top"][0]
                np.testing.assert_array_equal(np.asarray(Image.open(path.parent / back))[..., 3] > 0, self.behind)
                self.assertFalse(np.asarray(Image.open(path.parent / data["generated_masks"][back])).any())
                self.assertEqual(data["backing"]["split"]["status"], split)

    def test_registered_previous_image_is_independent_of_dressed_depth(self):
        self.stage(later=True)
        earlier = self.folder.parent / "outer"
        (earlier / "labels/000").mkdir(parents=True)
        Image.fromarray(self.strip.astype(np.uint8)*255).save(earlier / "labels/000/trim.png")
        prior = self.sheet.copy()
        prior[self.strip, :3] = self.truth[self.strip]
        Image.fromarray(prior).save(earlier / "without_000.png")
        answer = item_draw.draw(self.work, "trim")
        self.assertEqual(answer["view_evidence"]["000"]["source_state"], "outer")
        self.check_stack(self.folder, answer["occlusion"]["000"])
        np.testing.assert_array_equal(np.asarray(Image.open(earlier / "without_000.png")), prior)
        self.edit.assert_not_called()

    def test_named_peer_repair_remains_a_sheet_drawing_on_rebuild(self):
        self.stage()
        item_draw.write(self.work / "character.json", dict(seed=17, layers=[self.row, dict(self.row, id="cord")]))
        answer = item_draw.draw(self.work, "trim")
        expected = (self.folder / "object_000.png").read_bytes()
        self.assertTrue(answer["occlusion"]["000"]["applied"])
        (self.folder / answer["occlusion"]["000"]["record"]).unlink()
        rebuilt = item_draw.draw(self.work, "trim")
        self.assertEqual((self.folder / "object_000.png").read_bytes(), expected)
        self.assertTrue(rebuilt["occlusion"]["000"]["applied"])
        self.edit.assert_not_called()

    def test_fitted_cloth_retains_the_patch_in_the_registered_drawing(self):
        self.row.update(kind="cloth", material="cloth")
        self.stage(shape=(120, 180))
        answer = item_draw.draw(self.work, "trim")
        self.assertTrue(answer["occlusion"]["000"]["applied"])
        self.check_stack(self.folder, answer["occlusion"]["000"])
        placed = np.asarray(Image.open(self.folder / "object_000.png"))
        self.assertTrue(np.all(placed[self.gap, 3] >= 128))
        self.edit.assert_not_called()

    def test_conflicting_depth_labels_do_not_select_a_winner_by_name(self):
        self.stage()
        Image.fromarray(self.front.astype(np.uint8)*255).save(self.labels / "strand.png")
        original = self.split

        def conflicting(rgb, owned, crossing):
            if np.array_equal(crossing, self.front):
                return dict(status="confirmed", front=self.gap, hidden=self.gap,
                            behind=self.front & ~self.gap, evidence={})
            if np.array_equal(owned, self.front):
                return dict(status="none", evidence={})
            return original(rgb, owned, crossing)

        with patch.object(sys.modules["occlusion_split"], "split_occlusion", conflicting):
            answer = item_draw.draw(self.work, "trim")
        record = answer["occlusion"]["000"]
        self.assertEqual(record["status"], "uncertain")
        self.assertNotIn("fill", self.calls)
        self.assertEqual(len(json.loads((self.folder / record["record"]).read_text())["candidates"]), 2)

    def hand_over(self):
        rows = [dict(self.row, under=["cord"]), dict(self.row, id="cord")]
        dest = self.work.parent / "off"
        item_draw.write(dest / "undress.json", {"layers": rows, "open": {}})
        item_draw.write(self.work / "figure.json", {"layers": [
            {"id": row["id"], "parts": {label: label}} for row, label in zip(rows, ("edge", "cord"))]})

        def draw(name, work, key):
            self.assertEqual(name, "item_draw.py")
            try:
                answer = item_draw.draw(work, key)
            except item_draw.EvidenceOnly as exc:
                answer = exc.answer(key)
            return SimpleNamespace(returncode=int(not answer["ok"]), stdout=json.dumps(answer), stderr="")

        with patch.object(undress, "tool", draw):
            undress.whole(self.work, dest)
        step = json.loads((dest / "layers/step.json").read_text())
        self.assertEqual(step, json.loads((dest / "undress.json").read_text()))
        self.assertEqual([r["id"] for r in step["layers"]], ["trim", "cord"])
        row = step["layers"][0]
        self.assertNotIn("take_off", row)
        self.assertEqual(row["under"], ["cord"])
        self.assertIn("occlusion", row)
        return dest, row

    def test_a_small_drawing_survives_the_handoff(self):
        self.stage(owner="edge", shape=(40, 64))
        dest, row = self.hand_over()
        self.assertNotIn("undrawn", row)
        self.assertTrue((dest / "layers/trim/object_000.png").exists())
        self.check_stack(dest / "layers/trim", row["occlusion"]["000"])

    def test_default_handoff_retains_part_labels_and_local_order(self):
        self.stage(owner="edge", overlap=True)
        dest, row = self.hand_over()
        self.assertNotIn("undrawn", row)
        data = self.check_stack(dest / "layers/trim", row["occlusion"]["000"])
        self.assertEqual(data["candidates"][0]["label"], "cord")
        self.assertEqual(data["candidates"][0]["layer"], "cord")
        recipe = json.loads((Path(six_run.__file__).parents[2] / "workflows/artpipe/six/2-layers.json").read_text())
        delivery = next(d for d in recipe["deliver"] if d["from"] == "@off/layers")
        target = self.root / "2-layers"
        with patch.object(six_run, "runtime_home", self.root):
            files = six_run.delivered(target, "2-layers", dict(manifest="manifest.json", deliver=[delivery]))
        expected = six_steps.files(dest / "layers")
        self.assertTrue(any("occlusion/" in name for name in expected))
        self.assertTrue(set(expected) <= {str(p.relative_to(target)) for _, p in files})
