"""Read real step 2 cuts from independent drawing calls. No split or fill doubles."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_draw
import item_stage_folder

setUpModule = item_stage_folder.away


class OrderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(item_draw, "edit", side_effect=ValueError("offline")))
        self.y, self.x = np.indices((128, 156))
        self.strip = (abs(self.y-34) <= 4) & (abs(self.x-78) <= 61)
        self.front = (abs(self.x-104) <= 6) & (abs(self.y-34) <= 27)
        self.back = (abs(self.x-49) <= 4) & (abs(self.y-34) <= 27)
        self.colours = {"west": (26, 92, 204), "east": (204, 85, 24)}

    def export(self, *, prior=False, reverse=False, aliases=False, opening=False, shared=False,
               islands=False, conflict=False):
        work = self.root / str(len(list(self.root.iterdir())))
        directory = work / "2-layers/_work/00-dressed/labels/000"
        directory.mkdir(parents=True)
        marks = {"west": self.strip & ~self.front, "east": self.front | (self.back & ~self.strip)}
        if islands:
            a, b = marks.values()
            marks = {"west": a | np.roll(b, 60, 0), "east": b | np.roll(a, 60, 0)}
        sheet = np.zeros((*self.strip.shape, 4), np.uint8)
        rows = []
        for name, mask in marks.items():
            colour = self.colours[name]
            sheet[mask] = (*colour, 255)
            rows.append(dict(id=name, name=name, form="object", kind="hard", views="flat",
                             colour="#%02x%02x%02x" % colour, material="wood", under=["base"], seed=31))
            if aliases and name == "east":
                rows[-1]["take_off"] = dict(parts={"part_a": "part a", "part_b": "part b"})
                for label, part in (("part_a", mask & self.front), ("part_b", mask & ~self.front)):
                    Image.fromarray(part).save(directory / f"{label}.png")
            else:
                Image.fromarray(mask).save(directory / f"{name}.png")
        if conflict:
            sheet[self.back & (self.y > 38), 0] = 126
        if opening:
            Image.fromarray(self.front & self.strip).save(directory / "skin.png")
        if shared:
            Image.fromarray(self.back & ~self.strip).save(directory / "common.png")
            for row in rows:
                row["take_off"] = dict(parts={"common": "shared material"})
        sheet[self.front & (self.y < 14), 3] = 172
        if prior:
            rows.reverse()
        rows[0]["under"] = [rows[1]["id"]]
        item_draw.write(work / "character.json", dict(layers=rows, seed=31))
        path = work / "1-sheet/view_000.png"
        path.parent.mkdir()
        Image.fromarray(sheet).save(path)
        sources = {p: p.read_bytes() for p in (path, *directory.glob("*.png"))}
        self.sheet, self.work = sheet, work
        self.records = {}
        for name in (reversed(marks) if reverse else marks):
            answer = item_draw.draw(work, name)
            folder = work / "2-layers" / name
            self.assertIn("object_000.png", answer["files"])
            view = answer.get("occlusion", {}).get("000")
            if not view:
                continue
            record = folder / view["record"]
            data = json.loads(record.read_text())
            self.assertEqual((data["layer"], data["status"]), (name, view["status"]))
            linked = {folder / f for f in answer["files"] if f.startswith("occlusion/")}
            if data["status"] != "complete":
                self.assertEqual(linked, {record})
                self.assertNotIn("bottom_to_top", data)
                self.assertEqual(view["generated_pixels"], 0)
                continue
            self.assertEqual(view["backing"], data["backing"]["status"])
            files = [*data["bottom_to_top"], *data["generated_masks"].values()]
            self.assertEqual(linked, {record, *(record.parent / f for f in files)})
            self.records[name] = record.parent, data
        for source, original in sources.items():
            self.assertEqual(source.read_bytes(), original)

    def check_cuts(self, name, offset=0, uncertain=False):
        folder, data = self.records[name]
        back, piece, front = cuts = [
            Image.open(folder / f).convert("RGBA") for f in data["bottom_to_top"]]
        self.assertEqual(data["backing"]["status"], "uncertain" if uncertain else "complete")
        region = abs(self.y - (34+offset)) <= 27
        sheet = self.sheet.copy()
        sheet[~region] = 0
        near, strip, rear = (np.roll(m, offset, axis=0) for m in (self.front, self.strip, self.back))
        for cut, key, mask in zip(cuts, data["bottom_to_top"], (rear & ~strip if uncertain else rear,
                                                             strip, near)):
            actual = np.asarray(cut)
            np.testing.assert_array_equal(actual[..., 3] > 0, mask)
            generated = np.zeros_like(mask)
            if key in data["generated_masks"]:
                generated = np.asarray(Image.open(folder / data["generated_masks"][key])) > 0
            expected = strip & near if cut is piece else rear & strip if cut is back and not uncertain else False
            np.testing.assert_array_equal(generated, expected)
            np.testing.assert_array_equal(actual[mask & ~generated], sheet[mask & ~generated])
        # The same sheet could hide a reversed order. Check each reveal independently.
        under = np.zeros_like(sheet)
        under[rear & ~strip] = sheet[rear & ~strip]
        if not uncertain:
            other = next(k for k in self.colours if k != name)
            under[rear & strip] = (*self.colours[other], 255)
        np.testing.assert_array_equal(np.asarray(back), under)
        under[strip] = (*self.colours[name], 255)
        middle = Image.alpha_composite(back, piece)
        np.testing.assert_array_equal(np.asarray(middle), under)
        np.testing.assert_array_equal(np.asarray(Image.alpha_composite(middle, front)), sheet)

    def test_order_is_independent_of_peel_and_draw_order(self):
        for prior in (False, True):
            for reverse in (False, True):
                with self.subTest(prior=prior, reverse=reverse):
                    self.export(prior=prior, reverse=reverse, aliases=reverse)
                    self.assertEqual(set(self.records), {"west"})
                    self.check_cuts("west")

    def test_distinct_interleavings_of_the_same_pair(self):
        self.export(islands=True)
        self.assertEqual(set(self.records), {"west", "east"})
        self.check_cuts("west")
        self.check_cuts("east", 60)

    def test_colour_disagreement_keeps_only_observed_backing(self):
        self.export(conflict=True)
        self.assertEqual(set(self.records), {"west"})
        self.check_cuts("west", uncertain=True)

    def test_short_arm_cannot_promote_the_reverse(self):
        self.front &= self.y <= 39
        self.export()
        self.assertFalse(self.records)

    def test_tied_interleaving_and_shared_labels(self):
        for prior in (True, False):
            self.export(shared=True, prior=prior)
            self.assertFalse(self.records)
        woven = (abs(abs(self.x-78)-28) <= 4) & (abs(self.y-64) < 54)
        self.strip = (abs(abs(self.y-64)-24) <= 5) & (abs(self.x-78) <= 62)
        self.front = woven & ((self.x-78)*(self.y-64) > 0)
        self.back = woven & ~self.front
        self.export()
        self.assertFalse(self.records)

    def test_single_depth_keeps_ordinary_completion_without_empty_rank(self):
        self.back[:] = False
        self.export()
        self.assertFalse(self.records)
        placed = np.asarray(Image.open(self.work / "2-layers/west/object_000.png"))
        gap = self.strip & self.front
        self.assertTrue((placed[gap] == (*self.colours["west"], 255)).all())
        self.export(opening=True)
        self.assertFalse(self.records)
        placed = np.asarray(Image.open(self.work / "2-layers/west/object_000.png"))
        self.assertFalse(placed[gap, 3].any())

    def test_one_sided_contact_and_flush_edge(self):
        self.back &= self.y < 30
        self.export()
        self.assertFalse(self.records)
        self.front &= self.y < 30
        self.export()
        self.assertFalse(self.records)
