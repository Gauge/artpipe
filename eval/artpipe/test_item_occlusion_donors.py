"""The two completions of one crossing rest on measured marks, never on recovered sheet.

These tests run the real isolation, split and fill. Nothing is mocked. Each case
draws a strip crossed by a band in front of a plain board, writes the registered
marks, then reads both layers' stacks back as the exporter does.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_draw
import item_stage_folder
import item_isolate
import item_occlusion

BAND = ((38, 145, 185), (46, 155, 197))
BASE = dict(shape=(200, 260), board=(138, 138, 138), cord=(211, 53, 31), near=(22, 30), far=(-40, -32),
            length=44, band=(-60, 60), half=6, box=(100, 90), mirror=False, turn=False,
            stripe=None, beads=(), marked_rows=None, grey_cord=False)


def scene(**options):
    """Return RGBA truth layers (bottom to top), the picture, marks and the two hidden areas."""
    p = BASE | options
    h, w = p["shape"]
    y, x = np.indices((h, w))
    x, y = x - w//2, y - h//2
    if p["mirror"]:
        x = -x
    if p["turn"]:
        y, x = -x, y
    board = (abs(x) < p["box"][0]) & (abs(y) < p["box"][1])
    near = (x >= p["near"][0]) & (x < p["near"][1]) & (abs(y) < p["length"])
    far = (x >= p["far"][0]) & (x < p["far"][1]) & (abs(y) < p["length"] + 1)
    band = (x >= p["band"][0]) & (x < p["band"][1]) & (y >= -p["half"]) & (y < p["half"])
    stripe = np.zeros_like(near)
    for strip in (near, far):
        mid = (x[strip].min() + x[strip].max()) // 2
        if p["stripe"]:
            stripe |= strip & (abs(x - mid) < p["stripe"][1])
        for c in p["beads"]:
            # A small unmarked patch wholly inside the marked strip.
            stripe |= strip & (abs(x - mid) < 4) & (abs(y - c) < 4)
    layers = np.zeros((3, h, w, 4), np.uint8)
    cord = p["board"] if p["grey_cord"] else p["cord"]
    layers[0, far] = (*cord, 255)
    layers[0, far & (y == -p["length"]), 3] = 119
    layers[1, band] = (*BAND[0], 255)
    layers[1, band & (y >= 0), :3] = BAND[1]
    layers[1, band & (x == p["band"][0]), 3] = 161
    layers[2, near] = (*cord, 255)
    layers[2, near & (y == -p["length"] + 1), 3] = 107
    if p["stripe"]:
        for layer in (0, 2):
            layers[layer, stripe, :3] = p["stripe"][0]
    picture = np.zeros((h, w, 4), np.uint8)
    picture[board] = (*p["board"], 255)
    for layer in layers:
        picture[layer[..., 3] > 0] = layer[layer[..., 3] > 0]
    cord_mark = ((far & ~band) | near) & ~stripe
    if p["marked_rows"]:
        # Only a few rows each side of the band carry a mark.
        cord_mark &= abs(y) <= p["half"] + p["marked_rows"]
    marks = dict(cord=cord_mark, trim=band & ~near, figure=picture[..., 3] > 0)
    return layers, picture, marks, [far & band & ~near, band & near], stripe


def save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(path), image)

setUpModule = item_stage_folder.away


class Donors(unittest.TestCase):
    def export(self, **options):
        """Stack both layers of one drawn crossing. Return the records and the pictures."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        layers, picture, marks, holes, stripe = scene(**options)
        save(root / "1-sheet/view_000.png", picture[..., [2, 1, 0, 3]])
        for name, mark in marks.items():
            save(root / "2-layers/_work/00-dressed/labels/000" / f"{name}.png", mark.astype(np.uint8) * 255)
        self.truth = dict(layers=layers, picture=picture, holes=holes, stripe=stripe, marks=marks)
        out = {}
        for name in ("cord", "trim"):
            folder = root / "2-layers" / name
            row = dict(id=name, name=name, kind="hard", form="object", views="flat", material="wood",
                       colour="#d3351f" if name == "cord" else "#2691b9",
                       _before="_work/00-dressed", _layers=["trim", "cord"], take_off=dict(parts={name: name}))
            view = item_isolate.labelled_view(folder, row, "000")
            crossing = item_occlusion.stack(folder, row, "000", view["sheet_state"])
            record, images, drawing = crossing or (None, {}, {})
            if record and "ordinary" in record:
                # Nothing backs this object, so its order stays uncertain and
                # public files are withheld. Read the private completion of
                # the ordinary drawing, held to the same pixel checks.
                self.assertEqual((record["status"], images), ("uncertain", {}))
                self.assertNotIn("bottom_to_top", record)
                record = {**record, **record["ordinary"]}
                images = drawing
            out[name] = dict(view=view, record=record,
                             images={k: self.rgba(v) for k, v in images.items()})
        return out

    @staticmethod
    def rgba(bgra):
        return bgra[..., [2, 1, 0, 3]] if bgra.ndim == 3 else bgra

    @staticmethod
    def over(base, top):
        a, b = base.astype(float) / 255, top.astype(float) / 255
        keep = a[..., 3:] * (1 - b[..., 3:])
        alpha = b[..., 3:] + keep
        rgb = (a[..., :3] * keep + b[..., :3] * b[..., 3:]) / np.where(alpha > 0, alpha, 1)
        return np.rint(np.concatenate([rgb, alpha], axis=2) * 255).astype(np.uint8)

    def wrong(self, cut, mask, expected):
        return int(np.any(cut[mask] != expected[mask], axis=1).sum())

    def check_object(self, out, *, expect_hidden):
        """The completed object, its observed pixels, and the way its cuts reassemble."""
        record, images = out["cord"]["record"], out["cord"]["images"]
        self.assertEqual(record["status"], "complete", record.get("reason") or record.get("fill"))
        generated = images["generated.png"] > 0
        np.testing.assert_array_equal(generated, expect_hidden)
        piece = images["object.png"]
        self.assertEqual(self.wrong(piece, generated, self.truth["layers"][0]), 0)
        self.assertTrue((piece[generated, 3] == 255).all())
        picture = self.truth["picture"]
        seen = (piece[..., 3] > 0) & ~generated
        np.testing.assert_array_equal(piece[seen], picture[seen])
        cover = np.where(self.truth["marks"]["trim"][..., None], picture, 0).astype(np.uint8)
        cuts = [images.get("behind.png", np.zeros_like(piece)), piece, images.get("front.png", cover)]
        union = np.any([c[..., 3] > 0 for c in cuts], axis=0)
        np.testing.assert_array_equal(self.over(self.over(*cuts[:2]), cuts[2])[union], picture[union])
        return record, generated

    def test_the_board_between_two_marks_is_not_claimed(self):
        out = self.export()
        view = out["cord"]["view"]["sheet_state"]
        # The board goes on outside the space between the strips, so it is no inset of theirs.
        self.assertFalse((view["visible"] & ~view["labelled"]).any())
        record, generated = self.check_object(out, expect_hidden=self.truth["holes"][0])
        piece = out["cord"]["images"]["object.png"]
        self.assertFalse(np.all(piece[generated][:, :3] == BASE["board"], axis=1).any())
        self.assertEqual(record["donors"]["measured_pixels"], int(view["labelled"].sum()))
        self.assertEqual(record["donors"]["unmarked_pixels"], 0)
        self.assertEqual(int(((piece[..., 3] > 0) & ~self.truth["layers"][..., 3].any(0)).sum()), 0)

    def test_object_and_backing_agree_on_the_shared_hidden_pixels(self):
        out = self.export()
        self.check_object(out, expect_hidden=self.truth["holes"][0])
        trim = out["trim"]
        self.assertEqual(trim["record"]["status"], "complete")
        self.assertEqual(trim["record"]["backing"]["status"], "complete")
        back_mask = trim["images"]["behind-generated.png"] > 0
        np.testing.assert_array_equal(back_mask, self.truth["holes"][0])
        back = trim["images"]["behind.png"]
        cord = out["cord"]["images"]["object.png"]
        np.testing.assert_array_equal(cord[back_mask], back[back_mask])
        # Both reveals of the middle layer.
        layers, holes = self.truth["layers"], self.truth["holes"]
        middle = trim["images"]["object.png"]
        self.assertEqual(self.wrong(middle, holes[1], layers[1]), 0)
        np.testing.assert_array_equal(self.over(back, middle)[holes[1]], self.over(layers[0], layers[1])[holes[1]])
        self.assertEqual(self.wrong(back, holes[0], layers[0]), 0)

    def test_varied_size_orientation_and_colour(self):
        for name, options in {
            "larger board": dict(shape=(260, 320), box=(150, 120), length=60, near=(26, 36), far=(-48, -38)),
            "wide spacing": dict(near=(70, 78), far=(-90, -82), band=(-110, 110)),
            "thick strips": dict(near=(20, 34), far=(-52, -38), length=50, half=10),
            "mirrored": dict(mirror=True),
            "turned": dict(turn=True, shape=(260, 260)),
            "turned mirrored": dict(turn=True, mirror=True, shape=(260, 260)),
            "dark board": dict(board=(30, 34, 40), cord=(240, 200, 40)),
            "pale board": dict(board=(224, 222, 216), cord=(40, 150, 60)),
            "near the board colour": dict(board=(120, 120, 120), cord=(160, 160, 165)),
        }.items():
            with self.subTest(name):
                out = self.export(**options)
                record, generated = self.check_object(out, expect_hidden=self.truth["holes"][0])
                self.assertEqual(out["trim"]["record"]["backing"]["status"], "complete")
                back = out["trim"]["images"]["behind.png"]
                np.testing.assert_array_equal(out["cord"]["images"]["object.png"][generated], back[generated])
                self.assertEqual(record["donors"]["unmarked_pixels"], 0)

    def test_a_marked_part_the_colour_of_the_board_is_still_a_donor(self):
        # Provenance, not hue, selects donors: a registered mark may legitimately be board-coloured.
        out = self.export(grey_cord=True, cord=BASE["board"])
        record, generated = self.check_object(out, expect_hidden=self.truth["holes"][0])
        self.assertTrue(np.all(out["cord"]["images"]["object.png"][generated][:, :3] == BASE["board"]))

    def test_distinct_unmarked_insets_stay_observed_without_colouring_the_gap(self):
        cases = {
            # An enclosed patch of a different colour well clear of the gap.
            "bead": dict(stripe=((250, 220, 30), 0), beads=(-28, 28), near=(20, 34), far=(-52, -38)),
            "turned bead": dict(stripe=((20, 200, 200), 0), beads=(-28, 28), near=(20, 34), far=(-52, -38),
                                turn=True, shape=(260, 260)),
            "mirrored bead": dict(stripe=((250, 90, 200), 0), beads=(-28, 28), near=(20, 34), far=(-52, -38), mirror=True),
            # A stripe the length of the strip. Marks sit either side of it.
            "stripe": dict(stripe=((250, 220, 30), 3), near=(60, 76), far=(-76, -60), band=(-100, 100),
                           length=50, half=12),
            "turned stripe": dict(stripe=((20, 200, 200), 3), near=(60, 76), far=(-76, -60), band=(-100, 100),
                                  length=50, half=12, turn=True, shape=(260, 260)),
        }
        for name, options in cases.items():
            with self.subTest(name):
                out = self.export(**options)
                record, view = out["cord"]["record"], out["cord"]["view"]["sheet_state"]
                inset = self.truth["stripe"]
                self.assertTrue((view["visible"] & inset).any(), "recovery keeps the unmarked inset as observed")
                self.assertFalse((view["labelled"] & inset).any())
                if "bead" in name:
                    self.assertEqual(record["status"], "complete")
                if record["status"] != "complete":
                    self.assertGreater(record["donors"]["unmarked_pixels"], 0)
                    # Honest uncertainty: no completion, no assets, the evidence is kept.
                    self.assertEqual(out["cord"]["images"], {})
                    self.assertIn("fill", record)
                    continue
                piece = out["cord"]["images"]["object.png"]
                generated = out["cord"]["images"]["generated.png"] > 0
                seen = (piece[..., 3] > 0) & ~generated
                np.testing.assert_array_equal(piece[seen], self.truth["picture"][seen])
                self.assertTrue((seen & inset).any(), "the inset is part of the observed cut, as drawn")
                self.assertEqual(self.wrong(piece, generated, self.truth["layers"][0]), 0)
                self.assertFalse(np.all(piece[generated][:, :3] == BASE["board"], axis=1).any())
                self.assertGreater(record["donors"]["unmarked_pixels"], 0)

    def test_short_marks_complete_from_the_marks_or_stay_uncertain(self):
        # Marks reach a few rows beyond the band. Recovery still adds the board between the strips.
        out = self.export(marked_rows=6)
        self.check_object(out, expect_hidden=self.truth["holes"][0])
        for rows in (1, 3):
            with self.subTest(rows=rows):
                out = self.export(marked_rows=rows)
                record = out["cord"]["record"]
                self.assertNotEqual(record and record["status"], "complete")
                self.assertEqual(out["cord"]["images"], {})
                self.assertNotIn("generated_masks", record or {})

    def test_placed_assets_and_stacks_agree_through_the_real_draw(self):
        for name, options in {"default": {}, "wide spacing": dict(near=(70, 78), far=(-90, -82), band=(-110, 110)),
                              "turned": dict(turn=True, shape=(260, 260))}.items():
            with self.subTest(name):
                temp = tempfile.TemporaryDirectory()
                self.addCleanup(temp.cleanup)
                root = Path(temp.name)
                layers, picture, marks, holes, _ = scene(**options)
                save(root / "1-sheet/view_000.png", picture[..., [2, 1, 0, 3]])
                for key, mark in marks.items():
                    save(root / "2-layers/_work/00-dressed/labels/000" / f"{key}.png", mark.astype(np.uint8) * 255)
                rows = [dict(id=n, name=n, kind="hard", form="object", views="flat", material="wood", seed=17,
                             under=["base"]) for n in ("trim", "cord")]
                item_draw.write(root / "character.json", dict(layers=rows, seed=17))
                placed, stacked = {}, {}
                with patch.object(item_draw, "edit", side_effect=ValueError("offline")):
                    for key in ("cord", "trim"):
                        answer = item_draw.draw(root, key)
                        view = answer["occlusion"]["000"]
                        folder = root / "2-layers" / key
                        assets = folder / "occlusion/000"
                        if key == "cord":
                            evidence = answer["view_evidence"]["000"]
                            self.assertEqual((view["status"], view.get("applied")), ("uncertain", None))
                            self.assertTrue(evidence["ordinary_applied"])
                            assets = folder / evidence["ordinary_completion"]
                        else:
                            self.assertEqual((view["status"], view.get("applied")), ("complete", True))
                        placed[key] = self.rgba(cv.imread(str(folder / "object_000.png"), cv.IMREAD_UNCHANGED))
                        stacked[key] = {n: self.rgba(cv.imread(str(assets / n), cv.IMREAD_UNCHANGED))
                                        for n in ("object.png", "behind.png") if (assets / n).is_file()}
                        stacked[key]["generated"] = cv.imread(str(assets / "generated.png"), 0) > 0
                for key, truth_layer, mask in (("cord", 0, holes[0]), ("trim", 1, holes[1])):
                    np.testing.assert_array_equal(stacked[key]["generated"], mask)
                    # What was placed over the hidden pixels is what the stack generated, and the truth.
                    np.testing.assert_array_equal(placed[key][mask], stacked[key]["object.png"][mask])
                    self.assertEqual(self.wrong(placed[key], mask, layers[truth_layer]), 0)
                # The cord's own hidden pixels are the trim's backing, in both stored forms.
                np.testing.assert_array_equal(placed["cord"][holes[0]], stacked["trim"]["behind.png"][holes[0]])

    def test_the_check_flags_a_contaminated_completion(self):
        out = self.export()
        piece = out["cord"]["images"]["object.png"].copy()
        generated = out["cord"]["images"]["generated.png"] > 0
        self.assertEqual(self.wrong(piece, generated, self.truth["layers"][0]), 0)
        for count in (1, 40, int(generated.sum())):
            bad = piece.copy()
            index = np.argwhere(generated)[:count]
            bad[index[:, 0], index[:, 1], :3] = BASE["board"]
            self.assertEqual(self.wrong(bad, generated, self.truth["layers"][0]), count)
        back = out["trim"]["images"]["behind.png"]
        bad = piece.copy()
        bad[generated, :3] = BASE["board"]
        self.assertTrue(np.any(bad[generated] != back[generated]))

    def test_records_are_json_and_keep_the_stack_contract(self):
        out = self.export()
        json.dumps(out["cord"]["record"])
        self.assertEqual(set(out["cord"]["images"]), {"object.png", "generated.png"})
        record = out["trim"]["record"]
        json.dumps(record)
        self.assertEqual(record["bottom_to_top"], list(item_occlusion.STACK))
        self.assertEqual(set(out["trim"]["images"]), set(item_occlusion.ASSETS))


if __name__ == "__main__":
    unittest.main()
