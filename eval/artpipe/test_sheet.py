"""Write labeled sheets and measure the pixels they contain."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import sheet

RED, BLUE = (200, 30, 30), (30, 60, 200)
LINE = sheet.LINE
CELL_H = 128


def block(path, size, color):
    Image.new("RGB", size, color).save(path)
    return str(path)


def find(image, box, color, tol=0):
    """Bounding box of pixels near a colour inside a cell box, or None."""
    x0, y0, x1, y1 = box
    crop = image.crop((x0 + 3, y0 + 3, x1 - 2, y1 - 2)).convert("RGB")
    hits = [(x, y) for y in range(crop.height) for x in range(crop.width)
            if all(abs(a - b) <= tol for a, b in zip(crop.getpixel((x, y)), color))]
    if not hits:
        return None
    xs, ys = [h[0] for h in hits], [h[1] for h in hits]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def check_aspect(image, box, color, source):
    """Fail when the figure drawn in a cell does not keep its source proportions."""
    found = find(image, box, color, tol=6)
    assert found, "no figure pixels in the cell"
    w, h = found[2] - found[0], found[3] - found[1]
    want = source[0] / source[1]
    assert abs(w / h - want) <= 1.5 / min(w, h) + 0.02, f"drawn {w}x{h} breaks the source ratio {want:.3f}"
    return w, h


def saturated(image, box):
    crop = image.crop(box).convert("HSV")
    return sum(1 for s in crop.getchannel("S").getdata() if s > 120)


def ink(image, box):
    crop = image.crop(box).convert("L")
    return sum(1 for v in crop.getdata() if v < 110)


class SheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.tall = block(cls.dir / "tall.png", (300, 600), RED)        # taller than a cell: shrinks
        cls.wide = block(cls.dir / "wide.png", (400, 100), BLUE)      # landscape: fits the width cap
        cls.small = block(cls.dir / "small.png", (40, 60), RED)       # smaller than a cell: never upscaled
        cls.layout = {
            "title": "Review title", "columns": ["Front", "Side", "Back"], "cell_height": CELL_H,
            "min_cell_width": 120, "max_cell_width": 200,
            "rows": [
                {"label": "Row one\nmethod a", "cells": [{"image": cls.tall, "caption": "seed 4"},
                                                          {"image": cls.wide}, {"image": cls.small}]},
                {"label": "Row two", "cells": [{"image": cls.small}, {"empty": "not built yet"}, None]},
            ]}
        cls.result = sheet.build(cls.layout, cls.dir / "out", cls.dir, now=None)
        cls.image = Image.open(cls.result["png"]).convert("RGB")
        cls.cells = {(c["row"], c["column"]): c for c in json.loads(Path(cls.result["report"]).read_text())["cells"]}

    def test_outputs_and_preview(self):
        out = self.dir / "out"
        self.assertTrue((out / "latest.png").is_file() and (out / "latest.jpg").is_file())
        preview = Image.open(self.result["jpg"])
        self.assertLessEqual(max(preview.size), 2048)
        self.assertEqual(Image.open(out / "latest.png").size, self.image.size)

    def test_cell_count_and_gaps(self):
        self.assertEqual(self.result["cells"], 6)
        page = sheet.BASE
        for cell in self.cells.values():
            x0, y0, x1, y1 = cell["box"]
            self.assertEqual(self.image.getpixel((x0, y0)), LINE)        # frame corner
            self.assertEqual(self.image.getpixel((x0 - 4, y0 + 10)), (222, 225, 230))  # page gap on the left
        self.assertEqual(len({(c["box"][0], c["box"][2]) for c in self.cells.values()}), 3)
        self.assertEqual(len({(c["box"][1], c["box"][3]) for c in self.cells.values()}), 2)
        self.assertEqual(page, (222, 225, 230))

    def test_label_strips_hold_text(self):
        w = self.image.width
        x0, y0, x1, y1 = self.result["heads"]
        self.assertGreater(ink(self.image, (x0, y0, x1, y1)), 200)       # column labels
        lx0, lx1 = self.result["labels"]
        for r in range(2):
            top, bottom = self.cells[(r, 0)]["box"][1], self.cells[(r, 0)]["box"][3]
            self.assertGreater(ink(self.image, (lx0, top, lx1, bottom)), 150, f"row {r} label")
        self.assertGreater(ink(self.image, (0, 0, w, y0 - 4)), 300)      # title band
        # Captions sit below the cell, inside the row.
        box = self.cells[(0, 0)]["box"]
        self.assertGreater(ink(self.image, (box[0], box[3] + 2, box[2], box[3] + 60)), 100)

    def test_aspect_kept_and_never_upscaled(self):
        tall = check_aspect(self.image, self.cells[(0, 0)]["box"], RED, (300, 600))
        self.assertEqual(tall[1], CELL_H - 8)                                  # shrunk to the cell height
        wide = check_aspect(self.image, self.cells[(0, 1)]["box"], BLUE, (400, 100))
        self.assertEqual(wide[0], 192)                                     # capped by the column width
        small = check_aspect(self.image, self.cells[(0, 2)]["box"], RED, (40, 60))
        self.assertEqual(small, (40, 60))                                   # native size, not enlarged
        self.assertTrue(self.cells[(0, 0)]["scaled"] and not self.cells[(0, 2)]["scaled"])
        self.assertEqual(self.cells[(0, 2)]["size"], [40, 60])

    def test_stretched_figure_is_caught(self):
        """Known-bad case: a figure squeezed to fill its cell must fail the aspect check."""
        bad = self.image.copy()
        box = self.cells[(0, 0)]["box"]
        w, h = box[2] - box[0], box[3] - box[1]
        bad.paste(Image.new("RGB", (w - 8, h - 8), RED), (box[0] + 4, box[1] + 4))
        with self.assertRaises(AssertionError):
            check_aspect(bad, box, RED, (300, 600))

    def test_empty_cells_say_so_and_hold_no_figure(self):
        shown, empty = self.cells[(0, 2)]["box"], self.cells[(1, 1)]["box"]
        inset = (empty[0] + 20, empty[1] + 20, empty[2] - 20, empty[3] - 20)
        self.assertEqual(saturated(self.image, inset), 0)
        self.assertGreater(saturated(self.image, tuple(shown)), 500)
        self.assertGreater(ink(self.image, (empty[0] + 4, empty[1] + 30, empty[2] - 4, empty[3] - 30)), 40)
        self.assertTrue(self.cells[(1, 1)]["empty"] and self.cells[(1, 2)]["empty"])
        self.assertEqual(self.cells[(1, 1)]["reason"], "not built yet")
        other = sheet.build({**self.layout, "rows": [self.layout["rows"][0],
                            {"label": "Row two", "cells": [{"image": self.small}, {"empty": "waiting"}, None]}]},
                            self.dir / "again.png", self.dir)
        again = Image.open(other["png"]).convert("RGB")
        self.assertNotEqual(list(again.crop(empty).getdata()), list(self.image.crop(empty).getdata()))

    def test_missing_image_is_empty_and_reported(self):
        built = sheet.build({"columns": ["A"], "cell_height": CELL_H,
                             "rows": [{"label": "x", "cells": ["nothing.png"]}]}, self.dir / "m.png", self.dir)
        self.assertEqual(built["empty"], 1)
        self.assertEqual(len(built["missing"]), 1)
        with self.assertRaises(ValueError):
            sheet.build({"columns": ["A"], "cell_height": CELL_H, "rows": [{"cells": ["nothing.png"]}]},
                        self.dir / "m.png", self.dir, strict=True)

    def test_run_references_resolve_through_the_callback(self):
        seen = []

        def resolve(ref):
            seen.append(ref)
            return self.small
        layout = {"columns": ["A", "B"], "cell_height": CELL_H, "run": "R1",
                  "rows": [{"cells": ["@step/frames/0001.png", "@R2:other"]}]}
        built = sheet.build(layout, self.dir / "r.png", self.dir, resolve=resolve)
        self.assertEqual(seen, ["@R1:step/frames/0001.png", "@R2:other"])
        self.assertEqual(built["empty"], 0)

    def test_overlay_draws_the_silhouette_outline(self):
        figure = Image.new("RGBA", (100, 160), (0, 0, 0, 0))
        figure.paste(Image.new("RGBA", (50, 120), (30, 160, 60, 255)), (25, 20))
        a, b = self.dir / "fig.png", self.dir / "fig2.png"
        figure.save(a)
        shifted = Image.new("RGBA", (100, 160), (0, 0, 0, 0))
        shifted.paste(Image.new("RGBA", (50, 120), (90, 90, 90, 255)), (35, 20))
        shifted.save(b)
        built = sheet.build({"columns": ["A", "B"], "cell_height": CELL_H, "min_cell_width": 120,
                             "rows": [{"cells": [{"image": str(a), "overlay": str(b), "overlay_color": "#ff00ff"},
                                                 {"image": str(a)}]}]}, self.dir / "o.png", self.dir)
        image = Image.open(built["png"]).convert("RGB")
        cells = json.loads(Path(built["report"]).read_text())["cells"]
        magenta = lambda box: sum(1 for p in image.crop(box).getdata() if p[0] > 200 and p[1] < 80 and p[2] > 200)
        self.assertGreater(magenta(cells[0]["box"]), 100)
        self.assertEqual(magenta(cells[1]["box"]), 0)

    def test_difference_cell_is_blank_for_equal_images_and_marks_changes(self):
        same = block(self.dir / "d1.png", (60, 90), RED)
        other = Image.new("RGB", (60, 90), RED)
        other.paste(Image.new("RGB", (30, 45), BLUE), (0, 0))
        other.save(self.dir / "d2.png")
        built = sheet.build({"columns": ["A", "B"], "cell_height": CELL_H, "min_cell_width": 100,
                             "rows": [{"cells": [{"image": same, "difference": same},
                                                 {"image": same, "difference": str(self.dir / "d2.png")}]}]},
                            self.dir / "d.png", self.dir)
        image = Image.open(built["png"]).convert("RGB")
        cells = json.loads(Path(built["report"]).read_text())["cells"]
        self.assertEqual(saturated(image, tuple(cells[0]["box"])), 0)
        self.assertGreater(saturated(image, tuple(cells[1]["box"])), 100)

    def test_journey_rows_import_best_row_and_missing_stage_is_empty(self):
        stage = self.dir / "stage.json"
        stage.write_text(json.dumps({"columns": ["Close", "Far"], "rows": [
            {"label": "weak", "cells": [{"image": self.small}]},
            {"label": "best try", "best": True, "cells": [{"image": self.tall, "caption": "m"}, {"image": self.wide}]}]}))
        journey = {"columns": ["A", "B"], "cell_height": CELL_H, "rows": [
            {"label": "S1", "from": str(stage)},
            {"label": "S3", "from": str(stage), "take": [1]},
            {"label": "S2", "from": str(self.dir / "absent.json")}]}
        built = sheet.build(journey, self.dir / "j.png", self.dir)
        cells = json.loads(Path(built["report"]).read_text())["cells"]
        by = {(c["row"], c["column"]): c for c in cells}
        self.assertFalse(by[(0, 0)]["empty"])
        self.assertEqual(by[(1, 0)]["size"], [400, 100])                   # take [1] places the second cell first
        self.assertTrue(by[(2, 0)]["empty"] and by[(2, 1)]["empty"])
        self.assertEqual(by[(2, 0)]["reason"], "not built yet")
        image = Image.open(built["png"]).convert("RGB")
        self.assertEqual(saturated(image, tuple(by[(2, 0)]["box"])) + saturated(image, tuple(by[(2, 1)]["box"])), 0)

    def test_unbuilt_rows_are_never_picked_and_missing_comparisons_leave_the_cell_empty(self):
        stage = self.dir / "stage2.json"
        stage.write_text(json.dumps({"columns": ["A"], "rows": [
            {"label": "planned", "best": True, "cells": [{"image": "not/yet.png"}]},
            {"label": "real", "cells": [{"image": self.small}]}]}))
        built = sheet.build({"columns": ["A", "B"], "cell_height": CELL_H, "rows": [
            {"label": "S", "from": str(stage)},
            {"label": "O", "cells": [{"image": self.small, "overlay": "nothing.png"},
                                     {"image": self.small, "difference": "nothing.png"}]}]}, self.dir / "k.png", self.dir)
        cells = {(c["row"], c["column"]): c for c in json.loads(Path(built["report"]).read_text())["cells"]}
        self.assertEqual(cells[(0, 0)]["size"], [40, 60])                  # the real row, not the unbuilt flagged row
        self.assertTrue(cells[(1, 0)]["empty"] and cells[(1, 1)]["empty"])  # no outline-less stand-in

    def test_flatten_gives_every_cell_the_same_background(self):
        dark = Image.new("RGB", (80, 120), (60, 60, 60))
        dark.paste(Image.new("RGB", (30, 70), RED), (25, 25))
        dark.save(self.dir / "dark.png")
        noisy = Image.effect_noise((80, 120), 90).convert("RGB")
        noisy.paste(Image.new("RGB", (30, 70), RED), (25, 25))
        noisy.save(self.dir / "noisy.png")
        layout = {"columns": ["A", "B"], "cell_height": CELL_H, "min_cell_width": 100, "flatten": True,
                  "rows": [{"cells": [str(self.dir / "dark.png"), str(self.dir / "noisy.png")]}]}
        built = sheet.build(layout, self.dir / "f.png", self.dir)
        image = Image.open(built["png"]).convert("RGB")
        cells = json.loads(Path(built["report"]).read_text())["cells"]
        box = cells[0]["box"]
        self.assertTrue(cells[0]["flattened"] and not cells[1]["flattened"])   # a noisy border is left alone
        self.assertEqual(image.getpixel((box[0] + 14, box[1] + 14)), (255, 255, 255))   # grey ground cleared
        self.assertGreater(len(find(image, box, RED, tol=6) or ()), 0)        # the figure stays
        plain = sheet.build({**layout, "flatten": False}, self.dir / "g.png", self.dir)
        unflat = Image.open(plain["png"]).convert("RGB")
        self.assertEqual(unflat.getpixel((box[0] + 14, box[1] + 14)), (60, 60, 60))

    def test_bad_layouts_are_rejected(self):
        for layout in ({"rows": []}, {"rows": [{"cells": [], "bogus": 1}]}, {"rows": [{"cells": ["a.png"]}], "cell_height": "x"},
                       {"rows": [{"cells": [{"image": "a.png", "x": 1}]}]}, {"rows": [{"cells": ["a.txt"]}]},
                       {"rows": [{"cells": []}], "background": "red"}):
            with self.assertRaises(ValueError, msg=str(layout)):
                sheet.build(layout, self.dir / "bad.png", self.dir)
        for field in ("show_size", "flatten", "coordinates"):
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "^Expected show_size, flatten and coordinates as true or false$",
            ):
                sheet.build({"rows": [{"cells": [self.small]}], field: "yes"}, self.dir / "bad.png", self.dir)
        tiny = sheet.build({"rows": [{"cells": [self.small]}], "cell_height": 64},
                           self.dir / "smallest.png", self.dir)
        cell, = json.loads(Path(tiny["report"]).read_text())["cells"]
        self.assertEqual(cell["box"][3] - cell["box"][1], 63)

    def test_external_destination_suggests_staging_and_copying(self):
        with tempfile.TemporaryDirectory() as other:
            dest = Path(other) / "review.png"
            with self.assertRaisesRegex(ValueError, r"--out output/review/.*copy"):
                sheet.build({"rows": [{"cells": [self.small]}]}, dest, self.dir, roots=[self.dir])
            self.assertFalse(dest.exists())

    def test_paths_outside_the_allowed_folders_fail(self):
        with self.assertRaises(ValueError):
            sheet.build({"rows": [{"cells": ["/etc/hostname.png"]}]}, self.dir / "p.png", self.dir, roots=[self.dir])
        no_run = {"rows": [{"cells": ["@part/source.png"]}]}
        report = sheet.build(no_run, self.dir / "no-run.png", self.dir)
        self.assertEqual(report["missing"], ["rows[0].cells[0]: @part/source.png needs a run: set run in the layout"])


if __name__ == "__main__":
    unittest.main()
