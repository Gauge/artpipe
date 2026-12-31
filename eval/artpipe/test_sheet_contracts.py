"""Exact review-sheet composition on small, local image fixtures."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import sheet


class SheetContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_word_wrapping_preserves_text_and_exact_fit(self):
        draw = Mock()
        draw.textlength.side_effect = lambda text, *, font: len(text)
        self.assertEqual(sheet.wrap(draw, "ok abcdef a\nxy a", None, 2), ["ok", "ab", "cd", "ef", "a", "xy", "a"])
        self.assertEqual(sheet.wrap(draw, "a b", None, 3), ["a b"])
        narrow = Mock()
        narrow.textlength.side_effect = [1, 1]
        self.assertEqual(sheet.wrap(narrow, "a", None, 0), ["a"])
        self.assertEqual([sheet.column_name(i) for i in (0, 25, 26, 27, 701, 702)], ["A", "Z", "AA", "AB", "ZZ", "AAA"])

    def test_nested_layout_preserves_label_selection_paths_and_directives(self):
        sub = {"columns": ["Near", "Far"], "run": "fixture-run", "rows": [
            {"label": "First", "cells": [{"image": "near.png", "overlay": "ring.png", "caption": "keep"}, "@far"]},
            {"label": "Second", "cells": ["other.png", None]},
        ]}
        (self.root / "sub.json").write_text(json.dumps(sub))
        present = lambda *args: True
        doc = {"columns": ["Near", "Far"], "rows": [
            {"from": "sub.json", "label": "Compare", "pick": 0, "take": [1, 0]},
        ]}
        cols, rows = sheet.normalize(doc, self.root, present)
        self.assertEqual(cols, ["Near", "Far"])
        self.assertEqual(rows, [{"label": "Compare\nFirst", "cells": [
            {"image": "@fixture-run:far", "caption": "Far"},
            {"image": str(self.root / "near.png"), "overlay": str(self.root / "ring.png"), "caption": "Near: keep"},
        ]}])
        doc["rows"][0]["take"] = [True]
        with self.assertRaisesRegex(ValueError, r"^Expected rows\[0\].take as column numbers within the picked row$"):
            sheet.normalize(doc, self.root, present)
        with self.assertRaisesRegex(ValueError, "^Expected pick as a row index or best$"):
            sheet._pick(sub["rows"], "latest", present)
        row = {"from": "sub.json", "pick": 0}
        same_columns = sheet.layout_rows({"columns": ["Near", "Far"], "rows": [row]}, self.root, present)
        self.assertEqual(same_columns[0]["cells"][0]["caption"], "keep")
        unavailable = sheet.layout_rows({"columns": ["Near", "Far"], "rows": [{"from": "not-built.json"}]},
                                        self.root, present)
        self.assertEqual(unavailable, [{"label": "", "cells": [{"empty": "not built yet"}] * 2}])
        self.assertEqual(sheet.load("@take", self.root, None, None),
                         (None, "@take needs a run: set run in the layout"))

    def test_invalid_layout_reports_the_offending_field(self):
        for layout, reason in (
            ([], "^Expected a layout object$"),
            ({"rows": [{"cells": "path"}]}, r"^Expected rows\[0\].cells as a list$"),
            ({"rows": [{"cells": [4]}]}, r"^Expected rows\[0\].cells\[0\] as a path, a reference or an object$"),
            ({"rows": [{"cells": [{"image": 4}]}]}, r"^Expected rows\[0\].cells\[0\].image as text$"),
        ):
            with self.subTest(layout=layout), self.assertRaisesRegex(ValueError, reason):
                sheet.normalize(layout, self.root, None)
        with self.assertRaisesRegex(ValueError, "^Expected show_size, flatten and coordinates as true or false$"):
            sheet.build({"show_size": 1, "rows": [{"cells": [None]}]}, "invalid.png", self.root)

    def test_silhouette_alpha_boundary_and_border_connected_flattening(self):
        image = Image.new("RGBA", (6, 6), (10, 20, 30, 255))
        image.putpixel((2, 2), (180, 190, 200, 130))
        image.putpixel((3, 3), (180, 190, 200, 0))
        self.assertEqual((sheet.silhouette(image).getpixel((2, 2)), sheet.silhouette(image).getpixel((3, 3))), (255, 0))
        unchanged, cleared = sheet.flatten(image)
        self.assertFalse(cleared)
        self.assertEqual(unchanged.tobytes(), image.tobytes())
        image = Image.new("RGBA", (6, 6), (10, 20, 30, 250))
        image.putpixel((3, 3), (180, 190, 200, 250))
        mask = sheet.silhouette(image)
        self.assertEqual(mask.getbbox(), (3, 3, 4, 4))
        self.assertEqual((mask.getpixel((0, 0)), mask.getpixel((3, 3))), (0, 255))
        image = Image.new("RGBA", (40, 40), (10, 20, 30, 255))
        image.paste((210, 120, 80, 255), (8, 0, 13, 5))
        image.putpixel((10, 0), (10, 20, 30, 255))
        image.putpixel((10, 3), (10, 20, 30, 255))
        flattened, cleared = sheet.flatten(image)
        self.assertTrue(cleared)
        alpha = flattened.getchannel("A")
        self.assertEqual([alpha.getpixel(xy) for xy in ((0, 0), (10, 0), (10, 1), (10, 2), (10, 3))],
                         [0, 0, 140, 255, 255])

    def test_dashes_draw_every_side_with_gaps(self):
        canvas = Image.new("RGB", (25, 25), (0, 0, 0))
        white = (255, 255, 255)
        sheet.dashed(ImageDraw.Draw(canvas), (2, 2, 22, 22), white, step=4)
        for at in ((4, 2), (4, 22), (2, 4), (22, 4)):
            self.assertEqual(canvas.getpixel(at), white)
        for at in ((8, 2), (8, 22), (2, 8), (22, 8)):
            self.assertEqual(canvas.getpixel(at), (0, 0, 0))

    def test_composition_records_geometric_and_text_positions(self):
        Image.new("RGBA", (31, 112), (120, 35, 60, 255)).save(self.root / "sprite.png")
        Image.new("RGBA", (31, 112), (110, 15, 59, 255)).save(self.root / "diff.png")
        overlay = Image.new("RGBA", (22, 40))
        overlay.paste((0, 0, 0, 255), (9, 14, 15, 23))
        overlay.save(self.root / "over.png")
        layout = {"title": "Title", "subtitle": "Sub", "background": "#112233", "cell_background": "#223344",
                  "coordinates": True, "columns": ["a", "b", "c"], "cell_height": 65, "min_cell_width": 64,
                  "max_cell_width": 128, "label_width": 120, "show_size": False, "preview": 256,
                  "rows": [{"label": "Row", "cells": [
                      {"image": "sprite.png", "overlay": "over.png", "difference": "diff.png", "caption": "A\nB"},
                      {"empty": "AB"}, {"image": "missing.png"},
                  ]}]}
        trace = []
        resizes = []
        draw_text = ImageDraw.ImageDraw.text
        resize = Image.Image.resize

        def capture(draw, xy, content, *args, **kwargs):
            trace.append((xy, content, kwargs["fill"], kwargs["font"].size))
            return draw_text(draw, xy, content, *args, **kwargs)

        def capture_resize(image, size, *args, **kwargs):
            if image.mode == "RGBA":
                resizes.append((image.size, size))
            return resize(image, size, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", capture), patch.object(Image.Image, "resize", capture_resize), \
                patch.object(sheet, "outline", wraps=sheet.outline) as outline:
            out = sheet.build(layout, "out", self.root, now=datetime(2001, 2, 3, tzinfo=timezone.utc))
        self.assertEqual(resizes.count(((31, 112), (16, 57))), 2)
        self.assertEqual(outline.call_args.args[1], 2)
        self.assertEqual((out["size"], out["preview"], out["heads"], out["labels"]),
                         ([410, 441], [238, 256], [28, 144, 382, 256], [28, 148]))
        self.assertEqual((out["cells"], out["empty"], out["missing"], out["warnings"]), (
            3, 2, ["rows[0].cells[2]: missing file missing.png"],
            ["rows[0].cells[0] overlay aspect differs from its image"],
        ))
        self.assertEqual([Path(out[key]).name for key in ("png", "jpg", "report")],
                         ["20010203-000000.png", "20010203-000000.jpg", "20010203-000000.json"])
        report = Path(out["report"]).read_text()
        self.assertEqual(report.splitlines()[1], ' "size": [')
        cells = json.loads(report)["cells"]
        self.assertEqual(cells, [
            {"row": 0, "column": 0, "image": str(self.root / "sprite.png"), "empty": False,
             "box": [162, 256, 225, 320], "difference": True, "overlay": True, "size": [31, 112],
             "shown": [16, 57], "scaled": True, "flattened": False, "cell": "A1"},
            {"row": 0, "column": 1, "image": "", "empty": True, "box": [240, 256, 303, 320],
             "reason": "AB", "cell": "B1"},
            {"row": 0, "column": 2, "image": "", "empty": True, "box": [318, 256, 381, 320],
             "reason": "not built yet", "cell": "C1"},
        ])
        for item in (((28, 100), "Sub", (92, 98, 108), 34), ((194, 144), "A", (30, 90, 170), 46),
                     ((194, 192), "a", (24, 26, 30), 40), ((28, 264), "1", (30, 90, 170), 40),
                     ((28, 306), "Row", (24, 26, 30), 34), ((166, 331), "A", (92, 98, 108), 26),
                     ((166, 363), "B", (92, 98, 108), 26), ((272, 306), "B", (92, 98, 108), 30)):
            self.assertIn(item, trace)
        with Image.open(out["png"]) as png:
            samples = [(20, 20), (163, 260), (164, 260), (196, 270), (248, 264), (256, 264)]
            self.assertEqual([png.getpixel(xy) for xy in samples],
                             [(17, 34, 51), (176, 182, 192), (34, 51, 68), (225, 195, 252),
                              (176, 182, 192), (176, 182, 192)])
            self.assertIn((224, 36, 94), png.crop((186, 274, 202, 307)).get_flattened_data())

    def test_default_geometry_budget_and_empty_label(self):
        layout = {"empty": "Awaiting", "rows": [{"cells": [None]}, {"cells": [None]}]}
        out = sheet.build(layout, "default.png", self.root)
        self.assertEqual((out["size"], out["preview"]), ([794, 1620], [794, 1620]))
        cells = json.loads(Path(out["report"]).read_text())["cells"]
        self.assertEqual([c["box"] for c in cells], [[382, 28, 765, 795], [382, 810, 765, 1577]])
        self.assertEqual([c["reason"] for c in cells], ["Awaiting", "Awaiting"])
        self.assertTrue(all("cell" not in c for c in cells))
        Image.new("RGBA", (120, 90), (81, 91, 31, 255)).save(self.root / "wide.png")
        layout = {"min_cell_width": 64, "label_width": 120, "cell_height": 65, "show_size": False,
                  "rows": [{"cells": [{"image": "wide.png", "overlay": "wide.png"}]}]}
        expected = [274, 135]
        with patch.dict(sheet.LIMITS, {"pixels": expected[0] * expected[1]}):
            result = sheet.build(layout, "limit.png", self.root)
        self.assertEqual((result["size"], result["warnings"]), (expected, []))
        with patch.dict(sheet.LIMITS, {"pixels": expected[0] * expected[1] - 1}):
            with self.assertRaisesRegex(ValueError, "^Sheet of 274x135 px is too large$"):
                sheet.build(layout, "oversize.png", self.root)
