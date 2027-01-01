"""Reference set checks and fixes, measured on written pixels of a procedural ground-truth set."""
import json
import ntpath
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for sub in ("tools/artpipe", "eval/artpipe/refcheck"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import dircheck  # noqa: E402
import doll  # noqa: E402
import knownbad  # noqa: E402
import refcheck  # noqa: E402
import sheet  # noqa: E402

SIZE = (208, 304)


def failing_keys(findings):
    return {(f["check"], f["view"], f["element"]) for f in refcheck.failing(findings)}


FIXTURE = {}


def setUpModule():
    FIXTURE["tmp"] = tempfile.TemporaryDirectory()
    FIXTURE["inv"] = doll.write_set(Path(FIXTURE["tmp"].name) / "good", SIZE, removals=("tail_left", "bow"))


def tearDownModule():
    FIXTURE["tmp"].cleanup()


class Base(unittest.TestCase):
    @property
    def inv(self):
        return FIXTURE["inv"]

    def load(self):
        return refcheck.load_inventory(self.inv)


class GoodSet(Base):
    def test_windows_refuses_view_and_element_names_that_share_a_filename(self):
        import paths

        red = np.full((4, 4, 4), (255, 0, 0, 255), dtype=np.uint8)
        blue = np.full((4, 4, 4), (0, 0, 255, 255), dtype=np.uint8)
        front, back = refcheck.View("Front", 0, red), refcheck.View("front", 180, blue)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(paths, "os", wraps=os) as windows:
            windows.path = ntpath
            target = Path(folder) / "result"
            for view_set, message in ((refcheck.RefSet([front, back], []), "view names"),
                                      (refcheck.RefSet([front], [refcheck.Element("Tip"), refcheck.Element("tip")]), "element names")):
                with self.assertRaisesRegex(ValueError, message + ".*same filename"):
                    refcheck.write_pass(view_set, [], {}, target)
                self.assertFalse(target.exists())

    def test_consistent_set_passes_every_check(self):
        findings, _ = refcheck.check_all(self.load())
        self.assertGreater(len(findings), 150)
        self.assertEqual(refcheck.failing(findings), [])
        self.assertEqual({f["check"] for f in findings}, set(refcheck.CHECKS))

    def test_inventory_masks_and_yaws_load(self):
        rs = self.load()
        self.assertEqual([v.yaw for v in rs.views], [0, 45, 90, 135, 180])
        tail = next(e for e in rs.elements if e.name == "tail_left")
        self.assertEqual(tail.pair, "tail_right")
        self.assertTrue(tail.masks["front"].any())

    def test_a_16_bit_inventory_mask_uses_half_scale_as_its_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "item-mask.png"
            Image.fromarray(np.array([[0, 1024, 32767, 32768, 65535]], dtype=np.uint16)).save(path)
            mask = refcheck.read_mask(path, (5, 1))
        np.testing.assert_array_equal(mask, [[False, False, False, True, True]])

    def test_tolerance_names_are_checked(self):
        with self.assertRaises(ValueError):
            refcheck.tolerances({"max_palette": 3})
        with self.assertRaises(ValueError):
            refcheck.tolerances({"max_palette_de": -1})


class KnownBad(Base):
    """Each corruption is caught by its check, at its view and element."""

    def case(self, *spec):
        rs = self.load()
        knownbad.apply(rs, *spec)
        findings, facts = refcheck.check_all(rs)
        return rs, findings, facts

    def test_shortened_tail(self):
        _, findings, _ = self.case("shorten", "tail_left", "front", 0.10)
        bad = failing_keys(findings)
        self.assertIn(("rows", "front", "tail_left"), bad)
        row = next(f for f in findings if f["check"] == "rows" and f["view"] == "front" and f["element"] == "tail_left"
                   and f["metric"] == "bottom_dev")
        self.assertLess(row["px"], -5)  # ends higher than in the other views

    def test_recoloured_element(self):
        _, findings, _ = self.case("recolour", "tie", "front", 120)
        palette = {k for k in failing_keys(findings) if k[0] == "palette"}
        self.assertEqual(palette, {("palette", "front", "tie")})

    def test_removed_element(self):
        rs, findings, _ = self.case("remove", "bow", "back")
        hit = [f for f in refcheck.failing(findings) if f["check"] == "hull" and f["view"] == "back" and f["element"] == "bow"]
        self.assertTrue(hit)
        # The highlight lies where the bow was drawn in the good set.
        good = self.load()
        was = next(e for e in good.elements if e.name == "bow").masks["back"]
        self.assertGreater((hit[0]["mask"] & was).sum(), 0.5 * was.sum())

    def test_scaled_view(self):
        _, findings, _ = self.case("scale", "three_quarter", 1.03)
        crown = next(f for f in findings if f["check"] == "framing" and f["view"] == "three_quarter" and f["metric"] == "crown_dev")
        self.assertFalse(crown["ok"])
        self.assertLess(crown["px"], -4)

    def test_speck(self):
        _, findings, _ = self.case("speck", "side")
        speck = next(f for f in findings if f["metric"] == "speck_px" and f["view"] == "side")
        self.assertEqual(speck["value"], 9)
        self.assertFalse(speck["ok"])

    def test_asymmetric_pair(self):
        _, findings, _ = self.case("stretch", "sleeve_right", "front", 1.15)
        self.assertTrue(any(k[0] == "pairs" and k[1] == "front" for k in failing_keys(findings)))

    def test_shifted_ground_line(self):
        _, findings, _ = self.case("ground", "back_three_quarter", 12)
        sole = next(f for f in findings if f["check"] == "framing" and f["view"] == "back_three_quarter" and f["metric"] == "sole_dev")
        self.assertFalse(sole["ok"])
        self.assertEqual(round(sole["px"]), 12)


class Fixes(Base):
    RUNS = {}

    def run_case(self, *spec, passes=3):
        """Run a case once per test session; returns (result, folder)."""
        if spec not in self.RUNS:
            rs = self.load()
            knownbad.apply(rs, *spec)
            out = Path(FIXTURE["tmp"].name) / "_".join(map(str, spec))
            self.RUNS[spec] = (refcheck.run(rs, out, passes=passes, sheets=False), out)
        return self.RUNS[spec]

    def test_deterministic_cases_are_repaired(self):
        for spec in (("recolour", "tie", "front", 120), ("scale", "three_quarter", 1.03), ("speck", "side"),
                     ("ground", "back_three_quarter", 12), ("stretch", "sleeve_right", "front", 1.15)):
            with self.subTest(case=spec[0]):
                result, tmp = self.run_case(*spec)
                self.assertTrue(result["ok"], result["passes"][-1]["cells"])
                self.assertTrue((Path(tmp) / "pass-1" / "report.json").is_file())

    def test_recolour_touches_only_the_element(self):
        if True:
            _, tmp = self.run_case("recolour", "tie", "front", 120)
            before = np.asarray(Image.open(Path(tmp) / "pass-0/views/front.png"))
            after = np.asarray(Image.open(Path(tmp) / "pass-1/views/front.png"))
            mask = np.asarray(Image.open(Path(tmp) / "pass-0/masks/front/tie.png")) > 0
            changed = np.any(before != after, axis=-1)
            self.assertTrue(changed.any())
            self.assertFalse((changed & ~mask).any())
            good = np.asarray(Image.open(self.inv.parent / "views/front.png").convert("RGBA"))
            was = np.abs(before[mask, :3].astype(int) - good[mask, :3].astype(int)).mean()
            now = np.abs(after[mask, :3].astype(int) - good[mask, :3].astype(int)).mean()
            self.assertLess(now, 0.15 * was)

    def test_speck_clear_touches_only_the_speck(self):
        if True:
            _, tmp = self.run_case("speck", "side")
            before = np.asarray(Image.open(Path(tmp) / "pass-0/views/side.png"))
            after = np.asarray(Image.open(Path(tmp) / "pass-1/views/side.png"))
            changed = np.any(before != after, axis=-1)
            self.assertLessEqual(changed.sum(), 25)
            self.assertGreaterEqual(changed.sum(), 9)

    def test_non_deterministic_case_gets_a_repair_mask(self):
        if True:
            result, _ = self.run_case("remove", "bow", "back")
            self.assertFalse(result["ok"])
            jobs = result["passes"][-1]["repairs"]
            self.assertEqual([j["view"] for j in jobs], ["back"])
            mask = np.asarray(Image.open(jobs[0]["mask"])) > 0
            was = next(e for e in self.load().elements if e.name == "bow").masks["back"]
            self.assertGreater((mask & was).sum(), 0.8 * was.sum())
            self.assertIn("bow", jobs[0]["prompt"])
            cells = result["passes"][-1]["cells"]
            self.assertTrue(any(c["element"] == "bow" and c["view"] == "back" for c in cells))


class Sheet(Base):
    def cells_of(self, tmp, name):
        meta = json.loads((Path(tmp) / f"pass-0/{name}.json").read_text())
        return meta, {(c["row"], c["column"]): c for c in meta["cells"]}

    def test_breakdown_sheet_has_coordinates_and_red_borders(self):
        with tempfile.TemporaryDirectory() as tmp:
            rs = self.load()
            knownbad.apply(rs, "recolour", "tie", "front", 120)
            result = refcheck.run(rs, tmp, passes=0, sheets=True)
            sheet_name = next(Path(p).name[:-len("-layout.json")] for p in result["passes"][0]["sheets"]
                              if "tie\nalone" in [r["label"] for r in json.loads(Path(p).read_text())["rows"]])
            layout = json.loads((Path(tmp) / f"pass-0/{sheet_name}-layout.json").read_text())
            self.assertTrue(layout["coordinates"])
            names = [r["label"].split("\n")[0] for r in layout["rows"]]
            self.assertEqual(names[::2], names[1::2])
            tie_row = 1 + 2 * [r["label"] for r in layout["rows"][::2]].index("tie\nalone")
            img = Image.open(Path(tmp) / f"pass-0/{sheet_name}.png").convert("RGB")
            _, cells = self.cells_of(tmp, sheet_name)
            cell = cells[(tie_row - 1, 0)]
            self.assertEqual(cell["cell"], f"A{tie_row}")
            self.assertEqual(cell.get("border"), "#d01830")
            x0, y0, x1, y1 = cell["box"]
            self.assertEqual(img.getpixel((x0 + 2, (y0 + y1) // 2)), (208, 24, 48))
            self.assertNotIn("border", cells[(tie_row - 1, 1)])
            listed = result["passes"][0]["cells"]
            self.assertIn((sheet_name, f"A{tie_row}"), {(c["sheet"], c["cell"]) for c in listed if c["element"] == "tie"})

    def test_full_views_are_shown_at_native_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            rs = self.load()
            refcheck.run(rs, tmp, passes=0, sheets=True)
            meta, cells = self.cells_of(tmp, "breakdown")
            self.assertEqual(len(cells), 2 * len(rs.views))
            for (row, column), c in cells.items():
                self.assertFalse(c["scaled"], c)
                self.assertEqual(c["shown"], list(SIZE))
                x0, y0, x1, y1 = c["box"]
                self.assertGreaterEqual(y1 - y0 + 1, SIZE[1])

    def test_element_crops_are_zoomed_and_removal_rows_share_the_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            rs = self.load()
            result = refcheck.run(rs, tmp, passes=0, sheets=True)
            sheets = result["passes"][0]["sheets"]
            self.assertGreater(len(sheets), 1)
            seen = removed = 0
            for path in sheets:
                name = Path(path).name[:-len("-layout.json")]
                if name == "breakdown":
                    continue
                layout = json.loads(Path(path).read_text())
                meta, cells = self.cells_of(tmp, name)
                self.assertGreaterEqual(layout["cell_height"], 768)
                for (row, column), c in cells.items():
                    if c["empty"]:
                        continue
                    x0, y0, x1, y1 = c["box"]
                    self.assertGreaterEqual(y1 - y0 + 1, 768)
                    w, h = c["size"]
                    self.assertGreaterEqual(min(w - refcheck.LOCATOR_W, h), refcheck.MIN_SHORT - 1)   # crop beside the locator strip
                    self.assertFalse(c["scaled"], c)
                    self.assertGreaterEqual(min(c["shown"]) - 0, 1)
                    caption = layout["rows"][row]["cells"][column]["caption"]
                    self.assertIn("zoom", caption)
                    seen += 1
                    if row % 2:
                        removed += 1
                        above = cells[(row - 1, column)]
                        self.assertEqual(c["size"], above["size"])   # same window, same crop size
                        self.assertEqual(layout["rows"][row]["cells"][column]["caption"].split("\n")[0],
                                         layout["rows"][row - 1]["cells"][column]["caption"].split("\n")[0])
            self.assertGreater(seen, 10)
            self.assertGreater(removed, 0)

    def test_layouts_stay_within_sheet_limits_for_large_views(self):
        # Views larger than a sheet cell allows are shown scaled rather than failing the sheet.
        with tempfile.TemporaryDirectory() as tmp:
            rs = self.load()
            refcheck.run(rs, tmp, passes=0)
            report = {"pass": 0, "failing": 0, "summary": {}, "findings": []}
            with mock.patch.object(type(rs), "size", new_callable=mock.PropertyMock, return_value=(5000, 3000)):
                layouts, _ = refcheck.breakdown_layouts(rs, report, Path(tmp) / "pass-0")
            for _, layout in layouts:
                self.assertLessEqual(layout["cell_height"], 2048)
                self.assertLessEqual(layout["max_cell_width"], 4096)

    def test_crop_window_has_margin_and_stays_inside_the_image(self):
        mask = np.zeros((304, 208), bool)
        mask[100:140, 50:70] = True            # 20 wide, 40 tall
        x, y, w, h = refcheck.crop_window(mask, (208, 304))
        self.assertTrue(x <= 50 - 0.2 * 20 and x + w >= 70 + 0.2 * 20)
        self.assertTrue(y <= 100 - 0.2 * 40 and y + h >= 140 + 0.2 * 40)
        edge = np.zeros((304, 208), bool)
        edge[0:30, 0:10] = True
        x, y, w, h = refcheck.crop_window(edge, (208, 304))
        self.assertTrue(x >= 0 and y >= 0 and x + w <= 208 and y + h <= 304)
        thin = np.zeros((304, 208), bool)
        thin[10:290, 100:102] = True           # long thin element
        w, h = refcheck.crop_window(thin, (208, 304))[2:]
        self.assertLessEqual(max(w, h) / min(w, h), refcheck.MAX_ASPECT + 0.05)

        source = Image.new("RGB", (100, 800), (0, 120, 220))
        zoomed, factor = refcheck.zoom_crop(source, (10, 10, 20, 40), source)
        self.assertEqual((zoomed.size, factor), ((752, 1024), 25.6))
        self.assertEqual(zoomed.getpixel((568, 8)), (255, 255, 255))
        self.assertEqual(zoomed.getpixel((569, 8)), (0, 120, 220))
        self.assertEqual(zoomed.getpixel((694, 8)), (0, 120, 220))
        self.assertEqual(zoomed.getpixel((695, 8)), (255, 255, 255))

    def test_sheet_coordinates_option_draws_letters(self):
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (40, 60), (200, 40, 40)).save(Path(tmp) / "a.png")
            layout = {"columns": ["x", "y"], "rows": [{"label": "r", "cells": ["a.png", {"image": "a.png", "border": "#00ff00"}]}],
                      "cell_height": 96, "coordinates": True, "show_size": False}
            plain = dict(layout, coordinates=False)
            a = sheet.build(layout, Path(tmp) / "c.png", tmp)
            b = sheet.build(plain, Path(tmp) / "p.png", tmp)
            meta = json.loads(Path(a["report"]).read_text())
            self.assertEqual([c["cell"] for c in meta["cells"]], ["A1", "B1"])
            self.assertGreater(a["size"][1], b["size"][1])  # a header line for the letters
            x0, y0, x1, y1 = meta["cells"][1]["box"]
            self.assertEqual(Image.open(a["png"]).convert("RGB").getpixel((x0 + 1, (y0 + y1) // 2)), (0, 255, 0))
            with self.assertRaises(ValueError):
                sheet.build(dict(layout, rows=[{"cells": [{"image": "a.png", "border": "red"}]}]), Path(tmp) / "x.png", tmp)


class Kind(Base):
    def test_options_validate(self):
        dircheck.validate({"input": "inv.json", "fix_passes": 2, "checks": ["rows", "hull"],
                           "tolerances": {"max_line_dev": 0.01}, "accept": ["tie:palette:front"],
                           "masks": "sam3", "mask_threshold": 0.5, "mask_min_threshold": 0.15})
        for bad in ({"input": "i.json", "fix_passes": 9}, {"input": "i.json", "checks": ["x"]},
                    {"input": "i.json", "tolerances": {"nope": 1}}, {"input": "i.json", "accept": ["tie"]},
                    {"input": "i.json", "removal": "x/{view}.png"}, {"input": "i.json", "masks": "unknown"},
                    {"input": "i.json", "mask_threshold": 0.0}, {"input": "i.json", "mask_min_threshold": 0.8}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dircheck.validate(bad)
        dircheck.check_path(self.inv)
        self.assertTrue(dircheck.is_inventory(self.inv))
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "invalid.json"
            invalid.write_text("[]")
            with self.assertRaisesRegex(ValueError, "invalid[.]json: expected an inventory object with elements"):
                refcheck.load_inventory(invalid)

    def test_mask_backend_option_separates_layers_without_weights(self):
        # Load the consistent procedural set with masks="sam3" using a weight-free predictor derived
        # from the ground-truth inventory masks, and prove that a known-bad merged skirt/tie predictor
        # triggers false failures that the separated masks avoid.
        truth = self.load()
        truth_by_view = {v.name: {e.name: e.masks[v.name] for e in truth.elements if v.name in e.masks} for v in truth.views}
        by_rgba = {tuple(v.rgba[150, 104].tolist()) + (int(v.fg.sum()), i): v.name for i, v in enumerate(truth.views)}
        del by_rgba
        view_Queue = [v.name for v in truth.views]

        def make_predictor(merge_all=False):
            calls = {"i": 0}
            def _pred(_pil, phrases):
                vname = view_Queue[calls["i"] % len(view_Queue)]
                calls["i"] += 1
                vm = truth_by_view[vname]
                union = np.logical_or.reduce(list(vm.values()))
                out = []
                for p in phrases:
                    key = p.replace(" ", "_")
                    m = union if merge_all else vm.get(key, vm.get(p))
                    out.append(([0.85], [m]) if m is not None else ([], []))
                return out
            return _pred

        with tempfile.TemporaryDirectory() as tmp:
            # Build a maskless inventory copy (views + element names only).
            doc = json.loads(self.inv.read_text())
            for v in doc["views"]:
                v["image"] = str((self.inv.parent / v["image"]).resolve())
            for e in doc["elements"]:
                e["canonical"] = e["id"]
                for vs in (e.get("views") or {}).values():
                    vs.pop("mask", None)
            plain = Path(tmp) / "plain.json"
            plain.write_text(json.dumps(doc))

            rs_good = refcheck.load_inventory(plain, masks="sam3", mask_out=Path(tmp) / "m_good",
                                              predictor=make_predictor(merge_all=False))
            self.assertEqual(rs_good.masks_backend, "sam3")
            self.assertEqual(rs_good.shared, [])
            findings_good, _ = refcheck.check_all(rs_good)
            self.assertEqual(refcheck.failing(findings_good), [])

            rs_merged = refcheck.load_inventory(plain, masks="sam3", mask_out=Path(tmp) / "m_bad",
                                                predictor=make_predictor(merge_all=True))
            self.assertGreater(len(rs_merged.shared), 0, "known-bad merged predictor must trigger shared-mask drops")

    def test_step_writes_report_and_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rs = self.load()
            knownbad.apply(rs, "ground", "side", 10)
            inv = knownbad.save(rs, Path(tmp) / "bad")
            dest = Path(tmp) / "out"
            dest.mkdir()
            out = dircheck.dircheck({"input": str(inv), "fix_passes": 2}, dest, lambda p: p, None)
            report = json.loads(out.read_text())
            self.assertTrue(report["ok"])
            self.assertEqual(report["passes"][0]["failing"] > 0, True)
            self.assertEqual(report["passes"][1]["actions"][0]["fix"], "reframe")
            self.assertTrue((dest / "refcheck/pass-1/views/side.png").is_file())
            accepted = dircheck.dircheck({"input": str(inv), "accept": [":framing:side"]}, dest, lambda p: p, None)
            with self.assertRaises(ValueError):
                dircheck.dircheck({"input": str(inv.parent / "views"), "fix_passes": 1}, dest, lambda p: p, None)
            self.assertTrue(json.loads(accepted.read_text())["passes"][0]["failing"] < report["passes"][0]["failing"])


if __name__ == "__main__":
    unittest.main()
