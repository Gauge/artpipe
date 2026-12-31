"""Review actions preserve the chosen matte outside the named places."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import cutout_opinion


class CutoutOpinionTests(unittest.TestCase):
    def test_line_anchors_shared_refit_without_finder_and_keeps_surroundings(self):
        from cutout_places import answers, find, line_mask, uses_models, validate_bounds
        from scipy import ndimage as ndi

        actions = [{"keep": True, "line": [[10, 13], [20, 13], [30, 14]], "width": 3},
                   {"drop": True, "line": [[19, 10], [19, 17]], "width": 1}]
        _, entries = answers(actions)
        validate_bounds(entries, (64, 64))
        self.assertEqual(uses_models({"engine": "alpha", "places": actions}), (False, True))
        with self.assertRaisesRegex(ValueError, "point lies outside"):
            validate_bounds(entries, (24, 64))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            answers([{**actions[0], "width": True}])
        source = np.full((64, 64, 3), 78, np.uint8)
        original = np.dstack((source, np.zeros(source.shape[:2], np.uint8)))
        keep, drop = (line_mask(entry, (64, 64)) for entry in entries)
        original[40:, :, 3] = 255
        guides = []

        def refit(rows, **kwargs):
            row, = rows
            with Image.open(row["trimap"]) as guide:
                alpha = np.asarray(guide).copy()
            guides.append(alpha.copy())
            alpha[alpha == 128] = 51
            Image.fromarray(alpha).save(row["out_mask"])

        with tempfile.TemporaryDirectory() as work, patch("part_split.split_many") as sam, \
                patch("layer_matte.vitmatte", side_effect=refit) as matte:
            named = find(source, entries, out_dir=work, device="cpu")
            out, _, _ = cutout_opinion.repair(original, source, None, [], {}, named=named, work_dir=work)
        sam.assert_not_called()
        self.assertEqual(2, matte.call_count)
        for guide, line, value in zip(guides, (keep, drop), (255, 0)):
            self.assertTrue((guide[line[:guide.shape[0], :guide.shape[1]]] == value).all())
        # The drop crosses the finished keep line.
        self.assertTrue((out[..., 3][keep & ~drop] == 255).all())
        self.assertFalse(out[..., 3][drop].any())
        self.assertTrue((out[..., 3] == 51).any())
        outside = ~ndi.binary_dilation(keep | drop, iterations=3)
        np.testing.assert_array_equal(out[outside], original[outside])

    def test_line_core_colour_unmixes_only_a_measured_source_mixture(self):
        from cutout import unmix_foreground

        source = np.full((25, 25, 3), (148, 180, 104), np.uint8)
        alpha = np.zeros(source.shape[:2], np.float32)
        alpha[12, 8:17] = 1
        source[12, 8:17] = (30, 24, 20)
        source[12, 12:15] = (89, 102, 62)
        core = np.zeros_like(alpha, bool)
        core[12, 12:14] = True
        expected = unmix_foreground(source, alpha)
        unspilled = unmix_foreground(source, alpha, mixed_core=core)
        np.testing.assert_array_equal(unspilled[~core], expected[~core])
        np.testing.assert_allclose(unspilled[12, 12:14], source[12, 8:10], atol=1)

    def test_thin_comparison_drop_uses_the_shared_matte(self):
        from pathlib import Path

        image = np.full((64, 64, 4), 255, np.uint8)
        evidence = np.zeros(image.shape[:2], bool)
        evidence[24:42, 30:32] = True
        offered = [{"id": "P1", "kind": cutout_opinion.COVERED, "mask": evidence}]
        with patch("layer_matte.vitmatte") as fit:
            def fit_trimap(rows, **kwargs):
                row, = rows
                matte = np.where(np.asarray(Image.open(row["trimap"])) > 0, 255, 0).astype(np.uint8)
                Image.fromarray(matte).save(Path(row["out_mask"]))

            fit.side_effect = fit_trimap
            out, _, applied = cutout_opinion.repair(image, image[..., :3], None, offered, {"P1": "drop"})
        fit.assert_called_once()
        self.assertEqual({"drop": ["P1"]}, applied)
        self.assertFalse(out[..., 3][evidence].any())

    def test_last_number_wins_and_all_only_answers_unmentioned_places(self):
        from cutout_places import answers, ordering, uses_models

        image = np.full((32, 32, 4), 255, np.uint8)
        left = np.zeros(image.shape[:2], bool)
        left[8:16, 6:12] = True
        right = np.roll(left, 12, axis=1)
        offered = [{"id": oid, "kind": "opening", "mask": m} for oid, m in (("P1", left), ("P2", right))]
        for payload in ([{"P1": "drop"}, {"1": "keep"}, {"ALL": "drop"}],
                        {"all": "drop", "P1": "keep"}, {"P1": "keep", "all": "drop"}):
            with self.subTest(payload=payload):
                numbered, _ = answers(payload)
                edits = []
                out, _, applied = cutout_opinion.repair(
                    image, image[..., :3], None, offered, numbered,
                    refit=False, order=ordering(payload), edit_report=edits)
                self.assertEqual({"drop": ["P2"], "keep": ["P1"]}, applied)
                self.assertEqual({"P1": 0, "P2": 48}, {o["id"]: o["changed_pixels"] for o in edits})
                self.assertEqual(2, len(edits))
                self.assertTrue(out[..., 3][left].all())
                self.assertFalse(out[..., 3][right].any())
        self.assertEqual((False, False), uses_models({"engine": "alpha", "places": [{"P1": "drop"}, {"1": "keep"}]}))
        self.assertEqual((False, False), uses_models({"engine": "flat", "places": {"P1": "drop"}}))
        self.assertEqual((False, True), uses_models({"engine": "flat", "rim_walk": True}))      # its first page solves the edge again
        self.assertEqual((False, False), uses_models({"engine": "flat", "rim_walk": True, "device": "cpu"}))    # and only on a card
        from capabilities.cutout import plan
        for step in ({"engine": "birefnet"}, {"engine": "flat"}, {"engine": "birefnet", "device": "cpu"}):
            self.assertLessEqual({"numpy", "scipy", "cv2"}, set(plan.needs({"kind": "cutout", "input": "a.png", "rim_walk": True, **step})["packages"]))
        edits = []
        cutout_opinion.repair(image, image[..., :3], None, offered[:1],
                              {"ALL": "drop", "P1": "keep"}, refit=False, edit_report=edits)
        self.assertEqual(["P1"], [o["id"] for o in edits])

    def test_zero_pixel_answers_report_why_once(self):
        import json
        from cutout import warnings

        image = np.zeros((32, 32, 4), np.uint8)
        mask = np.ones(image.shape[:2], bool)
        offered = [{"id": "P1", "kind": "opening", "mask": mask}]
        miss = {"id": "N1", "drop": "branch", "found": False, "reason": "SAM 3 found no outline for this place"}
        edits = []
        with patch("layer_matte.vitmatte") as fit:
            cutout_opinion.repair(image, image[..., :3], None, offered, {"P1": "drop"},
                                  named=[(miss, None)], edit_report=edits)
        fit.assert_not_called()
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "cutout.json").write_text(json.dumps({"place_changes": edits, "named_places": [miss]}))
            self.assertEqual([
                "P1 drop changed 0 pixels because nothing of the place was left in the cutout.",
                "N1 drop changed 0 pixels because SAM 3 found no outline for this place.",
            ], warnings(root))

    def test_saved_model_list_excludes_explicit_keeps_and_detached_drops(self):
        import json
        from cutout_places import uses_models

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "cutout.png"
            Image.new("RGBA", (32, 32)).save(path)
            Image.new("L", (32, 32), 1).save(root / "offers-masks.png")
            (root / "cutout.json").write_text(json.dumps({"offers": [
                {"id": "P1", "kind": "opening"}, {"id": "P2", "kind": "detached piece"},
            ]}))
            step = {"engine": "alpha", "input": str(path), "places": {"P1": "keep", "ALL": "drop"}}
            self.assertEqual((False, False), uses_models(step))
            step["places"] = {"P2": "keep", "ALL": "drop"}
            self.assertEqual((False, True), uses_models(step))

    def test_grouped_numbered_answers_match_the_dictionary_form(self):
        from cutout_places import answers, ordering

        numbered = {"P8": "drop", "P11": "drop"}
        for payload in (numbered, [numbered]):
            self.assertEqual((numbered, []), answers(payload))
            self.assertEqual(list(numbered.items()), ordering(payload))

    def test_strands_box_changes_only_fractional_rgb_and_preview_keeps_publish(self):
        from types import SimpleNamespace
        from capabilities.cutout import plan, run

        original = np.full((80, 96, 3), 96, np.uint8)
        original[:8, :] = (32, 64, 110)
        matte = np.full(original.shape[:2], 100, np.uint8)
        matte[20:60, 30:65] = 255
        primary = np.dstack((original, matte))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            Image.fromarray(original).save(root / "source.png")
            Image.fromarray(primary).save(root / "primary.png")
            dest = root / "out"
            dest.mkdir()
            step = {"engine": "alpha", "input": "primary.png", "opinion_source": "source.png",
                    "places": [{"despill": "strands", "box": [15, 15, 50, 45]}], "device": "cpu"}
            plan.validate(step)
            mock_estimate = lambda rgb, a: np.full(rgb.shape, .75, np.float32)
            with patch("cutout.matting_library", return_value=SimpleNamespace(estimate_foreground_ml=mock_estimate)), \
                    patch("part_split.split_many") as sam, patch("layer_matte.vitmatte") as fit:
                output = run.run(step, dest, root.joinpath, None)
            sam.assert_not_called()
            fit.assert_not_called()
            self.assertTrue((dest / "despill-preview.png").is_file())
            result = np.asarray(Image.open(output))
            np.testing.assert_array_equal(result[..., 3], matte)
            self.assertEqual(191, result[16, 16, 0])
            self.assertEqual(96, result[22, 35, 0])
            self.assertEqual(primary[2, 2, 0], result[2, 2, 0])

    def test_overlapping_global_and_boxed_strands_reports_actual_changes(self):
        from types import SimpleNamespace

        source = np.full((128, 128, 3), 80, np.uint8)
        alpha = np.full((128, 128), 128, np.uint8)
        original = np.dstack((source, alpha))
        mask = np.zeros_like(alpha, dtype=bool)
        mask[32:40, 40:64] = True
        named = [({"despill": "strands", "box": [40, 32, 64, 40]}, mask)]
        changes, summary = [], {}
        lib = SimpleNamespace(estimate_foreground_ml=lambda rgb, a: np.full_like(rgb, .7))
        with patch("cutout.matting_library", return_value=lib):
            out, _, _ = cutout_opinion.repair(original, source, None, [], {}, named=named,
                                               despill="strands", edit_report=changes, colour_report=summary)
        np.testing.assert_array_equal(out[..., 3], original[..., 3])
        self.assertEqual(changes[0]["changed_pixels"], 192)
        self.assertEqual(summary["despill_changed_pixels"], 128 * 128 - 192)

    def test_hard_alpha_excludes_strands_in_whole_cutout_and_places(self):
        from capabilities.cutout import plan

        for opts in ({"despill": "strands"}, {"places": [{"despill": "strands", "box": [2, 2, 12, 12]}]}):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "requires a soft matte"):
                plan.validate({"engine": "alpha", "hard_alpha": True, **opts})

    def test_cells_cannot_expand_past_transparent_input_or_original(self):
        shape = (96, 96)
        grid = {"style_mode": "pixel_art", "grid_size": 4, "grid_offset": [0, 0]}
        before = np.full((*shape, 4), 255, np.uint8)
        before[:2, :, 3] = 0
        source = before.copy()
        source[-2:, :, 3] = 0
        with patch("layer_fill_flat_pixel.detect_fill_style", return_value=grid):
            after, _, _ = cutout_opinion.repair(before, source[..., :3], None, [], {}, hard=True,
                                                despill="cells", colour_source=source, alpha_ceiling=source[..., 3])
        self.assertTrue((after[..., 3] <= before[..., 3]).all())
        self.assertTrue((after[..., 3] <= source[..., 3]).all())

    def test_named_strands_needs_sam_and_selects_pinned_cpu_library(self):
        from capabilities.cutout import plan
        from cutout_places import uses_models

        step = {"engine": "alpha", "places": [{"despill": "strands", "element": "loose hair"}]}
        plan.validate(step)
        self.assertEqual((True, False), uses_models(step))
        rows = {row["group"]: row for row in plan.weights(step, [])}
        self.assertEqual("MIT", rows["pymatting"]["license"])
        self.assertIn("1.1.16", rows["pymatting"]["path"])

    def test_review_leaves_default_metadata_untouched_and_respects_despill_false(self):
        from capabilities.cutout import run
        from cutout_colour import preview

        rgba = np.full((64, 64, 4), 120, np.uint8)
        with tempfile.TemporaryDirectory() as work:
            dest = Path(work)
            source = dest / "source.png"
            primary = dest / "pass-01.png"
            meta = dest / "cutout.json"
            Image.fromarray(rgba[..., :3]).save(source)
            Image.fromarray(rgba).save(primary)
            meta.write_text('{"statistics": 12}\n')
            with patch.object(run, "_run", return_value=primary):
                run.run({"input": str(source)}, dest, Path, None)
                with patch("cutout_colour.preview", wraps=preview) as check:
                    run.run({"input": str(source), "despill": False}, dest, Path, None)
                check.assert_not_called()
            self.assertFalse((dest / "despill-preview.png").exists())
            self.assertEqual(meta.read_text(), '{"statistics": 12}\n')

    def test_literal_boxes_use_the_source_matte_only_inside_the_box(self):
        from capabilities.cutout import plan, run
        from cutout_places import uses_models

        source = np.full((80, 80, 3), 137, np.uint8)
        primary = np.zeros((80, 80, 4), np.uint8)
        primary[4:35, 4:35] = (137, 137, 137, 255)
        alternate = np.dstack((source, np.full((80, 80), 90, np.uint8)))
        boxes = [{"drop": True, "box": [9, 9, 29, 29], "box_mode": "box"},
                 {"keep": "tab", "box": [43, 10, 64, 30], "box_mode": "box"},
                 {"other": "reflection", "box": [43, 43, 63, 63], "box_mode": "box"}]
        step = {"engine": "alpha", "input": "primary.png", "opinion_source": "source.png",
                "second_opinion": "alternate.png", "places": boxes, "device": "cpu"}
        plan.validate(step)
        self.assertEqual((False, True), uses_models(step))
        self.assertEqual((False, False), uses_models({**step, "places": boxes[2:]}))

        def fit_trimap(rows, **kwargs):
            row, = rows
            band = np.asarray(Image.open(row["trimap"]))
            Image.fromarray(np.where(band == 128, 112, band).astype(np.uint8)).save(row["out_mask"])

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            dest = root / "result"
            dest.mkdir()
            for name, array in (("source", source), ("primary", primary), ("alternate", alternate)):
                Image.fromarray(array).save(root / f"{name}.png")
            with patch("part_split.split_many") as sam, patch("layer_matte.vitmatte", side_effect=fit_trimap) as fit:
                output = run.run(step, dest, root.joinpath, None)
            sam.assert_not_called()
            self.assertEqual(2, fit.call_count)
            result = np.asarray(Image.open(output))
        self.assertEqual((0, 255, 90), tuple(result[y, x, 3] for y, x in ((19, 19), (20, 54), (52, 52))))
        self.assertEqual(112, result[19, 9, 3])
        inside = np.zeros(primary.shape[:2], bool)
        for entry in boxes:
            x0, y0, x1, y1 = entry["box"]
            inside[y0:y1, x0:x1] = True
        np.testing.assert_array_equal(result[~inside], primary[~inside])

    def test_planning_rejects_points_outside_their_box_and_ignored_haze(self):
        from capabilities.cutout import plan
        from cutout_places import validate_bounds

        with self.assertRaisesRegex(ValueError, "outside its box"):
            validate_bounds([{"drop": "grass", "box": [0, 0, 20, 20], "points": [[24, 12]]}], (32, 32))
        with self.assertRaisesRegex(ValueError, "haze settings"):
            plan.validate({"engine": "alpha", "places": {"P1": "keep"}, "clean_haze": False})

    def test_explicit_source_does_not_inherit_a_stale_alternate(self):
        from capabilities.cutout import run

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            prior, dest = root / "prior", root / "out"
            prior.mkdir()
            dest.mkdir()
            Image.new("RGBA", (32, 32), (15, 40, 90, 255)).save(prior / "cutout.png")
            Image.new("L", (32, 32), 255).save(prior / "places-other.png")
            Image.new("RGB", (32, 32), (60, 35, 30)).save(root / "new.png")
            with self.assertRaisesRegex(ValueError, "needs second_opinion"):
                run.run({"engine": "alpha", "input": "prior/cutout.png", "opinion_source": "new.png",
                         "places": [{"other": True, "box": [2, 2, 14, 14]}]}, dest, root.joinpath, None)

    def test_agreed_pocket_is_still_offered_and_difference_includes_the_soft_pixels(self):
        main = np.full((40, 40), 255, dtype=np.uint8)
        other = main.copy()
        pocket = np.zeros(main.shape, bool)
        pocket[26:33, 26:33] = True
        rule = {"mask": pocket, "kind": "opening"}
        agreed, = cutout_opinion.offers(main, other, [rule])
        self.assertEqual(agreed["kind"], "opening")
        other[10:13, 10:13] = 0
        other[13, 10:13] = 224
        found, kept = cutout_opinion.offers(main, other, [rule])
        self.assertEqual(kept["kind"], "opening")
        self.assertEqual(found["kind"], "model difference")
        self.assertEqual(found["pixels"], 12)

    def test_drop_passes_a_shared_trimap_and_other_takes_exact_alpha(self):
        rgba = np.full((60, 60, 4), 255, dtype=np.uint8)
        drop = np.zeros((60, 60), bool)
        drop[22:27, 20:25] = True
        other = np.zeros_like(drop)
        other[27:29, 25:30] = True
        alternate = rgba[..., 3].copy()
        alternate[other] = 73
        alternate[drop] = 0
        alternate[24, 19] = 100
        offered = [
            {"kind": "opening", "id": "P1", "mask": drop},
            {"kind": "model difference", "id": "P2", "mask": other},
        ]

        def matte(items, device):
            self.assertEqual(device, "cpu")
            item, = items
            with Image.open(item["trimap"]) as im:
                guide = np.asarray(im)
                self.assertEqual(int(guide[24, 22]), 0)
                self.assertEqual(int(guide[24, 19]), 128)
                self.assertEqual(int(guide[24, 16]), 255)
                Image.fromarray(np.where(guide == 128, 90, guide).astype(np.uint8)).save(item["out_mask"])

        with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=matte) as model:
            repaired, remaining, applied = cutout_opinion.repair(
                rgba, rgba[..., :3], alternate, offered, {"P1": "drop", "P2": "other"},
                work_dir=Path(work), device="cpu")
        model.assert_called_once()
        self.assertFalse(remaining)
        self.assertEqual(applied, {"drop": ["P1"], "other": ["P2"]})
        self.assertTrue((repaired[drop, 3] == 0).all())
        self.assertTrue((repaired[other, 3] == 73).all())
        self.assertEqual(int(repaired[24, 19, 3]), 90)
        np.testing.assert_array_equal(repaired[5], rgba[5])

    def test_named_search_uses_one_crop_batch_and_reports_misses(self):
        import cutout_places

        source = np.zeros((90, 100, 3), dtype=np.uint8)
        numbered, named = cutout_places.answers({"P1": "keep", "named": [
            {"drop": "grass", "box": [20, 20, 40, 40], "points": [[28, 29]]},
            {"keep": True, "points": [[55, 42]]},
        ]})
        self.assertEqual(numbered, {"P1": "keep"})

        def search(batch, **kwargs):
            self.assertEqual(len(batch), 2)
            self.assertEqual(batch[0]["parts"]["place"]["phrases"], ["grass"])
            self.assertEqual(batch[1]["parts"]["place"]["phrases"], [])
            with Image.open(batch[0]["image"]) as im:
                self.assertEqual(max(im.size), 1008)
                folder = Path(batch[0]["out"])
                folder.mkdir()
                found = np.zeros((im.height, im.width), dtype=np.uint8)
                found[400:600, 400:600] = 255
                Image.fromarray(found).save(folder / "mask.png")
            return [{"parts": [{"name": "place", "found": True, "mask": "mask.png"}]}, {"parts": []}]

        with tempfile.TemporaryDirectory() as work, patch("segment.segment_batch", side_effect=search) as model:
            (kept, mask), (missed, none) = cutout_places.find(source, named, out_dir=work, device="cpu")
        model.assert_called_once()
        self.assertTrue(kept["found"])
        self.assertTrue(mask[30, 30])
        self.assertFalse(missed["found"])
        self.assertIsNone(none)
        self.assertEqual(missed["changed_pixels"], 0)

    def test_named_keep_and_drop_are_fitted_one_after_the_other(self):
        source = np.full((76, 76, 3), 211, dtype=np.uint8)
        rgba = np.dstack((source, np.full(source.shape[:2], 255, dtype=np.uint8)))
        rgba[46:60, 38:51] = 0
        drop = np.zeros(source.shape[:2], bool)
        drop[14:22, 15:25] = True
        keep = np.zeros_like(drop)
        keep[46:60, 38:51] = True
        named = [({"drop": "ground"}, drop), ({"keep": "strap"}, keep)]

        def matte(items, device):
            item, = items
            guide = np.asarray(Image.open(item["trimap"]))
            Image.fromarray(np.where(guide == 128, 180, guide).astype(np.uint8)).save(item["out_mask"])

        with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=matte) as model:
            out, _, _ = cutout_opinion.repair(rgba, source, None, [], {}, work_dir=work, named=named)
        self.assertEqual(2, model.call_count)
        self.assertEqual(out[18, 18, 3], 0)
        np.testing.assert_array_equal(out[50, 43], (211, 211, 211, 255))
        np.testing.assert_array_equal(out[3], rgba[3])
        self.assertGreater(named[0][0]["changed_pixels"], 0)
        self.assertGreater(named[1][0]["changed_pixels"], 0)

    def test_saved_cutout_box_takes_alpha_and_original_paint(self):
        import json
        from capabilities.cutout import plan, run

        source = np.full((40, 40, 3), 137, np.uint8)
        base = np.zeros((40, 40, 4), np.uint8)
        base[4:25, 4:25, :3] = source[4:25, 4:25]
        base[4:25, 4:25, 3] = 255
        base[34, 34, 3] = 255
        alt = base.copy()
        alt[..., :3] = (255, 0, 255)
        alt[9:16, 25:30, 3] = 255
        alt[9:16, 30, 3] = 113
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, array in (("base", base), ("source", source), ("alternate", alt)):
                Image.fromarray(array).save(root / (name + ".png"))
            review = root / "review"
            repair = root / "repair"
            second_pass = root / "second"
            for folder in (review, repair, second_pass):
                folder.mkdir()
            options = {"kind": "cutout", "engine": "alpha", "input": "base.png",
                       "second_opinion": "alternate.png", "opinion_source": "source.png"}
            self.assertEqual("cpu", plan.needs(options)["group"])
            self.assertEqual("second_opinion", next(plan.inputs(options))[1])
            run.run(options, review, root.joinpath, None)
            offers = json.loads((review / "cutout.json").read_text())["offers"]
            self.assertEqual("detached piece", offers[0]["kind"])
            with patch("layer_matte.vitmatte") as matte, patch("segment.segment_batch") as segment:
                out = run.run({"engine": "alpha", "input": "review/cutout.png", "places": {
                    "P1": "drop", "named": [{"other": True, "box": [24, 8, 31, 16]}],
                }}, repair, root.joinpath, None)
                matte.assert_not_called()
                segment.assert_not_called()
            rgba = np.asarray(Image.open(out))
            np.testing.assert_array_equal(rgba[10, 27], (137, 137, 137, 255))
            self.assertEqual(int(rgba[10, 30, 3]), 113)
            self.assertEqual(int(rgba[34, 34, 3]), 0)
            saved = run.run({"engine": "alpha", "input": "repair/cutout.png",
                             "places": [{"other": True, "box": [24, 14, 31, 16]}]},
                            second_pass, root.joinpath, None)
            np.testing.assert_array_equal(np.asarray(Image.open(saved)), rgba)

    def test_interleaved_answers_obey_later_claim_and_hard_grid_thirds(self):
        import cutout_places

        for size in (3, 5):
            with self.subTest(size=size):
                src = np.full((30, 30, 3), 128, np.uint8)
                rgba = np.dstack((src, np.full(src.shape[:2], 255, np.uint8)))
                touched = np.zeros(src.shape[:2], bool)
                touched[0, :size] = True
                style = {"grid_size": size, "grid_offset": [0, 0]}
                offer = {"mask": touched, "kind": "opening", "id": "P1"}
                with patch("layer_fill_flat_pixel.detect_fill_style", return_value=style):
                    out, _, _ = cutout_opinion.repair(rgba, src, None, [offer], {"P1": "drop"}, hard=True)
                    self.assertTrue(np.all(out[:size, :size, 3] == (0 if size == 3 else 255)))
                    raw = [{"P1":"keep"}, {"drop":"tip", "points":[[1,1]]}]
                    answer, named = cutout_places.answers(raw)
                    changes = []
                    out, _, _ = cutout_opinion.repair(
                        rgba,src,None,[offer],answer,hard=True,named=[(named[0],touched)],
                        order=cutout_places.ordering(raw),edit_report=changes)
                    self.assertFalse(out[:size, :size].any())
                    self.assertEqual([0,size*size],[x["changed_pixels"] for x in changes])
                    out, _, _ = cutout_opinion.repair(
                        rgba,src,None,[offer],answer,hard=True,named=[(named[0],touched)],
                        order=cutout_places.ordering(list(reversed(raw))))
                    # Point selects a 5px cell that the short numbered strip does not cover by a third.
                    self.assertTrue(np.all(out[:size,:size,3] == (255 if size == 3 else 0)))

    def test_tight_caller_box_clips_a_larger_sam_hit(self):
        import cutout_places

        source = np.zeros((96, 96, 3), np.uint8)

        def search(batch, **kwargs):
            item, = batch
            out = Path(item["out"])
            out.mkdir()
            with Image.open(item["image"]) as im:
                Image.new("L", im.size, 255).save(out / "all.png")
            return [{"parts": [{"name": "place", "found": True, "mask": "all.png", "confidence": .91}]}]

        with tempfile.TemporaryDirectory() as work, patch("segment.segment_batch", side_effect=search):
            (info, mask), = cutout_places.find(source, [{"drop": "stone", "box": [40,40,60,60]}],
                                               out_dir=work, device="cpu")
        self.assertEqual(info["outline"], [40,40,60,60])
        self.assertEqual(int(mask.sum()), 400)

    def test_each_answer_counts_what_it_changed_itself(self):
        import cutout_places

        rgb = np.full((30, 30, 3), 128, np.uint8)
        rgba = np.dstack((rgb, np.full(rgb.shape[:2], 255, np.uint8)))
        mask = np.zeros(rgb.shape[:2], bool)
        mask[10:20, 10:20] = True
        offer = {"id":"P1", "kind":"opening", "mask":mask}
        wording = [{"P1":"keep"}, {"drop":"stone"}]
        answers, named = cutout_places.answers(wording)
        def fill(items, **kwargs):
            item, = items
            guide = np.asarray(Image.open(item["trimap"]))
            Image.fromarray(np.where(guide == 128, soft, guide).astype(np.uint8)).save(item["out_mask"])

        soft = 90
        with patch("layer_matte.vitmatte", side_effect=fill):
            changes = []
            dropped, _, _ = cutout_opinion.repair(
                rgba, rgb, None, [offer], answers, named=[(named[0],mask)],
                order=cutout_places.ordering(wording), edit_report=changes)
            self.assertEqual(int(dropped[15,15,3]), 0)
            self.assertEqual(changes[0]["changed_pixels"], 0)
            changes, soft = [], 255          # now the matte sees the thing on the edge
            kept, _, _ = cutout_opinion.repair(
                rgba, rgb, None, [offer], answers, named=[(named[0],mask)],
                order=cutout_places.ordering(list(reversed(wording))), edit_report=changes)
            np.testing.assert_array_equal(kept, rgba)
            self.assertEqual([True, True], [change["changed_pixels"] >= 64 for change in changes])

    def test_drop_line_in_empty_space_does_not_load_matte(self):
        from cutout_places import line_mask

        image = np.zeros((40, 40, 4), np.uint8)
        image[20:30, 12:32] = (60, 100, 175, 255)
        line = {"drop": True, "line": [[13, 18], [27, 18]], "width": 1}
        edits = []
        with patch("layer_matte.vitmatte") as fit:
            out, _, _ = cutout_opinion.repair(image, image[..., :3], None, [], {},
                named=[(line, line_mask(line, (40, 40)))], edit_report=edits)
        fit.assert_not_called()
        np.testing.assert_array_equal(out, image)
        self.assertEqual(edits[0]["reason"], "the line meets no cutout paint")

    def test_even_line_caps_share_the_stroke_width(self):
        from cutout_places import line_mask

        for width in (2, 4, 6):
            horizontal = line_mask({"line": [[8, 12], [24, 12]], "width": width}, (36, 36))
            vertical = line_mask({"line": [[12, 8], [12, 24]], "width": width}, (36, 36))
            self.assertEqual(int(horizontal.any(1).sum()), width)
            self.assertEqual(int(vertical.any(0).sum()), width)
            np.testing.assert_array_equal(horizontal.T, vertical)

    def test_cells_after_places_matches_two_steps(self):
        from capabilities.cutout import plan, run

        source = np.full((60, 70, 3), (32, 151, 35), np.uint8)
        source[13:46, 19:51] = (171, 80, 30)
        alpha = np.zeros((60, 70), np.uint8)
        alpha[13:47, 18:52] = 255
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for folder in ("combined", "placed", "cells"):
                (root / folder).mkdir()
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(np.dstack((source, alpha))).save(root / "input.png")
            step = {"engine": "alpha", "input": "input.png", "opinion_source": "source.png",
                    "hard_alpha": True, "places": [{"drop": True, "line": [[18, 16], [18, 30]], "width": 1}]}
            both = dict(step, despill="cells")
            plan.validate(both)
            primary = run.run(both, root / "combined", root.joinpath, None)
            placed = run.run(step, root / "placed", root.joinpath, None)
            finish = run.run({**both, "input": str(placed), "places": None}, root / "cells", root.joinpath, None)
            self.assertEqual(primary.read_bytes(), finish.read_bytes())

    def test_drop_line_cannot_add_paint_or_cut_solid_neighbour(self):
        from cutout_places import line_mask

        image = np.zeros((40, 40, 4), np.uint8)
        image[20:30, 12:32] = (60, 100, 175, 255)
        image[18, 10:23] = (90, 170, 20, 50)
        line = {"drop": True, "line": [[13, 18], [27, 18]], "width": 1}
        mask = line_mask(line, (40, 40))

        def confused_refit(rows, **kwargs):
            row, = rows
            with Image.open(row["trimap"]) as guide:
                alpha = np.where(np.asarray(guide) == 128, 130, 0).astype(np.uint8)
                Image.fromarray(alpha).save(row["out_mask"])

        with patch("layer_matte.vitmatte", side_effect=confused_refit):
            out, _, _ = cutout_opinion.repair(image, image[..., :3], None, [], {}, named=[(line, mask)])
        self.assertTrue((out[..., 3] <= image[..., 3]).all())
        np.testing.assert_array_equal(out[20:30, 12:32], image[20:30, 12:32])
        self.assertFalse(out[mask][..., 3].any())

    def test_missed_named_drop_suggests_a_line_inside_the_box(self):
        import json
        from cutout import warnings

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            row = {"id": "N1", "drop": "straw", "box": [31, 93, 73, 105], "found": False}
            (root / "cutout.json").write_text(json.dumps({
                "place_changes": [{"id": "N1", "action": "drop", "changed_pixels": 0,
                                   "reason": "SAM 3 found no outline for this place"}],
                "named_places": [row],
            }))
            self.assertIn('"line": [[41, 99], [62, 99]]', warnings(root)[1])

    def test_closed_area_sets_its_core_and_refits_opaque_border_without_sam(self):
        from cutout_places import answers, find, uses_models, validate_bounds

        source = np.full((60, 70, 3), 90, np.uint8)
        primary = np.dstack((source, np.full((60, 70), 255, np.uint8)))
        primary[30:, :, :] = 0
        places = [{"drop": True, "area": [[8, 7], [23, 7], [23, 23], [8, 23]]},
                  {"keep": True, "area": [[42, 38], [60, 38], [60, 53], [42, 53]]}]
        _, entries = answers(places)
        self.assertEqual(uses_models({"engine": "alpha", "places": places}), (False, True))
        self.assertEqual(uses_models({"engine": "alpha", "hard_alpha": True, "places": places}), (False, False))
        with self.assertRaisesRegex(ValueError, "enclosing"):
            answers([{"drop": True, "area": [[10, 10], [11, 11], [12, 12]]}])
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_bounds(entries, (50, 60))

        guides = []

        def fit(rows, **kwargs):
            row, = rows
            with Image.open(row["trimap"]) as im:
                guide = np.asarray(im)
            guides.append(guide)
            result = np.where(guide == 128, 113, guide).astype(np.uint8)
            Image.fromarray(result).save(row["out_mask"])

        with tempfile.TemporaryDirectory() as work, patch("part_split.split_many") as sam, \
                patch("layer_matte.vitmatte", side_effect=fit) as matte:
            named = find(source, entries, out_dir=work, device="cpu")
            out, _, _ = cutout_opinion.repair(primary, source, None, [], {}, named=named, work_dir=work)
        sam.assert_not_called()
        self.assertEqual(2, matte.call_count)
        self.assertEqual((0, 128), tuple(guides[0][14, [12, 7]]))
        self.assertEqual((128, 255), tuple(guides[1][44, [41, 50]]))
        self.assertEqual((0, 113, 113, 255), tuple(out[y, x, 3] for y, x in
                         ((14, 12), (14, 7), (44, 41), (44, 50))))
        np.testing.assert_array_equal(out[:, 30:36], primary[:, 30:36])

    def _area_probe(self, alpha, *places):
        from cutout_places import find

        source = np.full((*alpha.shape, 3), 90, np.uint8)
        image = np.dstack((source, alpha))
        image[alpha == 0] = 0
        guides, changes = [], []

        def fit(rows, **kwargs):
            row, = rows
            with Image.open(row["trimap"]) as im:
                guide = np.array(im)
            guides.append(guide)
            Image.fromarray(np.where(guide == 128, 111, guide).astype(np.uint8)).save(row["out_mask"])

        with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=fit):
            named = find(source, places, out_dir=work, device="cpu")
            out, _, _ = cutout_opinion.repair(image, source, None, [], {}, named=named,
                                              work_dir=work, edit_report=changes)
        return out, guides, changes

    def test_cells_and_numbered_places_on_flat_source_with_alpha(self):
        from cutout import finalize_rgba

        source = np.full((64, 64, 4), (90, 120, 70, 255), np.uint8)
        source[0, :, 3] = 110
        alpha = np.ones(source.shape[:2], np.float32)
        area = np.zeros(source.shape[:2], bool)
        area[20:32, 20:32] = True
        offer = {"id": "P1", "kind": "opening", "box": [20, 20, 32, 32], "mask": area}
        out = finalize_rgba(source, alpha, engine="flat", despill="cells",
                            hard_alpha=True, offers=[offer], places={"P1": "drop"})
        self.assertEqual(out.shape, source.shape)
        self.assertFalse(out[area].any())
        self.assertFalse(out[0].any())

    def test_keep_area_is_idempotent_in_opaque_paint_and_never_lowers_alpha(self):
        keep = {"keep": True, "area": [[13, 12], [31, 12], [31, 35], [13, 35]]}
        alpha = np.full((64, 64), 255, np.uint8)
        out, guides, changes = self._area_probe(alpha, keep)
        self.assertFalse(guides)
        self.assertEqual(changes[0]["changed_pixels"], 0)
        np.testing.assert_array_equal(out[..., 3], alpha)

        alpha[:, 22:] = 0
        out, guides, _ = self._area_probe(alpha, keep)
        self.assertEqual(len(guides), 1)
        self.assertTrue((out[..., 3] >= alpha).all())
        self.assertEqual(out[20, 27, 3], 255)

    def test_later_drop_area_clears_earlier_keep_on_empty_ground(self):
        alpha = np.zeros((64, 64), np.uint8)
        keep = {"keep": True, "area": [[8, 10], [31, 10], [31, 30], [8, 30]]}
        drop = {"drop": True, "area": [[27, 10], [43, 10], [43, 30], [27, 30]]}
        out, guides, changes = self._area_probe(alpha, keep, drop)
        self.assertEqual(len(guides), 2)
        self.assertTrue(out[19, 22, 3])
        self.assertFalse(out[13:28, 30:41, 3].any())
        self.assertGreater(changes[1]["changed_pixels"], 100)       # what the keep had brought there

    def test_symmetric_and_asymmetric_crossing_areas_are_rejected(self):
        from cutout_places import answers

        for endpoint in (30, 26):
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, "crossing sides"):
                answers([{"drop": True, "area": [[10, 10], [30, 30], [30, 10], [10, endpoint]]}])

    def test_wide_area_keeps_a_certain_core_in_its_two_pixel_neck(self):
        alpha = np.full((64, 64), 255, np.uint8)
        drop = {"drop": True, "area": [[5, 12], [21, 12], [21, 19], [42, 19],
                                      [42, 20], [21, 20], [21, 27], [5, 27]]}
        out, guides, _ = self._area_probe(alpha, drop)
        self.assertEqual(guides[0][19, 32], 0)
        self.assertFalse(out[19:21, 30:36, 3].any())
        self.assertEqual(guides[0][12, 10], 128)

    def test_drop_area_does_not_clamp_rim_of_keep_across_two_pixel_gap(self):
        alpha = np.zeros((64, 64), np.uint8)
        alpha[10:30, 8:24] = 255
        drop = {"drop": True, "area": [[8, 10], [23, 10], [23, 29], [8, 29]]}
        keep = {"keep": True, "area": [[26, 10], [43, 10], [43, 29], [26, 29]]}
        for order in ((drop, keep), (keep, drop)):
            with self.subTest(order=order):
                out, _, _ = self._area_probe(alpha, *order)
                self.assertEqual(tuple(out[20, [18, 25, 32], 3]), (0, 111, 255))


    def test_isolated_cutout_worker_can_parse_cli_before_local_imports(self):
        import subprocess
        import sys
        import cutout

        result = subprocess.run([sys.executable, "-I", cutout.__file__, "--help"],
                                capture_output=True, text=True, check=True)
        self.assertIn("--worker-job", result.stdout)


class ReviewQuestions(unittest.TestCase):
    def test_other_box_reports_its_new_edge_and_keeps_all_pixels_as_answered(self):
        from cutout_opinion import repair

        image = np.zeros((30, 42, 4), np.uint8)
        source = np.full((30, 42, 3), 180, np.uint8)
        alternate = np.zeros(image.shape[:2], np.uint8)
        alternate[12:19, 6:36] = 255
        region = np.zeros_like(alternate, bool)
        region[7:25, 2:24] = True
        entry = {"other": True, "box": [2, 7, 24, 25]}
        seen = {}
        out, _, _ = repair(image, source, alternate, [], {}, refit=False,
                            named=[(entry, region)], answer_look=seen)
        np.testing.assert_array_equal(out[..., 3], np.where(region, alternate, 0))
        self.assertEqual(seen["rows"], [{"id": "N1", "action": "other", "box": [6, 12, 24, 19]}])
        self.assertEqual(seen["questions"][0]["box"], [23, 12, 24, 19])
        self.assertIn("absent in the input mattes", seen["questions"][0]["reason"])

    def test_the_answer_sheet_shows_only_the_moved_pixels_in_their_source_colour(self):
        import tempfile
        from cutout import _record_offers
        from cutout_opinion import repair

        source = np.full((60, 80, 3), 90, np.uint8)
        source[20:23, 10:50] = 250, 0, 250
        source[40:44, 60:70] = 10, 200, 30
        image = np.dstack((source, np.full(source.shape[:2], 255, np.uint8)))
        image[36:48, 56:74] = 0
        gone, back = np.zeros((2, 60, 80), bool)
        gone[20:23, 10:50] = True
        back[40:44, 60:70] = True
        seen = {}
        out, _, _ = repair(image, source, None, [], {}, refit=False, answer_look=seen, despill=False,
                           named=[({"drop": True, "box": [10, 20, 50, 23]}, gone),
                                  ({"keep": True, "box": [60, 40, 70, 44]}, back)])
        whole = []
        for (left, top), *directions in seen["moved"]:
            for part in directions:
                whole.append(np.zeros((60, 80), bool))
                whole[-1][top:top + part.shape[0], left:left + part.shape[1]] = part
        taken, nothing, no_loss, came = whole
        np.testing.assert_array_equal(taken, gone)
        np.testing.assert_array_equal(came, back)
        self.assertFalse(nothing.any() or no_loss.any())
        with tempfile.TemporaryDirectory() as folder:
            note = {"answer_review": seen["rows"]}
            _record_offers([], source, out, folder, note, moved=seen["moved"])
            with Image.open(Path(folder) / "pockets-preview.png") as sheet:
                shown = np.asarray(sheet.convert("RGB"))
        self.assertEqual(set(note["answer_review"][0]), {"id", "action", "box"})
        # The drop has the paint once on the source panel at 200% and once alone at 300%, off the paint's own colour.
        magenta = np.all(shown == (250, 0, 250), axis=2)
        self.assertGreaterEqual(magenta.sum(), 120 * (4 + 9))
        y, x = np.nonzero(magenta)
        alone = shown[y[x == x.max()][0] - 3, x.max()]
        self.assertGreater(np.abs(alone.astype(int) - (250, 0, 250)).sum(), 300)
