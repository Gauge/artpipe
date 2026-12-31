"""Regression tests for the seven shared-join review findings (must fail before each mend)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import contract  # noqa: E402
import draft_join  # noqa: E402
import job_fit  # noqa: E402
import layer_fill_flat_pixel  # noqa: E402
import layer_fill_shared as lfs  # noqa: E402
import remove_shared  # noqa: E402
import segment  # noqa: E402
import steer  # noqa: E402
import whole_edit  # noqa: E402


class TestSharedJoinMends(unittest.TestCase):
    def test_f1_default_join_tight_wall_tone_matched_and_honest_outside_changed(self):
        """Finding 1: direct join defaults to tight; uniform wall tone drift is matched; outside_changed tells the truth; small canvas flags far change."""
        h, w = 256, 400
        y, x = np.ogrid[:h, :w]
        canvas = np.full((h, w, 3), (207, 198, 182), np.uint8)
        wall = (y >= 130) & (x >= 0)
        canvas[wall] = (145, 125, 105)
        target = (y >= 108) & (y < 157) & (x >= 30) & (x < 75)
        source = canvas.copy()
        source[target] = (72, 32, 20)
        draft = canvas.copy()
        draft[wall] = (85, 78, 72)

        # Direct caller with no follow_connected gets tight join by default
        out_def, _, _, facts_def = draft_join.join(Image.fromarray(source), Image.fromarray(draft), exclude=target)
        self.assertFalse(facts_def["follow_connected"])
        changed_def = np.any(np.asarray(out_def)[..., :3] != source, axis=2)
        true_outside = int((changed_def & ~target).sum())
        self.assertEqual(facts_def["outside_changed"], true_outside)
        self.assertLess(int((changed_def & wall & ~target).sum()), 2500)

        # Even with follow_connected=True, uniform wall tone drift is matched, not swallowed
        out_con, _, _, facts_con = draft_join.join(
            Image.fromarray(source), Image.fromarray(draft), exclude=target, follow_connected=True
        )
        changed_con = np.any(np.asarray(out_con)[..., :3] != source, axis=2)
        self.assertEqual(facts_con["outside_changed"], int((changed_con & ~target).sum()))
        self.assertLess(int((changed_con & wall & ~target).sum()), 3000)

        # Small canvas (47x47) where an actual non-uniform connected change reaches out still flags far_change_taken
        sh, sw = 47, 47
        sy, sx = np.mgrid[:sh, :sw]
        a = np.full((sh, sw, 3), 190, np.uint8)
        thing = (sy >= 18) & (sy < 28) & (sx >= 4) & (sx < 12)
        extra = (sy >= 18) & (sy < 30) & (sx >= 12) & (sx < 40)
        a[thing] = [55, 175, 71]
        a[extra] = np.stack([
            (70 + (sx * 7) % 50).astype(np.uint8),
            (60 + (sy * 5) % 40).astype(np.uint8),
            (80 + (sx * 3) % 40).astype(np.uint8),
        ], axis=-1)[extra]
        d = np.full((sh, sw, 3), 190, np.uint8)
        _, _, _, facts_s = draft_join.join(Image.fromarray(a), Image.fromarray(d), exclude=thing, follow_connected=True)
        self.assertTrue(facts_s["far_change_taken"], f"expected far_change_taken on small canvas: {facts_s}")

    def test_f2_bend_tapers_to_zero_validates_full_map_skips_flat_sky_and_protects_pixel_art(self):
        """Finding 2: bend tapers to zero outside ring and at edges, full-res Jacobian stays > 0.5, flat sky does nothing, pixel art adds 0 colours."""
        h, w = 320, 720
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.full((h, w, 3), (214, 208, 190), np.uint8)
        bg[((y % 29) < 2) | ((x % 41) < 2)] = (48, 45, 39)
        bg[np.abs(y - (0.15 * x + 41)) < 2] = (90, 45, 45)
        thin_dx = (7 + 5 * np.sin(y / 40)) * np.exp(-((x - 125) / 170) ** 2)
        thin_dy = 5 * np.cos(x / 110) * np.exp(-((x - 125) / 160) ** 2)
        small_edge = (y > 66) & (y < 251) & (x < 141)

        # 2a. Edge-touching target: full-res map has zero folds, zero edge collapse, zero distant drift
        src = bg.copy()
        src[small_edge] = (72, 91, 141)
        draft = cv2.remap(bg, x + thin_dx, y + thin_dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        maps = []
        orig_remap = cv2.remap

        def capture(arr, mx, my, *args, **kw):
            if arr.shape[:2] == (h, w) and arr.ndim == 3:
                maps.append((mx.copy(), my.copy()))
            return orig_remap(arr, mx, my, *args, **kw)

        with patch.object(cv2, "remap", new=capture):
            aligned, facts = draft_join.align_thing(src, draft, exclude=small_edge, ring_width=65, ground=False, local=True)
        if maps:
            mx, my = maps[-1]
            actual_jac = draft_join._jacobian_min(mx - x, my - y)
            self.assertGreaterEqual(actual_jac, 0.50, f"actual full-res jacobian folded: {actual_jac}")
            distant = x > 580
            dist_p90 = float(np.quantile(np.hypot(mx - x, my - y)[distant], 0.90))
            self.assertLessEqual(dist_p90, 0.15, f"bend leaked to distant canvas: {dist_p90}")
            self.assertEqual(int((np.any(aligned != draft, axis=2) & distant).sum()), 0)

        # 2b. Flat sky ring without evidence bends and shifts nothing
        sky = np.full_like(bg, (145, 175, 227))
        sky_src = sky.copy()
        sky_src[small_edge] = (72, 91, 141)
        sky_al, sky_facts = draft_join.align_thing(sky_src, sky, exclude=small_edge, ring_width=65, ground=False, local=True)
        self.assertFalse(sky_facts["used_global"])
        self.assertFalse(sky_facts["used_local"])
        np.testing.assert_array_equal(sky_al, sky)

        # 2c. True pixel art (measured 8x8 square grid) never introduces interpolated colours
        pixel = np.full_like(bg, (200, 190, 180))
        pixel[((y // 8 + x // 8) % 3) == 0] = (50, 60, 70)
        p_src = pixel.copy()
        p_src[small_edge] = (72, 91, 141)
        p_dft = cv2.remap(pixel, x + thin_dx, y + thin_dy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        p_al, _ = draft_join.align_thing(p_src, p_dft, exclude=small_edge, ring_width=65, ground=False, local=True)
        new_cols = set(map(tuple, p_al.reshape(-1, 3))) - set(map(tuple, p_dft.reshape(-1, 3)))
        self.assertEqual(len(new_cols), 0, f"pixel art alignment introduced {len(new_cols)} interpolated colours")

        # 2d. _harmonic_carry tapers to zero far from support when zero_mask is provided
        weights = ((x > 75) & (x < 105) & (y > 110) & (y < 150)).astype(np.float32)
        far_zero = x > 300
        flow, _, _ = draft_join._harmonic_carry(np.full_like(x, 7), np.zeros_like(y), weights, 12, zero_mask=far_zero)
        self.assertLess(abs(float(flow[130, -1])), 0.1)

    def test_f3_faint_neighbour_kept_and_contradictory_stay_go_refused(self):
        """Finding 3: alpha-0.30 neighbour keeps its share; contradictory stay+go refused before paying for a draft."""
        h, w = 256, 400
        y, x = np.ogrid[:h, :w]
        canvas = np.full((h, w, 3), (207, 198, 182), np.uint8)
        target = (y >= 108) & (y < 157) & (x >= 30) & (x < 75)
        source = canvas.copy()
        source[target] = (72, 32, 20)
        small = (y >= 132) & (y < 146) & (x >= 41) & (x < 57)
        go = (y >= 131) & (y < 148) & (x >= 80) & (x < 110)
        alpha = np.zeros((h, w), np.float32)
        alpha[small] = 0.30
        draft = canvas.copy()
        draft[go] = (170, 148, 118)

        out, _, wt, facts = draft_join.join(
            Image.fromarray(source), Image.fromarray(draft), exclude=target, neighbours=alpha, goes_too=go
        )
        self.assertGreater(facts["neighbours_pixels"], 0)
        # Every faint neighbour pixel keeps >= 0.30 weight from source (not 0!)
        wt_arr = np.asarray(wt, dtype=np.float32) / 255.0
        self.assertGreaterEqual(float(wt_arr[small].min()), 0.28)

        # Opposing stay (neighbours) and go (goes_too) on overlapping pixels raises before any draft is paid for
        overlap_go = (y >= 132) & (y < 148) & (x >= 50) & (x < 92)
        with tempfile.TemporaryDirectory() as tmp:
            def must_not_run(*args, **kwargs):
                raise AssertionError("draft runner must not be called when neighbours and goes_too contradict")

            with self.assertRaises(ValueError):
                lfs.fill_behind(
                    source, target, "thing",
                    neighbours={"name": "vase", "mask": small},
                    goes_too={"name": "vase", "mask": overlap_go},
                    runner=must_not_run, stage=Path(tmp),
                )

    def test_f4_box_outline_rejects_foreign_twin_lists_multiple_notes_cut_and_supports_outline_only(self):
        """Finding 4: rejects foreign twin unconditionally, numbers multiple in-box objects, notes cut-by-box, supports outline_only."""
        h, w = 224, 280
        box = (40, 40, 120, 120)
        y, x = np.ogrid[:h, :w]
        twin = (y >= 28) & (y < 125) & (x >= 174) & (x < 255)
        inside = (y >= 48) & (y < 85) & (x >= 52) & (x < 67)
        second = (y >= 62) & (y < 93) & (x >= 85) & (x < 108)
        partial = (y >= 94) & (y < 113) & (x >= 24) & (x < 46)
        specks = np.zeros((h, w), bool)
        for row in range(3):
            for k in range(6):
                specks[45 + row * 12:47 + row * 12, 50 + k * 10:52 + k * 10] = True

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src.png"
            Image.new("RGB", (w, h), (166, 156, 149)).save(source)

            def run_case(tag, supplied):
                def seg_stub(image, out, **kwargs):
                    if supplied is None:
                        return {"parts": []}
                    Image.fromarray(supplied.astype(np.uint8) * 255).save(Path(out) / "stub.png")
                    return {"parts": [{"found": True, "mask": "stub.png", "method": "fake"}]}

                with patch.object(segment, "segment_image", side_effect=seg_stub):
                    return whole_edit.resolve_target_mask(
                        source, (w, h), "Remove the shape", root / tag, box=box, predictor=object()
                    )

            # Tiny flecks + outside twin: twin must NEVER be included; falls back to rectangle with note
            m_tw, f_tw = run_case("tw", specks | twin)
            self.assertEqual(int((m_tw & twin).sum()), 0)
            self.assertEqual(f_tw["source"], "box_rectangle_fallback")

            # Multiple things in one box: twin excluded, both numbered with boxes
            m_mu, f_mu = run_case("mu", inside | second | twin)
            self.assertEqual(int((m_mu & twin).sum()), 0)
            self.assertTrue(f_mu.get("multiple_in_box"))
            self.assertEqual(len(f_mu.get("box_candidates") or []), 2)

            # Cut by box: may reach outside box, WITH a note
            m_cut, f_cut = run_case("cut", partial)
            self.assertGreater(int((m_cut & partial & (x < 40)).sum()), 0)
            self.assertTrue(f_cut.get("extends_outside_box"))
            self.assertGreater(f_cut.get("outside_box_pixels", 0), 0)

            # outline_only=True produces outline preview image without running fill_behind
            out_dir = root / "outline_only"
            out_dir.mkdir()
            with patch.object(lfs, "fill_behind", side_effect=AssertionError("must not call fill_behind")):
                primary = remove_shared.run(
                    {"kind": "edit", "operation": "remove", "keep_unchanged": True, "outline_only": True},
                    out_dir, Image.open(source).convert("RGBA"), source, m_mu, f_mu, None,
                )
            self.assertTrue(primary.is_file())
            self.assertTrue((out_dir / "target.png").is_file())

    def test_f5_rejoin_persists_prior_masks_and_reports_uncovered_crop(self):
        """Finding 5: rejoin takes over saved neighbours mask and reports when a stored draft does not reach goes_too."""
        h, w = 192, 384
        src = np.full((h, w, 3), (185, 174, 165), np.uint8)
        y, x = np.ogrid[:h, :w]
        thing = (x >= 32) & (x < 96) & (y >= 65) & (y < 120)
        go = (x >= 304) & (x < 344) & (y >= 72) & (y < 107)
        kept = thing & (y < 94)
        bg = src.copy()
        src[thing] = (114, 48, 52)
        src[go] = (30, 90, 45)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source, target, raw = (base / fn for fn in ("source.png", "target.png", "tight_1-raw.png"))
            Image.fromarray(src).save(source)
            Image.fromarray(thing.astype(np.uint8) * 255).save(target)
            crop = (0, 0, 180, h)
            Image.fromarray(bg[:, :180]).save(raw)
            prior = {
                "_source_path": str(source),
                "_thing_mask_path": str(target),
                "crop_box": crop,
                "candidates": [{"id": "tight_1", "mode": "tight", "raw_path": str(raw), "draft_box": crop}],
            }
            with patch.object(layer_fill_flat_pixel, "detect_fill_style", return_value={"style_mode": "general"}):
                initial = lfs.rejoin_behind(
                    prior, neighbours={"name": "near edge", "mask": kept}, stage=base / "initial", include_unfit=True
                )
                result = lfs.rejoin_behind(initial, goes_too=go, stage=base / "rejoined", include_unfit=True)
                picked = lfs.pick_candidate(result, "tight_1")
            # Previously preserved neighbour pixels must stay preserved
            half_lost = int((np.any(picked["image"] != src, axis=2) & kept).sum())
            self.assertEqual(half_lost, 0)
            self.assertIn("near edge", result["neighbours_used"])
            # Uncovered goes_too outside tight_1 crop must NOT pass silently
            cand = picked["candidates"][0]
            self.assertFalse(cand["composite"]["fits"])
            self.assertFalse(cand["passed"])
            self.assertIn("draft_does_not_cover_goes_too", cand["issues"])

    def test_f6_rejoin_card_accounting_in_steer_and_job_fit(self):
        """Finding 6: rejoin naming a word or box hint needs SAM 3 card & VRAM; explicit mask paths stay CPU."""
        word_step = {
            "kind": "edit", "keep_unchanged": True, "rejoin": "prior/removal.json",
            "stays": [{"element": "lamp"}],
        }
        box_step = {
            "kind": "edit", "keep_unchanged": True, "rejoin": "prior/removal.json",
            "neighbours": [10, 10, 50, 50],
        }
        mask_step = {
            "kind": "edit", "keep_unchanged": True, "rejoin": "prior/removal.json",
            "neighbours": [{"name": "lamp", "mask": "prior/lamp.png"}],
        }
        for step in (word_step, box_step):
            self.assertEqual(steer.backend(step), "sam3")
            self.assertTrue(job_fit.needs_card(step))
            _, vram, _ = job_fit.declarations(step, "sam3")
            self.assertGreater(vram, 0)

        self.assertEqual(steer.backend(mask_step), "cpu")
        self.assertFalse(job_fit.needs_card(mask_step))

    def test_f7_replace_and_add_support_neighbours_and_goes_too_through_shared_join(self):
        """Finding 7 superseded by shared-join unification: replace and add accept non-overlapping neighbours/goes_too and refuse overlap."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.png"
            Image.new("RGB", (64, 64), (128, 128, 128)).save(src)
            for op in ("replace", "add"):
                step = {
                    "kind": "edit", "id": "change", "engine": "klein", "input": str(src),
                    "prompt": f"{op.title()} the bag", "keep_unchanged": True, "operation": op,
                    "neighbours": [12, 12, 22, 22], "goes_too": [30, 12, 42, 22], "seed": 3,
                }
                contract.step(step, {}, Path)
                bad = {**step, "stays": "bag", "goes_too": "bag"}
                with self.assertRaises(ValueError):
                    contract.step(bad, {}, Path)


if __name__ == "__main__":
    unittest.main()
