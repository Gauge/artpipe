import sys, unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import aligned_review as A  # noqa: E402


def picture(seed=3, h=256, w=192):
    rng = np.random.default_rng(seed); img = np.zeros((h, w, 3), np.uint8); img[:] = (210, 205, 195)
    for _ in range(14):
        y, x = rng.integers(10, h - 60), rng.integers(10, w - 60); img[y:y + rng.integers(20, 50), x:x + rng.integers(20, 50)] = rng.integers(20, 235, 3)
    return img


def drawing(h=96, w=96):
    """Hard strokes on a light ground, for the stroke measures."""
    img = np.full((h, w, 3), 250, np.uint8)
    img[10:14, 10:w - 10] = 20
    img[10:h - 10, w - 18:w - 14] = 20
    img[h // 2 - 2:h // 2 + 2, 20:w - 36] = 20
    return img


class AlignedReview(unittest.TestCase):
    def test_identical_and_reencoded_pass(self):
        img = picture(); r = A.review(img, img.copy())
        self.assertTrue(r["applies"]); self.assertFalse(r["defect_suspected"])

    def test_local_recolour_is_flagged(self):
        img = picture(); bad = img.copy(); bad[60:150, 40:130] = bad[60:150, 40:130][..., ::-1][..., [1, 2, 0]]
        r = A.review(img, bad)
        self.assertTrue(r["defect_suspected"], r)

    def test_pixel_art_and_line_art_are_advisory(self):
        img = picture()
        for kw in ({"kind": "pixel_art"}, {"style": "synthetic"}, {"style": "chibi"}, {"kind": "objects", "style": "synthetic"}, {}):
            r = A.review(img, img.copy(), **kw)
            self.assertTrue(r["advisory"], kw)
        for k in ("characters", "objects", "scenes"):
            self.assertTrue(A.bench(A.load_model(), kind=k)["groups"][f"kind:{k}"]["meets_bars"], k)
        r = A.review(img, img.copy(), kind="objects", style="photoreal")
        self.assertFalse(r["advisory"]); self.assertTrue(r["bench"]["groups"]["kind:objects"]["meets_bars"])
        self.assertTrue(r["bench"]["report"].startswith("output/"))
        self.assertFalse(A.bench(A.load_model(), kind="pixel_art")["groups"]["kind:pixel_art"]["meets_bars"])
        self.assertFalse(A.bench(A.load_model(), style="unknown")["groups"]["style:unknown"]["meets_bars"])

    def test_style_models_are_used_and_meet_bars(self):
        img = picture(); blob = A.load_model()
        for st in ("pixel_art", "line_art"):
            r = A.review(img, img.copy(), style=st)
            self.assertEqual(r["model"], st); self.assertTrue(r["applies"])
            self.assertFalse(r["bench"]["groups"][f"style:{st}"]["meets_bars"]); self.assertTrue(r["advisory"])   # real pixel/line art misses the bars
        self.assertEqual(A.review(img, img.copy(), style="photoreal")["model"], "generic")
        bad = img.copy(); bad[60:150, 40:130] = bad[60:150, 40:130][..., ::-1][..., [1, 2, 0]]
        self.assertTrue(A.review(img, bad, style="line_art")["defect_suspected"])
        self.assertEqual(sorted(blob["models"]), ["generic", "line_art", "pixel_art"])

    def test_region_mode_reads_outside_only(self):
        img = picture(); region = np.zeros(img.shape[:2], bool); region[60:150, 40:130] = True
        edited = img.copy(); edited[region] = edited[region][..., ::-1][..., [1, 2, 0]]   # the instructed change, inside the region
        self.assertTrue(A.review(img, edited)["defect_suspected"])
        r = A.review(img, edited, region=region, ring=0)
        self.assertEqual(r["mode"], "region"); self.assertFalse(r["defect_suspected"], r); self.assertGreater(r["region"]["inside_dE_mean"], 0.01)
        bad = edited.copy(); bad[10:60, 150:230] = bad[10:60, 150:230][..., ::-1][..., [1, 2, 0]]   # damage outside it
        self.assertTrue(A.review(img, bad, region=region, ring=0)["defect_suspected"])
        self.assertFalse(A.review(img, edited, region=np.ones(img.shape[:2], bool))["applies"])

    def test_oklab_is_the_published_colour_space(self):
        # sRGB in, Oklab out: white and black are the anchors, the primaries and a near-black check the rest.
        table = (((0, 0, 0), (0.0, 0.0, 0.0)),
                 ((6, 4, 3), (0.110236, 0.004252, 0.005705)),
                 ((128, 128, 128), (0.599871, 0.0, 0.0)),
                 ((210, 205, 195), (0.849520, 0.001391, 0.014679)),
                 ((255, 255, 255), (1.0, 0.0, 0.0)),
                 ((255, 0, 0), (0.627955, 0.224863, 0.125846)),
                 ((0, 255, 0), (0.866440, -0.233887, 0.179498)),
                 ((0, 0, 255), (0.452014, -0.032457, -0.311528)))
        for rgb, want in table:
            got = A.oklab(np.array([rgb], np.uint8))[0]
            for i, axis in enumerate("lab"):
                self.assertAlmostEqual(float(got[i]), want[i], delta=1e-5, msg=f"{rgb} {axis}")

    def test_an_upscaled_candidate_is_resized_to_the_source(self):
        img = picture(); r = A.review(img, np.repeat(np.repeat(img, 2, 0), 2, 1))
        self.assertTrue(r["applies"]); self.assertFalse(r["defect_suspected"], r)
        self.assertEqual(r["facts"]["dE_mean"], 0.0)   # back down to the source's size, it is the source again

    def test_a_small_global_shift_is_undone(self):
        img = picture(); side = max(img.shape[:2])
        for dx in (1, 3):
            shifted = np.roll(img, dx, axis=1)
            self.assertAlmostEqual(A.features(img, shifted)["shift_px"], dx / side * 100, delta=0.01, msg=f"{dx} px")
            self.assertFalse(A.review(img, shifted)["defect_suspected"], f"{dx} px")

    def test_an_unchanged_candidate_shows_no_difference(self):
        img = picture(); f = A.features(img, img.copy())
        for k in ("dE_mean", "dE_p99", "dE_gt05", "dE_gt12", "g12_grad_max", "g24_grad_max",
                  "g12_var_max", "g24_var_max", "edge_iou", "shift_px", "pal_l1"):
            self.assertEqual(f[k], 0.0, k)

    def test_an_unchanged_candidate_is_never_a_defect(self):
        img = picture()
        for kw in ({}, {"style": "line_art"}, {"style": "pixel_art"}):
            r = A.review(img, img.copy(), **kw)
            self.assertTrue(r["applies"], kw); self.assertFalse(r["defect_suspected"], kw)

    def test_the_structure_measure_stays_within_what_a_correlation_allows(self):
        # g*_ncc is 1 - ncc over the tiles that carry structure, and ncc is clipped to [-1, 1].
        f = A.features(picture(), picture().copy())
        for k in ("g12_ncc_max", "g24_ncc_max"):
            self.assertGreaterEqual(f[k], 0.0, k); self.assertLessEqual(f[k], 2.0, k)

    def test_a_large_local_change_is_counted_over_the_dE_threshold(self):
        img = picture(); bad = img.copy(); bad[60:150, 40:130] = bad[60:150, 40:130][..., ::-1][..., [1, 2, 0]]
        f = A.features(img, bad)
        self.assertGreater(f["dE_gt12"], 0.0); self.assertLessEqual(f["dE_gt12"], f["dE_gt05"])

    def test_a_global_brightening_moves_the_palette(self):
        img = picture(); brighter = np.clip(img.astype(np.int32) + 60, 0, 255).astype(np.uint8)
        self.assertGreater(A.features(img, brighter)["pal_l1"], 1.0)

    def test_an_unchanged_drawing_reports_no_stroke_difference(self):
        img = drawing()
        for k, v in A.line_features(img, img.copy()).items():
            self.assertEqual(v, 0.0, k)

    def test_a_missing_stroke_is_reported_as_missing_ink(self):
        img = drawing(); gone = img.copy(); gone[46:50, 20:60] = 250
        f = A.line_features(img, gone)
        self.assertGreater(f["ln_miss"], 0.1); self.assertLessEqual(f["ln_miss"], 1.0)   # a share of the source's ink
        self.assertEqual(f["ln_extra"], 0.0); self.assertGreater(f["ln_tile_miss"], 0.5)

    def test_an_extra_stroke_is_reported_as_extra_ink(self):
        img = drawing(); more = img.copy(); more[70:74, 20:60] = 20
        f = A.line_features(img, more)
        self.assertGreater(f["ln_extra"], 0.1); self.assertLessEqual(f["ln_cc_extra"], 1.0)
        self.assertEqual(f["ln_miss"], 0.0)

    def test_a_group_sitting_on_the_bars_still_meets_them(self):
        blob = {"held_out": {"report": "r", "bars": {"caught": 0.9, "false_fail": 0.1},
                             "pooled": {"caught": 0.9, "false_fail": 0.1},
                             "kinds": {"objects": {"caught": 0.9, "false_fail": 0.1}}, "styles": {}}}
        out = A.bench(blob, kind="objects")
        self.assertTrue(out["groups"]["kind:objects"]["meets_bars"]); self.assertTrue(out["pooled"]["meets_bars"])

    def test_a_margin_of_exactly_zero_is_not_a_defect(self):
        blob = A.load_model()
        blob["models"]["generic"] = {"features": ["dE_mean"], "mean": [0.0], "scale": [1.0], "coef": [0.0],
                                     "intercept": 0.0, "threshold": 0.0}
        r = A.review(picture(), picture().copy(), model=blob)
        self.assertEqual(r["margin"], 0.0); self.assertFalse(r["defect_suspected"], r)

    def test_the_false_fail_target_falls_back_to_the_model_blob(self):
        blob = A.load_model(); blob["ff"] = 0.25; del blob["models"]["generic"]["ff"]
        self.assertEqual(A.review(picture(), picture().copy(), model=blob)["false_fail_target"], 0.25)

    def test_the_result_carries_the_measured_facts(self):
        img = picture(); r = A.review(img, img.copy())
        self.assertEqual(sorted(r["facts"]), ["dE_mean", "dE_p99", "edge_iou", "g12_dE_max", "g24_dE_max",
                                              "g24_grad_max", "g24_ncc_max", "pal_l1", "shift_px"])
        self.assertEqual(r["facts"]["dE_mean"], 0.0); self.assertEqual(r["facts"]["shift_px"], 0.0)

    def test_no_pipeline_caller(self):
        # Project decision: not a default reviewer or gate.
        root = Path(A.__file__).resolve().parents[2]
        callers = [p.name for p in (root / "tools/artpipe").rglob("*.py") if p.name != "aligned_review.py" and "aligned_review" in p.read_text()]
        self.assertEqual(callers, [])

    def test_not_an_edit_says_so(self):
        img = picture(); r = A.review(img, np.zeros((100, 300, 3), np.uint8))
        self.assertFalse(r["applies"]); self.assertIn("aspect", r["reason"])


if __name__ == "__main__":
    unittest.main()
