"""Unit tests for unified standalone cutout & pixelicon mends (haze, eye holes, small pockets, flat rims, key rings, and numbered offers)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import cutout  # noqa: E402
import layer_cleanup  # noqa: E402
import layer_matte  # noqa: E402
from capabilities.cutout import run as cutout_run  # noqa: E402
from capabilities.pixelicon import run as pixelicon_run  # noqa: E402
from checks import figure as cf  # noqa: E402


class StandaloneCutoutMendsTests(unittest.TestCase):
    def test_hard_alpha_keeps_entire_measured_pixel_cells(self):
        rng = np.random.default_rng(20)
        swatches = np.array([(25, 35, 42), (225, 170, 75), (87, 140, 52), (184, 90, 69)], np.uint8)
        small = swatches[rng.integers(len(swatches), size=(35, 39))]
        # Clip the first cells so that the measured grid is not anchored at (0, 0).
        rgb = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)[1:, 2:]
        src = np.dstack((rgb, np.full(rgb.shape[:2], 255, np.uint8)))
        alpha = np.zeros(src.shape[:2], np.float32)
        alpha[3:7, 2:6] = 1
        alpha[3, 2:6] = 0
        alpha[3, 6:10] = 1

        facts = {}
        out = cutout.finalize_rgba(src, alpha, engine="feynobg", hard_alpha=True,
                                   close_interiors=False, report=facts)
        self.assertEqual(facts["alpha_grid"], {"size": 4, "offset": [2, 3]})
        np.testing.assert_array_equal(out[3:7, 2:6, 3], 255)
        np.testing.assert_array_equal(out[3:7, 2:6, :3], src[3:7, 2:6, :3])
        np.testing.assert_array_equal(out[3:7, 6:10], 0)

    def test_connected_far_low_alpha_haze_shelf_is_cleared_while_glow_stays(self):
        h, w = 256, 256
        yy, xx = np.mgrid[:h, :w]
        subject = ((xx - 128) ** 2 + (yy - 128) ** 2 <= 42 ** 2).astype(np.uint8) * 255
        hazy = subject.copy()
        # Attach a 1..5/255 haze puff extending 24 px outside the silhouette edge (like pixelmatte s01)
        hazy[116:140, 168:194] = np.maximum(hazy[116:140, 168:194], 3)
        hazy[122:134, 174:188] = np.maximum(hazy[122:134, 174:188], 5)
        out = cutout.clean_alpha_haze(hazy)
        # Far puff (> 4 px from subject) must be completely gone
        self.assertEqual(int((out[116:140, 175:194] > 0).sum()), 0)
        # Subject body stays untouched
        np.testing.assert_array_equal(out[subject == 255], subject[subject == 255])

    def test_backdrop_veil_is_cleared_beside_model_ground_and_leaves_isolated_paint(self):
        rgb = np.full((48, 48, 3), (205, 218, 222), np.uint8)
        rgb[12:36, 15:34] = (40, 72, 85)
        alpha = np.zeros((48, 48), np.float32)
        alpha[12:36, 15:34] = 1
        alpha[12:36, 13:15] = 0.25
        rgb[21:27, 21:27] = (205, 218, 222)
        alpha[21:27, 21:27] = 0.25
        rgb[18:22, 34] = (100, 123, 134)
        alpha[18:22, 34] = 0.33

        cleaned = cutout.clear_backdrop_veil(rgb, alpha)
        np.testing.assert_array_equal(cleaned[12:36, 13:15], 0)
        np.testing.assert_array_equal(cleaned[21:27, 21:27], alpha[21:27, 21:27])
        np.testing.assert_array_equal(cleaned[18:22, 34], alpha[18:22, 34])

    def test_neural_partial_eye_dip_on_cream_ground_closes_and_writes_numbered_offer(self):
        h, w = 160, 160
        cream = (250, 246, 236)
        src = np.full((h, w, 4), (*cream, 255), dtype=np.uint8)
        # Solid figure with dark outline and bright white eye sclera matching the cream paper
        src[30:130, 40:120, :3] = (120, 75, 50)
        src[52:64, 72:84, :3] = (20, 18, 16)     # dark eyelid outline around sclera
        src[54:62, 74:82, :3] = (247, 243, 235)  # eye sclera
        # Neural matte dips to 60/255 in the eye (not sure background) and drops to 0 in a real arm gap
        src[82:102, 50:66, :3] = cream
        raw_a = np.zeros((h, w), dtype=np.float32)
        raw_a[30:130, 40:120] = 1.0
        raw_a[54:62, 74:82] = 60.0 / 255.0  # tentative dip in eye
        raw_a[82:102, 50:66] = 0.0          # sure 0-alpha opening matching cream ground

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            rep: dict = {}
            out = cutout.finalize_rgba(src, raw_a, engine="feynobg", despill=False, dest=dest, report=rep)
            # Eye dip is closed solid, real sure opening stays open
            self.assertEqual(int(out[58, 78, 3]), 255)
            self.assertEqual(int(out[92, 58, 3]), 0)
            self.assertGreater(rep.get("closed_interior_px", 0), 0)
            self.assertEqual(len(rep.get("offers", [])), 1)
            self.assertTrue((dest / "pockets-preview.png").is_file())

    def test_comfy_birefnet_fast_path_closes_eye_hole_without_postprocessing_flags(self):
        h, w = 128, 128
        src = np.full((h, w, 3), (40, 45, 55), dtype=np.uint8)
        src[24:104, 32:96] = (130, 80, 55)
        src[48:58, 56:66] = (248, 248, 248)  # bright eye on dark background
        raw_out = np.dstack((src, np.zeros((h, w), dtype=np.uint8)))
        raw_out[24:104, 32:96, 3] = 255
        raw_out[50:56, 58:64, 3] = 0         # false hole in white eye

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_p = root / "in.png"
            Image.fromarray(src, "RGB").save(src_p)
            dest = root / "out"
            dest.mkdir()

            def fake_visual(_job, out_dir, _resolve, _render):
                p = out_dir / "pass-01.png"
                Image.fromarray(raw_out, "RGBA").save(p)
                return p

            with mock.patch("visual.visual", side_effect=fake_visual):
                out_p = cutout_run.run({"kind": "cutout", "engine": "birefnet", "input": str(src_p)}, dest, Path, None)
            with Image.open(out_p) as im:
                alpha = np.asarray(im.convert("RGBA"))[..., 3]
            self.assertEqual(int(alpha[53, 61]), 255)
            meta = json.loads((dest / "cutout.json").read_text())
            self.assertGreater(meta.get("closed_interior_px", 0), 0)

    def test_flat_keeps_enclosed_pockets_offers_them_and_recovers_pale_rim(self):
        h, w = 160, 160
        bg = (250, 246, 236)
        src = np.full((h, w, 4), (*bg, 255), dtype=np.uint8)
        # Dark-outlined figure with 1-px pale cream AA rim on the left edge
        src[20:140, 30:130, :3] = (35, 55, 75)
        src[20:140, 29, :3] = (142, 150, 155)  # 50% blend of (35,55,75) over (250,246,236)
        # Tiny 4x5 (20 px) exact-ground enclosed spot indistinguishable from paint
        src[50:55, 50:54, :3] = bg
        # Doubtful off-white eye/patch (Lab ~2.5 away from digital flat bg): MUST stay solid and become numbered offer
        src[80:90, 80:90, :3] = (244, 240, 230)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            offers: list = []
            raw_a, bg_rgb = cutout.cpu_raw_alpha(src, engine="flat", offers_out=offers)
            rep: dict = {}
            out = cutout.finalize_rgba(
                src, raw_a, engine="flat", detected_bg_rgb=bg_rgb, despill=True, dest=dest, offers=offers, report=rep,
            )
            # Both enclosed patches remain opaque.
            self.assertEqual(int(out[52, 52, 3]), 255)
            # Off-white interior patch stays solid and is offered on pockets-preview.png
            self.assertEqual(int(out[85, 85, 3]), 255)
            self.assertEqual(len(rep.get("offers", [])), 2)
            self.assertTrue((dest / "pockets-preview.png").is_file())
            # 1-px pale rim recovered via shared known-ground rim solve
            self.assertGreater(rep.get("rim_recovered_px", 0), 0)
            self.assertLess(int(out[60, 29, 3]), 200)
            # Write cutout.json and verify warnings mentions the numbered offer
            (dest / "cutout.json").write_text(json.dumps(rep))
            notes = cutout.warnings(dest)
            self.assertTrue(any("P1" in n and "pockets-preview.png" in n for n in notes))

    def test_pixelicon_clears_enclosed_key_ring_in_both_nyx_and_pixelize_while_keeping_compass_dial(self):
        # 1. Nyx native 32x32 RGBA key with dark outline around neutral paper bow fill
        key = np.zeros((32, 32, 4), dtype=np.uint8)
        key[6:16, 14:24] = (20, 18, 16, 255)     # dark outline ring
        key[8:14, 16:22] = (220, 224, 228, 255)  # trapped paper colour inside key bow
        key[16:28, 18:21] = (90, 92, 96, 255)    # iron shaft
        cleaned_key = cf.clear_enclosed_paper_pockets(key)
        self.assertEqual(int(cleaned_key[10, 18, 3]), 0)
        self.assertEqual(int(cleaned_key[20, 19, 3]), 255)

        # 2. Nyx native 32x32 RGBA compass with warm cream dial & red needle must stay solid
        compass = np.zeros((32, 32, 4), dtype=np.uint8)
        compass[6:26, 6:26] = (180, 140, 50, 255)   # brass bezel
        compass[9:23, 9:23] = (240, 232, 210, 255)  # warm cream face
        compass[14:18, 15:17] = (210, 40, 35, 255)  # red needle
        cleaned_compass = cf.clear_enclosed_paper_pockets(compass)
        np.testing.assert_array_equal(cleaned_compass, compass)

        # 3. Pixelize flat_backdrop on opaque image with enclosed paper key ring
        flat_key = np.full((64, 64, 4), (248, 245, 238, 255), dtype=np.uint8)
        flat_key[12:36, 20:44, :3] = (30, 30, 35)
        flat_key[18:30, 26:38, :3] = (248, 245, 238)  # enclosed paper bow
        out_im = pixelicon_run.flat_backdrop(Image.fromarray(flat_key, "RGBA"))
        out_arr = np.asarray(out_im)
        self.assertEqual(int(out_arr[24, 32, 3]), 0)
        self.assertEqual(int(out_arr[14, 32, 3]), 255)

    def test_standalone_close_interiors_keeps_soft_feathered_fur_silhouette(self):
        # Soft dark fur sloping smoothly from 0 -> 1 over ~20 px must not snap to a hard 1.0 cliff 2 px inside 0.5.
        h, w = 128, 128
        src = np.full((h, w, 4), (10, 10, 12, 255), dtype=np.uint8)
        yy, _ = np.mgrid[:h, :w]
        src[yy >= 24, :3] = (55, 40, 30)
        raw_a = np.clip((yy - 24.0) / 36.0, 0.0, 1.0).astype(np.float32)
        out = cutout.finalize_rgba(src, raw_a, engine="pixelmatte", despill=False, clean_haze=True)
        # Transition rows where raw_a was 0.50..0.70 must stay smoothly fractional, not hard 255.
        mid = (raw_a >= 0.52) & (raw_a <= 0.68)
        self.assertLess(float((out[mid, 3] == 255).mean()), 0.1)

    def test_wide_trimap_and_close_interiors_preserve_white_on_white_plumes(self):
        h, w = 160, 160
        rgb = np.full((h, w, 3), (235, 236, 238), dtype=np.uint8)  # uniform white mist background
        rgb[50:110, 50:110] = (140, 132, 124)                      # contrasting bird body
        rgb[20:55, 60:100] = (232, 233, 235)                       # white plumes matching mist
        first = np.zeros((h, w), dtype=np.float32)
        first[20:110, 50:110] = 1.0
        tri = cutout.wide_trimap(first, band=8, rgb=rgb)
        # Contrasting body stays sure foreground (255), while white-on-white plume zone relaxes to unknown (128).
        self.assertEqual(int(tri[80, 80]), 255)
        self.assertEqual(int(tri[35, 80]), 128)
        # Misty gap between white feather barbs must NOT snap to 1.0 in standalone close_hidden_interiors.
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[20:110, 50:110] = 1.0
        alpha[26:46, 68:92] = 0.05  # misty gap between white barbs
        out, closed = layer_matte.close_hidden_interiors(rgb, alpha, np.ones((h, w), bool), standalone=True)
        self.assertEqual(closed, 0)
        self.assertLess(float(out[36, 80]), 0.1)

    def test_standalone_closes_dip_in_wood_that_matches_a_mixed_backdrop(self):
        rgb = np.full((100, 100, 3), (115, 134, 93), dtype=np.uint8)
        rgb[:, 50:] = (119, 88, 57)
        rgb[20:80, 30:70] = (119, 88, 57)
        alpha = np.zeros((100, 100), dtype=np.uint8)
        alpha[20:80, 30:70] = 255
        alpha[30:60, 46:53] = 100
        restored, _ = layer_matte.close_hidden_interiors(rgb, alpha, np.ones(alpha.shape, bool), standalone=True)
        self.assertEqual(int(restored[40, 50]), 255)

    def test_despill_cleans_coloured_rim_on_dark_outline_without_darkening_whisker(self):
        h, w = 96, 96
        rgb = np.full((h, w, 3), (45, 200, 130), dtype=np.uint8)   # bright green backdrop
        rgb[20:76, 24:72] = (18, 20, 22)                           # dark flat-vector outline/body
        # Overestimated neural alpha (0.85) on 2-px bright green rim pixel right outside dark body
        rgb[20:76, 22:24] = (42, 182, 119)  # 10% line pigment and 90% backdrop
        # Thin bright white whisker sticking 18 px into green backdrop
        rgb[48, 72:90] = (240, 240, 240)
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[20:76, 24:72] = 1.0
        alpha[20:76, 22:24] = 0.85
        alpha[48, 72:90] = 0.60
        rgb[41, 22] = (84, 190, 125)  # cannot be a mix of the dark line and green backing
        alpha[30:34, 31:61] = 0.96
        rgb[30:34, 31:61] = (52, 85, 48)
        out = cutout.unmix_foreground(rgb, alpha)
        np.testing.assert_array_equal(out[41, 22], rgb[41, 22])
        np.testing.assert_array_equal(out[30:34, 31:61], rgb[30:34, 31:61])
        # The measured two-pixel mix can be removed without colouring the adjacent paint.
        self.assertLess(int(out[40, 22, 1]), 35)
        # White whisker far from solid core stays bright
        self.assertGreater(int(out[48, 85, 0]), 210)

    def test_thin_coloured_streak_is_offered_without_an_occlusion_claim(self):
        src = np.full((70, 70, 3), (92, 150, 52), dtype=np.uint8)
        alpha = np.zeros(src.shape[:2], dtype=np.uint8)
        alpha[10:50, 10:60] = 255
        src[10:50, 10:60] = (105, 61, 40)
        src[24:50, 34:37] = (92, 150, 52)
        offers = cutout.find_rim_remains(src, alpha)
        self.assertTrue(any(o["mask"][24, 35] for o in offers))

    def test_drop_clears_faint_ends_only_and_respects_explicit_keeps(self):
        rgb = np.full((32, 48, 4), 255, dtype=np.uint8)
        rgb[:, 15:, 3] = 0
        rgb[12, 15:26, 3] = 12
        mask = np.zeros((32, 48), bool)
        mask[12, 15:24] = True
        offer = {"kind": "smudge", "mask": mask, "in_front": True, "box": [15, 12, 24, 13]}
        from cutout_opinion import repair

        out, _, _ = repair(rgb, rgb[..., :3], None, [offer], {"P1": "drop"}, refit=False)
        self.assertFalse(out[12, 15:26].any())
        np.testing.assert_array_equal(out[:, :15], rgb[:, :15])
        keep = np.zeros_like(mask)
        keep[12, 25] = True
        out, _, _ = repair(rgb, rgb[..., :3], None, [offer, {"mask": keep}],
                           {"P1": "drop", "P2": "keep"}, refit=False)
        np.testing.assert_array_equal(out[keep], rgb[keep])

    def test_correction_opening_pocket_clears_offer_and_warning(self):
        h, w = 160, 160
        cream = (250, 246, 236)
        src = np.full((h, w, 4), (*cream, 255), dtype=np.uint8)
        src[30:130, 40:120, :3] = (120, 75, 50)
        src[54:62, 74:82, :3] = (247, 243, 235)
        raw_a = np.zeros((h, w), dtype=np.float32)
        raw_a[30:130, 40:120] = 1.0
        raw_a[54:62, 74:82] = 60.0 / 255.0

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            src_p = dest / "src.png"
            corr_p = dest / "corr.png"
            Image.fromarray(src[..., :3], "RGB").save(src_p)
            # Black RGBA stroke opening the pocket at [74:82, 54:62]
            corr = np.zeros((h, w, 4), dtype=np.uint8)
            corr[52:64, 72:84] = (0, 0, 0, 255)
            Image.fromarray(corr, "RGBA").save(corr_p)
            rep: dict = {}
            out = cutout.finalize_rgba(
                src, raw_a, engine="feynobg", despill=False,
                step={"correction": str(corr_p)}, input_path=src_p, resolve=Path, dest=dest, report=rep,
            )
            self.assertEqual(int(out[58, 78, 3]), 0)
            self.assertNotIn("offers", rep)
            self.assertFalse((dest / "pockets-preview.png").exists())
            (dest / "cutout.json").write_text(json.dumps(rep))
            self.assertEqual(cutout.warnings(dest), [])

    def test_rim_remains_and_places_answer_on_followup_alpha_step(self):
        h, w = 200, 200
        # White snow background, dark blue pixel-art figure with two protruding 4x4 snow cells
        src = np.full((h, w, 4), (248, 250, 252, 255), dtype=np.uint8)
        src[40:160, 52:148, :3] = (32, 48, 86)
        raw_a = np.zeros((h, w), dtype=np.float32)
        raw_a[40:160, 52:148] = 1.0
        # Two protruding snow cells kept by the first mask (different sizes: 24 px and 16 px -> P1 largest first)
        raw_a[60:66, 48:52] = 1.0  # 24 px snow protrusion
        raw_a[110:114, 148:152] = 1.0  # 16 px snow protrusion

        with tempfile.TemporaryDirectory() as td:
            d1, d2 = Path(td) / "s1", Path(td) / "s2"
            d1.mkdir(); d2.mkdir()
            rep1: dict = {}
            out1 = cutout.finalize_rgba(src, raw_a, engine="feynobg", hard_alpha=True, despill=False, dest=d1, report=rep1)
            # Nothing removed automatically!
            self.assertEqual(int(out1[62, 50, 3]), 255)
            self.assertEqual(int(out1[112, 150, 3]), 255)
            self.assertEqual(len(rep1["offers"]), 2)
            self.assertEqual(rep1["offers"][0]["id"], "P1")
            self.assertGreaterEqual(rep1["offers"][0]["pixels"], rep1["offers"][1]["pixels"])
            self.assertTrue((d1 / "pockets-preview.png").is_file())
            self.assertTrue((d1 / "offers-masks.png").is_file())
            Image.fromarray(out1, "RGBA").save(d1 / "pass-01.png")
            (d1 / "cutout.json").write_text(json.dumps(rep1))
            notes1 = cutout.warnings(d1)
            self.assertTrue(any("P1" in n and "places" in n for n in notes1))

            # Follow-up CPU engine=alpha step answers P1=drop, P2=keep
            rep2: dict = {}
            raw_a2, _ = cutout.cpu_raw_alpha(out1, engine="alpha")
            out2 = cutout.finalize_rgba(
                out1, raw_a2, engine="alpha", hard_alpha=True, despill=False,
                input_path=d1 / "pass-01.png", dest=d2,
                places={"P1": "drop", "P2": "keep"}, report=rep2,
            )
            self.assertEqual(int(out2[62, 50, 3]), 0)     # P1 dropped
            self.assertEqual(int(out2[112, 150, 3]), 255) # P2 kept
            self.assertEqual(rep2["places_applied"], {"dropped": ["P1"], "kept": ["P2"]})
            self.assertNotIn("offers", rep2)
            (d2 / "cutout.json").write_text(json.dumps(rep2))
            self.assertEqual(cutout.warnings(d2), ["P2 keep changed 0 pixels because the cutout already keeps this place."])


if __name__ == "__main__":
    unittest.main()
