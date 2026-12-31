"""Unit tests for tools/artpipe/layer_gaps.py:
- Continuous soft opacity (openings + outer edge in one)
- Dual matting agreement & 2x-3x second look on connected disagreements
- Uncertain region protection (kept closed + box + one-sentence note)
- Scope margin & front-occluder preservation (two overlapping things)
- 16 GiB RAM fallback (feynobg + pixelmatte vs feynobg + birefnet_matting)
- Edge & half-open colour unmixing via layer_cleanup.front_colour on 1, 3, and 10 px edges + exact rest
- Solid pattern traps (zero holes opened)
- Audit entries 6 (no silent 0.80 fallback) and 10 (no spoke/lattice templates)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import layer_cleanup  # noqa: E402
import layer_gaps  # noqa: E402


def _make_scene(h=160, w=200):
    rgb = np.full((h, w, 3), (180, 200, 230), dtype=np.uint8)
    depth = np.full((h, w), 0.15, dtype=np.float32)
    owner = np.zeros((h, w), dtype=np.int32)
    rows = [{"id": "bg", "name": "sky", "role": "scene", "z": 0}]
    return rgb, depth, owner, rows


class TestLayerGaps(unittest.TestCase):
    def test_select_engines_ram_threshold(self):
        hi = layer_gaps.select_engines(free_ram_gib=20.0)
        self.assertEqual((hi["primary"], hi["secondary"], hi["first_matte"]), ("feynobg", "pixelmatte", "feynobg"))
        self.assertFalse(hi["fallback"])

        lo = layer_gaps.select_engines(free_ram_gib=12.5)
        self.assertEqual((lo["primary"], lo["secondary"], lo["first_matte"]), ("feynobg", "birefnet_matting", None))
        self.assertTrue(lo["fallback"])
        self.assertIn("birefnet_matting", lo["reason"])

    def test_continuous_soft_opacity_for_openings_and_outer_edge(self):
        rgb, depth, owner, rows = _make_scene(140, 160)
        owner[30:110, 30:130] = 1
        depth[30:110, 30:130] = 0.75
        rgb[30:110, 30:130] = (90, 60, 40)
        rows.append({"id": "gate", "name": "gate", "z": 10})

        def runner(crop_rgb, *, engines, label, pass_name):
            ch, cw = crop_rgb.shape[:2]
            a = np.zeros((ch, cw), dtype=np.float32)
            # Inside mask crop: solid body, soft outer edge (0.65), open hole (0.0), half-open wire (0.45)
            # Crop box starts at (6, 6) for mask [30:110, 30:130] with pad=24
            a[24:104, 24:124] = 1.0
            a[23, 24:124] = 0.65            # soft outer rim inside margin
            a[44:84, 54:94] = 0.0           # clear opening
            a[60:64, 54:94] = 0.45          # half-open thin wire crossing the opening
            return a, a.copy()

        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, depth, runner=runner, free_ram_gib=20.0
        )
        a_gate = alphas[1]
        # Hole opened in discrete owner map and reassigned to sky (0), never -1
        self.assertTrue((new_own >= 0).all())
        self.assertEqual(int((new_own[50:60, 60:90] == 0).sum()), 300)
        # Continuous soft opacity preserved (not snapped to binary 0/1)
        self.assertAlmostEqual(float(a_gate[68, 70]), 0.45, places=2)
        self.assertAlmostEqual(float(a_gate[29, 70]), 0.65, places=2)
        self.assertEqual(facts[1]["engines"], ["feynobg", "pixelmatte"])
        self.assertFalse(facts[1]["ram_fallback"])
        self.assertEqual(facts[1]["second_looks"], [])
        self.assertEqual(facts[1]["uncertain"], [])
        self.assertGreater(facts[1]["gaps_opened"], 1000)
        self.assertEqual(facts[1]["given_to"].get("sky"), facts[1]["gaps_opened"])

    def test_second_look_resolves_disagreement_on_enlarged_crop(self):
        rgb, depth, owner, rows = _make_scene(180, 180)
        owner[40:140, 40:140] = 1
        depth[40:140, 40:140] = 0.7
        # Real open hole in the chair back sees distant background depth
        depth[76:100, 76:100] = 0.2
        rows.append({"id": "chair_back", "name": "chair_back", "z": 10})

        calls = []

        def runner(crop_rgb, *, engines, label, pass_name):
            calls.append((pass_name, crop_rgb.shape[:2]))
            ch, cw = crop_rgb.shape[:2]
            if pass_name == "first":
                a1 = np.ones((ch, cw), dtype=np.float32)
                a2 = np.ones((ch, cw), dtype=np.float32)
                # Models disagree inside a 24x24 patch in the middle of the chair back
                a1[60:84, 60:84] = 0.0
                a2[60:84, 60:84] = 0.9
                return a1, a2
            # Second look on 2x-3x enlarged tight crop: both models agree it is open (0.05)
            return np.full((ch, cw), 0.05, dtype=np.float32), np.full((ch, cw), 0.05, dtype=np.float32)

        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, depth, runner=runner, free_ram_gib=12.0
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "first")
        self.assertEqual(calls[1][0], "second")
        # Enlarged crop must be at least 2x larger than the disagreed tight crop
        self.assertGreaterEqual(facts[1]["second_looks"][0]["scale"], 2.0)
        self.assertGreater(facts[1]["second_looks"][0]["resolved_px"], 400)
        self.assertEqual(facts[1]["uncertain"], [])
        self.assertTrue(facts[1]["ram_fallback"])
        self.assertEqual(facts[1]["engines"], ["feynobg", "birefnet_matting"])
        # Resolved opening is opened with soft opacity ~0.05
        self.assertLess(float(alphas[1][85, 85]), 0.15)
        self.assertEqual(int(new_own[85, 85]), 0)

    def test_persistent_disagreement_stays_closed_and_reported_with_box_and_note(self):
        rgb, depth, owner, rows = _make_scene(180, 180)
        owner[40:140, 40:140] = 1
        depth[40:140, 40:140] = 0.7
        rows.append({"id": "back_rest", "name": "back_rest", "z": 10})

        def runner(crop_rgb, *, engines, label, pass_name):
            ch, cw = crop_rgb.shape[:2]
            if pass_name == "first":
                a1 = np.ones((ch, cw), dtype=np.float32)
                a2 = np.ones((ch, cw), dtype=np.float32)
                a1[60:84, 60:84] = 0.0
                a2[60:84, 60:84] = 0.95
                return a1, a2
            # Second look STILL disagrees -> must stay closed!
            return np.zeros((ch, cw), dtype=np.float32), np.ones((ch, cw), dtype=np.float32)

        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, depth, runner=runner, free_ram_gib=20.0
        )
        self.assertEqual(facts[1]["gaps_opened"], 0)
        self.assertTrue((new_own[40:140, 40:140] == 1).all())
        self.assertGreaterEqual(float(alphas[1][85, 85]), 0.90)
        self.assertEqual(len(facts[1]["uncertain"]), 1)
        u = facts[1]["uncertain"][0]
        self.assertEqual(len(u["box"]), 4)
        self.assertGreater(u["pixels"], 400)
        self.assertIn("not sure", u["note"])

    def test_overlapping_things_front_stays_cut_out_and_distant_bg_ignored(self):
        """A bicycle (z=20) leaning in front of a wooden fence (z=10) over grass (z=0):
        opening the fence must not steal pixels from the bicycle in front OR outside its margin."""
        rgb, depth, owner, rows = _make_scene(200, 240)
        # Fence (row 1, z=10): [60:170, 30:210], with a real open picket slot seeing distant depth
        owner[60:170, 30:210] = 1
        depth[60:170, 30:210] = 0.50
        depth[80:150, 44:64] = 0.20
        # Bicycle (row 2, z=20) overlapping front of fence: [70:160, 80:150]
        owner[70:160, 80:150] = 2
        depth[70:160, 80:150] = 0.85
        rows.append({"id": "fence", "name": "fence", "z": 10})
        rows.append({"id": "bicycle", "name": "bicycle", "z": 20})

        def runner(crop_rgb, *, engines, label, pass_name):
            # Model falsely returns alpha=1.0 EVERYWHERE (including distant sky & the front bicycle),
            # except a clean picket slot on the left of the fence (x in [40:55] -> crop x depends on box).
            ch, cw = crop_rgb.shape[:2]
            a = np.ones((ch, cw), dtype=np.float32)
            # Clear slot inside fence at top-left of fence (far from bicycle)
            a[45:115, 42:56] = 0.0
            return a, a.copy()

        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, depth, runner=runner, only=["fence"], free_ram_gib=20.0
        )
        # Bicycle pixels in front MUST stay owned by bicycle (2) and alpha=0 in fence!
        bike_region = owner == 2
        self.assertTrue((new_own[bike_region] == 2).all())
        self.assertTrue((alphas[1][bike_region] == 0.0).all())
        # Distant sky outside fence margin MUST stay owned by sky (0) and alpha=0 in fence!
        self.assertTrue((new_own[:25, :] == 0).all())
        self.assertTrue((alphas[1][:25, :] == 0.0).all())
        # Fence picket slot opened cleanly and given back to sky (0)
        self.assertGreater(facts[1]["gaps_opened"], 400)
        self.assertTrue((new_own >= 0).all())

    def test_solid_pattern_trap_never_opens(self):
        """A solid disc with painted dark wedges matching backdrop and flat depth must lose 0 px."""
        rgb, depth, owner, rows = _make_scene(160, 160)
        yy, xx = np.mgrid[0:160, 0:160]
        disc = np.hypot(xx - 80, yy - 80) <= 50
        owner[disc] = 1
        depth[disc] = 0.75  # Flat depth across the solid disc!
        rgb[disc] = (230, 220, 200)
        # Paint 6 backdrop-coloured dots/wedges onto the solid disc (depth stays 0.75!)
        for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            cx, cy = 80 + 25 * np.cos(ang), 80 + 25 * np.sin(ang)
            dot = np.hypot(xx - cx, yy - cy) <= 7
            rgb[dot] = (180, 200, 230)
        rows.append({"id": "shield", "name": "shield", "z": 10})

        # 1) CPU fast mode: flat depth -> 0 px opened
        new_fast, _, facts_fast = layer_gaps.exact(rgb, rows, owner, depth, mode="fast")
        self.assertEqual(facts_fast[1]["gaps_opened"], 0)
        self.assertTrue((new_fast[disc] == 1).all())

        # 2) Dual matting where one model hallucinates holes on painted dots and the other keeps solid -> 0 px opened!
        def runner(crop_rgb, *, engines, label, pass_name):
            ch, cw = crop_rgb.shape[:2]
            solid = np.ones((ch, cw), dtype=np.float32)
            hallucinated = solid.copy()
            hallucinated[ch // 2 - 12:ch // 2 + 12, cw // 2 - 12:cw // 2 + 12] = 0.0
            return hallucinated, solid

        new_dual, _, facts_dual = layer_gaps.exact(rgb, rows, owner, depth, runner=runner, free_ram_gib=20.0)
        self.assertEqual(facts_dual[1]["gaps_opened"], 0)
        self.assertTrue((new_dual[disc] == 1).all())

    def test_unmix_rim_on_1_3_and_10_px_edges_and_exact_rest(self):
        """Edge and half-open colour unmixing via layer_cleanup.front_colour on 1, 3, and 10 px rims."""
        bg_col = np.array([210, 230, 250], dtype=np.float32)
        fg_col = np.array([35, 55, 25], dtype=np.float32)
        for edge_w in (1, 3, 10):
            h, w = 96, 96
            behind = np.broadcast_to(bg_col.astype(np.uint8), (h, w, 3)).copy()
            alpha = np.zeros((h, w), dtype=np.float32)
            # Ramp across edge_w pixels on all 4 sides of an interior square
            for i in range(edge_w):
                val = (i + 1) / (edge_w + 1)
                alpha[20 + i:76 - i, 20 + i:76 - i] = val
            alpha[20 + edge_w:76 - edge_w, 20 + edge_w:76 - edge_w] = 1.0
            mixed = np.rint(fg_col * alpha[..., None] + bg_col * (1.0 - alpha[..., None])).astype(np.uint8)
            mask = alpha >= 0.5

            u_rgb, u_a, st = layer_gaps.unmix_rim(mixed, mask, alpha, behind_rgb=behind)
            self.assertEqual(st["closer_to_bg_after"], 0, f"failed on {edge_w}px edge: {st}")
            # Verify compositing unmixed front over behind matches source within 1/255 (strict rest check!)
            comp = np.rint(u_rgb.astype(np.float32) * u_a[..., None] + behind.astype(np.float32) * (1.0 - u_a[..., None]))
            # Using layer_cleanup.front_colour directly reproduces exact mixed colour on reliable alpha >= 0.4
            reliable = alpha >= 0.4
            max_err = float(np.max(np.abs(comp[reliable] - mixed[reliable])))
            self.assertLessEqual(max_err, 2.0, f"edge_w={edge_w} max_err={max_err}")

        # Verify unmix_rim + layer_cleanup.rest_error on an exact 2-layer stack
        h, w = 64, 64
        rgb = np.full((h, w, 3), (200, 220, 245), dtype=np.uint8)
        rgb[16:48, 16:48] = (40, 60, 30)
        owner = np.zeros((h, w), dtype=np.int32)
        owner[16:48, 16:48] = 1
        u_fg, u_a, _ = layer_gaps.unmix_rim(rgb, owner == 1, (owner == 1).astype(np.float32), owner=owner, my_idx=1)
        import layerset
        ls = layerset.LayerSet(w, h)
        ls.add("bg", np.dstack([rgb, np.full((h, w), 255, np.uint8)]), z=0, role="background")
        ls.add("fg", np.dstack([u_fg, np.rint(u_a * 255).astype(np.uint8)]), z=10, role="element")
        rest = layer_cleanup.rest_error(ls, rgb)
        self.assertTrue(rest["ok"], f"rest_error failed: {rest}")

    def test_removed_legacy_helpers_are_deleted(self):
        """Dead legacy helpers, spoke/lattice templates, and empty-plate vote are deleted."""
        for dead in (
            "_polar_spokes", "_solve_small_wheel_4x", "_lattice_2d", "chroma_key_matte", "upscale_4x_crop",
            "_edge_crispness", "rim_contamination", "decontaminate_layers", "_find_empty_vote_places",
            "apply_place_choices", "render_places_sheet", "_find_flat_backdrop_places", "_depth_pockets",
        ):
            self.assertFalse(hasattr(layer_gaps, dead), f"{dead} must be deleted from layer_gaps")

    def test_validation_and_return_alphas_false(self):
        rgb, depth, owner, rows = _make_scene(64, 64)
        with self.assertRaises(ValueError):
            layer_gaps.exact(rgb, rows, owner, depth, mode="typo")
        new_own, alphas, facts = layer_gaps.exact(rgb, rows, owner, depth, mode="fast", return_alphas=False)
        self.assertEqual(alphas, [])
        self.assertEqual(new_own.shape, (64, 64))
        self.assertEqual(len(facts), 1)

    def test_subject_drop_guard_rejects_bad_cutout_and_uses_plain_ground_opacity_only(self):
        """If cutout models drop large contiguous pieces of the object, reject them and use plain-ground opacity only."""
        h, w = 160, 160
        # Textured garden background so flat-backdrop guard does not engage
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 0] = (60 + (xx * 3 + yy * 2) % 70).astype(np.uint8)
        rgb[..., 1] = (120 + (xx * 5 + yy * 3) % 80).astype(np.uint8)
        rgb[..., 2] = (50 + (xx * 2 + yy * 7) % 60).astype(np.uint8)
        # Cage bars across x=20..140, y=20..140
        cage_mask = np.zeros((h, w), dtype=bool)
        cage_mask[20:140, 20:140] = True
        true_bars = np.zeros((h, w), dtype=bool)
        for x in range(20, 135, 20):
            true_bars[20:140, x : x + 6] = True
        true_bars[20:28, 20:140] = True
        true_bars[132:140, 20:140] = True
        rgb[true_bars] = [180, 150, 40]

        owner = np.zeros((h, w), dtype=np.int32)
        owner[cage_mask] = 1
        rows = [{"name": "bg", "role": "scene", "z": 0}, {"name": "cage", "role": "element", "z": 10}]

        plain_calls = []

        def fake_plain(crop_rgb, mask_crop, *, label, bg_name, bg_rgb):
            plain_calls.append((label, bg_name))
            # Plain ground edit puts cage bars on flat magenta (used ONLY for opacity!)
            out = np.full_like(crop_rgb, bg_rgb)
            # Detect brass bars in crop_rgb
            is_bar = (crop_rgb[..., 0] > 160) & (crop_rgb[..., 1] > 130) & (crop_rgb[..., 2] < 60)
            out[is_bar] = crop_rgb[is_bar]
            return out

        def runner(crop_rgb, *, engines, label, pass_name):
            ch, cw = crop_rgb.shape[:2]
            if pass_name == "first":
                # Simulate salient bias: erase right 75% of cage (only keep left sliver!)
                bad = np.zeros((ch, cw), dtype=np.float32)
                bad[:, : cw // 4] = 1.0
                return bad, bad
            # On plain-ground pass, model isolates brass bars cleanly against magenta
            is_bar = (crop_rgb[..., 0] > 160) & (crop_rgb[..., 1] > 130) & (crop_rgb[..., 2] < 60)
            good = is_bar.astype(np.float32)
            return good, good

        # 1. Way A (default): subject_guard is a note only (does NOT auto-reject or call plain_runner)
        _, _, facts_a = layer_gaps.exact(
            rgb, rows, owner, None, runner=runner, plain_runner=fake_plain, only=[1], free_ram_gib=24.0
        )
        self.assertEqual(len(plain_calls), 0)
        self.assertEqual(facts_a[1]["status"], "ok")
        self.assertTrue(facts_a[1]["subject_guard"]["primary"]["dropped"])
        self.assertTrue(facts_a[1]["notes"])

        # 2. Way C (way='one_draft'): uses plain-ground opacity only, RGB strictly from source
        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, None, runner=runner, plain_runner=fake_plain, way="one_draft", only=[1], free_ram_gib=24.0
        )
        self.assertEqual(len(plain_calls), 1)
        self.assertEqual(facts[1]["subject_guard"]["way_used"], "one_draft_aligned")
        # All brass bars across the full cage (including right side!) must survive
        self.assertGreater(float((alphas[1][true_bars] >= 0.5).mean()), 0.90)
        # Opacity openings between bars must open
        gaps = cage_mask & (~true_bars)
        self.assertGreater(float((alphas[1][gaps] < 0.5).mean()), 0.85)
        # RGB colours come strictly from source rgb, NEVER magenta from plain ground!
        u_rgb, _, _ = layer_gaps.unmix_rim(rgb, new_own == 1, alphas[1], owner=new_own, my_idx=1)
        kept_rgb = u_rgb[new_own == 1]
        self.assertFalse(bool(((kept_rgb[:, 0] > 230) & (kept_rgb[:, 2] > 200)).any()))

    def test_subject_drop_guard_allows_legitimate_dense_net(self):
        """A cargo net opening 75% of its mask in separated diamonds must NOT trip the subject-drop guard."""
        h, w = 160, 160
        mask = np.ones((h, w), dtype=bool)
        yy, xx = np.mgrid[0:h, 0:w]
        net = (((xx + yy) % 32) < 4) | (((xx - yy) % 32) < 4)
        g = layer_gaps._model_dropped_subject(net.astype(np.float32), mask)
        self.assertFalse(g["dropped"], f"Legitimate net tripped subject-drop guard: {g}")

    def test_peel_front_to_back_cuts_behind_from_peeled_picture(self):
        """Front object is peeled via layer_fill_shared before cutting behind object, and front stays cut out."""
        h, w = 140, 140
        yy, xx = np.mgrid[0:h, 0:w]
        bg_tex = np.stack([
            (40 + (xx * 3 + yy * 2) % 50).astype(np.uint8),
            (110 + (xx * 4 + yy * 5) % 60).astype(np.uint8),
            (50 + (xx * 2 + yy * 3) % 50).astype(np.uint8),
        ], axis=-1)
        rgb = bg_tex.copy()
        # Behind slatted fence (z=10): horizontal brown slats across y=20..120
        fence_env = np.zeros((h, w), dtype=bool)
        fence_env[20:120, 10:130] = True
        fence_slats = np.zeros((h, w), dtype=bool)
        for y in (24, 52, 80, 106):
            fence_slats[y : y + 12, 10:130] = True
        rgb[fence_slats] = [150, 120, 90]

        # Peeled picture (with front bicycle removed): shows the unobstructed fence + background!
        peeled = rgb.copy()

        # Front bicycle bar (z=20) painted bright red across the middle of the fence
        bike_mask = np.zeros((h, w), dtype=bool)
        bike_mask[30:110, 55:85] = True
        rgb[bike_mask] = [210, 35, 35]

        owner = np.zeros((h, w), dtype=np.int32)
        owner[fence_env] = 1
        owner[bike_mask] = 2
        rows = [
            {"name": "bg", "role": "scene", "z": 0},
            {"name": "fence", "role": "element", "z": 10},
            {"name": "bike", "role": "element", "z": 20},
        ]

        seen_order = []
        fence_saw_red_bike = []

        def runner(crop_rgb, *, engines, label, pass_name):
            seen_order.append(label)
            if label == "bike":
                a = ((crop_rgb[..., 0] > 180) & (crop_rgb[..., 1] < 60)).astype(np.float32)
                return a, a
            # Record whether the red bicycle was already peeled off before cutting the fence!
            has_red = bool(((crop_rgb[..., 0] > 180) & (crop_rgb[..., 1] < 60)).any())
            fence_saw_red_bike.append(has_red)
            a = ((crop_rgb[..., 0] > 130) & (crop_rgb[..., 1] > 105) & (crop_rgb[..., 1] < 135)).astype(np.float32)
            return a, a

        source_map = {}
        new_own, alphas, facts = layer_gaps.exact(
            rgb,
            rows,
            owner,
            None,
            runner=runner,
            behind_map={2: peeled, 1: bg_tex},
            only=[1, 2],
            source_map_out=source_map,
            free_ram_gib=24.0,
        )
        self.assertEqual(seen_order[:2], ["bike", "fence"])
        self.assertTrue(facts[1]["peeled_input"])
        self.assertTrue(facts[1]["whole_behind"])
        self.assertGreater(facts[1]["hidden_pixels"], 100)
        self.assertIn(1, source_map)
        self.assertEqual(fence_saw_red_bike, [False])
        # Front bicycle keeps ownership at rest (exact rest map), while behind fence becomes ONE whole piece!
        self.assertTrue(bool((new_own[bike_mask] == 2).all()))
        # Slats continue unbroken behind the front bicycle AND gaps between slats open behind the bicycle too
        hidden_slats = fence_slats & bike_mask
        hidden_gaps = fence_env & (~fence_slats) & bike_mask
        self.assertGreater(float((alphas[1][hidden_slats] >= 0.5).mean()), 0.90)
        self.assertGreater(float((alphas[1][hidden_gaps] < 0.5).mean()), 0.85)
        # Fence slats outside bike survive while gaps between slats open
        vis_slats = fence_slats & (~bike_mask)
        vis_gaps = fence_env & (~fence_slats) & (~bike_mask)
        self.assertGreater(float((alphas[1][vis_slats] >= 0.5).mean()), 0.95)
        self.assertGreater(float((alphas[1][vis_gaps] < 0.5).mean()), 0.90)
        # Visible pixels far from the cover stay exact from source in joined RGB
        far_vis = vis_slats & ((xx < 40) | (xx >= 100))
        self.assertTrue(np.array_equal(source_map[1][far_vis], rgb[far_vis]))

    def test_explicit_garment_isolate_field_uses_plain_ground_opacity_only_without_guessing(self):
        """Caller-named garment field isolates lace on plain ground for opacity only; without field, never guesses."""
        h, w = 160, 160
        yy, xx = np.mgrid[0:h, 0:w]
        # Textured dark dress worn by a figure
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 0] = (30 + (xx * 3 + yy) % 25).astype(np.uint8)
        rgb[..., 1] = (45 + (xx + yy * 3) % 25).astype(np.uint8)
        rgb[..., 2] = (75 + (xx * 2 + yy * 2) % 30).astype(np.uint8)
        # Cream lace shawl covering [25:135, 35:125] with open square lace holes showing dark dress inside
        shawl_env = np.zeros((h, w), dtype=bool)
        shawl_env[25:135, 35:125] = True
        holes = ((yy >= 45) & (yy < 65) & (xx >= 55) & (xx < 75)) | ((yy >= 85) & (yy < 105) & (xx >= 80) & (xx < 100))
        lace_threads = shawl_env & (~holes)
        rgb[lace_threads] = [235, 225, 205]

        owner = np.zeros((h, w), dtype=np.int32)
        owner[shawl_env] = 1
        plain_calls = []

        def fake_plain(crop_rgb, mask_crop, *, label, bg_name, bg_rgb):
            plain_calls.append(label)
            out = np.full_like(crop_rgb, bg_rgb)
            is_cream = crop_rgb[..., 0] > 200
            out[is_cream] = crop_rgb[is_cream]
            return out

        def runner(crop_rgb, *, engines, label, pass_name):
            if pass_name == "first":
                # Salient cutout keeps the whole shawl+dress solid (kept_frac=1.0 -> NO collapse!)
                return np.ones(crop_rgb.shape[:2], dtype=np.float32), np.ones(crop_rgb.shape[:2], dtype=np.float32)
            # On plain-ground edit, cutout opens every lace hole crisply against contrasting studio colour
            is_cream = (crop_rgb[..., 0] > 200) & (crop_rgb[..., 1] > 190) & (crop_rgb[..., 2] > 170)
            a = is_cream.astype(np.float32)
            return a, a

        # 1. WITHOUT explicit field: must NOT guess from kept share -> 0 plain_runner calls
        rows_no_field = [{"name": "dress", "role": "scene", "z": 0}, {"name": "shawl", "role": "element", "z": 10}]
        _, alphas_no, facts_no = layer_gaps.exact(
            rgb, rows_no_field, owner, None, runner=runner, plain_runner=fake_plain, only=[1], free_ram_gib=24.0
        )
        self.assertEqual(plain_calls, [])
        self.assertFalse(facts_no[1]["plain_ground_requested"])
        self.assertGreater(float(alphas_no[1][holes].mean()), 0.95)

        # 2. WITH explicit isolate_subject field: cuts garment alone on plain ground for opacity ONLY!
        rows_with_field = [
            {"name": "dress", "role": "scene", "z": 0},
            {"name": "shawl", "role": "element", "z": 10, "isolate_subject": "cream crocheted lace shawl"},
        ]
        new_own, alphas_yes, facts_yes = layer_gaps.exact(
            rgb, rows_with_field, owner, None, runner=runner, plain_runner=fake_plain, only=[1], free_ram_gib=24.0
        )
        self.assertEqual(plain_calls, ["cream crocheted lace shawl"])
        self.assertTrue(facts_yes[1]["plain_ground_requested"])
        self.assertEqual(facts_yes[1]["subject_guard"]["way_used"], "one_draft_aligned")
        self.assertLess(float(alphas_yes[1][holes].mean()), 0.05)
        self.assertGreater(float(alphas_yes[1][lace_threads].mean()), 0.95)
        # RGB stays strictly from source (never bright magenta/green from plain ground)
        u_rgb, _, _ = layer_gaps.unmix_rim(rgb, new_own == 1, alphas_yes[1], owner=new_own, my_idx=1)
        kept_rgb = u_rgb[new_own == 1]
        self.assertFalse(bool(((kept_rgb[:, 0] > 240) & (kept_rgb[:, 2] > 210) & (kept_rgb[:, 1] < 40)).any()))

    def test_bw_aligned_garment_lace_opens_pores_and_uses_source_rgb(self):
        """Case 1: shifted+scaled black & white drafts align via draft_join.align_thing and derive opacity via B+W."""
        import cv2
        import draft_join

        h, w = 180, 180
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.stack([
            (30 + (xx * 3 + yy) % 25).astype(np.uint8),
            (55 + (xx + yy * 3) % 25).astype(np.uint8),
            (35 + (xx * 2 + yy * 2) % 25).astype(np.uint8),
        ], axis=-1)
        env = np.zeros((h, w), dtype=bool)
        env[30:150, 35:145] = True
        lace = env & ((((xx - 35) % 20) < 6) | (((yy - 30) % 20) < 6))
        holes = env & (~lace)
        rgb[lace] = [235, 225, 200]

        owner = np.where(env, 1, 0).astype(np.int32)
        rows = [
            {"name": "dress", "role": "scene", "z": 0},
            {"name": "shawl", "role": "element", "z": 10, "isolate_subject": "ivory crocheted lace shawl"},
        ]

        def one_runner(crop_rgb, mask_crop, *, label, is_garment, ground_key, ground_rgb):
            ch, cw = crop_rgb.shape[:2]
            is_lace = (crop_rgb[..., 0] > 190) & (crop_rgb[..., 1] > 180)
            draft = np.full((ch, cw, 3), ground_rgb, dtype=np.uint8)
            draft[is_lace] = [235, 225, 200]
            # Drift draft (shift + scale!) so align_thing must align it back onto source
            mx, my = draft_join._apply_scale_shift_map(ch, cw, cw / 2.0, ch / 2.0, 1.06, 0.96, 6.0, -5.0)
            return cv2.remap(draft, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=ground_rgb)

        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, None, one_draft_runner=one_runner, only=[1], total_ram_gib=24.0
        )
        self.assertEqual(facts[1]["status"], "ok")
        self.assertIsNone(facts[1]["fault"])
        self.assertEqual(facts[1]["subject_guard"]["way_used"], "one_draft_aligned")
        self.assertIn("one_draft", facts[1]["align_facts"])
        self.assertGreater(float((alphas[1][lace] >= 0.5).mean()), 0.85)
        self.assertGreater(float((alphas[1][holes] < 0.5).mean()), 0.85)

    def test_subject_drop_is_note_only_never_returns_solid_box(self):
        """Numeric subject-drop check is a note only: refuses nothing and never returns a solid box."""
        h, w = 160, 160
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.stack([
            (20 + (xx * 3 + yy * 2) % 20).astype(np.uint8),
            (45 + (xx * 2 + yy * 5) % 25).astype(np.uint8),
            (22 + (xx + yy * 3) % 20).astype(np.uint8),
        ], axis=-1)
        env = np.zeros((h, w), dtype=bool)
        env[24:136, 24:136] = True
        inner = np.zeros((h, w), dtype=bool)
        inner[44:116, 44:116] = True
        bars = inner & ((((xx - 44) % 24) < 6) | (((yy - 44) % 24) < 6))
        rgb[bars] = [18, 20, 22]

        owner = np.where(env, 1, 0).astype(np.int32)
        rows = [{"name": "ivy", "role": "scene", "z": 0}, {"name": "bench", "role": "element", "z": 10}]

        def sparse_runner(crop_rgb, *, engines, label, pass_name):
            # Returns thin bars (~20% of solid box) -> triggers largest_cc_frac on outer background!
            is_bar = (crop_rgb[..., 0] < 20) & (crop_rgb[..., 1] < 24)
            m = is_bar.astype(np.float32)
            return m, m

        # Must NOT refuse or return solid rectangle; keeps sparse bars and records subject_guard as note!
        _, alphas_ok, facts_ok = layer_gaps.exact(
            rgb, rows, owner, None, runner=sparse_runner, only=[1], total_ram_gib=24.0
        )
        self.assertEqual(facts_ok[1]["status"], "ok")
        self.assertIsNone(facts_ok[1]["fault"])
        self.assertTrue(facts_ok[1]["subject_guard"]["primary"]["dropped"])
        self.assertTrue(facts_ok[1]["notes"])
        self.assertGreater(float((alphas_ok[1][bars] >= 0.5).mean()), 0.90)
        self.assertGreater(float((alphas_ok[1][env & (~bars)] < 0.5).mean()), 0.90)

    def test_way_c_one_draft_plain_ground_and_place_blend(self):
        """Way C (one plain-ground draft) picks contrasting ground, keys + aligns, and blends places without steps."""
        h, w = 160, 160
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.full((h, w, 3), (220, 205, 185), dtype=np.uint8)
        env = np.zeros((h, w), dtype=bool)
        env[24:136, 24:136] = True
        lace = env & ((((xx - 24) % 20) < 5) | (((yy - 24) % 20) < 5))
        rgb[lace] = [20, 22, 25]  # dark lace -> should pick pure white ground!

        g_key, _, g_rgb = layer_gaps.pick_one_draft_ground(rgb, env)
        self.assertEqual(g_key, "white")
        self.assertEqual(g_rgb, (255, 255, 255))

        # Light net -> should pick pure black ground!
        light_rgb = np.full((h, w, 3), (235, 230, 215), dtype=np.uint8)
        g_key_l, _, g_rgb_l = layer_gaps.pick_one_draft_ground(light_rgb, env)
        self.assertEqual(g_key_l, "black")
        self.assertEqual(g_rgb_l, (0, 0, 0))

        owner = np.where(env, 1, 0).astype(np.int32)
        rows = [{"name": "blouse", "role": "scene", "z": 0}, {"name": "mantilla", "role": "element", "z": 10}]

        def cut_runner(crop_rgb, *, engines, label, pass_name):
            # Cutout leaves every hole closed (solid box)
            m = np.ones(crop_rgb.shape[:2], dtype=np.float32)
            return m, m

        def one_runner(crop_rgb, mask_crop, *, label, is_garment, ground_key, ground_rgb):
            # Clean dark lace on pure white, shifted by +3 px horizontally so align_thing has to align it!
            ch, cw = crop_rgb.shape[:2]
            is_lace = (crop_rgb[..., 0] < 45) & mask_crop
            draft = np.full((ch, cw, 3), 255, dtype=np.uint8)
            shifted = np.zeros_like(is_lace)
            shifted[:, 3:] = is_lace[:, :-3]
            draft[shifted] = [22, 24, 26]
            return draft

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "candidates"
            sheet = Path(tmp) / "ways.png"
            # Step 1: compare=True saves A and C + 1:1 ways.png and returns unwatched A
            _, a_unwatched, f_cmp = layer_gaps.exact(
                rgb, rows, owner, None, runner=cut_runner, one_draft_runner=one_runner,
                only=[1], compare=True, candidates_dir=cdir, ways_sheet_path=sheet, total_ram_gib=24.0
            )
            self.assertEqual(f_cmp[1]["candidates"], ["A", "C"])
            self.assertTrue(sheet.is_file())
            self.assertFalse(f_cmp[1]["watched"])
            # Unwatched A kept holes closed
            self.assertGreater(float(a_unwatched[1][env & (~lace)].mean()), 0.90)

            # Step 2: caller chooses C + goes_too on top strip [24, 24, 136, 48] + neighbours from A on right strip [100, 50, 136, 136]
            _, a_chosen, f_pick = layer_gaps.exact(
                rgb, rows, owner, None, only=[1], from_candidates=cdir, way="C",
                goes_too=[[24, 24, 136, 48]],
                neighbours=[{"box": [100, 50, 136, 136], "way": "A", "feather": 8}],
                pixel_art=False,
            )
            self.assertTrue(f_pick[1]["watched"])
            self.assertEqual(f_pick[1]["way_chosen"], "C")
            # Top strip was cleanly removed by goes_too
            self.assertLess(float(a_chosen[1][28:42, 40:120].mean()), 0.05)
            # Left lace holes opened cleanly by C; right strip kept closed from A via neighbours
            self.assertGreater(float((a_chosen[1][60:130, 30:90][lace[60:130, 30:90]] >= 0.5).mean()), 0.80)
            self.assertGreater(float((a_chosen[1][60:130, 30:90][(env & (~lace))[60:130, 30:90]] < 0.5).mean()), 0.85)
            self.assertGreater(float(a_chosen[1][70:120, 112:130].mean()), 0.85)

    def test_clipped_outline_expands_beyond_straight_box_cut(self):
        """A finder mask cut off in a straight vertical line expands outward so the cut-off third is recovered."""
        h, w = 160, 200
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.full((h, w, 3), (170, 200, 230), dtype=np.uint8)
        # Real arched gate spans x=35..165, y=30..159 (touching bottom frame), but finder cut off left at x=75!
        arch = ((xx - 100) / 65.0) ** 2 + ((yy - 85) / 55.0) ** 2 <= 1.0
        true_gate = (yy >= 85) & (xx >= 35) & (xx <= 165) | arch
        rgb[true_gate] = [30, 35, 40]
        finder_clipped = true_gate & (xx >= 75)
        owner = np.where(finder_clipped, 1, 0).astype(np.int32)
        rows = [{"name": "sky", "role": "scene", "z": 0}, {"name": "gate", "role": "element", "z": 10}]

        def runner(crop_rgb, *, engines, label, pass_name):
            is_gate = crop_rgb[..., 0] < 80
            return is_gate.astype(np.float32), is_gate.astype(np.float32)

        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, None, runner=runner, only=[1], total_ram_gib=24.0
        )
        self.assertIn("left", facts[1]["clipped_sides"])
        self.assertTrue(facts[1]["outline_expanded"])
        # Recovered pixels to the left of the finder's straight cut x=75!
        self.assertGreater(int((new_own[50:155, 50:75] == 1).sum()), 1500)
        self.assertGreater(facts[1]["pixels_taken"], 1500)

    def test_finder_cpu_stages_exits_early_without_running_matting(self):
        """Item 2b: finder CPU pass (`stages=('lattice', 'thin')`) exits immediately without calling matting."""
        rgb, depth, owner, rows = _make_scene(120, 120)
        owner[20:100, 20:100] = 1
        rows.append({"name": "fence", "role": "element", "z": 10})
        called = []

        def runner(crop_rgb, *, engines, label, pass_name):
            called.append(pass_name)
            return np.ones(crop_rgb.shape[:2], dtype=np.float32), np.ones(crop_rgb.shape[:2], dtype=np.float32)

        new_own, alphas, facts = layer_gaps.exact(
            rgb, rows, owner, depth, runner=runner, stages=("lattice", "thin"), only=[1],
        )
        self.assertEqual(called, [])
        self.assertEqual(facts[1]["gaps_opened"], 0)
        self.assertTrue(np.array_equal(new_own, owner))

    def test_fill_behind_passes_unattended_or_choose_and_propagates_sheet(self):
        """Item 2a: fill_behind is called with unattended=True or choose, and returns sheet on status='choose'."""
        rgb, depth, owner, rows = _make_scene(120, 120)
        owner[20:100, 20:100] = 1
        rows.append({"name": "fence", "role": "element", "z": 10})
        seen_kw = []

        def fake_fill_behind(picture, thing_mask, thing_name, *, runner=None, priority=3, choose=None, unattended=False, look=None):
            seen_kw.append({"choose": choose, "unattended": unattended, "look": look})
            if not unattended and choose is None:
                return {"status": "choose", "image": None, "sheet": "/tmp/fill_sheet.png", "candidates": [{"id": "w1"}]}
            return {"status": "not looked at" if unattended else "ok", "image": np.full_like(picture, 128)}

        def runner(crop_rgb, *, engines, label, pass_name):
            return np.ones(crop_rgb.shape[:2], dtype=np.float32), np.ones(crop_rgb.shape[:2], dtype=np.float32)

        with patch("layer_fill_shared.fill_behind", side_effect=fake_fill_behind):
            with patch("layer_gaps.unmix_rim", wraps=layer_gaps.unmix_rim) as rim:
                _, _, f_unatt = layer_gaps.exact(
                    rgb, rows, owner, depth, runner=runner, fill_runner=object(), only=[1], total_ram_gib=24.0,
                )
            self.assertTrue(any(c.kwargs.get("behind_rgb") is not None for c in rim.call_args_list), "a draft taken without an eye must be used")
            _, _, f_choose = layer_gaps.exact(
                rgb, rows, owner, depth, runner=runner, fill_runner=object(), fill_unattended=False, only=[1], total_ram_gib=24.0,
            )
            _, _, f_picked = layer_gaps.exact(
                rgb, rows, owner, depth, runner=runner, fill_runner=object(), fill_choose="w1", only=[1], total_ram_gib=24.0,
            )
        self.assertTrue(seen_kw[0]["unattended"])
        self.assertEqual(f_unatt[1]["fill_behind"]["status"], "not looked at")
        self.assertFalse(seen_kw[1]["unattended"])
        self.assertEqual(f_choose[1]["fill_behind"]["status"], "choose")
        self.assertEqual(f_choose[1]["fill_behind"]["sheet"], "/tmp/fill_sheet.png")
        self.assertIn("fill_behind_choose", f_choose[1]["notes"])
        self.assertEqual(seen_kw[2]["choose"], "w1")
        self.assertEqual(f_picked[1]["fill_behind"]["status"], "ok")

    def test_grid_snap_includes_partial_cells_at_top_and_left(self):
        from unittest.mock import patch

        alpha = np.full((8, 9), 0.7, dtype=np.float32)
        alpha[:2, :3] = 0.2
        info = {"style_mode": "pixel_art", "grid_size": 4, "grid_offset": [3, 2]}
        with patch("layer_fill_flat_pixel.detect_fill_style", return_value=info):
            got, _ = layer_gaps.snap_alpha_to_pixel_grid(alpha, np.zeros((8, 9, 3), dtype=np.uint8))
        expected = np.ones_like(alpha)
        expected[:2, :3] = 0
        np.testing.assert_array_equal(got, expected)

    def test_grid_snap_cannot_fill_the_front_cover_on_candidate_replay(self):
        from unittest.mock import patch

        owner = np.ones((12, 12), np.int32)
        owner[4, 4] = 2
        rgb = np.zeros((12, 12, 3), np.uint8)
        rows = [{"name": "wall", "role": "scene", "z": 0}, {"name": "grid", "z": 1}, {"name": "cover", "z": 2}]
        with (patch.object(layer_gaps, "_load_candidates", return_value=({"A": np.ones(owner.shape, np.float32)}, None, {})),
              patch("layer_fill_flat_pixel.detect_fill_style", return_value={"style_mode": "pixel_art", "grid_size": 4})):
            _, alpha, facts = layer_gaps.exact(rgb, rows, owner, None, only=["grid"], from_candidates="saved")
        self.assertFalse(facts[1]["watched"])
        self.assertEqual(float(alpha[1][4, 4]), 0)
        self.assertEqual(float(alpha[1][4, 5]), 1)

    def test_snap_alpha_to_pixel_grid_snaps_pixel_art_and_respects_opt_out(self):
        """Item 4: pixel-art edges snap cleanly onto the 8x8 big-pixel grid; pixel_art=False skips snapping."""
        h, w = 256, 256
        # Build a clean 8x8 pixel-art tile image (32x32 cells -> clear grid for shared detect_fill_style)
        rng = np.random.default_rng(7)
        small = rng.integers(20, 235, size=(h // 8, w // 8, 3), dtype=np.uint8)
        rgb = np.repeat(np.repeat(small, 8, axis=0), 8, axis=1)
        # Soft rounded alpha ramp across block boundaries
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[48:208, 48:208] = 1.0
        alpha[46:48, 48:208] = 0.25   # rounded soft fringe outside 8x8 block -> should snap to 0.0
        alpha[48:50, 48:208] = 0.75   # soft interior edge inside 8x8 block -> should snap to 1.0

        snapped, info = layer_gaps.snap_alpha_to_pixel_grid(alpha, rgb, pixel_art=None)
        self.assertIsNotNone(info)
        self.assertEqual(info["grid_size"], 8)
        # Every 8x8 block is now crisp and uniform (0.0 or 1.0)
        self.assertTrue(np.all((snapped == 0.0) | (snapped == 1.0)))
        self.assertEqual(float(snapped[46:48, 48:208].max()), 0.0)
        self.assertEqual(float(snapped[48:56, 48:208].min()), 1.0)

        # Opt-out keeps soft alpha untouched
        untouched, info_off = layer_gaps.snap_alpha_to_pixel_grid(alpha, rgb, pixel_art=False)
        self.assertIsNone(info_off)
        self.assertAlmostEqual(float(untouched[46, 80]), 0.25, places=3)


if __name__ == "__main__":
    unittest.main()
