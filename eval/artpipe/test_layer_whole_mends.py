"""Tests with synthetic ('made') pictures for shared whole/rounds mends B1–B4:
1. One-line pixel ownership correction (`layer_own.give_to_*` / `layer_work.give_to`).
2. Cutout protection of sure finder core while keeping real/named openings (`cutout.protect_sure_interior` / `dual_matte` / `layer_rounds.lift`).
3. Tone-mismatched small `seen` islands between bars/pickets (`layer_cleanup.mismatched_seen_islands` / `layer_work`).
4. Loose crumb removal and pixel-art grid + source-palette snapping (`layer_cleanup.drop_loose_crumbs`, `layer_fill_flat_pixel.snap_painted_pixel_art`, `layer_rounds.lift`).
"""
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
import layer_fields  # noqa: E402
import layer_fill_flat_pixel as lffp  # noqa: E402
import layer_matte  # noqa: E402
import layer_own  # noqa: E402
import layer_rounds  # noqa: E402
import layer_work  # noqa: E402
import layerset  # noqa: E402


def guided_test_alpha(jobs, **_kwargs):
    """Use the test's supplied outline in place of the learned matte."""
    for _image, rows in jobs:
        for row in rows:
            row["alpha"] = row["mask"]
    return [{} for _ in jobs]


def corrected(layers, y, x):
    """The colour the topmost correction for the picture at rest holds at a place, or None."""
    for la in reversed(layers.ordered()):
        if layers.rest_patch_carrier(la) and la.alpha[y, x]:
            return tuple(int(v) for v in la.rgba[y, x, :3])


class TestGiveToB1(unittest.TestCase):
    def test_give_to_moves_hand_down_and_chest_corner_up_with_exact_rest(self):
        # Made 120x120 picture: grey wall (bg), tan floor (neighbours z=1),
        # brown coat/chest (target z=2) with a purple hand patch inside it (x=50..65, y=45..60),
        # and a shadowed dark-brown corner (x=25..40, y=65..80) mistakenly given to floor (z=1),
        # plus a red cover bar on z=3 (x=15..25, y=40..90).
        h, w = 120, 120
        pic = np.full((h, w, 3), (210, 210, 210), dtype=np.uint8)
        pic[65:, :] = (180, 145, 100)            # tan floor
        pic[30:80, 25:75] = (120, 85, 55)        # brown target
        pic[65:80, 25:40] = (95, 65, 40)         # shadowed chest corner
        pic[45:60, 50:65] = (110, 45, 95)        # purple hand inside target
        pic[40:90, 15:25] = (200, 35, 35)        # red cover bar

        bg_m = np.ones((h, w), dtype=bool)
        cov_m = np.zeros((h, w), dtype=bool)
        cov_m[40:90, 15:25] = True
        tgt_m = np.zeros((h, w), dtype=bool)
        tgt_m[30:80, 25:75] = True
        tgt_m[65:80, 25:40] = False              # mis-owned corner given to floor
        floor_m = np.zeros((h, w), dtype=bool)
        floor_m[65:, :] = True
        floor_m &= ~tgt_m & ~cov_m

        rows = [
            {"name": "background", "role": "scene", "mask": bg_m},
            {"name": "neighbours", "role": "object", "mask": floor_m},
            {"name": "target", "role": "object", "mask": tgt_m},
            {"name": "cover", "role": "object", "mask": cov_m},
        ]
        lset, _ = layer_fields.assemble(pic, rows, profile="rig", name="b1_case")
        self.assertTrue(layer_cleanup.rest_error(lset, pic)["ok"])

        # 1. Move purple hand DOWN from target -> neighbours in one line by point + tolerance
        out1, rep1 = layer_work.give_to(lset, pic, "neighbours", point=(57, 52), tolerance=20.0)
        self.assertGreater(rep1["moved_px"], 180)
        self.assertEqual(rep1["rest"]["max"], 0)
        self.assertEqual(int(out1.get("target").alpha[52, 57]), 0)
        self.assertEqual(int(out1.get("neighbours").alpha[52, 57]), 255)
        # Adjacent brown target pixels stay untouched
        self.assertEqual(int(out1.get("target").alpha[35, 35]), 255)

        # 2. Move shadowed chest corner UP from neighbours -> target in one line by point + tolerance
        out2, rep2 = layer_work.give_to(out1, pic, "target", point=(32, 72), tolerance=20.0)
        self.assertGreater(rep2["moved_px"], 180)
        self.assertEqual(rep2["rest"]["max"], 0)
        self.assertEqual(int(out2.get("target").alpha[72, 32]), 255)
        # Previous non-scene owner below (neighbours) was cleared so no stale duplicate stays behind
        self.assertEqual(int(out2.get("neighbours").alpha[72, 32]), 0)
        # Cover bar above stays untouched
        self.assertEqual(int(out2.get("cover").alpha[72, 20]), 255)

        # 3. Also works by box through `layer_work.run(..., do="give_to")`
        out3, rep3 = layer_work.run(
            lset,
            pic,
            "give_to",
            "target",
            give_to=[{"to": "neighbours", "box": [50, 45, 65, 60], "from": "target"}],
        )
        self.assertEqual(rep3["rest"]["max"], 0)
        self.assertEqual(int(out3.get("target").alpha[52, 57]), 0)
        self.assertEqual(int(out3.get("neighbours").alpha[52, 57]), 255)

    def test_give_to_owners_supports_piece_id_and_number(self):
        h, w = 40, 40
        pic = np.full((h, w, 3), 100, dtype=np.uint8)
        owner = np.zeros((h, w), dtype=np.int32)
        owner[10:20, 10:20] = 1
        names = ["bg", "rem_piece", "chest"]
        pieces = {"L18": owner == 1}
        out, rep = layer_own.give_to_owners(pic, owner, names, {"to": "chest", "piece": 18}, pieces=pieces)
        self.assertEqual(rep["moved_px"], 100)
        self.assertTrue((out[10:20, 10:20] == 2).all())


class TestSureInteriorB2(unittest.TestCase):
    def test_dual_matte_protects_sure_core_but_keeps_real_and_named_openings(self):
        h, w = 128, 128
        rgb = np.full((h, w, 3), (30, 30, 30), dtype=np.uint8)
        # Arch/object box [20:108, 20:108] with a bright white central doorway [44:84, 50:78]
        rgb[20:108, 20:108] = (140, 110, 60)
        rgb[44:84, 50:78] = (248, 245, 240)

        finder = np.zeros((h, w), dtype=bool)
        finder[20:108, 20:108] = True
        sure_core = np.zeros((h, w), dtype=bool)
        sure_core[28:100, 28:100] = True

        # Cutout model wrongly drops bright white doorway inside sure_core to 0
        def fake_cutout(crop):
            a = np.zeros(crop.shape[:2], dtype=np.float32)
            a[20:108, 20:108] = 1.0
            a[44:84, 50:78] = 0.0
            return a, a

        # 1. Without openings named: doorway stays solid inside sure_core
        alpha1, info1 = cutout.dual_matte(rgb, scope=finder, sure_core=sure_core, zoom=False, runner=fake_cutout)
        self.assertGreater(info1["protected_interior_px"], 1000)
        self.assertEqual(float(alpha1[64, 64]), 1.0)

        # 2. When caller names an opening there: real opening stays open
        opening = np.zeros((h, w), dtype=bool)
        opening[44:84, 50:78] = True
        alpha2, info2 = cutout.dual_matte(rgb, scope=finder, sure_core=sure_core, openings=opening, zoom=False, runner=fake_cutout)
        self.assertEqual(info2["protected_interior_px"], 0)
        self.assertEqual(float(alpha2[64, 64]), 0.0)

        # 3. When finder itself has an opening (sure_core is False inside the opening): real opening stays open
        sure_with_hole = sure_core & ~opening
        alpha3, info3 = cutout.dual_matte(rgb, scope=finder & ~opening, sure_core=sure_with_hole, zoom=False, runner=fake_cutout)
        self.assertEqual(info3["protected_interior_px"], 0)
        self.assertEqual(float(alpha3[64, 64]), 0.0)

    def test_rounds_lift_protects_sure_core_against_false_cutout_hole(self):
        h, w = 128, 128
        before = np.full((h, w, 3), (40, 45, 50), dtype=np.uint8)
        after = np.full((h, w, 3), (40, 45, 50), dtype=np.uint8)
        # Solid arch in [20:108, 20:108] with a bright sunlit interior doorway [48:80, 48:80]
        # that does NOT match the dark backdrop, yet cutout falsely drops it to 0.
        before[20:108, 20:108] = (170, 120, 70)
        before[48:80, 48:80] = (248, 245, 240)

        mask = np.zeros((h, w), dtype=bool)
        mask[20:108, 20:108] = True

        # Cutout wrongly punches a hole at the bright white doorway
        def fake_cut(crops):
            out = []
            for c in crops:
                a = np.ones(c.shape[:2], dtype=np.float32)
                bright = c.min(axis=2) > 235
                a[bright] = 0.0
                out.append(a)
            return out

        res_solid = layer_rounds.lift(before, after, [{"name": "arch", "mask": mask}], [], cut=fake_cut)
        arch_rgba = res_solid["lifted"][0]["rgba"]
        # Sure core stays solid when doorway is not a ground-matching opening
        self.assertGreaterEqual(int(arch_rgba[64, 64, 3]), 250)

        # When caller names an opening at [48:80, 48:80], it stays open
        opening = np.zeros((h, w), dtype=bool)
        opening[48:80, 48:80] = True
        res_open = layer_rounds.lift(before, after, [{"name": "arch", "mask": mask}], [], cut=fake_cut, openings=opening)
        arch_open = res_open["lifted"][0]["rgba"]
        self.assertLessEqual(int(arch_open[64, 64, 3]), 10)


    def test_rounds_lift_keeps_disconnected_visible_detail(self):
        before = np.full((160, 160, 3), 220, dtype=np.uint8)
        after = before.copy()
        mask = np.zeros(before.shape[:2], dtype=bool)
        mask[30:130, 30:130] = True
        mask[80, 137] = True
        before[mask] = (50, 80, 110)
        res = layer_rounds.lift(before, after, [{"name": "pendant", "mask": mask}], [])
        np.testing.assert_array_equal(res["lifted"][0]["rgba"][80, 137], (50, 80, 110, 255))


class TestSeenIslandsB3(unittest.TestCase):
    def test_mismatched_seen_island_painted_over_while_resting_picture_stays_exact(self):
        h, w = 160, 200
        # Grey stone wall, orange fox body [30:130, 20:170], vertical picket cover [70:130, 90:175]
        # with one 14x16 gap at [88:104, 130:144] where the seen tail is shadowed dark brown (80, 40, 20)
        # while the sunlit painted tail in the emptied picture is bright orange (210, 110, 35).
        src = np.full((h, w, 3), (150, 150, 150), dtype=np.uint8)
        src[30:130, 20:170] = (210, 110, 35)
        cov = np.zeros((h, w), dtype=bool)
        cov[70:135, 95:175] = True
        island = np.zeros((h, w), dtype=bool)
        island[88:104, 130:144] = True
        cov &= ~island
        src[cov] = (115, 110, 105)               # grey wooden picket
        src[island] = (80, 40, 20)               # dark shadowed tail seen between pickets

        seen = np.zeros((h, w), dtype=bool)
        seen[30:130, 20:170] = True
        seen &= ~cov

        # Emptied picture shows smooth sunlit orange fox across entire [30:130, 20:170]
        emptied = np.full((h, w, 3), (150, 150, 150), dtype=np.uint8)
        emptied[30:130, 20:170] = (210, 110, 35)

        # Direct unit check on shared helper
        whole_m = np.zeros((h, w), dtype=bool)
        whole_m[30:130, 20:170] = True
        rep_mask, info = layer_cleanup.mismatched_seen_islands(src, emptied, seen, whole_m, cov)
        self.assertEqual(info["islands"], 1)
        self.assertTrue(rep_mask[95, 137])

        # Control: if island matches painted tone, it is NOT replaced
        src_match = src.copy()
        src_match[island] = (208, 109, 36)
        rep_match, info_match = layer_cleanup.mismatched_seen_islands(src_match, emptied, seen, whole_m, cov)
        self.assertEqual(info_match["islands"], 0)
        self.assertFalse(rep_match.any())

        # End-to-end through layer_work.run(..., do="whole"):
        rows = [
            {"name": "background", "role": "scene", "mask": np.ones((h, w), dtype=bool)},
            {"name": "fox", "role": "object", "mask": seen},
            {"name": "planter", "role": "object", "mask": cov},
        ]
        lset, _ = layer_fields.assemble(src, rows, profile="rig", name="b3_fox")

        def fake_find(_rgb, _q):
            return whole_m.astype(np.uint8) * 255

        def fake_matte(crop):
            m = (np.abs(crop.astype(int) - np.array([210, 110, 35])).max(axis=2) < 60).astype(np.float32)
            return m, m

        with tempfile.TemporaryDirectory() as td:
            res = layer_rounds.whole_thing(
                src,
                seen.astype(np.uint8) * 255,
                {"name": "fox", "say": "red fox", "cover_mask": cov},
                emptied={"cover_mask": cov, "candidates": [{"id": "cand1", "joined_rgb": emptied, "edit_mask": cov.astype(np.uint8) * 255}]},
                pick="cand1",
                find_fn=fake_find,
                outline=whole_m,
                dest=td,
            )
            self.assertTrue(res["accepted"])
            self.assertEqual(res["full_rgba"][95, 137, 3], 255)
            # Finished fox has bright sunlit orange over the island (no dark square sticker!)
            self.assertGreater(int(res["full_rgba"][95, 137, 0]), 180)

        # Verify layer_work creates resting fox_seen layer and keeps rest_error == 0
        from unittest import mock

        with tempfile.TemporaryDirectory() as td, mock.patch("layer_rounds.whole_thing", return_value=res):
            out_set, report = layer_work.run(lset, src, "whole", "fox", dest=td)
            self.assertEqual(report["rest"]["max"], 0)
            # Finished fox layer itself is sunlit orange at the island
            self.assertGreater(int(out_set.get("fox").rgba[95, 137, 0]), 180)
            # The dark source pixels lie in a correction that is there only at rest
            self.assertEqual(corrected(out_set, 95, 137), (80, 40, 20))


class TestCrumbsAndPixelArtB4(unittest.TestCase):
    def test_drop_loose_crumbs_removes_stray_specks_and_preserves_rest(self):
        h, w = 128, 128
        src = np.full((h, w, 3), (200, 200, 200), dtype=np.uint8)
        src[24:96, 24:96] = (120, 70, 40)
        # 3 detached stray 2x2 black specks outside the chest
        src[110:112, 110:112] = (10, 10, 10)
        src[115:117, 102:104] = (10, 10, 10)
        alpha = np.zeros((h, w), dtype=np.uint8)
        alpha[24:96, 24:96] = 255
        alpha[110:112, 110:112] = 255
        alpha[115:117, 102:104] = 255

        clean_a, info = layer_cleanup.drop_loose_crumbs(alpha)
        self.assertEqual(info["dropped_components"], 2)
        self.assertEqual(info["dropped_pixels"], 8)
        self.assertEqual(int(clean_a[110, 110]), 0)
        self.assertEqual(int(clean_a[60, 60]), 255)

    def test_pixel_art_snap_puts_painted_part_on_source_grid_and_palette(self):
        # Made 128x128 pixel-art picture on exact 4x4 grid with 4-colour palette
        h, w, s = 128, 128, 4
        pal = [
            (220, 224, 232),  # light stone bg
            (24, 24, 32),     # dark outline
            (150, 88, 46),    # oak wood
            (116, 124, 140),  # iron strap
        ]
        src = np.zeros((h, w, 3), dtype=np.uint8)
        src[:, :] = pal[0]
        # Checkerboard stone tiles on 4x4 grid
        for gy in range(0, h, s):
            for gx in range(0, w, s):
                if ((gx // s) + (gy // s)) % 2 == 0:
                    src[gy:gy + s, gx:gx + s] = pal[0]
                else:
                    src[gy:gy + s, gx:gx + s] = pal[3]
        # Chest body [32:96, 24:104] in oak + dark outline on exact 4x4 grid
        src[32:96, 24:104] = pal[1]
        src[36:92, 28:100] = pal[2]
        src[36:92, 56:64] = pal[3]

        # Cover on right half [40:96, 68:104]
        cov = np.zeros((h, w), dtype=bool)
        cov[40:96, 68:104] = True

        # Blurry smooth painted draft (off-palette gradients & anti-aliased edges) on the right half
        painted = src.copy()
        for y in range(40, 96):
            for x in range(68, 104):
                t = (x - 68) / 36.0
                painted[y, x] = (
                    int(round(150 * (1 - 0.3 * t))),
                    int(round(88 * (1 - 0.2 * t))),
                    int(round(46 + 15 * t)),
                )
        alpha_soft = np.zeros((h, w), dtype=np.uint8)
        alpha_soft[32:96, 24:104] = 255
        alpha_soft[40:96, 102:104] = 140  # soft anti-aliased edge

        snapped_rgb, snapped_a, info = lffp.snap_painted_pixel_art(
            src, painted, cov, alpha=alpha_soft, exclude_mask=cov, pixel_art=True
        )
        self.assertTrue(info["applied"])
        self.assertEqual(info["grid_size"], 4)
        # A painted cell takes a colour of the source palette where one is near, and keeps the draft's own where none is
        from checks import colour
        import pixel_layers

        lab = lambda rows: colour.srgb_to_lab(np.asarray(rows, np.uint8)[None], scale="byte")[0]  # noqa: E731
        got = np.unique(snapped_rgb[cov].reshape(-1, 3), axis=0)
        far = np.linalg.norm(lab(got)[:, None] - lab(pal)[None], axis=2).min(axis=1)
        self.assertTrue(((far == 0) | (far > pixel_layers.NEAR)).all())
        self.assertTrue((far == 0).any())
        # Alpha is strictly binary 0 or 255 (zero soft halo)
        self.assertTrue(set(np.unique(snapped_a).tolist()).issubset({0, 255}))
        # Every 4x4 cell inside cov is spatially uniform (strictly on grid)
        for y0 in range(40, 96, s):
            for x0 in range(68, 104, s):
                cell = snapped_rgb[y0:y0 + s, x0:x0 + s]
                self.assertTrue((cell == cell[0, 0]).all(), f"cell ({x0},{y0}) not uniform on 4x4 grid")


class TestUnifiedRoundsWholeAndMends(unittest.TestCase):
    def test_whole_matte_cannot_open_opaque_paint_inside_the_outline(self):
        picture = np.full((72, 80, 3), 215, np.uint8)
        target = np.zeros((72, 80), bool)
        target[12:61, 10:71] = True
        picture[target] = (31, 22, 15)
        cover = np.zeros_like(target)
        cover[43:60, 21:49] = True
        source = picture.copy()
        source[cover] = (173, 200, 171)
        openings = np.zeros_like(target)
        openings[30:34, 35:38] = True
        picture[openings] = 215

        def empty_matte(items, **_):
            for item in items:
                with Image.open(item["trimap"]) as guide:
                    Image.new("L", guide.size, 0).save(item["out_mask"])

        with mock.patch.object(layer_rounds, "_run_segment_specs",
                               return_value={"target": [target], "open_0": [openings]}), \
             mock.patch.object(layer_matte, "vitmatte", side_effect=empty_matte) as matte:
            opts = dict(behind_rgb=picture, openings=[{"mask": openings}])
            result = layer_rounds.whole_thing(source, target & ~cover, {"name": "cabinet", "cover_mask": cover}, **opts)
            hard = layer_rounds.whole_thing(source, target & ~cover, {"name": "cabinet", "cover_mask": cover},
                                           pixel_art=True, **opts)
        matte.assert_called_once()
        alpha = result["full_rgba"][..., 3]
        self.assertEqual(alpha[28, 30], 255)
        self.assertEqual(alpha[12, 30], 0)
        self.assertFalse(alpha[openings].any())
        np.testing.assert_array_equal(hard["full_rgba"][..., 3], (target & ~openings) * 255)

    def test_a_find_that_only_touches_the_seen_part_is_not_the_thing(self):
        y, x = np.mgrid[:200, :300]
        box = lambda a, b, c, d: (x >= a) & (x < c) & (y >= b) & (y < d)  # noqa: E731
        target, cover, neighbour = box(65, 62, 131, 160), box(90, 72, 170, 160), box(181, 58, 242, 164)
        behind = np.where((target | neighbour)[..., None], (146, 99, 52), (180, 180, 190)).astype(np.uint8)
        picture = behind.copy()
        picture[cover] = (55, 45, 115)
        both = neighbour | box(65, 62, 66, 63)
        for finds, kept in (([target, neighbour], True), ([target, both], True), ([both], False)):
            with tempfile.TemporaryDirectory() as tmp:
                got = layer_rounds.whole_thing(picture, target & ~cover, {"name": "cupboard", "cover_mask": cover}, behind_rgb=behind, unattended=True,
                                               find_fn=lambda *_, finds=finds: finds, stop_at="outline", dest=tmp, seam="off")
                self.assertEqual(got["status"], "outline" if kept else "not_done")
                if kept:
                    with Image.open(got["outline"]) as im:
                        np.testing.assert_array_equal((np.asarray(im) & layer_rounds.OUTLINE_THING) > 0, target)

    def test_supplied_whole_matte_accepts_region_edits(self):
        rgb = np.full((32, 32, 3), 180, dtype=np.uint8)
        cover = np.zeros(rgb.shape[:2], bool)
        cover[14:22, 10:25] = True
        matte = np.zeros(cover.shape, np.uint8)
        matte[10:26, 5:20] = 205
        cut = np.zeros_like(cover)
        cut[10, 5] = True
        result = layer_rounds.whole_thing(rgb, np.zeros_like(cover), {"name": "panel", "cover_mask": cover},
                                          behind_rgb=rgb, outline=matte, exclude=[{"mask": cut}])
        matte[cut] = 0
        np.testing.assert_array_equal(result["full_rgba"][..., 3], matte)

    def test_mend1_measured_cover_rim_painted_over_and_rest_kept_exact(self):
        # Made 140x180 picture: light stone wall, brown wooden chest [30:110, 20:160],
        # grey barrel cover [40:115, 95:165] with a 5-px black ink outline + contact shade
        # at x=90..95 that lies OUTSIDE cover_mask inside chest's seen mask.
        h, w = 140, 180
        src = np.full((h, w, 3), (210, 210, 210), dtype=np.uint8)
        src[30:110, 20:160] = (155, 92, 48)          # clean oak chest
        cov = np.zeros((h, w), dtype=bool)
        cov[40:115, 95:165] = True
        src[cov] = (90, 65, 50)                      # barrel cover
        src[40:110, 90:95] = (18, 16, 16)            # 5-px black barrel outline inside chest's seen rim!

        seen = np.zeros((h, w), dtype=bool)
        seen[30:110, 20:160] = True
        seen &= ~cov

        # Emptied picture cleanly paints oak over both cover AND the 5-px black outline rim
        emptied = np.full((h, w, 3), (210, 210, 210), dtype=np.uint8)
        emptied[30:110, 20:160] = (155, 92, 48)

        rows = [
            {"name": "background", "role": "scene", "mask": np.ones((h, w), dtype=bool)},
            {"name": "chest", "role": "object", "mask": seen},
            {"name": "barrel", "role": "object", "mask": cov},
        ]
        lset, _ = layer_fields.assemble(src, rows, profile="rig", name="mend1_rim")
        whole_m = np.zeros((h, w), dtype=bool)
        whole_m[30:110, 20:160] = True

        with tempfile.TemporaryDirectory() as td:
            res = layer_rounds.whole_thing(
                src,
                seen.astype(np.uint8) * 255,
                {"name": "chest", "say": "oak chest", "cover_mask": cov},
                emptied={"cover_mask": cov, "candidates": [{"id": "c1", "joined_rgb": emptied}]},
                pick="c1",
                find_fn=lambda _r, _q: whole_m.astype(np.uint8) * 255,
                outline=whole_m,
                dest=td,
            )
            self.assertTrue(res["accepted"])
            self.assertTrue(res["prepared"]["take_draft"][70, 92])
            # Finished chest has clean oak (155, 92, 48) on the rim — black outline is GONE!
            self.assertGreater(int(res["full_rgba"][70, 92, 0]), 140)
            from unittest import mock
            with mock.patch("layer_rounds.whole_thing", return_value=res):
                out_set, report = layer_work.run(lset, src, "whole", "chest", dest=td)
            self.assertEqual(report["rest"]["max"], 0)
            self.assertGreater(int(out_set.get("chest").rgba[70, 92, 0]), 140)
            self.assertEqual(corrected(out_set, 70, 92), (18, 16, 16))
            out_set.get("barrel").visible = False           # its outline leaves with it
            self.assertGreater(int(out_set.composite()[70, 92, 0]), 140)

    def test_mend2_close_hidden_interiors_independent_of_finder_score(self):
        # Made 160x160 picture: dark stone ground (50, 55, 60) beside an arched window [20:140, 25:135]
        # with a bright doorway interior [50:140, 62:98] (245, 240, 232) behind a cover.
        # Cutout gives half values (0.35) on the top and 0.0 on the lower doorway — NOT matching
        # the dark stone ground beside the arch! Must close solid to 1.0 even without finder core.
        h, w = 160, 160
        pic = np.full((h, w, 3), (50, 55, 60), dtype=np.uint8)
        pic[20:140, 25:135] = (195, 160, 70)         # stained glass frame
        pic[50:140, 62:98] = (245, 240, 232)         # bright pale doorway
        cov = np.zeros((h, w), dtype=bool)
        cov[45:140, 58:102] = True

        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[20:140, 25:135] = 1.0
        alpha[50:80, 62:98] = 0.35                   # half-value pink ghost at top
        alpha[80:140, 62:98] = 0.0                   # zero-alpha cutout hole below

        closed_a, closed_px = layer_matte.close_hidden_interiors(pic, alpha, cov)
        self.assertGreater(closed_px, 2500)
        self.assertEqual(float(closed_a[65, 80]), 1.0)
        self.assertEqual(float(closed_a[110, 80]), 1.0)

        # Control: if the interior shows the SAME dark stone ground (50, 55, 60) seen beside the thing,
        # it is a real opening and MUST stay open!
        pic_open = pic.copy()
        pic_open[50:140, 62:98] = (52, 56, 61)
        still_open, closed_open = layer_matte.close_hidden_interiors(pic_open, alpha, cov)
        self.assertEqual(closed_open, 0)
        self.assertLess(float(still_open[110, 80]), 0.1)

        # Control 2: explicit caller `openings` stays open even when interior differs from ground
        op = np.zeros((h, w), dtype=bool)
        op[50:140, 62:98] = True
        kept_open, closed_op = layer_matte.close_hidden_interiors(pic, alpha, cov, openings=op)
        self.assertEqual(closed_op, 0)
        self.assertEqual(float(kept_open[110, 80]), 0.0)

        # Control 3: half-value dip inside a continuous painted surface closes solid even if
        # a minor patch of the outer ground happens to share that pale lightness.
        pic_dip = pic.copy()
        pic_dip[0:18, 0:25] = (245, 240, 232)        # minor bright highlight patch outside
        alpha_dip = np.zeros((h, w), dtype=np.float32)
        alpha_dip[20:140, 25:135] = 1.0
        alpha_dip[65:95, 70:90] = 0.50               # half-value dip inside continuous doorway
        closed_dip, n_dip = layer_matte.close_hidden_interiors(pic_dip, alpha_dip, cov)
        self.assertGreaterEqual(n_dip, 600)
        self.assertEqual(float(closed_dip[80, 80]), 1.0)

    def test_ground_coloured_aperture_is_not_painted_solid(self):
        pic = np.full((96, 96, 3), 90, dtype=np.uint8)
        alpha = np.zeros((96, 96), dtype=np.uint8)
        alpha[16:80, 16:80] = 255
        alpha[39:53, 39:53] = 0
        cover = np.zeros_like(alpha, dtype=bool)
        cover[35:56, 35:56] = True
        result, filled = layer_matte.close_hidden_interiors(pic, alpha, cover)
        self.assertEqual(filled, 0)
        np.testing.assert_array_equal(result, alpha)

    def test_whole_thing_supports_choose_patch_places_behind_rgb_and_multicover(self):
        from unittest import mock

        h, w = 100, 120
        src = np.full((h, w, 3), (200, 200, 200), dtype=np.uint8)
        src[20:80, 20:100] = (170, 70, 50)
        cov1 = np.zeros((h, w), dtype=bool)
        cov1[30:80, 55:80] = True
        cov2 = np.zeros((h, w), dtype=bool)
        cov2[30:80, 80:102] = True
        src[cov1] = (40, 120, 40)
        src[cov2] = (40, 60, 160)
        seen = np.zeros((h, w), dtype=bool)
        seen[20:80, 20:100] = True
        seen &= ~(cov1 | cov2)

        clean_full = np.full((h, w, 3), (200, 200, 200), dtype=np.uint8)
        clean_full[20:80, 20:100] = (170, 70, 50)
        alt_full = clean_full.copy()
        alt_full[30:80, 80:100] = (175, 75, 55)

        # 1. status="choose" with patch-only candidate materialization
        patch_box = (50, 25, 105, 85)
        patch_rgb = clean_full[25:85, 50:105].copy()
        patch_m = np.full((60, 55), 255, dtype=np.uint8)
        fake_fill = {
            "status": "choose",
            "proposal": None,
            "image": None,
            "candidates": [
                {"id": "whole_1", "mode": "whole", "seed": 17, "patch": patch_rgb, "patch_mask": patch_m, "patch_box": patch_box},
                {"id": "tight_1", "mode": "tight", "seed": 17, "image": alt_full, "mask": (cov1 | cov2).astype(np.uint8) * 255},
            ],
        }
        with tempfile.TemporaryDirectory() as td, mock.patch("layer_fill_shared.fill_behind", return_value=fake_fill):
            ch = layer_rounds.whole_thing(
                src, seen, {"name": "box", "say": "red box", "cover_mask": cov1 | cov2},
                unattended=False, dest=td,
            )
            self.assertEqual(ch["status"], "choose")
            self.assertEqual(ch["candidates"], ["whole_1", "tight_1"])
            self.assertTrue(Path(ch["peel_state"]).is_file())
            self.assertTrue(Path(ch["candidates_sheet"]).is_file())

            # 2. Re-pick with `emptied=` and `places=` (no new fill!)
            whole_m = np.zeros((h, w), dtype=bool)
            whole_m[20:80, 20:100] = True
            done = layer_rounds.whole_thing(
                src, seen, {"name": "box", "say": "red box"},
                emptied=ch["peel_state"],
                pick="whole_1",
                places=[{"box": [78, 28, 102, 82], "candidate": "tight_1"}],
                find_fn=lambda _r, _q: whole_m.astype(np.uint8) * 255,
                outline=whole_m,
                dest=td,
            )
            self.assertTrue(done["accepted"])
            self.assertTrue(done["facts"]["reused_emptied"])
            self.assertEqual(done["facts"]["places"][0]["candidate"], "tight_1")

            # 3. behind_rgb direct ground takeover (no new fill!)
            took = layer_rounds.whole_thing(
                src, seen, {"name": "box", "say": "red box", "cover_mask": cov1 | cov2},
                behind_rgb=clean_full,
                find_fn=lambda _r, _q: whole_m.astype(np.uint8) * 255,
                outline=whole_m,
                dest=td,
            )
            self.assertTrue(took["accepted"])
            self.assertTrue(took["facts"]["reused_ground"])

    def test_proposal_walks_across_a_wide_ramp_but_not_a_faint_halo(self):
        from types import SimpleNamespace
        import layerset

        stack = layerset.LayerSet(190, 90)
        target = np.zeros((90, 190, 4), np.uint8)
        target[:24, :32, 3] = 255
        ramp = np.zeros_like(target)
        ramp[:24, 32:92, 3] = np.linspace(14, 250, 60, dtype=np.uint8)
        ramp[:24, 92:104, 3] = 255
        far = np.zeros_like(target)
        far[18:23, 30:151, 3] = 2
        far[12:42, 151:176, 3] = 255
        stack.add("target", target)
        stack.add("wide", ramp)
        stack.add("far", far)
        stack.add("hidden", ramp, opacity=0)
        work = SimpleNamespace(layers=stack, old=stack.get("target"), name="target")
        support, hits = layer_work._touching_support(work, layer_work.cover(stack, "target") >= 1)
        self.assertEqual(hits, ["wide"])
        self.assertTrue(support[10, 100])
        self.assertFalse(support[18, 155])

    def test_soft_seam_does_not_take_another_objects_visible_pixels(self):
        from unittest.mock import patch
        import layerset

        stack = layerset.LayerSet(140, 80)
        ground = np.full((80, 140, 4), 230, np.uint8)
        ground[..., 3] = 255
        neighbour = np.zeros_like(ground)
        neighbour[24:54, 63:76] = (15, 125, 230, 255)
        target = np.zeros_like(ground)
        target[20:60, :25] = (170, 35, 50, 255)
        cover = np.zeros_like(ground)
        cover[15:65, 25:85, :3] = (235, 200, 30)
        cover[15:65, 25:85, 3] = np.linspace(5, 250, 60, dtype=np.uint8)
        cover[15:65, 85:120] = (235, 200, 30, 255)
        cover[18:20, 120:132] = (235, 200, 30, 20)
        cover[15:65, 132:140] = (235, 200, 30, 255)
        stack.add("ground", ground, role="background")
        stack.add("receiver", neighbour)
        stack.add("target", target)
        stack.add("cover", cover)
        src = stack.composite()
        draft = src[..., :3].copy()
        draft[20:60, :120] = (170, 35, 50)
        found = np.zeros(target.shape[:2], np.uint8)
        found[20:60, :120] = 255
        real_whole = layer_rounds.whole_thing

        def outline(*args, **kwargs):
            kwargs["find_fn"] = lambda *_: found
            result = real_whole(*args, **kwargs)
            self.assertTrue(result["cover_mask"][35, 100])
            self.assertFalse(result["cover_mask"][:, 132:].any())
            return result

        with (patch.object(layer_rounds, "whole_thing", side_effect=outline),
              patch.object(layer_matte, "refine", side_effect=guided_test_alpha)):
            out, _ = layer_work.run(stack, src, "whole", "target", covers=["cover"],
                                    behind_rgb=draft, pixel_art=False, exclude=[{"mask": neighbour[..., 3]}])
        np.testing.assert_array_equal(out.composite(), src)
        np.testing.assert_array_equal(out.get("receiver").rgba, neighbour)
        self.assertFalse(out.get("target").alpha[28:50, 64:74].any())
        self.assertTrue((out.get("target").alpha[28:50, 28:63] == 255).all())

    def test_whole_notes_where_translucent_rest_leaves_a_seam(self):
        from unittest.mock import patch
        import layerset

        stack = layerset.LayerSet(72, 48)
        ground = np.full((48, 72, 4), (190, 180, 160, 120), np.uint8)
        target = np.zeros_like(ground)
        target[12:36, 8:24] = (155, 74, 43, 255)
        cover = np.zeros_like(ground)
        cover[12:36, 24:40] = (61, 35, 14, 100)
        cover[12:36, 40:60] = (61, 35, 14, 255)
        stack.add("ground", ground, role="background")
        stack.add("target", target)
        stack.add("cover", cover)
        source = stack.composite()
        full = target.copy()
        full[12:36, 24:60] = (155, 74, 43, 255)
        seam = np.zeros(ground.shape[:2], bool)
        seam[12:36, 24:40] = True
        out, report = layer_work.run(stack, source, "whole", "target", covers=["cover"],
                                     behind_rgb=full[..., :3], mask=full[..., 3], dest=None)
        np.testing.assert_array_equal(out.composite(), source)
        self.assertFalse(out.get("target").alpha[12:36, 24:40].any())
        note, = report["whole"]["notes"]
        self.assertIn("pixels of target", note)
        self.assertIn("translucent", note)
        self.assertEqual(layer_work.words(stack, out, report).count(note), 1)

    def test_soft_cover_edges_1_3_10_px_and_adjacent_covers_leave_no_crack(self):
        from unittest import mock
        import layerset

        h, w = 100, 180
        bg_col = np.array([210, 210, 210], dtype=np.uint8)
        bar_col = np.array([150, 95, 45], dtype=np.uint8)
        cov_col = np.array([230, 150, 25], dtype=np.uint8)

        clean = np.full((h, w, 3), bg_col, dtype=np.uint8)
        clean[30:70, 20:155] = bar_col
        bar_mask = np.zeros((h, w), dtype=bool)
        bar_mask[30:70, 20:155] = True

        # 1. Single cover with soft edge of 1, 3, and 10 pixels between seen bar and solid cover
        for soft in (1, 3, 10):
            with self.subTest(soft=soft):
                lset = layerset.LayerSet(w, h)
                rest_rgba = np.zeros((h, w, 4), dtype=np.uint8)
                rest_rgba[..., :3] = bg_col
                rest_rgba[..., 3] = 255

                # Seen bar ends at x=60; cover's soft edge ramps over x=60..60+soft, solid at x>=60+soft
                bar_rgba = np.zeros((h, w, 4), dtype=np.uint8)
                bar_rgba[30:70, 20:60, :3] = bar_col
                bar_rgba[30:70, 20:60, 3] = 255
                cov_rgba = np.zeros((h, w, 4), dtype=np.uint8)
                cov_rgba[15:85, 60 + soft:145, :3] = cov_col
                cov_rgba[15:85, 60 + soft:145, 3] = 255
                for step_i in range(soft):
                    a_val = max(1, min(254, int(round(255.0 * (step_i + 1) / (soft + 1)))))
                    cov_rgba[15:85, 60 + step_i, :3] = cov_col
                    cov_rgba[15:85, 60 + step_i, 3] = a_val

                lset.add("rest", rest_rgba, z=0, role="background")
                lset.add("bar", bar_rgba, z=1, role="element")
                lset.add("cloth", cov_rgba, z=2, role="element")
                src = lset.composite()[..., :3]

                orig_wt = layer_rounds.whole_thing

                def _wt(*a, **kw):
                    kw["find_fn"] = lambda _r, _q: bar_mask.astype(np.uint8) * 255
                    return orig_wt(*a, **kw)

                with (tempfile.TemporaryDirectory() as td,
                      mock.patch("layer_rounds.whole_thing", side_effect=_wt),
                      mock.patch.object(layer_matte, "refine", side_effect=guided_test_alpha)):
                    out_set, report = layer_work.run(lset, src, "whole", "bar", behind_rgb=clean, dest=td)

                self.assertEqual(report["rest"]["max"], 0)
                bar_out = out_set.get("bar")
                # Every single pixel across the soft band (x=60..60+soft) and solid cover is opaque (zero crack!)
                self.assertTrue((bar_out.alpha[40:60, 25:140] == 255).all(), f"crack left for soft={soft}")
                self.assertTrue([la for la in out_set.layers if out_set.rest_patch_carrier(la) in ("bar", "cloth")])

        # 2. Two adjacent covers with a soft gap >15 px away from seen (p04_explorer skirt thread case)
        lset = layerset.LayerSet(w, h)
        rest_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rest_rgba[..., :3] = bg_col
        rest_rgba[..., 3] = 255
        bar_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        bar_rgba[30:70, 20:55, :3] = bar_col
        bar_rgba[30:70, 20:55, 3] = 255
        cov1 = np.zeros((h, w, 4), dtype=np.uint8)
        cov1[15:85, 55:85, :3] = cov_col
        cov1[15:85, 55:85, 3] = 255
        cov1[15:85, 85:88, :3] = cov_col
        cov1[15:85, 85:88, 3] = 90           # soft edge 30+ px away from seen bar!
        cov2 = np.zeros((h, w, 4), dtype=np.uint8)
        cov2[15:85, 88:145, :3] = (50, 120, 60)
        cov2[15:85, 88:145, 3] = 255
        lset.add("rest", rest_rgba, z=0, role="background")
        lset.add("bar", bar_rgba, z=1, role="element")
        lset.add("rope", cov2, z=2, role="element")
        lset.add("pouch", cov1, z=3, role="element")
        src = lset.composite()[..., :3]

        orig_wt = layer_rounds.whole_thing

        def _wt2(*a, **kw):
            kw["find_fn"] = lambda _r, _q: bar_mask.astype(np.uint8) * 255
            return orig_wt(*a, **kw)

        with (tempfile.TemporaryDirectory() as td,
              mock.patch("layer_rounds.whole_thing", side_effect=_wt2),
              mock.patch.object(layer_matte, "refine", side_effect=guided_test_alpha)):
            out_set, report = layer_work.run(lset, src, "whole", "bar", covers=["pouch", "rope"], behind_rgb=clean, dest=td)

        self.assertEqual(report["rest"]["max"], 0)
        # All 3 soft-edge columns between pouch and rope (x=85..88, 30 px from seen) are solid 255!
        self.assertTrue((out_set.get("bar").alpha[40:60, 84:90] == 255).all())
        from layer_move import Stack
        with tempfile.TemporaryDirectory() as td:
            parts = json.loads(out_set.export_parts(td).read_text())["parts"]
        self.assertEqual(next(p for p in parts if p["name"] == "pouch_draft_rest")["seen_of"], "pouch")
        self.assertEqual(out_set.export_label(out_set.get("pouch_draft_rest")), "pouch_draft_rest (rest only)")
        view = Stack(out_set)
        patch_at_rest, _ = view.moved("pouch_draft_rest", {})
        self.assertTrue(patch_at_rest[..., 3].any())
        patch_moved, _ = view.moved("pouch_draft_rest", {}, shift={view.top("pouch"): (13, 0)})
        self.assertFalse(patch_moved[..., 3].any())


class HiddenAgain(unittest.TestCase):
    def test_hidden_again_replaces_the_correction_of_the_earlier_draft(self):
        """One cover has one correction. A new draft makes it anew, and it goes when nothing needs it."""
        from scipy.ndimage import gaussian_filter
        from test_removal_drafts import Card
        import layer_cleanup

        size = 128
        y, x = np.mgrid[:size, :size]
        u8 = lambda v: np.rint(v).clip(0, 255).astype(np.uint8)  # noqa: E731
        ground = np.dstack([120 + x // 4, 150 - y // 4, 110 + (x + y) // 8]).astype(float)
        box = (x >= 30) & (x < 100) & (y >= 40) & (y < 105)
        ball = (x - 62) ** 2 + (y - 44) ** 2 < 400
        for soft in (1.2, 0):
            sb, sl = (gaussian_filter(m.astype(float), soft) if soft else m.astype(float) for m in (box, ball))
            clean = ground * (1 - sb[..., None]) + np.array([180, 120, 60]) * sb[..., None]
            picture = u8(clean * (1 - sl[..., None]) + np.array([60, 70, 160]) * sl[..., None])
            layers = layerset.LayerSet(size, size, profile="scene")
            layers.add("wall", np.dstack([u8(ground), np.full((size, size), 255, np.uint8)]), z=0., role="background")
            layers.add("box", np.dstack([np.full((size, size, 3), (180, 120, 60), np.uint8), np.where(u8(sl * 255) == 255, 0, u8(sb * 255))]), z=1.)
            layers.add("ball", np.dstack([np.full((size, size, 3), (60, 70, 160), np.uint8), u8(sl * 255)]), z=2.)
            layers.tree = {"parts": [{"name": n, "word": n, "role": "scene" if n == "wall" else "object", "parent": None}
                                     for n in ("wall", "box", "ball")], "orders": []}
            layer_cleanup.restore_exact(layers, picture)
            found = lambda rgb, specs, **kw: {q: [box.astype(np.float32)] if q == "target" else [] for q in specs}  # noqa: E731

            def matte(jobs, **kw):
                for _, rows in jobs:
                    for r in rows:
                        r["alpha"] = sb.astype(np.float32)
                return [{} for _ in jobs]

            with (self.subTest(soft=soft), tempfile.TemporaryDirectory() as td, mock.patch.object(layer_rounds, "_run_segment_specs", found),
                  mock.patch.object(layer_matte, "refine", matte)):
                draft = u8(clean + np.array([7, 3, -6]) * bool(soft))
                out, _ = layer_work.run(layers, picture, "whole", "box", covers=["ball"], behind_rgb=draft, dest=Path(td) / "a", seam="auto")
                corrections = [la for la in out.layers if la.extra.get("rest_delta")]
                self.assertEqual([la.name for la in corrections], ["ball_draft_rest"] if soft else [])
                if not soft:                            # one that an older draft left behind, with nothing to correct
                    pos = tuple(np.array(v) for v in ([44, 44], [60, 61]))
                    old = layer_cleanup.rest_patch(out, out.get("ball"), pos, picture[pos], top=True, suffix="draft_rest")
                    old.extra["rest_delta"] = {"box": list(old.bbox()), "pixels": np.zeros((1, 2, 3), np.int16)}
                again, told = layer_work.run(out, picture, "hidden", "box", runner=Card(Path(td) / "c", draft), dest=Path(td) / "b")
                self.assertEqual([la.name for la in again.layers if la.extra.get("rest_delta")], ["ball_draft_rest"] if soft else [])
                self.assertEqual({p["name"] for p in again.tree["parts"]}, set(again.names()))
                self.assertFalse(set(told["new"]) & set(told["changed"]))
                self.assertLessEqual(set(told["changed"]), set(again.names()))
                self.assertLessEqual(told["rest"]["max"], 1)


class WhatLeavesAndStays(unittest.TestCase):
    def test_fingers_a_cutout_is_half_sure_of_stay_with_the_hand(self):
        plate = np.zeros((400, 400), bool)
        plate[100:200, 60:340] = True
        cover = np.where(plate, 1, 0).astype(np.float32)
        cover[200:260, 100:300] = np.linspace(.95, .2, 200)         # one hand, of which the cutout is less and less sure
        cover[60:100, 200:203] = .4                                 # a loose thread of the plate
        found = layer_matte.loose(np.zeros((400, 400, 3), np.uint8), [plate], [((slice(0, 400), slice(0, 400)), cover)])
        self.assertLess(found[204:, :].mean(), .001)
        self.assertGreater(found[62:98, 200:203].mean(), .95)

    def test_hair_that_hangs_on_what_stays_does_not_leave_with_the_thing_beside_it(self):
        thing, head = np.zeros((400, 400), bool), np.zeros((400, 400), bool)
        thing[100:300, 200:300], head[100:300, 40:150] = True, True
        cover = np.where(thing, 1, 0).astype(np.float32)
        cover[120:123, 156:180] = cover[150:153, 170:200] = cover[200:203, 150:200] = .6      # of the head, of the thing, and one that meets both
        seen = [((slice(0, 400), slice(0, 400)), cover)]
        found = layer_matte.loose(np.zeros((400, 400, 3), np.uint8), [thing], seen, [head])
        self.assertEqual([0, 1, 1], [round(found[y:y + 3, x0:x1].mean()) for y, x0, x1 in ((120, 158, 178), (150, 172, 198), (200, 152, 198))])
        self.assertTrue(layer_matte.loose(np.zeros((400, 400, 3), np.uint8), [thing], seen)[121, 170])

    def test_dark_islands_in_the_shade_that_leaves_go_along(self):
        import layer_paint

        gone = np.zeros((1000, 1000), bool)
        gone[200:700, 200:700] = True
        shade = gone.copy()
        shade[:, 200:300] = False                                   # the thing itself
        speck, notch = np.zeros_like(gone), np.zeros_like(gone)
        speck[300:360, 400:404], speck[500, 500], notch[450:452, 600:700] = True, True, True
        lit = np.zeros_like(gone)
        lit[550:650, 450:550] = True                                # a place the shade leaves out
        own = np.zeros_like(gone)
        own[400:404, 240:244] = True                                # an opening in the thing, not in its shade
        out = speck | notch | lit | own
        found = layer_paint._islands(gone & ~out, shade & ~out)
        self.assertTrue(found[speck].all())
        self.assertGreater(found[notch].mean(), .95)                # a slit that runs out at the side
        self.assertFalse(found[lit | own | ~gone].any())


if __name__ == "__main__":
    unittest.main()
