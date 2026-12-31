"""Offline contract, geometry, seam-exactness, TSJ, and CLI tests for tools/artpipe/autotile.py."""

import json
import contextlib
import io
from unittest import mock
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import autotile  # noqa: E402
import contract  # noqa: E402
import main  # noqa: E402


def _border_matched_swatch(width: int, height: int, seed_offset: int = 0, alpha: int = 255) -> Image.Image:
    """Create a non-trivial textured swatch whose opposite borders match pixel-exactly.

    Specifically: col 0 == col (width-1) and row 0 == row (height-1), so placing any
    adjacent pair of tiles tests exact pixel equality across their shared seam.
    """
    yy = np.arange(height, dtype=np.float64)[:, None]
    xx = np.arange(width, dtype=np.float64)[None, :]
    # Cosine of 2*pi*i/(N-1) equals 1 at both i=0 and i=N-1, making opposite edges identical.
    cx = np.cos(2.0 * np.pi * xx / max(width - 1, 1))
    cy = np.cos(2.0 * np.pi * yy / max(height - 1, 1))
    r = np.clip(110 + seed_offset * 35 + 45 * cx + 25 * cy, 0, 255).astype(np.uint8)
    g = np.clip(140 - seed_offset * 30 + 30 * cy - 20 * cx, 0, 255).astype(np.uint8)
    b = np.clip(90 + seed_offset * 40 + 35 * cx * cy, 0, 255).astype(np.uint8)
    a = np.full((height, width), alpha, dtype=np.uint8)
    rgba = np.stack([r, g, b, a], axis=-1)
    assert np.array_equal(rgba[:, 0], rgba[:, -1])
    assert np.array_equal(rgba[0, :], rgba[-1, :])
    return Image.fromarray(rgba, mode="RGBA")


def _border_matched_mask(width: int, height: int) -> Image.Image:
    """Create a non-uniform grayscale mask with identical opposing edges."""
    yy = np.arange(height, dtype=np.float64)[:, None]
    xx = np.arange(width, dtype=np.float64)[None, :]
    cx = np.cos(2.0 * np.pi * xx / max(width - 1, 1))
    cy = np.cos(2.0 * np.pi * yy / max(height - 1, 1))
    gray = np.clip(128.0 + 95.0 * cx * cy, 0, 255).astype(np.uint8)
    assert np.array_equal(gray[:, 0], gray[:, -1])
    assert np.array_equal(gray[0, :], gray[-1, :])
    return Image.fromarray(gray, mode="L")


class AutotileContractTests(unittest.TestCase):
    def test_module_contract_and_describe(self):
        self.assertTrue(callable(autotile.validate))
        self.assertTrue(callable(autotile.autotile))
        self.assertEqual(set(autotile.REQUIRED.split()), {"input", "transition"})
        fields = set(autotile.FIELDS.split())
        self.assertTrue(
            {"input", "transition", "mask", "mode", "tile_size", "margin", "spacing", "corner_rule"}.issubset(fields)
        )
        desc = contract.describe()["autotile"]
        self.assertEqual(desc["required"], ["input", "transition"])
        self.assertEqual(desc["fields"], autotile.FIELDS.split())
        self.assertEqual(desc["defaults"], autotile.DEFAULTS)

    def test_valid_preflight_configs(self):
        for job in (
            {"input": "a.png", "transition": "b.png"},
            {"id": "t1", "kind": "autotile", "seed": 7, "input": "@a", "transition": "@b", "mode": "edge16"},
            {"input": "a.png", "transition": "b.png", "mask": "m.png", "mode": "blob47", "tile_size": 32},
            {"input": "a.png", "transition": "b.png", "tile_size": [32, 48], "columns": 6},
            {"input": "a.png", "transition": "b.png", "margin": 2, "spacing": 4, "extrude": True},
            {"input": "a.png", "transition": "b.png", "corner_rule": "square", "border": 0.5, "feather": "hard"},
            {"input": "a.png", "transition": "b.png", "corner_rule": "bevel", "feather": "linear", "preview": False},
        ):
            with self.subTest(job=job):
                autotile.validate(job)

    def test_invalid_preflight_configs_rejected(self):
        bad_jobs = [
            "not-a-dict",
            {"input": "a.png", "transition": "b.png", "mode": "blob16"},
            {"input": "a.png", "transition": "b.png", "tile_size": 3},
            {"input": "a.png", "transition": "b.png", "tile_size": [32, 3]},
            {"input": "a.png", "transition": "b.png", "tile_size": [32]},
            {"input": "a.png", "transition": "b.png", "tile_size": True},
            {"input": "a.png", "transition": "b.png", "margin": -1},
            {"input": "a.png", "transition": "b.png", "margin": True},
            {"input": "a.png", "transition": "b.png", "spacing": -2},
            {"input": "a.png", "transition": "b.png", "columns": 0},
            {"input": "a.png", "transition": "b.png", "corner_rule": "chamfer"},
            {"input": "a.png", "transition": "b.png", "border": 0},
            {"input": "a.png", "transition": "b.png", "border": 0.51},
            {"input": "a.png", "transition": "b.png", "border": float("nan")},
            {"input": "a.png", "transition": "b.png", "border": True},
            {"input": "a.png", "transition": "b.png", "feather": "cubic"},
            {"input": "a.png", "transition": "b.png", "extrude": "yes"},
            {"input": "a.png", "transition": "b.png", "extrude": True, "margin": 0, "spacing": 2},
            {"input": "a.png", "transition": "b.png", "extrude": True, "margin": 1, "spacing": 1},
            {"input": "a.png", "transition": "b.png", "name": "   "},
            {"input": "a.png", "transition": "b.png", "preview": 1},
            {"input": "a.png", "transition": "b.png", "unknown_opt": 1},
        ]
        for job in bad_jobs:
            with self.subTest(job=job):
                with self.assertRaises(ValueError):
                    autotile.validate(job)

    def test_recipe_schema_and_offline_plan(self):
        recipe_path = ROOT / "workflows/artpipe/autotile.json"
        doc = json.loads(recipe_path.read_text(encoding="utf-8"))
        plan = main.plan(doc)
        self.assertTrue(plan["ok"])
        step = next(s for s in plan["steps"] if s["kind"] == "autotile")
        self.assertTrue(step["input"].startswith("@"))
        self.assertTrue(step["transition"].startswith("@"))
        needs = main.steer.dependencies([step], [])
        self.assertEqual(needs["packages"], ["PIL", "numpy"])
        self.assertFalse(needs["nodes"])
        self.assertFalse(needs["blender"])


class EvenLightTests(unittest.TestCase):
    def test_light_that_falls_off_leaves_no_grid(self):
        rng = np.random.default_rng(3)
        y, x = np.mgrid[:256, :256] / 255

        def swatch(tone):
            light = 1.25 - .5 * x - .3 * y
            return Image.fromarray(((np.array(tone) * light[..., None]) + rng.normal(0, 5, (256, 256, 1))).clip(0, 255).astype(np.uint8))

        def step(leaf):                      # from one tile to the same tile beside it
            pixels = np.asarray(Image.open(leaf).convert("RGB")).astype(float)[:64, :64]
            return abs(pixels[:, :4].mean() - pixels[:, -4:].mean())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            swatch((150, 110, 70)).save(folder / "a.png")
            swatch((60, 130, 60)).save(folder / "b.png")
            found = {}
            for even in (False, True):
                job = {"input": "a.png", "transition": "b.png", "tile_size": 64, "even_light": even}
                autotile.validate(job)
                found[even] = step(autotile.autotile(job, folder / str(even), lambda name: folder / name, None))
                self.assertEqual(json.loads((folder / str(even) / "autotile.json").read_text()).get("even_light", False), even)
            self.assertGreater(found[False], 15)
            self.assertLess(found[True], 4)
            holed = Image.open(folder / "a.png").convert("RGBA")
            holed.putpixel((3, 3), (0, 0, 0, 0))
            holed.save(folder / "a.png")
            with self.assertRaisesRegex(ValueError, "without transparency"):
                autotile.autotile(job, folder / "holed", lambda name: folder / name, None)
        with self.assertRaisesRegex(ValueError, "phototile first"):
            autotile.validate({**job, "signatures": [{"edges": dict.fromkeys("NESW", "base")}]})


class AutotileMaskAndGatingTests(unittest.TestCase):
    def test_all_256_masks_map_with_corner_gating(self):
        for mode, expected_count in (("edge16", 16), ("blob47", 47)):
            with self.subTest(mode=mode):
                canonical, lookup = autotile.build_mask_lookup(mode)
                self.assertEqual(len(canonical), expected_count)
                self.assertEqual(len(lookup), 256)
                # Every 8-bit mask maps to a valid tile index and every tile is reachable.
                self.assertTrue(all(type(idx) is int and 0 <= idx < expected_count for idx in lookup))
                self.assertEqual(set(lookup), set(range(expected_count)))

                for raw in range(256):
                    idx = lookup[raw]
                    mapped = canonical[idx]
                    self.assertEqual(mapped, autotile.gate_mask(raw, mode))
                    # Verify corner gating invariant: a corner bit can be set ONLY if both adjacent edges are set.
                    if mapped & autotile.BIT_NE:
                        self.assertTrue((mapped & autotile.BIT_N) and (mapped & autotile.BIT_E))
                    if mapped & autotile.BIT_SE:
                        self.assertTrue((mapped & autotile.BIT_S) and (mapped & autotile.BIT_E))
                    if mapped & autotile.BIT_SW:
                        self.assertTrue((mapped & autotile.BIT_S) and (mapped & autotile.BIT_W))
                    if mapped & autotile.BIT_NW:
                        self.assertTrue((mapped & autotile.BIT_N) and (mapped & autotile.BIT_W))

                    if mode == "blob47":
                        # Cardinal bits must match raw exactly.
                        self.assertEqual(mapped & autotile._CARDINAL_MASK, raw & autotile._CARDINAL_MASK)
                        # Diagonal bit preserved iff both adjacent cardinal bits are present in raw.
                        for diag, a, b in (
                            (autotile.BIT_NE, autotile.BIT_N, autotile.BIT_E),
                            (autotile.BIT_SE, autotile.BIT_S, autotile.BIT_E),
                            (autotile.BIT_SW, autotile.BIT_S, autotile.BIT_W),
                            (autotile.BIT_NW, autotile.BIT_N, autotile.BIT_W),
                        ):
                            expected_diag = bool((raw & diag) and (raw & a) and (raw & b))
                            self.assertEqual(bool(mapped & diag), expected_diag)
                    else:
                        # edge16 strips all diagonal bits while keeping all four cardinal bits.
                        self.assertEqual(mapped, raw & autotile._CARDINAL_MASK)

    def test_explicit_corner_gating_examples(self):
        _, blob_lookup = autotile.build_mask_lookup("blob47")
        # Isolated diagonal corner without both adjacent cardinal edges must collapse to mask 0 or single edge.
        self.assertEqual(blob_lookup[autotile.BIT_NE], blob_lookup[0])
        self.assertEqual(blob_lookup[autotile.BIT_N | autotile.BIT_NE], blob_lookup[autotile.BIT_N])
        self.assertEqual(blob_lookup[autotile.BIT_E | autotile.BIT_NE], blob_lookup[autotile.BIT_E])
        # With both N and E present, NE produces a distinct tile from N|E without NE.
        self.assertNotEqual(
            blob_lookup[autotile.BIT_N | autotile.BIT_E],
            blob_lookup[autotile.BIT_N | autotile.BIT_E | autotile.BIT_NE],
        )


class AutotileCompositionAndSeamTests(unittest.TestCase):
    def _assert_all_shared_edges_match_pixel_exact(self, result):
        meta = result["meta"]
        mode = meta["mode"]
        tiles = [np.asarray(t, dtype=np.uint8) for t in result["tiles"]]
        masks = [entry["mask"] for entry in meta["tiles"]]

        # Horizontal adjacency: tile A (West) placed directly left of tile B (East).
        h_pairs = 0
        for i, ma in enumerate(masks):
            a_e = bool(ma & autotile.BIT_E)
            a_ne = bool(ma & autotile.BIT_NE)
            a_se = bool(ma & autotile.BIT_SE)
            for j, mb in enumerate(masks):
                b_w = bool(mb & autotile.BIT_W)
                b_nw = bool(mb & autotile.BIT_NW)
                b_sw = bool(mb & autotile.BIT_SW)
                if mode == "edge16":
                    compatible = a_e == b_w
                else:
                    compatible = (a_e == b_w) and (a_ne == b_nw) and (a_se == b_sw)
                if compatible:
                    h_pairs += 1
                    np.testing.assert_array_equal(
                        tiles[i][:, -1],
                        tiles[j][:, 0],
                        err_msg=f"Horizontal seam mismatch ({mode}): mask {ma} East vs mask {mb} West",
                    )

        # Vertical adjacency: tile A (North) placed directly above tile B (South).
        v_pairs = 0
        for i, ma in enumerate(masks):
            a_s = bool(ma & autotile.BIT_S)
            a_sw = bool(ma & autotile.BIT_SW)
            a_se = bool(ma & autotile.BIT_SE)
            for j, mb in enumerate(masks):
                b_n = bool(mb & autotile.BIT_N)
                b_nw = bool(mb & autotile.BIT_NW)
                b_ne = bool(mb & autotile.BIT_NE)
                if mode == "edge16":
                    compatible = a_s == b_n
                else:
                    compatible = (a_s == b_n) and (a_sw == b_nw) and (a_se == b_ne)
                if compatible:
                    v_pairs += 1
                    np.testing.assert_array_equal(
                        tiles[i][-1, :],
                        tiles[j][0, :],
                        err_msg=f"Vertical seam mismatch ({mode}): mask {ma} South vs mask {mb} North",
                    )

        self.assertGreater(h_pairs, 0)
        self.assertGreater(v_pairs, 0)

    def test_shared_edges_match_pixel_exact_all_modes_rules_feathers(self):
        base = _border_matched_swatch(24, 24, seed_offset=0)
        trans = _border_matched_swatch(24, 24, seed_offset=2)
        mask = _border_matched_mask(24, 24)

        for mode in ("edge16", "blob47"):
            for corner_rule in ("round", "square", "bevel"):
                for feather in ("smooth", "linear", "hard"):
                    with self.subTest(mode=mode, corner_rule=corner_rule, feather=feather):
                        res = autotile.compose_tileset(
                            base,
                            trans,
                            mode=mode,
                            corner_rule=corner_rule,
                            feather=feather,
                            border=0.25,
                            preview=False,
                        )
                        self._assert_all_shared_edges_match_pixel_exact(res)

        # Also verify exact shared edges with an optional tileable custom mask.
        for mode in ("edge16", "blob47"):
            with self.subTest(mode=mode, with_mask=True):
                res_plain = autotile.compose_tileset(base, trans, mode=mode, preview=False)
                res_masked = autotile.compose_tileset(base, trans, mask_img=mask, mode=mode, preview=False)
                self._assert_all_shared_edges_match_pixel_exact(res_masked)
                # Verify custom mask actually alters transition pixels on a boundary tile.
                self.assertFalse(
                    np.array_equal(np.asarray(res_plain["tiles"][0]), np.asarray(res_masked["tiles"][0]))
                )

    @staticmethod
    def _pixel_swatch(primary, secondary):
        rgba = np.empty((16, 16, 4), dtype=np.uint8)
        rgba[:] = primary
        rgba[::2, ::2] = secondary
        return Image.fromarray(rgba)

    def _assert_palette(self, images, palette):
        for image in images:
            colors = set(map(tuple, np.asarray(image.convert("RGBA")).reshape(-1, 4).tolist()))
            self.assertTrue(colors <= palette, f"off-palette colours: {sorted(colors - palette)[:8]}")

    def test_hard_feather_preserves_pixel_palette_through_resize_and_preview(self):
        base = self._pixel_swatch((255, 0, 0, 255), (0, 0, 255, 255))
        transition = self._pixel_swatch((0, 255, 0, 255), (255, 255, 0, 255))
        palette = {(255, 0, 0, 255), (0, 0, 255, 255), (0, 255, 0, 255), (255, 255, 0, 255)}
        result = autotile.compose_tileset(
            base, transition, mode="edge16", tile_size=300, feather="hard", preview=True,
        )
        self.assertIsNotNone(result["preview"])
        self._assert_palette([*result["tiles"], result["preview"]], palette)

    def test_omitted_feather_auto_selects_hard_for_pixel_art_and_reports_it(self):
        base = self._pixel_swatch((255, 0, 0, 255), (0, 0, 255, 255))
        transition = self._pixel_swatch((0, 255, 0, 255), (255, 255, 0, 255))
        palette = {(255, 0, 0, 255), (0, 0, 255, 255), (0, 255, 0, 255), (255, 255, 0, 255)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base.save(root / "base.png")
            transition.save(root / "transition.png")
            path = autotile.autotile(
                {"input": "base.png", "transition": "transition.png", "mode": "edge16",
                 "tile_size": 32, "preview": False}, root, root.joinpath, None,
            )
            meta = json.loads((root / "autotile.json").read_text())
            self.assertEqual(meta["feather"], "hard")
            self.assertTrue(meta["feather_report"]["auto_selected"])
            self.assertTrue(meta["warnings"])
            with Image.open(path) as sheet:
                self._assert_palette([sheet], palette)

    def test_explicit_feather_wins_and_continuous_photo_stays_smooth(self):
        base = self._pixel_swatch((255, 0, 0, 255), (0, 0, 255, 255))
        transition = self._pixel_swatch((0, 255, 0, 255), (255, 255, 0, 255))
        result = autotile.compose_tileset(base, transition, mode="edge16", feather="smooth", preview=False)
        self.assertEqual(result["meta"]["feather"], "smooth")
        self.assertFalse(result["meta"]["feather_report"]["auto_selected"])
        self.assertTrue(any("explicit" in note for note in result["meta"]["warnings"]))

        rng = np.random.default_rng(19)
        photo = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        other = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        photo_result = autotile.compose_tileset(photo, other, mode="edge16", tile_size=32, preview=False)
        self.assertEqual(photo_result["meta"]["feather"], "smooth")
        self.assertFalse(photo_result["meta"]["feather_report"]["auto_selected"])

    def test_transparent_transition_swatch_no_dark_halo(self):
        base = Image.new("RGBA", (16, 16), (120, 200, 80, 255))
        trans = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        res = autotile.compose_tileset(base, trans, mode="blob47", feather="linear", preview=False)
        self._assert_all_shared_edges_match_pixel_exact(res)
        # All visible pixels in tile 0 (isolated island) must preserve base RGB without dark premultiply fringe.
        tile0 = np.asarray(res["tiles"][0], dtype=np.uint8)
        visible = tile0[..., 3] > 0
        self.assertTrue(np.any(visible))
        np.testing.assert_array_equal(tile0[visible, :3], np.broadcast_to((120, 200, 80), (int(visible.sum()), 3)))
        # Full interior tile (mask 255) must match base swatch pixel-exactly.
        np.testing.assert_array_equal(np.asarray(res["tiles"][-1]), np.asarray(base))

    def test_incompatible_swatch_dimensions_rejected(self):
        base = Image.new("RGBA", (32, 32), (80, 140, 60, 255))
        bad_trans = Image.new("RGBA", (32, 16), (130, 100, 70, 255))
        good_trans = Image.new("RGBA", (32, 32), (130, 100, 70, 255))
        bad_mask = Image.new("L", (16, 16), 128)
        tiny = Image.new("RGBA", (3, 3), (80, 140, 60, 255))

        with self.assertRaisesRegex(ValueError, "swatch dimensions must match"):
            autotile.compose_tileset(base, bad_trans)
        with self.assertRaisesRegex(ValueError, "mask dimensions must match"):
            autotile.compose_tileset(base, good_trans, mask_img=bad_mask)
        with self.assertRaisesRegex(ValueError, "at least 4x4"):
            autotile.compose_tileset(tiny, tiny)

    def test_sheet_layout_margin_spacing_and_extrude(self):
        base = _border_matched_swatch(32, 32, seed_offset=0)
        trans = _border_matched_swatch(32, 32, seed_offset=1)

        for mode, expected_count, cols in (("edge16", 16, 4), ("blob47", 47, 10)):
            with self.subTest(mode=mode):
                res = autotile.compose_tileset(
                    base,
                    trans,
                    mode=mode,
                    tile_size=[16, 20],
                    margin=2,
                    spacing=4,
                    columns=cols,
                    extrude=True,
                    name=f"terrain_{mode}",
                    preview=True,
                )
                meta = res["meta"]
                sheet = res["sheet"]
                rows = (expected_count + cols - 1) // cols
                expected_w = 2 * 2 + cols * 16 + (cols - 1) * 4
                expected_h = 2 * 2 + rows * 20 + (rows - 1) * 4

                encoded = json.dumps(meta, allow_nan=False)
                decoded = json.loads(encoded)
                self.assertEqual(decoded["tile_count"], expected_count)
                self.assertEqual(decoded["tile_size"], {"w": 16, "h": 20})
                self.assertEqual(decoded["columns"], cols)
                self.assertEqual(decoded["margin"], 2)
                self.assertEqual(decoded["spacing"], 4)
                self.assertEqual(decoded["image"], "tileset.png")
                self.assertEqual(decoded["sheet_size"], {"w": expected_w, "h": expected_h})
                self.assertEqual(sheet.size, (expected_w, expected_h))

                # Verify tile interiors and 2px extruded gutters on the sheet.
                sheet_arr = np.asarray(sheet, dtype=np.uint8)
                for idx, entry in enumerate(meta["tiles"]):
                    rect = entry["rect"]
                    x, y, w, h = rect["x"], rect["y"], rect["w"], rect["h"]
                    tile_arr = np.asarray(res["tiles"][idx], dtype=np.uint8)
                    np.testing.assert_array_equal(sheet_arr[y : y + h, x : x + w], tile_arr)
                    # Check 2px extruded top and left gutters match tile border pixels.
                    np.testing.assert_array_equal(sheet_arr[y - 1, x : x + w], tile_arr[0, :])
                    np.testing.assert_array_equal(sheet_arr[y - 2, x : x + w], tile_arr[0, :])
                    np.testing.assert_array_equal(sheet_arr[y : y + h, x - 1], tile_arr[:, 0])
                    np.testing.assert_array_equal(sheet_arr[y : y + h, x - 2], tile_arr[:, 0])

                # Preview image matches 8x6 tile grid at 16x20.
                self.assertIsNotNone(res["preview"])
                self.assertEqual(res["preview"].size, (8 * 16, 6 * 20))


class AutotileCLIIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self._tmp.cleanup)
        self.work = Path(self._tmp.name)

    def _cli(self, *args, ok=True):
        output = io.StringIO()
        with (mock.patch.object(sys, "argv", ["art", *args]),
              mock.patch.object(main, "OUT", self.work / "output/artpipe"),
              mock.patch("execution.fingerprint", return_value={"fixture": "0" * 64}),
              contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(output)):
            code = main.cli()
        raw = output.getvalue()
        self.assertEqual(code, 0 if ok else 1, raw)
        result = json.loads(raw)
        self.assertEqual(raw, json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.assertEqual(result["ok"], ok, result)
        return result

    def test_describe_route_plan_dimension_rejection_make_and_bundle(self):
        desc = self._cli("describe", "autotile", "--full")
        self.assertIn("autotile", desc["step_fields"])
        self.assertEqual(desc["step_fields"]["autotile"]["required"], ["input", "transition"])
        self.assertEqual(desc["step_fields"]["autotile"]["defaults"], autotile.DEFAULTS)

        route = self._cli("route", "autotile", "--full")
        self.assertEqual(route["steps"], ["autotile"])
        self.assertEqual(route["guides"], ["docs/artpipe/kinds/autotile.md"])

        base_path = self.work / "base.png"
        trans_path = self.work / "trans.png"
        bad_trans_path = self.work / "bad_trans.png"
        mask_path = self.work / "mask.png"
        _border_matched_swatch(16, 16, seed_offset=0).save(base_path)
        _border_matched_swatch(16, 16, seed_offset=2).save(trans_path)
        _border_matched_swatch(24, 16, seed_offset=2).save(bad_trans_path)
        _border_matched_mask(16, 16).save(mask_path)

        rel_base = base_path.relative_to(ROOT).as_posix()
        rel_trans = trans_path.relative_to(ROOT).as_posix()
        rel_bad = bad_trans_path.relative_to(ROOT).as_posix()
        rel_mask = mask_path.relative_to(ROOT).as_posix()

        # Incompatible dimensions rejected offline during ./art plan.
        err = self._cli(
            "plan",
            json.dumps({"goal": "autotile", "input": rel_base, "transition": rel_bad}),
            ok=False,
        )
        self.assertIn("dimensions must match", err["error"])

        # Slot binding works for input, transition, and mask.
        bound = self._cli(
            "plan",
            json.dumps({"goal": "autotile", "input": "$base", "transition": "$edge", "mask": "$mask"}),
            "--inputs",
            json.dumps({"base": rel_base, "edge": rel_trans, "mask": rel_mask}),
            "--brief",
        )
        self.assertEqual(bound["needs"], ["cpu"])

        # End-to-end execution via ./art make autotile.
        made = self._cli(
            "make",
            "autotile",
            json.dumps(
                {
                    "input": rel_base,
                    "transition": rel_trans,
                    "mask": rel_mask,
                    "mode": "blob47",
                    "corner_rule": "round",
                }
            ),
        )
        sheet_path = self.work / made["results"]["asset"]

        step_dir = sheet_path.parent
        self.assertTrue((step_dir / "tileset.png").is_file())
        self.assertFalse((step_dir / "tileset.tsj").exists())
        self.assertTrue((step_dir / "autotile.json").is_file())
        self.assertTrue((step_dir / "preview.png").is_file())

        lookup = json.loads((step_dir / "autotile.json").read_text(encoding="utf-8"))
        self.assertEqual(lookup["tile_count"], 47)
        self.assertEqual(len(lookup["mask_to_tile"]), 256)

        # Bundle delivery files (tileset.png, autotile.json).
        bundled = self._cli("bundle", made["manifest"], "asset")
        review_path = self.work / bundled["review"]
        review = json.loads(review_path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(review["assets"][0]["files"]),
            {"tileset.png", "autotile.json"},
        )

        # Verify preview=False omits preview.png.
        made_no_preview = self._cli(
            "make",
            "autotile",
            json.dumps(
                {
                    "input": rel_base,
                    "transition": rel_trans,
                    "mode": "edge16",
                    "preview": False,
                }
            ),
        )
        sheet2 = self.work / made_no_preview["results"]["asset"]
        self.assertFalse((sheet2.parent / "preview.png").exists())
        meta2 = json.loads((sheet2.parent / "autotile.json").read_text(encoding="utf-8"))
        self.assertEqual(meta2["tile_count"], 16)


if __name__ == "__main__":
    unittest.main()
