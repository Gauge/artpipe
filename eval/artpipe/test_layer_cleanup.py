"""Layer cleanup (edge unmixing, speck moves, bleed) and CPU hidden fill on small answer-key cases."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layer_cleanup  # noqa: E402
import layer_fill  # noqa: E402
import layer_scenes  # noqa: E402
import layer_scoring  # noqa: E402
import layerset  # noqa: E402


class CleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Semi edges put a translucent pane over other edges: the shared-edge case.
        cls.truth = layer_scenes.scene_case(11, size=(128, 80), style="cel", background="stripes", edge="semi").truth

    def test_answer_key_survives_cleanup(self):
        out, report = layer_cleanup.clean(self.truth, self.truth.composite())
        m = layer_scoring.score(self.truth, out, recolour=False, seams=False)
        self.assertLessEqual(m["recomposite_max"], 3)
        self.assertLessEqual(m["halo_de"], 1.0)
        self.assertEqual(m["structure"], 0)
        self.assertIn("edges_unmixed", report)

    def test_naive_cut_edges_are_unmixed(self):
        cut = layer_scoring.naive_cut(self.truth)
        before = layer_scoring.score(self.truth, cut, recolour=False, seams=False)
        out, _ = layer_cleanup.clean(cut, self.truth.composite())
        after = layer_scoring.score(self.truth, out, recolour=False, seams=False)
        self.assertGreater(before["halo_de"], 2.0)
        self.assertLessEqual(after["halo_de"], 2.0)
        self.assertLessEqual(after["recomposite_max"], 3)
        # Hidden pixels are the fill's job: cleanup leaves them alone.
        hidden = self.truth.hidden_masks()
        for layer in out.layers:
            np.testing.assert_array_equal(layer.rgba[hidden[layer.name]], cut.get(layer.name).rgba[hidden[layer.name]])

    def test_specks_move_to_the_layer_below(self):
        planted, _ = layer_scoring.plant(self.truth, "island")
        self.assertGreater(len(planted.lint()), 0)
        out, report = layer_cleanup.clean(planted, self.truth.composite())
        self.assertEqual(out.lint(), [])
        self.assertTrue(report["specks_moved"])
        self.assertLessEqual(layer_scoring.score(self.truth, out, recolour=False, seams=False)["recomposite_max"], 3)

    def test_specks_on_a_partitioned_stack_keep_coverage(self):
        stack = layerset.LayerSet(10, 7)
        background = np.full((7, 10, 4), (220, 180, 150, 255), np.uint8)
        subject = np.zeros_like(background)
        subject[1:6, 1:6] = (25, 80, 100, 255)
        subject[3, 3] = 0
        subject[3, 8] = (25, 80, 100, 255)
        background[subject[..., 3] != 0, 3] = 0
        stack.add("background", background, role="background")
        stack.add("subject", subject)
        source = stack.composite()

        out, report = layer_cleanup.clean(stack, source)

        self.assertEqual(report["specks_moved"], {"subject": 1})
        self.assertEqual(out.get("background").rgba[3, 3, 3], 255)
        self.assertEqual(out.get("subject").rgba[3, 8, 3], 0)
        np.testing.assert_array_equal(out.composite(), source)

    def test_a_speck_of_the_subject_stays_out_of_the_scene(self):
        stack = layerset.LayerSet(12, 8)
        subject = np.zeros((8, 12, 4), np.uint8)
        subject[1:7, 1:7] = subject[3, 9] = (25, 80, 100, 255)
        stack.add("background", np.full((8, 12, 4), (220, 180, 150, 255), np.uint8), role="background")
        stack.add("cat", subject, role="figure")
        self.assertEqual(layer_cleanup.move_specks(stack.copy()), {"cat": 1})
        self.assertEqual(layer_cleanup.move_specks(stack, subject={"cat"}), {})
        self.assertEqual(tuple(stack.get("background").rgba[3, 9]), (220, 180, 150, 255))

    def test_input_is_not_modified(self):
        cut = layer_scoring.naive_cut(self.truth)
        snap = {l.name: l.rgba.copy() for l in cut.layers}
        layer_cleanup.clean(cut, self.truth.composite())
        for layer in cut.layers:
            np.testing.assert_array_equal(layer.rgba, snap[layer.name])


class RestoreTests(unittest.TestCase):
    """restore_exact corrects what shows and never paints the picture into a fill behind it."""

    def stack(self, alpha):
        ls = layerset.LayerSet(4, 1)
        back = np.full((1, 4, 4), (200, 200, 200, 255), np.uint8)
        front = np.full((1, 4, 4), (10, 20, 30, 255), np.uint8)
        front[..., 3] = alpha
        ls.add("back", back, role="background")
        ls.add("front", front)
        return ls

    def test_hidden_fill_keeps_its_colour(self):
        ls = self.stack([255, 255, 0, 0])
        source = ls.composite()
        source[0, 1, :3] = source[0, 2, :3] = (90, 80, 70)     # one wrong pixel in each layer's visible part
        self.assertEqual(layer_cleanup.restore_exact(ls, source), 2)
        np.testing.assert_array_equal(ls.composite(), source)
        self.assertEqual(ls.get("back").rgba[0, :, :3].tolist(), [[200] * 3, [200] * 3, [90, 80, 70], [200] * 3])

    def test_half_there_and_dark_is_mended_as_the_rest_check_judges_it(self):
        ls, source = layerset.LayerSet(32, 32), np.full((32, 32, 4), (100, 100, 100, 255), np.uint8)
        source[:8, :8, :3] = 0
        px = source.copy()
        px[:8, :8, 3], px[16:, :, :3] = 128, 102            # half there over black, and two levels off
        ls.add("leaf", px)
        self.assertFalse(layer_cleanup.rest_error(ls, source)["ok"])
        self.assertEqual(layer_cleanup.restore_exact(ls, source), 64 + 512)
        self.assertTrue(layer_cleanup.rest_error(ls, source)["ok"])
        self.assertEqual(layer_cleanup.restore_exact(ls, source), 0)

    def test_opacity_is_mended_between_layers_but_a_haze_is_not_made_solid(self):
        ls = self.stack([128, 255, 128, 0])
        ls.get("back").rgba[..., 3] = (255, 255, 90, 20)
        source = np.dstack([ls.composite()[..., :3], np.full((1, 4), 255, np.uint8)])
        layer_cleanup.restore_exact(ls, source)
        self.assertEqual(ls.get("back").alpha[0].tolist(), [255, 255, 90, 20])
        self.assertEqual(ls.get("front").alpha[0].tolist(), [128, 255, 255, 0])
        thin = np.dstack([source[..., :3], np.full((1, 4), 128, np.uint8)])      # too solid: only what can give way does
        ls = self.stack([255, 255, 255, 255])
        ls.get("back").rgba[..., 3] = 0
        layer_cleanup.restore_exact(ls, thin)
        self.assertTrue(layer_cleanup.rest_error(ls, thin)["ok"])

    def test_soft_edge_changes_only_the_layer_that_shows_most(self):
        ls = self.stack([204, 51, 255, 255])
        source = ls.composite()
        source[0, :2, :3] += 8
        layer_cleanup.restore_exact(ls, source)
        self.assertLessEqual(np.abs(ls.composite().astype(int) - source).max(), 2)
        self.assertEqual(ls.get("back").rgba[0, 0, 0], 200)
        self.assertEqual(ls.get("front").rgba[0, 1, 0], 10)

    def test_colour_out_of_range_falls_back_to_every_visible_layer(self):
        ls = self.stack([153, 255, 255, 255])
        source = ls.composite()
        source[0, 0, :3] = 255
        layer_cleanup.restore_exact(ls, source)
        self.assertLessEqual(np.abs(ls.composite().astype(int) - source).max(), 2)


class ShownTests(unittest.TestCase):
    def test_the_fast_composite_is_the_composite(self):
        rng, (h, w) = np.random.default_rng(3), (90, 140)
        for background in ("transparent", "#203040"):
            layers = layerset.LayerSet(w, h, background=background)
            for k in range(7):
                rgba = np.zeros((h, w, 4), np.uint8)
                y, x = rng.integers(0, 50), rng.integers(0, 80)
                rgba[y:y + 40, x:x + 60] = rng.integers(0, 256, (40, 60, 4))
                rgba[y + 4:y + 36, x + 4:x + 56, 3] = 255        # solid inside, soft at the rim
                layers.add(f"l{k}", rgba, blend="multiply" if k == 4 else "normal", opacity=.6 if k == 2 else 1.0, visible=k != 5)
            with self.subTest(background=background):
                np.testing.assert_array_equal(layer_cleanup.shown(layers), layers.composite())


class FillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = layer_scenes.scene_case(5, size=(128, 80), style="flat", background="flat", edge="hard").truth

    def test_given_extent_fill_restores_flat_hidden_colour(self):
        start = layer_fill.strip_hidden(self.truth)
        out, report = layer_fill.fill_layers(start, method="auto", extent="given")
        m = layer_scoring.score(self.truth, out, recolour=False, seams=False)
        self.assertEqual(m["recomposite_max"], 0)
        self.assertGreaterEqual(m["hidden_coverage_min"], 0.95)
        self.assertLessEqual(m["hidden_de"], 8.0)
        self.assertTrue(all(r["method"] == "nearest" for r in report["layers"]))
        for layer in out.layers:
            if layer.blend == "normal" and layer.completed is not None:
                # Only hidden pixels are marked completed.
                self.assertFalse((layer.completed & ~self.truth.hidden_masks()[layer.name]).any())

    def test_every_method_keeps_visible_pixels(self):
        start = layer_fill.strip_hidden(self.truth, keep_extent=False)
        for method in layer_fill.METHODS:
            out, _ = layer_fill.fill_layers(start, method=method, extent="hull")
            self.assertEqual(layer_scoring.score(self.truth, out, recolour=False, seams=False)["recomposite_max"], 0, method)
        bg = next(l for l in out.layers if l.role == "background")
        self.assertEqual(int(bg.alpha.min()), 255)

    def test_bad_options_are_refused(self):
        with self.assertRaises(ValueError):
            layer_fill.fill_layers(self.truth, method="magic")
        with self.assertRaises(ValueError):
            layer_fill.fill_layers(self.truth, extent="everywhere")


def _reference_below_above(layers, index, order):
    """Textbook O(N) full-canvas composite below `index` and affine map above, for parity tests."""
    h, w = layers.height, layers.width
    rgb = np.zeros((h, w, 3), np.float64)
    acc = np.zeros((h, w), np.float64)
    for layer in order[:index]:
        if not layer.visible:
            continue
        a = layer.alpha / 255.0 * layer.opacity
        c = layer.rgba[:, :, :3].astype(np.float64)
        if layer.blend == "multiply":
            c = c * rgb / 255.0 * acc[..., None] + c * (1 - acc[..., None])
        out_a = a + acc * (1 - a)
        num = c * a[..., None] + rgb * (acc * (1 - a))[..., None]
        rgb = np.where(out_a[..., None] > 0, num / np.maximum(out_a[..., None], 1e-12), 0.0)
        acc = out_a
    gain = np.ones((h, w, 3), np.float64)
    offset = np.zeros((h, w, 3), np.float64)
    for layer in order[index + 1:]:
        if not layer.visible:
            continue
        a = (layer.alpha / 255.0 * layer.opacity)[..., None]
        c = layer.rgba[:, :, :3].astype(np.float64)
        if layer.blend == "normal":
            gain, offset = gain * (1 - a), offset * (1 - a) + a * c
        elif layer.blend == "multiply":
            k = 1 - a + a * c / 255.0
            gain, offset = gain * k, offset * k
        else:
            gain = np.where(a > 0, 0.0, gain)
    return rgb, acc, offset, gain


def _reference_unmix_edges(layers, source):
    """Original O(N^2) unmix_edges used as an exact oracle for small parity cases."""
    s = np.asarray(source, dtype=np.float64)
    src = s[:, :, :3] * (s[:, :, 3:4] / 255.0 if s.shape[2] == 4 else 1.0)
    order = layers.ordered()
    picked = [i for i, layer in enumerate(order)
              if layer.blend == "normal" and layer.visible and layer.role != "background"
              and ((layer.alpha > 0) & (layer.alpha < 255)).any()]
    if not picked:
        return {}
    before = {i: order[i].rgba.copy() for i in picked}

    def premul_err(ls):
        c = ls.composite().astype(np.float64)
        return np.abs(c[:, :, :3] * (c[:, :, 3:4] / 255.0) - src).max(axis=-1)

    def solve(ls, i, ord_):
        la = ord_[i]
        a = la.alpha / 255.0 * la.opacity
        below, below_a, offset, gain = _reference_below_above(ls, i, ord_)
        inner = (src - offset) / np.maximum(gain, 1e-9)
        f = (inner - (1 - a[..., None]) * below * below_a[..., None]) / np.maximum(a[..., None], 1e-9)
        return np.rint(np.clip(f, 0, 255)).astype(np.uint8), gain.min(axis=-1), a

    def one_pass(ls, ord_, shared, lowest):
        sh = np.zeros(src.shape[:2], bool) if shared is None else shared
        solved = {}
        for i in picked:
            la = ord_[i]
            edge = (la.alpha > 0) & (la.alpha < 255)
            f, g, a = solve(ls, i, ord_)
            visible = edge & (g >= layer_cleanup.MIN_VISIBLE)
            ok = visible & (a >= layer_cleanup.MIN_ALPHA) & ~sh
            new = la.rgba.copy()
            new[ok, :3] = f[ok]
            layer_cleanup._nearest_into(new, ok, visible & ~ok & ~sh)
            la.rgba = new
            solved[i] = (ok, visible)
        if shared is None:
            return
        for i in picked:
            ok, visible = solved[i]
            new = ord_[i].rgba.copy()
            layer_cleanup._nearest_into(new, ok, visible & shared & (lowest != i))
            ord_[i].rgba = new
        for i in picked:
            want = (ord_[i].alpha > 0) & (ord_[i].alpha < 255) & shared & (lowest == i)
            if not want.any():
                continue
            f, g, a = solve(ls, i, ord_)
            ok = want & (g >= layer_cleanup.MIN_VISIBLE) & (a >= layer_cleanup.MIN_ALPHA)
            new = ord_[i].rgba.copy()
            new[ok, :3] = f[ok]
            layer_cleanup._nearest_into(new, ok | solved[i][0], want & (g >= layer_cleanup.MIN_VISIBLE) & ~ok)
            ord_[i].rgba = new

    err_before = premul_err(layers)
    edges = {i: (order[i].alpha > 0) & (order[i].alpha < 255) for i in picked}
    shared = sum(e.astype(np.int32) for e in edges.values()) >= 2
    if not shared.any():
        one_pass(layers, order, None, None)
    else:
        lowest = np.full(shared.shape, -1)
        for i in reversed(picked):
            lowest[edges[i]] = i
        plain = layers.copy()
        plain_order = plain.ordered()
        one_pass(plain, plain_order, None, None)
        one_pass(layers, order, shared, lowest)
        back = shared & (premul_err(layers) > np.maximum(premul_err(plain), 1.5))
        for i in picked:
            order[i].rgba[back] = plain_order[i].rgba[back]
    worse = premul_err(layers) > np.maximum(err_before, 1.0)
    for i in picked:
        order[i].rgba[worse] = before[i][worse]
    return {order[i].name: int(np.any(order[i].rgba != before[i], axis=-1).sum()) for i in picked}


def _make_overlap_stack(n_layers: int, size: int = 48, seed: int = 7):
    """Synthetic stack with overlaps, soft/shared edges, a covered layer, an empty layer, a hard layer, and blends."""
    rng = np.random.default_rng(seed + n_layers)
    yy, xx = np.mgrid[0:size, 0:size]
    ls = layerset.LayerSet(size, size)
    bg = np.zeros((size, size, 4), np.uint8)
    bg[..., 0] = (40 + xx * 160 // size).astype(np.uint8)
    bg[..., 1] = (60 + yy * 140 // size).astype(np.uint8)
    bg[..., 2] = 140
    bg[..., 3] = 255
    ls.add("background", bg, role="background", z=0.0)

    specs = [
        ("covered", "covered", "normal", 1.0, True),
        ("coverer", "coverer", "normal", 1.0, True),
        ("empty", "empty", "normal", 1.0, True),
        ("mul_tint", "soft", "multiply", 0.75, True),
    ]
    if n_layers >= 9:
        specs += [
            ("add_glow", "soft", "add", 0.6, True),
            ("scr_veil", "soft", "screen", 0.5, True),
            ("hard_only", "hard", "normal", 1.0, True),
            ("hidden_off", "soft", "normal", 1.0, False),
        ]
    while len(specs) < n_layers - 1:
        k = len(specs)
        specs.append((f"obj_{k:03d}", "soft", "normal", 0.85 if k % 6 == 0 else 1.0, True))
    specs = specs[: n_layers - 1]

    for z, (name, kind, blend, opacity, visible) in enumerate(specs, start=1):
        rgba = np.zeros((size, size, 4), np.uint8)
        col = rng.integers(30, 230, size=3)
        if kind == "covered":
            a = np.clip((size / 6 - np.hypot(xx - size / 3, yy - size / 3)) / 3.0, 0, 1)
            rgba[..., :3], rgba[..., 3] = col, np.rint(a * 255).astype(np.uint8)
        elif kind == "coverer":
            a = np.clip((size / 3 - np.hypot(xx - size / 3, yy - size / 3)) / 3.0, 0, 1)
            rgba[..., :3], rgba[..., 3] = col, np.rint(a * 255).astype(np.uint8)
        elif kind == "hard":
            m = (xx - 2 * size // 3) ** 2 + (yy - size // 3) ** 2 <= (size // 6) ** 2
            rgba[m, :3], rgba[m, 3] = col, 255
        elif kind == "soft":
            cx = int(rng.integers(size // 4, 3 * size // 4))
            cy = int(rng.integers(size // 4, 3 * size // 4))
            rad = max(6, int(rng.integers(size // 6, size // 3)))
            a = np.clip((rad - np.hypot(xx - cx, yy - cy)) / 3.5, 0, 1)
            rgba[..., :3], rgba[..., 3] = col, np.rint(a * 255).astype(np.uint8)
        ls.add(name, rgba, z=float(z), blend=blend, opacity=opacity, visible=visible)

    source = ls.composite()
    cut = ls.copy()
    for la in cut.ordered():
        if la.role != "background" and la.blend == "normal" and la.visible:
            m = la.alpha > 0
            la.rgba[m, :3] = source[m, :3]
    return cut, source


class ScalingAndParityTests(unittest.TestCase):
    """Exact parity against the textbook O(N^2) oracle and linear composite-count scaling."""

    def test_unmix_edges_matches_reference_across_blends_and_edge_cases(self):
        for n in (5, 12):
            with self.subTest(layers=n):
                cut, source = _make_overlap_stack(n, size=48, seed=19)
                ref = cut.copy()
                got = cut.copy()
                ref_rep = _reference_unmix_edges(ref, source)
                got_rep = layer_cleanup.unmix_edges(got, source)
                self.assertEqual(got_rep, ref_rep)
                for rl, gl in zip(ref.ordered(), got.ordered()):
                    diff = np.abs(rl.rgba.astype(np.int16) - gl.rgba.astype(np.int16)).max()
                    self.assertLessEqual(int(diff), 1, f"{rl.name} max diff {diff}")
                np.testing.assert_array_equal(got.composite(), ref.composite())

    def test_composite_count_per_layer_stays_constant_as_layers_grow(self):
        import compose
        import layer_steps

        def count_blends(fn):
            counts = {"below": 0, "above": 0, "compose": 0}
            orig_below = layer_cleanup._step_below
            orig_above = layer_cleanup._step_above
            orig_blend = compose._blend_step_in_place

            def wrap_below(*a, **kw):
                counts["below"] += 1
                return orig_below(*a, **kw)

            def wrap_above(*a, **kw):
                counts["above"] += 1
                return orig_above(*a, **kw)

            def wrap_blend(*a, **kw):
                counts["compose"] += 1
                return orig_blend(*a, **kw)

            layer_cleanup._step_below = wrap_below
            layer_cleanup._step_above = wrap_above
            compose._blend_step_in_place = wrap_blend
            try:
                fn()
            finally:
                layer_cleanup._step_below = orig_below
                layer_cleanup._step_above = orig_above
                compose._blend_step_in_place = orig_blend
            return sum(counts.values()), counts

        per_layer = {}
        for n in (5, 20, 80):
            cut, source = _make_overlap_stack(n, size=48, seed=31)
            total, parts = count_blends(lambda: layer_steps.clean(cut, source))
            per_layer[n] = total / n
            # Linear work: a fixed small number of per-layer steps regardless of N.
            self.assertLessEqual(per_layer[n], 16.0, f"N={n}: {parts}")
        # If an O(N^2) loop returns, per_layer[80] jumps ~4x over per_layer[20].
        self.assertLessEqual(per_layer[80], per_layer[20] * 1.25, f"grew with N: {per_layer}")

        # Empty and hard-edge-only layers add no unmix work.
        base_cut, base_src = _make_overlap_stack(10, size=48, seed=41)
        padded = base_cut.copy()
        for k in range(40):
            padded.add(f"empty_{k}", np.zeros((48, 48, 4), np.uint8), z=100.0 + k)
        c_base, _ = count_blends(lambda: layer_cleanup.unmix_edges(base_cut.copy(), base_src))
        c_pad, _ = count_blends(lambda: layer_cleanup.unmix_edges(padded, base_src))
        self.assertEqual(c_base, c_pad)

    def test_layerclean_plan_seconds_scales_with_layer_count(self):
        import json
        import tempfile
        from unittest import mock
        from capabilities.layerclean import plan
        import paths
        import step_measure

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(paths.Store, "local", side_effect=Path):
            paths_by_n = {}
            for n in (5, 20, 80):
                p = Path(tmp) / f"ls_{n}.json"
                doc = {"schema": layerset.SCHEMA, "canvas": {"width": 1024, "height": 1024},
                       "layers": [{"name": f"l{i}"} for i in range(n)]}
                p.write_text(json.dumps(doc), encoding="utf-8")
                paths_by_n[n] = str(p)
            s5 = plan.seconds({"layerset": paths_by_n[5]})
            s20 = plan.seconds({"layerset": paths_by_n[20]})
            s80 = plan.seconds({"layerset": paths_by_n[80]})
            self.assertLess(s5[0], s20[0])
            self.assertLess(s20[0], s80[0])
            self.assertLess(s5[1], s20[1])
            self.assertLess(s20[1], s80[1])
            # Chained reference not yet on disk still gives a sensible fallback range.
            s_ref = plan.seconds({"layerset": "@order/layerset"})
            self.assertGreater(s_ref[1], s_ref[0])
            self.assertGreaterEqual(s_ref[1], 30.0)
            # Measured history keys separate 5-layer and 80-layer runs.
            home = Path(tmp)
            k5 = next(step_measure.identities([{"id": "c", "kind": "layerclean", "layerset": paths_by_n[5], "input": "p.png"}],
                                              lambda _: "python", home))
            k80 = next(step_measure.identities([{"id": "c", "kind": "layerclean", "layerset": paths_by_n[80], "input": "p.png"}],
                                               lambda _: "python", home))
            self.assertNotEqual(k5, k80)

    def test_layer_leftover_take_matches_reference_owner_and_blur(self):
        import cv2
        from scipy import ndimage
        import layer_leftover

        # 1. Exact tie-breaking parity for _nearest_figure_owner (including empty and equidistant parts).
        h, w = 48, 48
        ls = layerset.LayerSet(w, h)
        ls.add("background", np.full((h, w, 4), (180, 175, 170, 255), np.uint8), role="background", z=0.0)
        parts = []
        for idx, (cx, cy) in enumerate([(16, 24), (32, 24), (24, 16), (24, 32)]):
            rgba = np.zeros((h, w, 4), np.uint8)
            rgba[cy - 3:cy + 4, cx - 3:cx + 4] = (40 + 40 * idx, 80, 120, 255)
            parts.append(ls.add(f"fig_part_{idx}", rgba, role="part", z=float(idx + 1)))
        # Empty figure part too.
        parts.append(ls.add("fig_empty", np.zeros((h, w, 4), np.uint8), role="part", z=9.0))
        mask = np.ones((h, w), bool)
        ref_dist = np.stack([ndimage.distance_transform_edt(la.alpha <= 127) if (la.alpha > 127).any()
                             else np.full((h, w), np.inf) for la in parts])
        ref_owner = np.where(mask, np.argmin(ref_dist, axis=0), -1)
        got_owner = layer_leftover._nearest_figure_owner(parts, mask)
        np.testing.assert_array_equal(got_owner, ref_owner)

        # 2. Exact parity for _gaussian_roi vs cv2.GaussianBlur on large and small sigmas.
        rng = np.random.default_rng(123)
        full = np.zeros((64, 64, 3), np.float32)
        full[12:40, 18:50] = rng.random((28, 32, 3), dtype=np.float32) * 80.0
        cache = {}
        for sigma in (2.5, 11.5, 28.0):
            ref = cv2.GaussianBlur(full, (0, 0), sigma)[10:44, 14:54]
            got = layer_leftover._gaussian_roi(full[12:40, 18:50], (64, 64), (12, 40, 18, 50), (10, 44, 14, 54),
                                               sigma, cache)
            self.assertLess(float(np.abs(ref - got).max()), 1e-4, f"sigma={sigma}")

    def test_layer_leftover_take_work_stays_linear_with_layers(self):
        import compose
        import cv2
        from scipy import ndimage
        import layer_leftover

        def make_take_stack(n_layers: int, size: int = 64):
            rng = np.random.default_rng(90 + n_layers)
            yy, xx = np.mgrid[0:size, 0:size]
            ls = layerset.LayerSet(size, size)
            bg = np.full((size, size, 4), (170, 180, 190, 255), np.uint8)
            ls.add("background", bg, role="background", z=0.0)
            subject = set()
            n_fig = max(2, (n_layers - 1) // 2)
            n_scene = n_layers - 1 - n_fig
            z = 1.0
            for k in range(n_scene):
                rgba = np.zeros((size, size, 4), np.uint8)
                cx, cy = int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10))
                m = (xx - cx) ** 2 + (yy - cy) ** 2 <= 10 ** 2
                rgba[m, :3] = rng.integers(40, 220, size=3)
                rgba[m, 3] = 255
                ls.add(f"prop_{k:03d}", rgba, role="element", z=z)
                z += 1.0
            for k in range(n_fig):
                rgba = np.zeros((size, size, 4), np.uint8)
                cx, cy = int(rng.integers(16, size - 16)), int(rng.integers(16, size - 16))
                a = np.clip((9.0 - np.hypot(xx - cx, yy - cy)) / 3.0, 0, 1)
                rgba[..., :3] = rng.integers(30, 230, size=3)
                rgba[..., 3] = np.rint(a * 255).astype(np.uint8)
                name = f"figure_part_{k:03d}"
                ls.add(name, rgba, role="part", z=z)
                subject.add(name)
                z += 1.0
            return ls, subject

        def count_take_work(ls, subject):
            counts = {"edts": 0, "blurs": 0, "composites": 0}
            orig_edt = ndimage.distance_transform_edt
            orig_roi = layer_leftover._gaussian_roi
            orig_cv = cv2.GaussianBlur
            orig_blend = compose._blend_step_in_place

            def wrap_edt(*a, **kw):
                counts["edts"] += 1
                return orig_edt(*a, **kw)

            def wrap_roi(*a, **kw):
                counts["blurs"] += 1
                return orig_roi(*a, **kw)

            def wrap_cv(*a, **kw):
                counts["blurs"] += 1
                return orig_cv(*a, **kw)

            def wrap_blend(*a, **kw):
                counts["composites"] += 1
                return orig_blend(*a, **kw)

            ndimage.distance_transform_edt = wrap_edt
            layer_leftover._gaussian_roi = wrap_roi
            cv2.GaussianBlur = wrap_cv
            compose._blend_step_in_place = wrap_blend
            try:
                layer_leftover.take(ls.copy(), subject)
            finally:
                ndimage.distance_transform_edt = orig_edt
                layer_leftover._gaussian_roi = orig_roi
                cv2.GaussianBlur = orig_cv
                compose._blend_step_in_place = orig_blend
            return counts

        per_layer = {}
        for n in (6, 20, 60):
            ls, subject = make_take_stack(n)
            c = count_take_work(ls, subject)
            # Global EDT count stays O(1), never growing with N_figures.
            self.assertLessEqual(c["edts"], 8, f"N={n}: {c}")
            per_layer[n] = (c["blurs"] + c["composites"]) / n
        self.assertLessEqual(per_layer[60], per_layer[20] * 1.25, f"work/layer grew with N: {per_layer}")

        # Empty layers add zero EDTs, blurs, or composites.
        base_ls, base_subj = make_take_stack(10)
        padded = base_ls.copy()
        for k in range(30):
            padded.add(f"empty_fig_{k}", np.zeros((64, 64, 4), np.uint8), role="part", z=200.0 + k)
        base_subj_pad = base_subj | {f"empty_fig_{k}" for k in range(30)}
        self.assertEqual(count_take_work(base_ls, base_subj), count_take_work(padded, base_subj_pad))


class RestCheck(unittest.TestCase):
    def stack(self, rgba):
        s = layerset.LayerSet(2, 2)
        if rgba:
            s.add("one", np.full((2, 2, 4), rgba, np.uint8))
        return s

    def picture(self, *colour):
        return np.full((2, 2, len(colour)), colour, np.uint8)

    def test_what_is_wrong_never_passes(self):
        check = layer_cleanup.rest_error
        # A black picture against no layer at all: the colours agree, the coverage does not.
        got = check(self.stack(None), self.picture(0, 0, 0))
        self.assertEqual((got["ok"], got["max"], got["over"]), (False, 255, 4))
        self.assertEqual(check(self.stack(None), self.picture(0, 0, 0), opaque=False)["opacity"], "not compared")
        # Pixels left out of the check are not passed.
        got = check(self.stack((9, 9, 9, 80)), self.picture(9, 9, 9, 255), where=np.zeros((2, 2), bool))
        self.assertEqual((got["ok"], got["over"], got["unscored"]), (False, 0, 4))
        self.assertEqual(check(self.stack((9, 9, 9, 80)), self.picture(9, 9, 9, 255))["over"], 4)
        # Two levels over white, though colour and opacity each differ by one only.
        got = check(self.stack((252, 252, 252, 128)), self.picture(255, 255, 255, 127))
        self.assertEqual((got["ok"], got["max"]), (False, 2))
        # Sizes.
        for wrong in (np.zeros((1, 1, 3), np.uint8), np.zeros((3, 3, 4), np.uint8)):
            with self.assertRaises(ValueError):
                check(self.stack((0, 0, 0, 255)), wrong)
        with self.assertRaises(ValueError):
            check(self.stack((0, 0, 0, 255)), self.picture(0, 0, 0), where=np.ones((1, 1), bool))

    def test_what_is_right_passes(self):
        for colour in ((10, 200, 30, 255), (10, 200, 30, 128), (10, 200, 30, 1)):
            self.assertTrue(layer_cleanup.rest_error(self.stack(colour), self.picture(*colour))["ok"])
        self.assertTrue(layer_cleanup.rest_error(self.stack((10, 200, 30, 255)), self.picture(11, 199, 30))["ok"])
        self.assertTrue(layer_cleanup.rest_error(self.stack(None), self.picture(90, 9, 9, 0))["ok"])

    def test_a_sum_is_filled_and_a_solid_front_stays_solid(self):
        a = lambda *v: [np.array([[k]], np.uint8) for k in v]
        limit = np.array([[254]], np.uint8)
        out, _, left = layer_cleanup.fill_alpha(a(254, 254), limit)
        self.assertGreaterEqual(int(out[0][0, 0]), 253)
        out, fill, left = layer_cleanup.fill_alpha(a(180, 60), limit)
        self.assertTrue(fill.all() and not left.any())
        self.assertAlmostEqual(1 - (1 - out[0][0, 0] / 255) * (1 - 60 / 255), 254 / 255, delta=.6 / 255)
        out, _, left = layer_cleanup.fill_alpha(a(20, 30), limit)          # a haze owns nothing ...
        self.assertTrue(left.all() and int(out[0][0, 0]) == 20)
        out, _, left = layer_cleanup.fill_alpha(a(20, 30), limit, backdrop=1)   # ... unless a backdrop lies behind
        self.assertFalse(left.any())
        self.assertGreater(int(out[1][0, 0]), 250)

    def test_a_layer_cut_by_another_is_shown_cut(self):
        import layerset
        full, hole = np.full((8, 8, 4), (200, 30, 30, 255), np.uint8), np.zeros((8, 8, 4), np.uint8)
        hole[2:6, 2:6] = 20, 90, 30, 255
        layers = layerset.LayerSet(8, 8)
        layers.add("slot", hole)
        layers.add("lid", full)
        layers.tree = {"schema": "artpipe.parttree/1", "width": 8, "height": 8, "orders": [],
                       "parts": [{"name": "slot", "parent": None, "role": "object"},
                                 {"name": "lid", "parent": None, "role": "object", "clip_to": "slot"}]}
        whole = layers.composite()
        self.assertEqual(int((whole[..., 3] > 0).sum()), 16)
        np.testing.assert_array_equal(layer_cleanup.shown(layers), whole)
        at = np.nonzero(np.ones((8, 8), bool))
        np.testing.assert_array_equal(layer_cleanup._composed(layers, at), whole[at])

    def test_front_colour_undoes_the_mix(self):
        front, back, a = np.array([200., 40., 10.]), np.array([20., 90., 240.]), np.array([.25])
        mixed = a * front + (1 - a) * .5 * back
        np.testing.assert_allclose(layer_cleanup.front_colour(mixed[None], a, back[None], .5)[0], front)

    def test_unmix_edges_rim_option(self):
        h, w = 64, 64
        bg_col = np.array([210, 230, 250], dtype=np.float32)
        fg_col = np.array([35, 55, 25], dtype=np.float32)
        behind = np.broadcast_to(bg_col.astype(np.uint8), (h, w, 3)).copy()
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[16:48, 16:48] = 0.5
        alpha[19:45, 19:45] = 1.0
        mixed = np.rint(fg_col * alpha[..., None] + bg_col * (1.0 - alpha[..., None])).astype(np.uint8)

        ls = layerset.LayerSet(w, h)
        ls.add("bg", np.dstack([behind, np.full((h, w), 255, np.uint8)]), z=0, role="background")
        ls.add("fg", np.dstack([mixed, np.rint(alpha * 255).astype(np.uint8)]), z=10, role="element")

        changed = layer_cleanup.unmix_edges(ls, mixed, rim=True, behind={"fg": behind})
        self.assertGreater(changed.get("fg", 0), 0)
        fg_rgba = ls.get("fg").rgba
        rim_px = (fg_rgba[..., 3] > 0) & (fg_rgba[..., 3] < 255)
        self.assertTrue(rim_px.any())
        # Unmixed rim pixels must be far closer to fg_col than to bright sky bg_col
        rim_rgb = fg_rgba[rim_px, :3].astype(np.float32)
        self.assertLess(float(np.linalg.norm(rim_rgb - fg_col, axis=-1).mean()), 15.0)


if __name__ == "__main__":
    unittest.main()
