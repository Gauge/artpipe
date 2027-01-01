"""Light split, flat-lit export, light-split bench pieces and the demo's safe selection."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/lightsplit"))

import flatlit  # noqa: E402
import layerset  # noqa: E402
import light_split  # noqa: E402


def _sphere(size=96, albedo=(200, 80, 60)):
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx - size / 2) / (size * 0.4)
    y = -(yy - size / 2) / (size * 0.4)
    r2 = x * x + y * y
    m = r2 < 1
    n = np.dstack([x, y, np.sqrt(np.clip(1 - r2, 0, 1))])
    n[~m] = (0, 0, 1)
    a8 = np.zeros((size, size, 3), np.uint8)
    a8[:] = albedo
    return m, n, a8


class SplitTests(unittest.TestCase):
    def test_capability_exports_a_named_stack_for_turn3d(self):
        from capabilities.light_split.run import run
        from turn3d import read_bundle

        mask, _, albedo = _sphere()
        height, width = mask.shape
        stack = layerset.LayerSet(width, height)
        stack.add("backdrop", np.full((height, width, 4), (40, 50, 80, 255), np.uint8), role="background")
        stack.add("subject", np.dstack((albedo, mask.astype(np.uint8) * 255)), group=("figure",), z=1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = stack.save(folder / "source")
            manifest = run({"layerset": str(source), "seed": 17}, folder / "result", Path, None)
            bundle = read_bundle(manifest)
            self.assertEqual(bundle["figure"], "figure")
            self.assertEqual([row["name"] for row in bundle["layers"]], ["subject"])
            self.assertEqual(flatlit.check(manifest.parent), [])

    def test_a_picture_without_a_cut_out_subject_says_that_nothing_was_split(self):
        from PIL import Image
        from capabilities.light_split.run import run, warnings

        mask, _, albedo = _sphere()
        normals = np.dstack(np.indices(mask.shape)[::-1])[..., 0] / mask.shape[1]
        lit = (albedo * (1 - .7 * normals[..., None])).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            for name, alpha, count in (("whole", np.full(mask.shape, 255, np.uint8), 1), ("cut", mask.astype(np.uint8) * 255, 0)):
                source = Path(tmp) / f"{name}.png"
                Image.fromarray(np.dstack((lit, alpha))).save(source)
                step = {"input": str(source), "seed": 17, "engine": "cpu"}
                run(step, Path(tmp) / name, Path, None)
                self.assertEqual(len(warnings(step, Path(tmp) / name)), count, name)

    def test_a_whole_picture_is_split_with_the_models_maps(self):
        """The model's albedo has colour errors: they must not become coloured light."""
        from unittest.mock import patch
        from PIL import Image
        from capabilities.light_split.run import run, warnings
        import light_models

        yy, xx = np.mgrid[:120, :160]
        paint = np.full((120, 160, 3), (.5, .4, .3))
        paint[60:, 80:] = (.05, .08, .3)
        light = np.clip(1 - .7 * ((xx > 40) & (xx < 110) & (yy > 30))[..., None] * np.ones(3), 0, 1)
        picture = np.rint(light_split.encode(paint * light) * 255).astype(np.uint8)
        wrong = paint.copy()
        wrong[60:, 80:] = (.10, .08, .10)
        normals = np.broadcast_to(np.array([0, 0, 1.]), paint.shape)
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "in.png", Path(tmp) / "out"
            Image.fromarray(picture).save(source)
            with patch.object(light_models, "available", return_value=True), \
                    patch.object(light_models, "maps", return_value=[
                        {"albedo": wrong, "shading": light * .8, "normals": normals}]):
                run({"input": str(source), "seed": 1}, dest, Path, None)
            self.assertEqual(warnings({}, dest), [])
            maps = flatlit.load_maps(dest, "image")
            self.assertEqual(flatlit.check(dest), [])
        lit, dark = maps["albedo"][80, 20].astype(int), maps["albedo"][80, 60].astype(int)
        self.assertLess(np.abs(lit - dark).max(), 12)                  # the shadow is out of the paint
        shade = maps["shading"][90, 95].astype(int)
        self.assertLess(int(np.ptp(shade)), 20)                         # and grey over the blue paint

    def test_a_commercial_project_is_told_the_licence_condition(self):
        from unittest.mock import patch
        from PIL import Image
        import art_config
        import light_models
        import main

        load, folder = art_config.load, ROOT / "data/artpipe/tmp"      # plan takes only files of the project
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp, patch.object(light_models, "available", return_value=True):
            picture = Path(tmp) / "in.png"
            Image.new("RGB", (64, 64), (90, 120, 150)).save(picture)
            for use, engine, count in (("yes", None, 1), ("yes", "marigold", 1), ("yes", "cpu", 0), ("no", None, 0)):
                def settings(*args, **kw):
                    cfg = load(*args, **kw)
                    cfg.values["commercial_use"] = use
                    return cfg
                job = {"steps": [{"id": "split", "kind": "light_split", "input": str(picture),
                                  **({"engine": engine} if engine else {})}]}
                with self.subTest(use=use, engine=engine), patch.object(art_config, "load", settings):
                    shown = main.plan(job)
                    told = [w for w in shown.get("warnings", []) if "commercial use only under conditions" in w]
                    self.assertEqual(len(told), count, shown.get("warnings"))
                    if told:
                        self.assertIn("forbids the uses it lists", told[0])
                    facts = shown.get("step_licenses", {}).get("split", {}).get("light", {})
                    self.assertEqual(facts.get("commercial_use"), None if engine == "cpu" else "conditional")

    def test_exact_split_recomposes_for_any_albedo(self):
        rng = np.random.default_rng(1)
        rgb = rng.integers(0, 256, (40, 40, 3)).astype(np.uint8)
        for alb in (rng.random((40, 40, 3)), np.full((40, 40, 3), 0.5), np.zeros((40, 40, 3))):
            a8, s8, h8 = light_split.exact_split(rgb, alb, rng.random((40, 40, 3)))
            back = light_split.recompose(a8, s8, h8)
            self.assertLessEqual(int(np.abs(back.astype(int) - rgb).max()), 1)

    def test_cel_bands_leave_a_flat_albedo(self):
        h, w = 64, 80
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[8:56, 10:70] = (180, 60, 50, 255)
        rgba[8:56, 40:70, :3] = (110, 35, 42)      # shadow band, hue-shifted
        stack = layerset.LayerSet(w, h)
        stack.add("thing", rgba, role="element")
        sp = light_split.split(rgba, stack, engine="anchored", normals="bevel")
        ls = sp.layers[0]
        m = rgba[..., 3] > 0
        alb = ls.albedo[m].astype(int)
        self.assertLessEqual(int(np.ptp(alb, axis=0).max()), 12, "albedo should be one colour")
        self.assertLess(float(alb.std(axis=0).max()), 2.0)
        lit, band = float(ls.shading[20, 20].mean()), float(ls.shading[20, 50].mean())
        self.assertLess(band, 0.8 * lit, "the band belongs in the shading")
        self.assertLessEqual(float(np.ptp(ls.shading[10:54, 12:38].reshape(-1, 3), axis=0).max()), 6,
                        "the lit side is one shading level")
        sp = light_split.split(rgba, stack, engine="anchored", normals="bevel", light_fit="shading", band_merge=False)
        self.assertGreater(float(sp.layers[0].shading[20, 20].mean()), 245, "unknown light: the lit side is unshaded")
        back = light_split.recompose(ls.albedo, ls.shading, ls.highlight)
        self.assertLessEqual(int(np.abs(back[m].astype(int) - rgba[m, :3]).max()), 1)

    def test_gentle_removes_the_broad_light_and_keeps_painted_lines(self):
        h, w = 120, 120
        yy, xx = np.mgrid[0:h, 0:w]
        light = 0.35 + 0.65 * xx / (w - 1)                     # broad light, dark at the left
        paint = np.where((xx % 12) < 2, 0.15, 0.7)             # thin painted lines
        lin = (paint * light)[..., None] * np.array([0.9, 0.5, 0.3])
        rgb8 = np.round(light_split.encode(lin) * 255).astype(np.uint8)
        rgba = np.dstack([rgb8, np.full((h, w), 255, np.uint8)])
        rgba[:4], rgba[-4:], rgba[:, :4], rgba[:, -4:] = 0, 0, 0, 0
        stack = layerset.LayerSet(w, h)
        stack.add("thing", rgba, role="element")
        m = rgba[..., 3] > 0
        lum = lambda a: light_split.luminance(light_split.to_linear(a))
        def lit_ratio(alb):                                    # lit paint, right side over left side
            l = lum(alb)
            return float(l[20:100, 86:96][(xx[20:100, 86:96] % 12) >= 4].mean() /
                         l[20:100, 26:36][(xx[20:100, 26:36] % 12) >= 4].mean())
        src_ratio = lit_ratio(rgb8)
        weak = light_split.split(rgba, stack, engine="gentle", normals="bevel", strength=0.4).layers[0]
        strong = light_split.split(rgba, stack, engine="gentle", normals="bevel", strength=1.0).layers[0]
        self.assertLess(lit_ratio(strong.albedo), lit_ratio(weak.albedo))
        self.assertLess(lit_ratio(weak.albedo), src_ratio, "some of the broad light leaves the albedo")
        self.assertLess(lit_ratio(strong.albedo), 1.35)
        l = lum(strong.albedo)
        self.assertLess(float(l[60, 48]), 0.4 * float(l[60, 52]), "a painted line stays in the albedo")
        back = light_split.recompose(strong.albedo, strong.shading, strong.highlight)
        self.assertLessEqual(int(np.abs(back[m].astype(int) - rgba[m, :3]).max()), 1)
        same = light_split.split(rgba, stack, engine="gentle", normals="bevel", strength=0.0).layers[0]
        self.assertLessEqual(int(np.abs(same.albedo[m].astype(int) - rgba[m, :3]).max()), 1, "strength 0 keeps the source")
        # A brown patch on a cream part under even light is paint: the gentle engine leaves it in the albedo.
        cream = np.zeros((h, w, 4), np.uint8)
        cream[8:112, 8:112] = (235, 222, 196, 255)
        cream[8:50, 8:112, :3] = (150, 108, 78)
        patches = layerset.LayerSet(w, h)
        patches.add("head", cream, role="element")
        g = light_split.split(cream, patches, engine="gentle", normals="bevel").layers[0]
        ratio = float(lum(g.albedo[[30], [60]]).mean() / lum(g.albedo[[90], [60]]).mean())
        self.assertLess(ratio, 1.15 * float(lum(cream[[30], [60], :3]).mean() / lum(cream[[90], [60], :3]).mean()))
        ball_m, n, a8 = _sphere(96)
        lit = light_split.relight(a8, n, {"key": {"direction": [-0.5, 0.5, 0.7], "colour": [1, 1, 1], "intensity": 0.7},
                                          "ambient": [0.3] * 3})
        ball = np.dstack([lit, ball_m.astype(np.uint8) * 255])
        balls = layerset.LayerSet(96, 96)
        balls.add("ball", ball)
        sp = light_split.split(ball, balls, normals="map", normal_map=n)
        self.assertTrue(sp.light["fit"]["known"])
        self.assertEqual(sp.report["engine"], "anchored", "a known light keeps the anchored engine")

    def test_gentle_keeps_other_paint_never_clips_and_matches_touching_parts(self):
        h, w = 240, 260                                  # two parts in the middle: neither is a backdrop
        yy, xx = np.mgrid[0:h, 0:w]
        light_l = 1.0 - 0.45 * np.clip((xx - 40) / 79.0, 0, 1)   # dimmer toward the seam on the left part
        light_r = np.full((h, w), 0.55)                  # evenly dim on the right part
        base = np.array([0.85, 0.78, 0.6])
        lin = np.where((xx < 120)[..., None], light_l[..., None], light_r[..., None]) * base
        lin[100:120, 90:110] = np.array([0.95, 0.35, 0.55]) * light_l[100:120, 90:110, None]   # pink paint
        lin[140:152, 100:112] = 1.15 * base                    # pale cream paint in the shade: must not burn out
        rgb8 = np.round(light_split.encode(np.clip(lin, 0, 1)) * 255).astype(np.uint8)
        left, right = np.zeros((h, w, 4), np.uint8), np.zeros((h, w, 4), np.uint8)
        left[60:180, 40:120, :3], left[60:180, 40:120, 3] = rgb8[60:180, 40:120], 255
        right[60:180, 120:200, :3], right[60:180, 120:200, 3] = rgb8[60:180, 120:200], 255
        stack = layerset.LayerSet(w, h)
        stack.add("left", left, role="element")
        stack.add("right", right, role="element")
        sp = light_split.split(rgb8, stack, engine="gentle", normals="bevel")
        lay = {l.name: l for l in sp.layers}
        lum = lambda a: light_split.luminance(light_split.to_linear(a))
        self.assertLessEqual(int(np.abs(lay["left"].albedo[110, 100].astype(int) - rgb8[110, 100]).max()), 12,
                             "other paint keeps its own colour")
        self.assertLess(int(lay["left"].albedo[140:152, 100:112].max()), 254, "pale paint does not burn out")
        for l in sp.layers:
            m = l.alpha > 0
            self.assertLess(float((l.albedo[m].max(-1) >= 254).mean()), 0.01, f"{l.name}: the gain clips")
        sl, sr = float(lum(lay["left"].shading[[120], [117]])[0]), float(lum(lay["right"].shading[[120], [122]])[0])
        self.assertLess(abs(np.log(sl / sr)), np.log1p(light_split.GENTLE_STEP) + 0.03, "seam step limited")

    def test_glow_facts_find_glowing_spots_not_lit_highlights(self):
        h, w = 120, 120
        yy, xx = np.mgrid[0:h, 0:w]
        stack = layerset.LayerSet(w, h)
        sun = np.zeros((h, w, 4), np.uint8)
        sun[:40] = (250, 110, 20, 255)                   # a named light: orange
        stack.add("sun", sun, role="background")
        face = np.zeros((h, w, 4), np.uint8)
        face[30:120, 0:120] = (50, 80, 150, 255)         # blue skin
        r = np.hypot((yy - 70) * 1.6, xx - 40)
        eye = r < 10
        face[r < 12] = (15, 10, 25, 255)                 # a dark outline round a pink eye
        face[eye] = (200, 70, 180, 255)
        lin = light_split.to_linear(face[..., :3])
        for cx in (35, 45):                              # with two bright cores whose light fades into it
            a = np.clip(1 - (np.hypot(yy - 70, xx - cx) - 1) / 4, 0, 1)[..., None]
            lin = (1 - a) * lin + a * light_split.to_linear(np.array([[[255, 150, 245]]], np.uint8))
        face[..., :3] = np.where(face[..., 3:4] > 0, np.round(light_split.encode(lin) * 255), 0).astype(np.uint8)
        face[np.hypot(yy - 68, xx - 80) < 18, :3] = (60, 60, 65)   # a grey eye with a pale green catchlight
        a = np.clip(1 - (np.hypot(yy - 68, xx - 80) - 2) / 8, 0, 1)[..., None]   # that does not tint its halo
        lin = (1 - a) * light_split.to_linear(face[..., :3]) + a * light_split.to_linear(np.array([[[170, 255, 205]]], np.uint8))
        face[..., :3] = np.where(face[..., 3:4] > 0, np.round(light_split.encode(lin) * 255), 0).astype(np.uint8)
        robe = np.hypot(yy - 95, xx - 85) < 5            # a lit highlight in the sun's orange, hard-edged
        face[robe, :3] = (250, 120, 30)
        stack.add("face", face, role="element")
        facts, masks = light_split.glow_facts(stack, unlit=["sun"])
        self.assertEqual([(u["layer"], u["source"]) for u in facts["unlit"]], [("sun", "caller")])
        self.assertIn("face", masks)
        self.assertGreater(float(masks["face"][eye].mean()), 0.95, "the whole glowing eye is found")
        self.assertFalse((masks["face"] & (r >= 12)).any(), "up to its dark outline")
        self.assertEqual(ndimage.label(masks["face"])[1], 1, "its two cores make one shape")
        self.assertFalse(masks["face"][95, 85], "the lit orange highlight is not")
        self.assertFalse(masks["face"][68, 80], "nor the pale catchlight")
        sp = light_split.split(stack.composite()[..., :3], stack, engine="gentle", normals="bevel", unlit=["sun"])
        self.assertEqual(sp.report["glow"]["unlit"][0]["layer"], "sun")
        self.assertIn("face", sp.extras["glow_masks"])

    def test_glow_facts_find_sparks_but_not_cutout_leftovers(self):
        h, w = 120, 160
        yy, xx = np.mgrid[0:h, 0:w]
        stack = layerset.LayerSet(w, h)
        back = np.zeros((h, w, 4), np.uint8)
        back[...] = (20, 15, 20, 255)                    # a dark background with embers of the fire's colour
        lin = light_split.to_linear(back[..., :3])
        for cy, cx in ((30, 20), (30, 50), (60, 20), (60, 50), (85, 35), (45, 70), (50, 90)):
            a = np.clip(1 - (np.hypot(yy - cy, xx - cx) - 2) / 3, 0, 1)[..., None]
            lin = (1 - a) * lin + a * light_split.to_linear(np.array([[[255, 140, 40]]], np.uint8))
        back[..., :3] = np.round(light_split.encode(lin) * 255).astype(np.uint8)
        stack.add("backdrop", back, role="background")
        fire = np.zeros((h, w, 4), np.uint8)
        fire[100:] = (250, 120, 20, 255)
        stack.add("fire", fire, role="element")
        robot = np.zeros((h, w, 4), np.uint8)
        robot[20:90, 90:150] = (90, 110, 130, 255)       # the last ember sits on its edge: a cutout's leftover
        stack.add("robot", robot, role="element")
        facts, masks = light_split.glow_facts(stack)
        self.assertIn({"layer": "fire", "source": "suggested", "reason": "layer name"}, facts["emissive"])
        self.assertTrue(masks["backdrop"][30, 20] and masks["backdrop"][45, 70], "free embers are sparks")
        self.assertFalse(masks["backdrop"][50, 90], "the one on the robot's edge is not")

    def test_own_light_is_only_the_glowing_colour(self):
        h, w = 120, 120
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.hypot(yy - 60, xx - 60)
        sun = np.zeros((h, w, 4), np.uint8)
        sun[r < 40] = (240, 215, 165, 255)               # cream paper rim and brush gaps
        sun[r < 34] = (250, 100, 15, 255)                # the orange sun
        sun[(r < 34) & ((xx // 6) % 4 == 0) & (yy > 70)] = (240, 215, 165, 255)
        paper = np.zeros((h, w, 4), np.uint8)
        paper[...] = (235, 225, 200, 255)
        stack = layerset.LayerSet(w, h)
        stack.add("paper", paper, role="background")
        stack.add("sun", sun, role="element")
        weight = light_split.own_light_weight(sun)
        self.assertGreater(float(weight[50, 60]), 0.95)
        self.assertLess(float(weight[60, 97]), 0.05, "paper rim is lit like the rest")
        self.assertLess(float(weight[80, 48]), 0.05, "brush gap is lit like the rest")
        src = stack.composite()[..., :3]
        sp = light_split.split(src, stack, engine="gentle", normals="bevel", unlit=["sun"])
        lay = {l.name: l for l in sp.layers}
        self.assertEqual(int(np.abs(lay["sun"].shading[50, 60].astype(int) - 255).max()), 0)
        facts = sp.report["glow"]["unlit"]
        self.assertEqual((facts[0]["layer"], facts[0]["mask"]), ("sun", "glow/sun.png"))
        self.assertAlmostEqual(float(sp.extras["glow_masks"]["sun"][60, 97]), 0.0, places=2)

    def test_bright_spot_goes_to_the_highlight(self):
        m, n, a8 = _sphere()
        light = {"key": {"direction": [-0.5, 0.5, 0.7], "colour": [1, 1, 1], "intensity": 0.6}, "ambient": [0.4] * 3}
        lit = light_split.relight(a8, n, light, highlight=light_split.specular(n, light, 0.8, 40))
        rgba = np.dstack([lit, m.astype(np.uint8) * 255])
        stack = layerset.LayerSet(*m.shape[::-1])
        stack.add("ball", rgba)
        ls = light_split.split(rgba, stack, engine="anchored", normals="bevel").layers[0]
        self.assertGreater(int((ls.highlight[m].max(-1) > 20).sum()), 10)

    def test_light_estimate_recovers_the_direction(self):
        m, n, _ = _sphere(128)
        light = {"key": {"direction": light_split.unit([-0.6, 0.5, 0.62]).tolist(), "colour": [1, 0.9, 0.8],
                         "intensity": 0.7}, "ambient": [0.25, 0.27, 0.3]}
        s = light_split.shade(n, light)
        est = light_split.estimate_light([(n[m], s[m], np.ones(int(m.sum())))])
        cos = float(light_split.unit(est["key"]["direction"]) @ light_split.unit(light["key"]["direction"]))
        self.assertGreater(cos, np.cos(np.radians(3)))
        np.testing.assert_allclose(est["ambient"], light["ambient"], atol=0.02)

    def test_backdrop_planes_take_the_light_level_and_unknown_light_is_reported(self):
        h, w = 96, 128
        nm = np.zeros((h, w, 3))
        nm[:56] = (0, 0, 1)                                   # wall
        nm[56:] = light_split.unit([0, 0.89, 0.45])            # floor
        light = {"key": {"direction": light_split.unit([-0.5, 0.7, 0.5]).tolist(), "colour": [1, 1, 1],
                         "intensity": 0.6}, "ambient": [0.2, 0.2, 0.2]}
        s = np.minimum(light_split.shade(nm, light), 1)
        alb = np.full((h, w, 3), 0.5)
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., :3] = np.rint(light_split.encode(alb * s) * 255)
        rgba[..., 3] = 255
        stack = layerset.LayerSet(w, h)
        stack.add("room", rgba, role="background")
        sp = light_split.split(rgba, stack, engine="anchored", normals="map", normal_map=nm, light=light)
        ls = sp.layers[0]
        self.assertEqual(len(ls.stats["planes"]), 2)
        a = ls.albedo.reshape(-1, 3).astype(int)
        self.assertLessEqual(int(np.ptp(a, axis=0).max()), 2, "one albedo across wall and floor")
        self.assertEqual(sp.light["fit"]["method"], "given")
        # No light given and nothing curved to fit: unshaded, and the light is reported unknown.
        sp = light_split.split(rgba, stack, engine="anchored", normals="bevel")
        self.assertFalse(sp.light["fit"]["known"])
        self.assertEqual(sp.layers[0].stats["flat_shading"], "unshaded (flat layer)")
        # The default (auto) turns to the gentle engine when the fit is unknown, even with a light given after.
        sp = light_split.split(rgba, stack, normals="map", normal_map=nm, light=light)
        self.assertEqual(sp.report["engine"], "gentle")
        self.assertIn("unknown", sp.report["engine_choice"])
        self.assertEqual(sp.light["fit"]["method"], "given")
        with self.assertRaises(ValueError):
            light_split.split(rgba, stack, light={"key": {"direction": [0, 0]}, "ambient": 0.3})

    def test_backlit_flat_object_keeps_its_darkness_in_the_shading(self):
        h, w = 96, 128
        light = {"key": {"direction": light_split.unit([0.3, 0.6, -0.74]).tolist(), "colour": [1, 1, 1],
                         "intensity": 0.6}, "ambient": [0.2, 0.2, 0.2]}
        nm = np.zeros((h, w, 3))
        nm[..., 2] = 1                                       # everything faces the camera: the key is behind
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., :3] = np.rint(light_split.encode(np.full((h, w, 3), 0.5) * 0.2) * 255)
        rgba[..., 3] = 255
        box = np.zeros((h, w, 4), np.uint8)
        box[30:70, 40:90, :3] = np.rint(light_split.encode(np.full(3, 0.6 * 0.2)) * 255)
        box[30:70, 40:90, 3] = 255
        stack = layerset.LayerSet(w, h)
        stack.add("room", rgba, role="background")
        stack.add("box", box, role="element")
        src = rgba.copy()
        src[30:70, 40:90] = box[30:70, 40:90]
        sp = light_split.split(src, stack, engine="anchored", normals="map", normal_map=nm, light=light)
        lb = next(la for la in sp.layers if la.name == "box")
        self.assertIn("evenly lit by the light model", lb.stats["flat_shading"])
        a = light_split.to_linear(lb.albedo[35:65, 45:85]).mean()
        self.assertAlmostEqual(float(a), 0.6, delta=0.03)       # the paint, not paint x ambient
        # A flat layer the model lights unevenly is unshaded paint: no level.
        curved = _sphere(64)[1]
        self.assertIsNone(light_split.flat_level(curved, _sphere(64)[0], {**light, "key": {
            **light["key"], "direction": light_split.unit([-0.5, 0.5, 0.7]).tolist()}}))

    def test_joint_light_unknown_when_shadows_disagree_or_a_rival_fits_better(self):
        m, n, _ = _sphere(128)
        light = {"key": {"direction": light_split.unit([-0.6, 0.5, 0.62]).tolist(), "colour": [1, 1, 1],
                         "intensity": 0.7}, "ambient": [0.25, 0.25, 0.25]}
        s = light_split.shade(n, light)
        items = [(n[m], s[m] * 0.5, np.zeros(int(m.sum()), int), np.ones(int(m.sum())))]
        est = light_split.estimate_light_joint(items)
        self.assertTrue(est["fit"]["known"])
        self.assertGreaterEqual(est["fit"]["rival"], 1.0)
        along = light_split.estimate_light_joint(items, shadows=[(np.array([1.0, 0.0]), 1.0)])   # falls right
        self.assertTrue(along["fit"]["known"])
        against = light_split.estimate_light_joint(items, shadows=[(np.array([-1.0, 0.0]), 1.0)])
        self.assertFalse(against["fit"]["known"])
        self.assertIn("cast shadows point against", against["fit"]["note"])

    def test_model_normals_fall_back_with_the_reason_in_the_report(self):
        import light_models
        real = light_models.available
        light_models.available = lambda kind: False
        try:
            maps, facts = light_split.model_normals(["a.png", "b.png"])
            self.assertEqual(maps, [None, None])
            self.assertIsNone(facts["normal_map"])
            self.assertIn("not installed", facts["reason"])
            with self.assertRaises(RuntimeError):
                light_split.model_normals(["a.png"], use="marigold")
        finally:
            light_models.available = real
        m, _, a8 = _sphere(48)
        rgba = np.dstack([a8, np.where(m, 255, 0).astype(np.uint8)])
        stack = layerset.LayerSet(48, 48)
        stack.add("ball", rgba, role="element")
        sp = light_split.split(rgba, stack, normal_facts=facts)
        self.assertEqual(sp.report["normal_map"]["fallback"], light_split.NORMAL_FALLBACK)

    def test_normals_are_opengl_y_up(self):
        mask = np.zeros((40, 40), bool)
        mask[5:35, 5:35] = True
        n = light_split.layer_normals(mask, method="bevel")
        self.assertGreater(n[7, 20, 1], 0.2, "top edge faces up (+y)")
        self.assertLess(n[33, 20, 1], -0.2)
        self.assertLess(n[20, 7, 0], -0.2, "left edge faces left (-x)")

    def test_unknown_engine_and_missing_inputs_raise(self):
        img = np.zeros((8, 8, 3), np.uint8)
        with self.assertRaises(ValueError):
            light_split.split(img, engine="nope")
        with self.assertRaises(ValueError):
            light_split.split(img, engine="marigold")
        with self.assertRaises(ValueError):
            light_split.split(img, normals="map")


class ExportTests(unittest.TestCase):
    def test_write_check_and_psd_round_trip(self):
        import layer_scenes
        import psd

        case = layer_scenes.scene_case(5, size=(96, 64), style="cel", background="gradient", edge="antialiased")
        sp = light_split.split(case.source, case.truth)
        with tempfile.TemporaryDirectory() as tmp:
            path = flatlit.write(tmp, case.source, sp, case.truth, meta={"note": "test"})
            self.assertEqual(flatlit.check(tmp), [])
            doc = json.loads(path.read_text())
            self.assertEqual(doc["schema"], flatlit.SCHEMA)
            self.assertEqual([r["name"] for r in doc["layers"]], [ls.name for ls in sp.layers])
            self.assertEqual(doc["shadows"][0]["caster"], "figure")
            self.assertLessEqual(doc["recomposite"]["mean"], flatlit.RECOMPOSITE_LIMITS["mean"])
            maps = flatlit.load_maps(tmp, "figure")
            np.testing.assert_allclose(np.linalg.norm(maps["normal"], axis=-1), 1, atol=1e-6)
            got = psd.read(Path(tmp) / "layers.psd")
            names = [layer["name"] for layer in got["layers"]]
            self.assertIn("figure.shading", names)
            blends = {layer["name"]: layer["blend"] for layer in got["layers"]}
            self.assertEqual((blends["figure.albedo"], blends["figure.shading"], blends["figure.highlight"]),
                             ("normal", "multiply", "add"))
            shown = {layer["name"]: layer["blend"] for layer in got["layers"] if layer["visible"]}
            self.assertEqual(shown["figure"], "normal")
            self.assertFalse({"figure.albedo", "figure.shading", "figure.highlight"} & set(shown))
            self.assertEqual(set(shown.values()), {"normal", "multiply"})     # materials, and shadows
            self.assertEqual(doc["psd_layout"], "baked")
            (Path(tmp) / "figure.normal.png").unlink()
            self.assertTrue(any("normal missing" in p for p in flatlit.check(tmp)))

    def test_baked_psd_matches_the_authored_look_at_half_transparent_pixels(self):
        """One visible Normal leaf per material: the PSD's visible leaves composited by plain over (what GIMP,
        Krita and Inochi Creator agree on) give composite.png; live passes in folders do not at alpha 128."""
        from PIL import Image
        import psd

        h, w = 8, 12
        full = np.full((h, w), 255, np.uint8)
        half = np.zeros((h, w), np.uint8)
        half[:, 4:] = 128
        flat3 = lambda c: np.broadcast_to(np.array(c, np.uint8), (h, w, 3)).copy()  # noqa: E731

        def layer(name, alpha, albedo, shading, highlight, z):
            return light_split.LayerSplit(name, alpha, flat3(albedo), flat3(shading), flat3(highlight),
                                          np.dstack([np.zeros((h, w, 2)), np.ones((h, w))]), np.zeros((h, w)),
                                          np.zeros((h, w, 3)), np.zeros((h, w), np.int16), z=z,
                                          role="background" if z == 0 else "element")
        sp = light_split.Split(w, h, [layer("back", full, (40, 160, 220), (255, 255, 255), (0, 0, 0), 0.0),
                                      layer("cloth", half, (230, 200, 90), (140, 140, 140), (30, 20, 0), 1.0)],
                               [], {}, {})
        lit = np.array([230, 200, 90]) * 140 / 255 + np.array([30, 20, 0])
        want = np.rint(np.array([40, 160, 220]) * (1 - 128 / 255) + lit * 128 / 255)
        with tempfile.TemporaryDirectory() as tmp:
            for layout in flatlit.PSD_LAYOUTS:
                flatlit.write(Path(tmp) / layout, sp.layers[0].albedo, sp, psd_layout=layout)
                with Image.open(Path(tmp) / layout / "composite.png") as im:
                    comp = np.asarray(im)[..., :3].astype(int)
                np.testing.assert_allclose(comp[0, 6], want, atol=1)            # composite.png: authored look
                got = psd.read(Path(tmp) / layout / "layers.psd")
                ls = layerset.LayerSet(w, h)
                for i, rec in enumerate(got["layers"]):
                    if rec["visible"]:
                        ls.add(rec["name"], rec["rgba"], blend=rec["blend"], z=float(i))
                shown = ls.composite()[0, 6, :3].astype(int)
                if layout == "baked":
                    np.testing.assert_allclose(shown, want, atol=1)
                else:
                    self.assertGreater(np.abs(shown - want).max(), 8)           # live passes over the backdrop


class BenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import light_scenes

        cls.case = light_scenes.lit_case(301, kind="scene", style="flat", shading="cel", background="flat")
        cls.doc = {"light": cls.case["light"], "relights": light_scenes.RELIGHTS, "roles": cls.case["roles"]}

    def test_answer_key_passes_and_each_plant_fails_its_check(self):
        import scoring

        key = scoring.answer_key_split(self.case["lit"], self.case["keys"], self.doc)
        checks = {c["name"]: c for c in scoring.checks(scoring.score(self.case["keys"], self.doc, key, self.case["source"]))}
        for name, (op, lim) in scoring.LIMITS.items():
            v = checks[name]["value"]
            self.assertTrue(v <= lim if op == "<=" else v >= lim, f"answer key fails {name}={v}")
        for kind, target in scoring.PLANTS.items():
            m = scoring.score(self.case["keys"], self.doc, scoring.plant(key, kind), self.case["source"])
            op, lim = scoring.LIMITS[target]
            self.assertFalse(m[target] <= lim if op == "<=" else m[target] >= lim, f"plant {kind} passes {target}")


class DemoSelectionTests(unittest.TestCase):
    def test_strict_rating_minor_terms_and_seeded_top_pick(self):
        import demo

        rows = [{"id": i, "nsfw_level": "None", "weight": 1000 - i, "prompt": "a castle", "file": f"images/{i}.jpg"}
                for i in range(20)]
        rows[0]["nsfw_level"] = "Soft"
        rows[1]["prompt"] = "a Young_Girl in a field"
        rows[2]["meta"] = {"tags": ["TEEN"]}
        rows[3]["negative"] = "child, kid"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "images").mkdir()
            for r in rows:
                (Path(tmp) / r["file"]).write_bytes(b"x")
            pool = Path(tmp) / "pool.jsonl"
            pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
            picks, stats = demo.select(pool, n=5, seed=3, top=10, image_root=Path(tmp), reproducible=False)
            again, _ = demo.select(pool, n=5, seed=3, top=10, image_root=Path(tmp), reproducible=False)
        self.assertEqual([p["id"] for p in picks], [p["id"] for p in again])
        self.assertTrue(all(p["id"] >= 4 and p["id"] < 14 for p in picks))
        self.assertEqual((stats["not_strict_safe"], stats["minor_terms"]), (1, 3))

    def test_discovery_retry_words_come_from_metadata(self):
        import demo

        row = {"subject": "plant_flower", "prompt": "macro shot of a flower with layered petals, a human eye"}
        self.assertEqual(demo.subject_words(row), ["plant", "flower"])
        self.assertEqual(demo.subject_words({"subject": "object_prop", "prompt": "portrait of a sorceress"}),
                         ["sorceress"])

    def test_reproducible_recipe_and_fill_conditioning(self):
        import repro

        meta = {"seed": 123, "sampler": "DPM++ 2M Karras", "steps": 30, "cfgScale": 5, "Size": "832x1216",
                "resources": [{"name": "styleA", "type": "lora", "weight": 0.7}]}
        row = {"id": 7, "base_model": "Illustrious", "prompt": "1girl, (red cloak:1.2), forest <lora:styleA:0.7>",
               "negative": "lowres", "meta": meta, "width": 1664, "height": 2432}
        rec, why = repro.recipe(row)
        self.assertIsNone(why)
        st = rec["step"]
        self.assertEqual((st["engine"], st["model"], st["sampler"], st["scheduler"]),
                         ("sdxl", "illustrious-xl-v11", "dpmpp_2m", "karras"))
        self.assertEqual((st["seed"], st["size"], st["steps"], st["cfg"]), (123, [832, 1216], 30, 5.0))
        self.assertNotIn("lora:", st["prompt"])
        self.assertEqual(rec["loras_not_applied"], [{"name": "styleA", "weight": 0.7}])
        fill, _ = repro.fill_recipe(rec)
        self.assertEqual((fill["model"], fill["sampler"], fill["seed"]), ("illustrious-xl-v11", "dpmpp_2m", 123))
        self.assertNotIn("red cloak", fill["prompt"]["background"])
        self.assertIn("red cloak", fill["prompt"]["*"])
        self.assertEqual(repro.style_words("a knight, oil painting, warm palette, castle"), "oil painting, warm palette")
        self.assertIsNone(repro.fill_recipe(rec, "cpu")[0])
        self.assertEqual(repro.recipe({**row, "base_model": "Flux.1 D"})[1], "family_not_installed")
        self.assertEqual(repro.recipe({**row, "base_model": "SDXL Lightning"})[1], "family_distilled")
        self.assertEqual(repro.recipe({**row, "meta": {**meta, "seed": None}})[1], "no_seed")
        self.assertEqual(repro.recipe({**row, "meta": {**meta, "sampler": "Undefined"}})[1], "no_sampler")
        z, _ = repro.recipe({**row, "base_model": "ZImageTurbo", "meta": {**meta, "sampler": "er_sde_simple"}})
        self.assertEqual((z["step"]["sampler"], z["step"]["scheduler"]), ("er_sde", "simple"))
        fill, note = repro.fill_recipe(z)
        self.assertEqual(set(fill), {"engine", "prompt", "seed", "image_engine", "size"})
        self.assertIn("zimage", note)

class PlanTests(unittest.TestCase):
    def test_the_plan_names_the_card_exactly_when_the_run_takes_it(self):
        from unittest.mock import patch

        import job_fit
        import light_models
        import registry
        import steer
        import step_measure
        from PIL import Image
        from capabilities.light_split import plan

        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            whole = np.full((40, 40, 4), 200, np.uint8)
            Image.fromarray(whole).save(Path(tmp) / "whole.png")
            whole[..., 3] = 0
            whole[10:30, 10:30, 3] = 255
            Image.fromarray(whole).save(Path(tmp) / "cut.png")
            step = lambda **kw: {"kind": "light_split", "id": "a", "seed": 1, **kw}
            whole, cut = (step(input=str(Path(tmp) / f"{n}.png")) for n in ("whole", "cut"))
            with patch.object(light_models, "available", return_value=True):
                for job, group, vram in ((whole, "cuda", 7000), (cut, "cpu", 0), (step(input="@earlier"), "cuda", 7000),
                                         (step(layerset="@set"), "cpu", 0), (dict(whole, engine="cpu"), "cpu", 0)):
                    self.assertEqual(registry.needs(job)["group"], group)
                    self.assertEqual(job_fit.declarations(job, group)[1], vram)
                    self.assertEqual(plan.licence(job)["light"]["engine"], "marigold" if group == "cuda" else "cpu")
                a, b = step_measure.identities([whole, cut], steer.backend, Path(tmp))
                self.assertNotEqual(a[:3], b[:3])               # their times are kept apart
            with patch.object(light_models, "model_dir", side_effect=FileNotFoundError("marigold not found")):
                self.assertEqual(registry.needs(whole)["group"], "cuda")     # what is installed never changes the engine

    def test_without_the_model_a_whole_picture_stops_before_any_work_and_names_the_other_way(self):
        from unittest.mock import patch
        from PIL import Image
        from capabilities.light_split import plan
        from capabilities.light_split.run import run
        import installation
        import light_models
        import block_needs
        import main
        import model_registry

        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            picture = np.full((64, 64, 4), 200, np.uint8)
            Image.fromarray(picture).save(Path(tmp) / "whole.png")
            picture[..., 3] = 0
            picture[16:48, 16:48, 3] = 255
            Image.fromarray(picture).save(Path(tmp) / "cut.png")
            whole, cut = ({"id": "a", "kind": "light_split", "seed": 1, "input": str(Path(tmp) / f"{n}.png")} for n in ("whole", "cut"))
            absent = FileNotFoundError("marigold not found")
            with patch.object(light_models, "model_dir", side_effect=absent), patch.object(light_models, "diffusers_python", return_value=None):
                for step, stops in ((whole, True), ({**whole, "input": "@earlier"}, True), ({**whole, "engine": "marigold"}, True),
                                    ({**whole, "engine": "cpu"}, False), (cut, False)):
                    found = list(plan.missing_model_groups(step))
                    self.assertEqual([row[0] for row in found], ["marigold"] if stops else [], step)
                    self.assertEqual("marigold" in block_needs.groups(step), stops, step)
                bare = Path(tmp) / "bare"         # the model may be installed on the computer of this test
                bare.mkdir()
                with patch.object(main, "runtime_home", bare), patch.object(main, "OUT", bare / "output/artpipe"):
                    for told in (main.doctor(False, [whole]), main.plan({"steps": [whole]})):
                        note, = [w for w in told["warnings"] if "cannot run here" in w]
                        self.assertRegex(note, "engine=auto cannot run here.*Installed ways.*engine=cpu.*stays unsplit")
                inventory = installation.Plan(Path(tmp) / "new", model_registry.Registry(main.locks()), [whole], lambda names: [])
                self.assertIn("packages/" + light_models.DIFFUSERS_WHEEL, {i.row["path"] for i in inventory.required})
                with self.assertRaisesRegex(RuntimeError, "Missing models.*engine=cpu") as stop:
                    inventory.require()
                self.assertIn("./art install", stop.exception.fix_cmd)
            with patch.object(light_models, "maps", side_effect=RuntimeError("card lost")), \
                    self.assertRaisesRegex(RuntimeError, "card lost.*engine=cpu"):      # a crash is no other method either
                run(whole, Path(tmp) / "out", Path, None)
            run(cut, Path(tmp) / "out", Path, None)
            self.assertEqual(json.loads((Path(tmp) / "out/flatlit.json").read_text())["engine"]["chosen"]["engine"], "cpu")

    def test_the_installed_wheel_is_enough_for_the_worker(self):
        import os
        from unittest.mock import patch
        import light_models
        import segment
        from capabilities.light_split import plan

        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp, \
                patch.dict(os.environ, {"ARTPIPE_HOME": tmp, "ARTPIPE_EXTRA_PACKAGES": "", "ARTPIPE_DIFFUSERS_PYTHON": ""}), \
                patch.object(segment, "ml_python", return_value=Path(sys.executable)):
            self.assertIsNone(light_models._staged_diffusers())
            wheel = Path(tmp) / "packages" / light_models.DIFFUSERS_WHEEL
            wheel.parent.mkdir(parents=True)
            wheel.touch()
            self.assertEqual(light_models._staged_diffusers(), wheel)
            self.assertEqual(light_models.diffusers_python(), (sys.executable, str(wheel)))
        self.assertIn("torch", plan.needs({"kind": "light_split", "engine": "marigold"})["packages"])
        self.assertEqual(plan.needs({"kind": "light_split", "engine": "cpu"}), {})

    def test_the_workers_windows_site_packages_can_supply_diffusers(self):
        import os
        from unittest.mock import patch
        import light_models
        import segment

        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp) / "comfyui/.venv"
            python = venv / "Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            pipeline = venv / "Lib/site-packages/diffusers/pipelines/marigold/pipeline_marigold_intrinsics.py"
            pipeline.parent.mkdir(parents=True)
            pipeline.touch()
            with (patch.dict(os.environ, {"ARTPIPE_HOME": tmp, "ARTPIPE_EXTRA_PACKAGES": "", "ARTPIPE_DIFFUSERS_PYTHON": ""}),
                  patch.object(segment, "ml_python", return_value=python)):
                self.assertEqual(light_models.diffusers_python(), (str(python), None))

    def test_one_worker_serves_both_models(self):
        from unittest.mock import patch

        import light_models
        import worker_run

        calls = []

        def fake(command, env, name):
            job = json.loads(Path(command[-1]).read_text())
            calls.append(list(job["models"]))
            for name in ("albedo", "normals"):
                np.save(Path(job["out"]) / f"0000.{name}.npy", np.zeros((2, 2, 3)))

        with patch.object(light_models, "diffusers_python", return_value=("python", None)), \
                patch.object(light_models, "model_dir", side_effect=lambda kind: Path(kind)), \
                patch.object(worker_run, "run", fake):
            maps = light_models.maps(["a.png"])
        self.assertEqual(calls, [["intrinsics", "normals"]])
        self.assertEqual(set(maps[0]), {"albedo", "normals"})

    def test_colour_past_white_keeps_its_hue(self):
        skin = np.full((40, 40, 3), (224, 176, 150), np.uint8)
        full = np.ones((40, 40), bool)
        a, shade = light_split.transfer(skin, np.ones((40, 40, 3)), skin, full, full.astype(float), light=np.ones((40, 40, 3)))
        lin = light_split.to_linear(skin)
        np.testing.assert_allclose(a[20, 20] / a[20, 20].max(), lin[20, 20] / lin[20, 20].max(), atol=.01)
        self.assertLessEqual(float(a.max()), 1)
        np.testing.assert_allclose((a * shade)[20, 20], lin[20, 20], atol=.01)

    def test_the_light_match_does_not_bleach_the_models_paint(self):
        from unittest.mock import patch

        from PIL import Image
        n = 128
        y, x = np.mgrid[:n, :n]
        u, v = (x - 63.5) / 60, (63.5 - y) / 60
        ball = u * u + v * v < 1
        normal = np.dstack([u, v, np.sqrt(np.clip(1 - u * u - v * v, 0, 1))])
        normal[~ball] = (0, 0, 1)
        shade = np.repeat((.2 + .7 * np.clip(normal @ np.array([-.6, .3, .74]), 0, 1))[..., None], 3, -1)
        paint = np.ones((n, n, 3)) * (.85, .6, .5)
        paint[:, ::4] *= .8
        img = Image.fromarray(np.dstack([np.uint8(light_split.encode(paint * shade) * 255 + .5), np.uint8(ball * 255)]), "RGBA")
        real = light_split.shade
        with patch.object(light_split, "shade", lambda *a, **k: real(*a, **k) * .3):     # a light fitted far too dark
            out = light_split.split(img, engine="marigold", albedo=paint, shading=shade, normal_map=normal,
                                    normal_facts=light_split.marigold_facts(), flat_shading="split", light_fit="shading")
        albedo = np.asarray(out.layers[0].albedo)[..., :3][ball]
        self.assertLess(float((albedo.min(-1) >= 250).mean()), .02)
        self.assertLess(float((albedo.max(-1) >= 254).mean()), .5)

    def test_an_empty_light_part_is_reported(self):
        from PIL import Image
        from capabilities.light_split import run

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("L", (32, 32), 255).save(tmp / "mask.png")
            Image.new("RGB", (32, 32)).save(tmp / "highlight.png")
            row = {"name": "image", "role": "element", "files": {n: f"{n}.png" for n in ("mask", "highlight", "shading")}}
            for level, engine, words in ((252, "marigold", "right for a flat drawing"), (252, "cpu", "Use engine marigold"),
                                         (120, "cpu", None)):
                Image.new("RGB", (32, 32), (level,) * 3).save(tmp / "shading.png")
                (tmp / "flatlit.json").write_text(json.dumps({"layers": [row], "engine": {"chosen": {"engine": engine}}}))
                notes = run.warnings({}, tmp)
                self.assertEqual(len(notes), int(words is not None))
                if words:
                    self.assertIn(words, notes[0])


if __name__ == "__main__":
    unittest.main()
