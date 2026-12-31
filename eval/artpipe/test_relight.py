"""Relight block: exact recomposition, light direction, cast shadows, emission, refusals and the file wrapper."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layerset  # noqa: E402
import light_split as ls  # noqa: E402
import relight  # noqa: E402


def scene(w=96, h=72):
    """A grey backdrop and a card in front of it, both facing the viewer."""
    split = ls.Split(w, h, [], [], ls.default_light(), {"engine": "test"})
    flat = np.zeros((h, w, 3))
    flat[..., 2] = 1
    for name, depth, box in (("wall", 0.2, (0, 0, w, h)), ("card", 0.6, (36, 20, 60, 52))):
        alpha = np.zeros((h, w), np.uint8)
        alpha[box[1]:box[3], box[0]:box[2]] = 255
        rgb = np.full((h, w, 3), 160 if name == "wall" else 200, np.uint8)
        white = np.full((h, w, 3), 255, np.uint8)
        split.layers.append(ls.LayerSplit(name, alpha, rgb, white, np.zeros_like(rgb), flat.copy(),
                                          np.where(alpha > 0, depth, 0.0), np.zeros((h, w, 3)), None, z=float(len(split.layers))))
    return split


def lit(split, lights, **kw):
    kw.setdefault("detail", 0.0)
    out, facts = relight.relight(split, lights, **kw)
    return {x.name: x for x in out}, facts


class Relight(unittest.TestCase):
    def test_maps_recompose_exactly_and_alpha_is_kept(self):
        split = scene()
        out, _ = lit(split, [{"direction": [-0.5, 0.3, 0.8], "colour": "#ffcc88", "intensity": 1.6, "specular": 0.4}],
                     ambient=[0.1, 0.1, 0.2])
        for l in split.layers:
            x = out[l.name]
            np.testing.assert_array_equal(x.rgba[..., 3], l.alpha)
            back = l.albedo / 255 * (x.shading / 255) * (x.shadow / 255) * 255 + x.highlight
            solid = l.alpha > 0
            self.assertLessEqual(np.abs(np.clip(back, 0, 255) - x.rgba[..., :3])[solid].max(), 0.51)

    def test_plain_full_ambient_returns_the_albedo(self):
        split = scene()
        out, _ = lit(split, [], ambient=1.0)
        self.assertLessEqual(int(np.abs(out["wall"].rgba[..., :3].astype(int) - 160).max()), 1)

    def test_shadow_falls_away_from_the_light(self):
        out, facts = lit(scene(), [{"direction": [-0.7, 0.0, 0.7]}], soft_backdrops=0)
        wall = out["wall"].shadow[36, :, 0].astype(int)
        self.assertLess(wall[66], 100)              # right of the card, away from the light on the left
        self.assertGreater(wall[28], 240)
        out, _ = lit(scene(), [{"direction": [-0.7, 0.0, 0.7], "shadow": False}])
        self.assertEqual(int(out["wall"].shadow.min()), 255)
        half, _ = lit(scene(), [{"direction": [-0.7, 0.0, 0.7], "shadow": 0.5}], soft_backdrops=0)
        self.assertTrue(120 < half["wall"].shadow[36, 66, 0] < 240)

    def test_text_sky_paper_and_own_light_neither_cast_nor_catch(self):
        light = [{"direction": [-0.7, 0.0, 0.7]}]
        split = scene()
        split.layers[1].name = "title_text"
        out, facts = lit(split, light, soft_backdrops=0)
        self.assertEqual(int(out["wall"].shadow.min()), 255)
        self.assertEqual(facts["no_cast"], {"title_text": "name"})
        out, _ = lit(split, light, soft_backdrops=0, no_cast=[])
        self.assertLess(int(out["wall"].shadow[36, 66, 0]), 100)
        split = scene()                             # a card glowing by itself casts none either
        out, facts = lit(split, light, soft_backdrops=0, emissive=[{"layer": "card"}])
        self.assertEqual(int(out["wall"].shadow.min()), 255)
        split = scene()
        split.layers[0].albedo[...] = 246           # a blank sheet of paper behind the card catches none
        out, facts = lit(split, light, soft_backdrops=0)
        self.assertEqual(facts["no_catch"], {"wall": "paper backdrop"})
        self.assertEqual(int(out["wall"].shadow.min()), 255)
        out, _ = lit(split, light, soft_backdrops=0, no_catch=[])
        self.assertLess(int(out["wall"].shadow[36, 66, 0]), 100)

    def test_shadow_on_a_blurred_backdrop_is_soft(self):
        light = [{"direction": [-0.7, 0.0, 0.7]}]
        rng = np.random.default_rng(3)
        texture = rng.integers(60, 200, (72, 96)).astype(np.float64)
        from scipy import ndimage

        def stack(blur):
            split = scene()
            wall = ndimage.gaussian_filter(texture, blur) if blur else texture
            split.layers[0].albedo[...] = np.clip(wall, 0, 255).astype(np.uint8)[..., None]
            split.layers[1].albedo[...] = np.clip(texture[::-1], 0, 255).astype(np.uint8)[..., None]
            return split
        sharp, facts = lit(stack(0), light)
        self.assertNotIn("wall", facts["soft_backdrops"])
        blurred, facts = lit(stack(3), light)
        self.assertGreater(facts["soft_backdrops"]["wall"], 0.5)
        h, s = sharp["wall"].shadow[36, :, 0].astype(int), blurred["wall"].shadow[36, :, 0].astype(int)
        self.assertGreater(s.min(), h.min() + 40, "lighter")
        self.assertGreater(int(((s > 20) & (s < 235)).sum()), int(((h > 20) & (h < 235)).sum()) + 4, "wider penumbra")

    def test_position_light_falls_off(self):
        out, _ = lit(scene(), [{"position": [10, 60, 40], "radius": 20, "intensity": 3, "shadow": False}])
        row = out["wall"].rgba[60, :, 0].astype(int)
        self.assertGreater(row[10], row[90] + 40)

    def test_layers_limit_a_light(self):
        out, _ = lit(scene(), [{"direction": [0, 0, 1], "layers": ["card"], "shadow": False}])
        self.assertEqual(int(out["wall"].rgba[..., :3].max()), 0)
        self.assertGreater(int(out["card"].rgba[30, 40, 0]), 180)

    def test_emission_glows_and_lights_neighbours(self):
        split = scene()
        mask = np.zeros((72, 96))
        mask[30:36, 44:50] = 1
        dark, _ = lit(split, [], ambient=0.02)
        glow, facts = lit(split, [], ambient=0.02, emissive=[{"mask": mask, "colour": "#ffaa33", "glow": 6, "light": 1.0}])
        self.assertGreater(int(glow["card"].rgba[33, 47, 0]), 230)
        self.assertGreater(int(glow["card"].highlight[33, 47, 0]), int(glow["card"].highlight[48, 38, 0]) + 30)
        self.assertGreater(int(glow["card"].rgba[33, 40, 0]), int(dark["card"].rgba[33, 40, 0]) + 20)
        self.assertEqual(facts["emitters"][0]["lights"], 1)
        self.assertLess(int(glow["wall"].rgba[2, 2, 0]), 100)

    def test_guide_brings_light_not_edges(self):
        split = scene()
        guide = np.zeros((72, 96, 3))
        guide[:, :48] = 0.3                          # a lit left half with a hard edge the art does not have
        out, _ = lit(split, [], guide=guide)
        row = out["wall"].shading[60, :, 0].astype(int)
        self.assertGreater(row[8], row[90] + 60)
        self.assertLess(np.abs(np.diff(row)).max(), 90)

    def test_inflated_disc_is_a_sphere(self):
        yy, xx = np.mgrid[0:101, 0:101] - 50.0
        disc = np.hypot(xx, yy) <= 40
        import normalmap
        with patch.object(normalmap, "inflate_u", wraps=normalmap.inflate_u) as solve:
            n = relight.inflate_normals(disc)
            self.assertEqual(solve.call_count, 1)
        inner = np.hypot(xx, yy) < 30
        np.testing.assert_allclose(n[..., 0][inner], xx[inner] / 40, atol=0.08)
        np.testing.assert_allclose(n[..., 1][inner], -yy[inner] / 40, atol=0.08)
        np.testing.assert_allclose(relight.inflate_normals(np.ones((20, 20), bool))[..., 2], 1, atol=1e-3)
        with patch.object(normalmap, "inflate_u", wraps=normalmap.inflate_u) as solve:
            h = normalmap.rounded(disc.astype(np.float32))
            self.assertEqual(solve.call_count, 1)
        gy, gx = np.gradient(h)
        m = np.stack([-gx, gy, np.ones_like(h)], -1)
        m /= np.linalg.norm(m, axis=-1, keepdims=True)
        np.testing.assert_allclose(m[inner], n[inner], atol=0.05)

    def test_colour_filed_as_highlight_is_restored(self):
        layer = scene().layers[1]
        source = layer.albedo.copy()
        layer.albedo[:], layer.highlight[:] = 3, 197
        self.assertEqual(relight.restore_colour(layer, source), int((layer.alpha > 0).sum()))
        self.assertEqual(int(layer.albedo[30, 40, 0]), 200)

    def test_dark_paint_beside_black_lines_keeps_its_colour(self):
        art = np.zeros((160, 160, 4), np.uint8)
        art[20:140, 20:140] = (0, 0, 0, 255)
        art[24:136, 24:78, :3] = (150, 90, 50)
        art[24:136, 82:136, :3] = (31, 12, 12)
        split, _ = relight.from_picture(art)
        relit = relight.relight(split, [], ambient=1.0)[0][0].rgba
        self.assertLess(np.abs(relit[60:100, 95:125, :3].astype(int) - (31, 12, 12)).max(), 6)

    def test_a_light_from_behind_draws_a_rim_on_its_side(self):
        yy, xx = np.mgrid[0:200, 0:200]
        r = np.hypot(xx - 100, yy - 100)
        art = np.zeros((200, 200, 4), np.uint8)
        art[r < 80] = (110, 80, 60, 255)
        split, _ = relight.from_picture(art, albedo_is_source=True)
        for x in (1, -1):
            relit = relight.relight(split, [{"direction": [0.6 * x, 0, -1]}], ambient=[.2] * 3)[0][0].rgba[100, :, 0].astype(int)
            near, far = (relit[176], relit[24]) if x > 0 else (relit[24], relit[176])
            self.assertGreater(near, 130)
            self.assertLess(far, 65)
            self.assertLess(relit[100], 65)

    def test_an_estimated_shape_follows_the_edges_of_the_picture(self):
        art = np.full((120, 160, 3), 200, np.uint8)
        art[:, 80:] = 60
        field = np.zeros((120, 160))
        field[:, 84:] = 1                                       # the estimate misses the outline by 4 px
        field += np.random.default_rng(3).normal(0, 0.2, field.shape)
        out = relight.by_picture(field, art, size=0.03)
        self.assertGreater(out[20:-20, 81:84].mean() - out[20:-20, 76:79].mean(), 0.4)
        self.assertLess(out[20:-20, 20:60].std(), 0.06)

    def test_blank_paper_is_flat_and_a_sky_is_not_paper(self):
        art = np.full((200, 200, 3), 246, np.uint8)
        art[50:150, 50:150] = (90, 120, 80)
        margin = relight.paper_margin(art)
        self.assertGreater(margin[20, 20], 0.95)
        self.assertLess(margin[100, 100], 0.05)
        art[120:] = (60, 80, 120)                               # sea to the lower rim: now it is a sky
        self.assertEqual(float(relight.paper_margin(art).max()), 0)
        whole = np.dstack([np.full((200, 200, 3), 246, np.uint8), np.full((200, 200), 255, np.uint8)])
        whole[50:150, 50:150, :3] = (90, 120, 80)
        hills = np.random.default_rng(1).random((5, 5))
        depth = relight._resize(hills, 200, 200)
        split, _ = relight.from_picture(whole, depth=depth, estimated=True)
        lit = relight.relight(split, [{"direction": [-1, .2, .4]}], ambient=[.2] * 3)[0][0].rgba
        self.assertLess(np.ptp(lit[5:40, 5:195, 0].astype(int)), 12)

    def test_bands_step_the_light(self):
        split = scene()
        yy, xx = np.mgrid[0:split.height, 0:split.width]
        n = np.dstack([np.sin((xx / split.width - 0.5) * 3), 0 * xx, np.cos((xx / split.width - 0.5) * 3)])
        split.layers = split.layers[:1]
        split.layers[0].normal = n
        lit = {b: relight.relight(split, [{"direction": [1, 0, 0.2], "bands": b, "shadow": False}], ambient=0.1,
                                  detail=0.0)[0][0].shading[5, :, 0] for b in (0, 2)}
        self.assertEqual(len(np.unique(lit[2])), 3)
        self.assertGreater(len(np.unique(lit[0])), 8)
        with self.assertRaises(ValueError):
            relight.validate([{"direction": [1, 0, 0], "bands": 2.5}])

    def test_far_backdrop_does_not_shade_its_own_ground(self):
        split = scene()
        split.layers = split.layers[:1]
        back = split.layers[0]
        yy = np.mgrid[0:split.height, 0:split.width][0]
        half = split.height // 2
        back.depth = np.where(yy < half, 0.0, (yy - half) / half)
        lit = relight.relight(split, [{"direction": [0.2, 0.6, -0.5]}], ambient=0.2, detail=0.0)[0][0]
        self.assertGreater(int(lit.shadow.min()), 250)

    def test_unlit_area_keeps_its_source_colours(self):
        split = scene()
        back = split.layers[0]
        back.shading[:] = 200
        back.highlight[:] = 11
        source = ls.recompose(back.albedo, back.shading, back.highlight)
        mask = np.zeros((split.height, split.width))
        mask[:20] = 1
        light = [{"direction": [1, 0.2, 0.4], "colour": "#ff3000"}]
        plain, _ = relight.relight(split, light, detail=0.0)
        lits, facts = relight.relight(split, light, detail=0.0, unlit=[{"mask": mask}])
        seen = (mask > 0) & (split.layers[1].alpha == 0)
        self.assertLessEqual(int(np.abs(lits[0].rgba[..., :3].astype(int) - source)[seen].max()), 1)
        np.testing.assert_array_equal(lits[0].rgba[20:], plain[0].rgba[20:])
        self.assertTrue(facts["unlit"][back.name][:20].any())
        dim, _ = relight.relight(split, light, detail=0.0, unlit=[{"mask": mask, "intensity": 0.2}])
        self.assertLess(int(dim[0].rgba[5, 5, :3].max()), int(source[5, 5].max()))
        for bad in ([{}], [{"area": "sky"}], [{"layer": "a", "intensity": -1}], {"mask": "m"}):
            with self.assertRaises(ValueError):
                relight.validate([], 0.5, None, bad)

    def test_streaks_a_split_cancels_are_not_detail(self):
        split = scene()
        back = split.layers[0]
        light = [{"direction": [0, 0, 1], "intensity": 0.8}]
        clean = relight.relight(split, light)[0][0].rgba.astype(int)
        whole = ls.recompose(back.albedo, back.shading, back.highlight).astype(int)
        back.shading[:, ::6] = back.shading[:, ::6] // 2
        back.highlight[:] = np.clip(whole - np.rint(back.albedo * (back.shading / 255.0)), 0, 255)
        streaked = relight.relight(split, light)[0][0].rgba.astype(int)
        self.assertLessEqual(int(np.abs(streaked - clean).max()), 2)

    def test_refusals(self):
        for lights, amb, emit in (([], None, None), ([{"intensity": 1}], None, None), ([{"direction": [0, 0, 0]}], None, None),
                                  ([{"direction": [0, 0, 1], "position": [1, 2, 3]}], None, None),
                                  ([{"direction": [0, 0, 1], "colour": "red"}], None, None),
                                  ([{"direction": [0, 0, 1], "shadow": 2}], None, None), ([], None, [{"glow": 3}])):
            with self.assertRaises(ValueError, msg=str((lights, emit))):
                relight.validate(lights, amb, emit)

    def test_computed_light_only_needs_a_card_for_depth_estimation(self):
        import job_fit

        host = {"device_resolution": {"ok": False, "mode": "error"}}
        step = dict(kind="relight", input="x.png", lights=[dict(direction=[1, 1, 1])])
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"))      # hidden cards would mean the processor
        for options in (dict(shape="flat"), dict(shape="bevel"), dict(depth="depth.png")):
            self.assertFalse(job_fit.needs_card({**step, **options}, host))
        self.assertTrue(job_fit.needs_card(step, host))
        self.assertTrue(job_fit.needs_card(dict(step, shape="flat", engine="redraw"), host))


class Files(unittest.TestCase):
    def run_step(self, tmp, **step):
        dest = Path(tmp) / f"out{len(list(Path(tmp).iterdir()))}"
        dest.mkdir()
        relight.run_relight(step, dest, lambda p: Path(tmp) / p)
        return dest, json.loads((dest / "relight.json").read_text())

    def test_flatlit_already_contains_depth(self):
        import main
        import job_fit
        import block_needs

        with tempfile.TemporaryDirectory() as tmp, patch.object(main, "ROOT", Path(tmp)):
            root = Path(tmp)
            Image.new("RGB", (64, 64), "blue").save(root / "in.png")
            import flatlit
            picture = np.full((64, 64, 4), 255, np.uint8)
            flatlit.write(root / "maps", picture, ls.split(picture, engine="gentle"), psd=False)
            split = dict(id="split", kind="light_split", input="in.png", engine="cpu")
            for source in ("maps/flatlit.json", "@split", "in.png"):
                light = dict(kind="relight", id="lit", input=source, lights=[{"direction": [0, 0, 1]}])
                step = main.validate({"steps": [split, light]})["steps"][-1]
                self.assertEqual(block_needs.DEPTH in block_needs.groups(step), source == "in.png")
                self.assertEqual(job_fit.needs_card(step), source == "in.png")

    def test_cutout_layerset_and_mask_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            yy, xx = np.mgrid[0:64, 0:64]
            ball = np.zeros((64, 64, 4), np.uint8)
            ball[(xx - 32) ** 2 + (yy - 32) ** 2 < 400] = (180, 90, 60, 255)
            Image.fromarray(ball).save(Path(tmp) / "ball.png")
            light = [{"direction": [-0.8, 0.0, 0.5]}]
            dest, doc = self.run_step(tmp, input="ball.png", lights=light, ambient=[0.05, 0.05, 0.05])
            relit = np.asarray(Image.open(dest / "relit.png"))
            self.assertGreater(int(relit[32, 16, 0]), int(relit[32, 48, 0]) + 60)      # lit from the left
            np.testing.assert_array_equal(relit[..., 3], ball[..., 3])
            self.assertEqual(doc["input"]["normals"], "bevel")
            self.assertLessEqual(doc["stack_error"]["max_solid"], 2)
            stack = layerset.load(dest / "stack/layerset.json")
            self.assertEqual([la.blend for la in stack.ordered()], ["normal", "multiply", "multiply", "add"])

            layers = layerset.LayerSet(64, 64)
            layers.add("back", np.full((64, 64, 4), 200, np.uint8) | np.array([0, 0, 0, 255], np.uint8), role="background")
            layers.add("ball", ball)
            layers.save(Path(tmp) / "set")
            Image.fromarray((ball[..., 3] // 2)).save(Path(tmp) / "mask.png")
            dest, doc = self.run_step(tmp, input="set/layerset.json", lights=light, shape="bevel",
                                      emissive=[{"mask": "mask.png", "colour": "#00ff00"}])
            self.assertEqual([r["name"] for r in doc["layers"]], ["back", "ball"])
            self.assertTrue((dest / "layers/ball.shadow.png").is_file())
            Image.new("RGB", (8, 8)).save(Path(tmp) / "small.png")
            with self.assertRaises(ValueError):          # a map of another size
                self.run_step(tmp, input="ball.png", lights=light, albedo="small.png")

    def test_flat_art_keeps_its_colours(self):
        with tempfile.TemporaryDirectory() as tmp:
            art = np.full((32, 32, 4), 255, np.uint8)
            art[:16, :, :3], art[16:, :, :3] = (40, 60, 90), (220, 180, 60)
            Image.fromarray(art).save(Path(tmp) / "art.png")
            dest, _ = self.run_step(tmp, input="art.png", ambient=[1, 1, 1], shape="flat", albedo_source=True)
            relit = np.asarray(Image.open(dest / "relit.png")).astype(int)
            self.assertLessEqual(np.abs(relit - art).max(), 1)

    def test_an_outline_in_the_depth_map_is_no_slope(self):
        depth = np.full((160, 160), 0.2)
        depth[:, 60:110] = 0.7
        soft = ndimage.gaussian_filter(depth, 1.5)
        n = ls.depth_normals(soft, np.ones(depth.shape, bool), 0.5 * 226)
        self.assertGreater(n[..., 2].min(), 0.99)              # both sides face the viewer, also on the outline
        sharp = ls.sharp_depth(soft)
        self.assertLess(((sharp > 0.25) & (sharp < 0.65)).mean(), 0.01)
        slope = np.tile(np.linspace(0, 1, 160), (160, 1))
        tilted = ls.depth_normals(slope, np.ones(depth.shape, bool), 0.5 * 226)
        self.assertLess(tilted[80, 80, 0], -0.4)               # rises to the right, so it leans to the left

    def test_the_dip_an_estimate_makes_beside_an_outline_is_not_spread(self):
        depth = np.full((160, 160), 0.2)
        depth[:, 60:110] = 0.7
        depth[:, 111:113] = 0.05                               # as an estimate undershoots
        self.assertGreater(ls.sharp_depth(depth)[80, 105:120].min(), 0.19)

    def test_an_estimated_outline_throws_no_specks(self):
        """Traced smaller than the picture, a thin arm in front of a far wall still has only two depths."""
        art = np.full((300, 300, 4), 255, np.uint8)
        art[..., :3] = 160
        yy, xx = np.mgrid[:300, :300]
        ring = np.hypot(yy - 150, xx - 100)
        depth = np.where(abs(ring - 50) < 5, 0.8, 0.1)
        depth[:20] = 0                                          # so the wall is not the far end, which takes no shadow
        split, _ = relight.from_picture(art, shape="flat", depth=depth)
        with patch.object(relight, "SHADOW_SIDE", 211):
            lit = relight.relight(split, [{"direction": [-.75, .4, .75]}], ambient=[.2] * 3)[0][0]
        self.assertGreater(lit.shadow[ring < 38].min(), 235)            # the ring's own shadow falls further right

    def test_a_gently_curved_thing_is_rounder_and_a_steep_floor_stays(self):
        across = np.tile(np.linspace(0, 1, 160), (160, 1))
        full = np.ones(across.shape, bool)
        for rise, low, high in ((0.1, 2.0, 3.1), (2.0, 0.99, 1.05)):
            n = ls.depth_normals(across, full, rise * 159)[80, 80]
            self.assertTrue(low < -n[0] / n[2] / rise < high, rise)

    def test_nearer_paper_does_not_turn_the_paintings_border(self):
        paper = np.ones((200, 200), np.float32)
        paper[30:170, 30:170] = 0
        depth = np.where(paper > 0, .6, .3).astype(np.float32)
        out = relight.without_paper(depth, paper)
        np.testing.assert_allclose(out, .3, atol=.01)
        sky = np.where(paper > 0, 0, .3).astype(np.float32)       # blank sky behind the scene stays behind it
        np.testing.assert_allclose(relight.without_paper(sky, paper), sky, atol=.01)
        np.testing.assert_array_equal(relight.without_paper(depth, np.zeros_like(paper)), depth)

    def test_a_burnt_highlight_takes_the_hue_of_its_own_surface(self):
        n = 256
        y, x = np.mgrid[:n, :n]
        spot = np.exp(-((x - 64) ** 2 + (y - 128) ** 2) / (2 * 26 ** 2))[..., None]
        skin = np.array([.36, .19, .13]) * (1 - spot) + np.array([.9, .85, .8]) * spot
        art = np.where((x < 128)[..., None], skin, np.array([.05, .1, .4]))          # skin beside a blue wall
        art[100:150, 180:230] = .95                                                 # a white mug on the wall
        rgb = np.uint8(np.clip(ls.encode(art), 0, 1) * 255 + .5)
        out = relight.true_hue(rgb, np.ones((n, n), bool))
        cheek, mug = out[128, 64], out[125, 205]
        self.assertLess(cheek[2] / cheek[0], .55)                                   # was .89, the skin has .36
        self.assertGreater(cheek[2] / cheek[0], .3)
        self.assertGreater(mug.min() / mug.max(), .93)
        np.testing.assert_allclose(out[20, 64], ls.to_linear(rgb)[20, 64], atol=.01)
        cloth = np.where((x < 200)[..., None], np.array([.9, .55, .05]), np.array([.3, .2, .08]))
        cloth = ndimage.gaussian_filter(cloth, (0, 20, 0))                          # yellow cloth with a dull fold
        rgb = np.uint8(ls.encode(cloth) * 255 + .5)
        np.testing.assert_allclose(relight.true_hue(rgb, np.ones((n, n), bool))[128, 60], ls.to_linear(rgb)[128, 60], atol=.01)

    def test_a_pale_room_is_not_paper(self):
        split = scene()
        wall = split.layers[0]
        wall.albedo[...] = 246
        self.assertTrue(relight.paper_like(wall))
        wall.depth[:] = np.linspace(0, 0.6, wall.depth.shape[0])[:, None]
        self.assertFalse(relight.paper_like(wall))

    def test_a_light_that_reaches_nothing_says_so(self):
        from capabilities.relight import run

        with tempfile.TemporaryDirectory() as tmp:
            art = np.full((64, 64, 4), 255, np.uint8)
            art[..., :3] = (150, 110, 90)
            Image.fromarray(art).save(Path(tmp) / "whole.png")
            for z, count in ((-1, 1), (1, 0)):
                dest, _ = self.run_step(tmp, input="whole.png", shape="flat", lights=[{"direction": [0.3, 0.4, z]}], ambient=[.2] * 3)
                notes = run.warnings({}, dest)
                self.assertEqual(len(notes), count)
                if count:
                    self.assertIn("behind the picture", notes[0])

    def test_an_almost_black_picture_is_brightened_and_says_so(self):
        from capabilities.relight import run

        with tempfile.TemporaryDirectory() as tmp:
            for level, low, high, words in ((30, 5, 200, "brightened"), (4, 0, 0, "too little light"), (120, 1, 1, None)):
                art = np.zeros((48, 48, 4), np.uint8)
                art[..., 3], art[:, :24, :3], art[:, 24:, :3] = 255, level, level // 2
                Image.fromarray(art).save(Path(tmp) / "dark.png")
                dest, doc = self.run_step(tmp, input="dark.png", ambient=[1, 1, 1], shape="flat")
                self.assertTrue(low <= doc["input"]["brightened"] <= high)
                notes = run.warnings({}, dest)
                self.assertEqual(len(notes), int(words is not None))
                shown = np.asarray(Image.open(dest / "relit.png"))[24, 6, 0]
                if words:
                    self.assertIn(words, notes[0])
                self.assertTrue(shown > 150 if level == 30 else abs(int(shown) - level) <= 2)


if __name__ == "__main__":
    unittest.main()
