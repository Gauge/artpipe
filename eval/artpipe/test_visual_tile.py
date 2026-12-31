"""Check that the tile step makes repeats without changing the colours."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import visual
import transform


def bricks(cut):
    """A brick wall whose last rows are cut off, so that a joint meets a brick."""
    a = np.full((160, 160, 3), (170, 165, 155), "uint8")
    for row in range(4):
        for col in range(-1, 4):
            x = col*40 + row % 2 * 20
            a[row*40+3:row*40+38, max(x+3, 0):max(x+38, 0)] = (150, 70, 55)
    return Image.fromarray(a[:160-cut])


def pattern_fixtures():
    """Cropped synthetic textures with and without known rectangular periods."""
    y, x = np.mgrid[7:160, 11:202]
    grid = np.where(((x % 31 < 3) | (y % 27 < 3))[..., None], (43, 62, 61), (207, 180, 116))
    joint = ((x + 22 * (y // 19 % 2)) % 44 < 3) | (y % 19 < 3)
    wall = np.where(joint[..., None], (218, 206, 184), (144, 65, 48))
    stripes = np.where((x % 23 < 8)[..., None], (57, 88, 120), (233, 201, 150))

    row = y // 44
    close = []
    for dy in (-1, 0, 1):
        cy = row + dy
        cell = (x - 27 * (cy % 2)) // 54
        for dx in (-1, 0, 1):
            cx = 54 * (cell + dx) + 27 * (cy % 2)
            close.append(np.hypot(x - cx, y - 44 * cy))
    first, second = np.partition(close, 1, axis=0)[:2]
    hexes = np.where((second - first < 4)[..., None], (47, 61, 71), (140, 183, 180))

    rng = np.random.default_rng(312)
    grain = rng.integers(0, 256, (*x.shape, 3), dtype=np.uint8)
    wash = np.clip(120 + 56 * np.sin((x / 17) + (y / 48)**2) + 38 * np.cos(y / 23 + x / 57), 0, 255)
    marbled = np.stack((wash, 0.75 * wash, 40 + 0.65 * wash), axis=-1)
    return {name: (Image.fromarray(a.astype(np.uint8)), repeat) for name, a, repeat in (
        ("grid", grid, (31, 27)), ("hexagons", hexes, (54, 88)), ("bricks", wall, (44, 38)),
        ("stripes", stripes, (23, None)), ("grain", grain, None), ("marbled", marbled, None),
    )}


class TileTests(unittest.TestCase):
    def test_gray16_tile_keeps_middle_grey(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "gris.png"
            Image.fromarray(np.full((31, 33), 32768, np.uint16)).save(source)
            out = visual.tile({"input": source}, root, Path)
            with Image.open(out) as tile:
                self.assertEqual(tile.convert("L").getextrema(), (128, 128))

    def drift(self, image, fixed):
        cells = [np.asarray(x.resize((4, 4), Image.Resampling.BOX), dtype=float) for x in (image, Image.fromarray(fixed))]
        return np.abs(cells[1] - cells[0]).max()

    def test_motifs_cut_at_the_border_are_not_smeared(self):
        a = np.full((128, 128, 3), (240, 235, 210), "uint8")
        a[40:60, :9] = a[90:100, -12:] = a[:7, 70:86] = (20, 20, 20)
        out = np.asarray(visual.seamless(Image.fromarray(a)))[..., 0]
        self.assertLess(((out > 60) & (out < 200)).mean(), .01)          # ink or paper, hardly anything between

    def test_a_cut_pattern_keeps_its_colours(self):
        image = bricks(6)
        self.assertGreater(self.drift(image, visual._make_tileable(image)), 20)
        fixed = visual.seamless(image)
        metrics = transform.seam_metrics(fixed)
        self.assertFalse(transform.has_seam(metrics))
        self.assertLess(self.drift(image, fixed), 20)
        middle = np.s_[40:114, 40:120]
        self.assertLessEqual(np.abs(fixed[middle].astype(int) - np.asarray(image)[middle]).max(), 1)

    def test_periodic_sine_is_preserved_without_doubled_wrap_edges(self):
        y, x = np.mgrid[:64, :64]
        gray = np.rint(127.5 + 127.5 * np.sin(2 * np.pi * x / 64) * np.cos(2 * np.pi * y / 64)).astype(np.uint8)
        source = np.repeat(gray[..., None], 3, axis=2)
        image = Image.fromarray(source)
        fixed = visual.seamless(image)
        np.testing.assert_array_equal(fixed, source)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            image.save(dest / "sine.png")
            out = visual.tile({"input": "sine.png"}, dest, lambda name: dest / name)
            with Image.open(out) as tiled:
                np.testing.assert_array_equal(np.asarray(tiled), source)
        blended = visual._blend_borders(source.astype(np.float32), broad=False)
        self.assertFalse(np.array_equal(blended[0], blended[-1]))
        self.assertFalse(np.array_equal(blended[:, 0], blended[:, -1]))
        for candidate in (fixed, blended):
            self.assertFalse(transform.has_seam(transform.seam_metrics(candidate)))

    def test_nonperiodic_eight_colour_tile_keeps_exact_palette(self):
        palette = np.array([(20, 28, 25), (35, 52, 39), (66, 92, 49), (94, 125, 60),
                            (130, 100, 69), (161, 132, 82), (211, 164, 101), (239, 198, 127)], dtype=np.uint8)
        y, x = np.mgrid[:24, :24]
        source = palette[(y * 3 + x // 2 + (y // 3) * x) % 4 + 4 * (x >= 12)]
        fixed = visual.seamless(Image.fromarray(source))
        self.assertEqual(set(map(tuple, fixed.reshape(-1, 3))), set(map(tuple, palette)))

    def test_tile_reports_residual_exact_palette_seam_and_redraw_limit(self):
        from tile_redraw import warnings

        palette = np.array([(20, 28, 25), (35, 52, 39), (66, 92, 49), (94, 125, 60),
                            (130, 100, 69), (161, 132, 82), (211, 164, 101), (239, 198, 127)], dtype=np.uint8)
        y, x = np.mgrid[:24, :24]
        cut = palette[(y * 3 + x // 2 + (y // 3) * x) % 4 + 4 * (x >= 12)]
        periodic = np.repeat(np.rint(127.5 + 127.5 * np.sin(2 * np.pi * x / 24)
                                    * np.cos(2 * np.pi * y / 24))[..., None], 3, axis=2).astype(np.uint8)
        for name, source in (("cut", cut), ("periodic", periodic)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                Image.fromarray(source).save(dest / "input.png")
                output = visual.tile({"input": "input.png"}, dest, dest.joinpath)
                notes = warnings(dest)
                if name == "cut":
                    with Image.open(output) as image:
                        pixels = np.asarray(image)
                    self.assertEqual(set(map(tuple, pixels.reshape(-1, 3))), set(map(tuple, palette)))
                    self.assertTrue(any("still visible in albedo.png" in note and "mean wrap step" in note
                                        and "No pixel-tile command redraws the cross" in note for note in notes), notes)
                else:
                    self.assertFalse(any("still visible" in note for note in notes), notes)

    def test_soft_repair_does_not_lock_a_new_doubled_edge(self):
        horizontal = np.broadcast_to(
            np.linspace(120, 130, 64, dtype=np.uint8)[None, :, None], (48, 64, 3),
        ).copy()
        vertical = np.broadcast_to(
            np.linspace(120, 130, 48, dtype=np.uint8)[:, None, None], (48, 64, 3),
        ).copy()
        for name, source, edge in (("horizontal", horizontal, "columns"), ("vertical", vertical, "rows")):
            with self.subTest(name=name):
                report = {}
                fixed = visual.seamless(Image.fromarray(source), report=report)
                self.assertEqual(report["method"], "blend_borders")
                if edge == "columns":
                    self.assertFalse(np.array_equal(fixed[:, 0], fixed[:, -1]))
                else:
                    self.assertFalse(np.array_equal(fixed[0], fixed[-1]))
                self.assertFalse(transform.has_seam(transform.seam_metrics(fixed)))

    def test_borders_are_cut_and_not_shown_through_each_other(self):
        """Dots of one colour on a ground: a fade of two copies would leave dots in between colours."""
        y, x = np.mgrid[:256, :250]
        place = np.random.default_rng(5).uniform(0, 256, (70, 2))
        near = np.min([np.hypot(x - a, y - b) for a, b in place], 0)
        image = np.where((near < 9)[..., None], (225, 215, 190), (50, 60, 45)).astype(np.float32)
        out = visual._blend_borders(image, broad=False)
        between = (out[..., 0] > 70) & (out[..., 0] < 205)
        self.assertLess(between.mean(), .02)
        metrics = transform.seam_metrics(out, channels="all")
        self.assertFalse(transform.has_seam(metrics))

    def test_the_cut_closes_where_the_picture_already_repeats(self):
        cost = np.random.default_rng(1).random((60, 20))
        line = visual._cut_line(cost, closed=True)
        self.assertEqual(line[0], line[-1])
        self.assertLessEqual(np.abs(np.diff(line)).max(), 1)

    def test_a_soft_light_change_still_uses_the_smooth_correction(self):
        ramp = np.linspace(120, 130, 64)[None, :, None]
        image = Image.fromarray(np.broadcast_to(ramp, (48, 64, 3)).astype("uint8"))
        np.testing.assert_array_equal(visual.seamless(image), visual._make_tileable(image))

    def test_generated_tileable_pictures_pass_the_seam_check(self):
        import json
        import transform
        from capabilities.materialset import run as material
        import qacheck

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wall.png"
            im = bricks(6)
            im.save(path)
            # Materialseam averages colour channels, while QA uses the largest channel per pixel.
            tm = transform.seam_metrics(im)
            md = material._seam_delta(np.asarray(im), wrap_u=True, wrap_v=True, periodic=False)
            qm, _, _ = qacheck._image(path, qacheck._DEFAULTS)
            self.assertAlmostEqual(tm["seam"], md, places=5)
            self.assertAlmostEqual(
                qm["seam"], max(transform.wrap_edge_steps(np.asarray(im), peak_channel=True)) / 255)
            self.assertGreater(qm["seam"], tm["seam"])
            # Automatic border repair is reported explicitly in tile_repair.json
            res = visual._verify_or_repair_tile(path)
            self.assertTrue(res.get("repaired"))
            rep = json.loads((Path(folder) / "tile_repair.json").read_text())
            self.assertTrue(rep["repaired"])
            self.assertIn(rep["method"], ("periodic", "blend_borders", "hard_cut"))
            import contract
            outputs = contract.declaration({"kind": "image", "tileable": True}, {})["named"]
            self.assertEqual(outputs["tile_repair"], {"path": "tile_repair.json", "type": "json"})
            self.assertLess(self.drift(bricks(6), np.asarray(Image.open(path))), 20)

    def test_step_writes_the_tile_and_its_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            bricks(6).save(dest / "in.png")
            out = visual.tile({"input": "in.png"}, dest, lambda name: dest / name)
            with Image.open(out) as tiled, Image.open(dest / "repeat-check.png") as repeat:
                self.assertEqual(tiled.size, (160, 80))
                self.assertEqual(repeat.size, (320, 160))

    def test_regular_patterns_use_untouched_whole_periods(self):
        for name, (image, period) in pattern_fixtures().items():
            if period is None:
                continue
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)
                image.save(dest / "source.png")
                out = visual.tile({"input": "source.png"}, dest, lambda name: dest / name)
                with Image.open(out) as tiled:
                    width, height = tiled.size
                    for n, original, unit in zip(tiled.size, image.size, period):
                        self.assertEqual(n % unit if unit else n, 0 if unit else original)
                    got = np.asarray(tiled)
                    src = np.asarray(image)
                    # Matching a short prefix locates the crop without comparing every full candidate.
                    self.assertTrue(any(np.array_equal(src[y:y+height, x:x+width], got)
                                        for y in range(image.height - height + 1)
                                        for x in range(image.width - width + 1)
                                        if np.array_equal(src[y:y+6, x:x+6], got[:6, :6])))

    def test_staggered_rows_can_reveal_a_repeat_without_a_full_vertical_overlap(self):
        from tile_period import crop_repeat

        image, _ = pattern_fixtures()["hexagons"]
        image = image.crop((0, 0, image.width, 104))
        fixed = crop_repeat(np.asarray(image))
        self.assertEqual(fixed.shape[:2], (88, 162))

    def test_irregular_and_fixed_size_callers_keep_the_previous_result(self):
        fixtures = pattern_fixtures()
        for name, image, preserve_size in (("grain", fixtures["grain"][0], False),
                                           ("marbled", fixtures["marbled"][0], False),
                                           ("grid", fixtures["grid"][0], True)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)
                image.save(dest / "source.png")
                out = visual.tile({"input": "source.png"}, dest, lambda name: dest / name,
                                  preserve_size=preserve_size)
                with Image.open(out) as tiled:
                    np.testing.assert_array_equal(tiled, visual.seamless(image))

    def tiled(self, rgba):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            Image.fromarray(rgba).save(dest / "source.png")
            with Image.open(visual.tile({"input": "source.png"}, dest, lambda name: dest / name)) as out:
                self.assertEqual(out.mode, "RGBA")
                return np.asarray(out)

    def test_a_cut_out_keeps_its_clear_parts(self):
        y, x = np.mgrid[:96, :96]
        rgba = np.zeros((96, 96, 4), "uint8")
        rgba[..., 0] = 255  # a colour hidden under the clear pixels
        rgba[np.hypot(x - 48, y - 48) < 30] = (40, 160, 70, 255)
        fixed = self.tiled(rgba)
        np.testing.assert_array_equal(fixed[..., 3], rgba[..., 3])
        self.assertEqual(set(map(tuple, fixed[fixed[..., 3] > 0][:, :3])), {(40, 160, 70)})

    def test_a_cut_out_across_the_border_repeats(self):
        y, x = np.mgrid[:96, :96]
        rgba = np.zeros((96, 96, 4), "uint8")
        rgba[..., 0] = 255
        rgba[np.hypot(x - 90, y - 40) < 25] = (40, 160, 70, 255)
        fixed = self.tiled(rgba)
        metrics = transform.seam_metrics(fixed, channels="all")
        self.assertFalse(transform.has_seam(metrics))
        self.assertEqual(fixed[80, 40, 3], 0)
        self.assertLess(np.abs(fixed[fixed[..., 3] > 8][:, :3].astype(int) - (40, 160, 70)).max(), 20)


if __name__ == "__main__":
    unittest.main()
