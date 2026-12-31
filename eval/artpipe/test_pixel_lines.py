"""Drawn lines on the pixel grid: the outline closes in one colour, and what has no drawn outline is left alone."""
import json
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import pixel_lines  # noqa: E402
import pixelize  # noqa: E402
import transform_grid  # noqa: E402
import uneven_grid  # noqa: E402

INK, FILL = (20, 16, 18), (90, 160, 90)


def thing(line=9, at=(256, 250), extra=()):
    """A round thing with a bar standing on it, antialiased, drawn four times as large."""
    s = 4
    canvas = np.zeros((512 * s, 512 * s, 4), np.uint8)
    c = (at[0] * s, at[1] * s)

    def shape(grow, colour):
        cv2.circle(canvas, c, int((170 + grow) * s), (*colour, 255), -1)
        cv2.rectangle(canvas, (int((at[0] - 40 - grow) * s), int((at[1] - 225 - grow) * s)),
                      (int((at[0] + 40 + grow) * s), at[1] * s), (*colour, 255), -1)

    if line:
        shape(line, INK)
    shape(0, FILL)
    for a, b, width in extra:
        cv2.line(canvas, tuple(v * s for v in a), tuple(v * s for v in b), (*INK, 255), width * s)
    a = canvas[..., 3:].astype(float)
    premultiplied = np.dstack([canvas[..., :3] * (a / 255), a])
    small = cv2.resize(premultiplied, (512, 512), interpolation=cv2.INTER_AREA)
    small[..., :3] = np.where(small[..., 3:] > 0, small[..., :3] * 255 / np.maximum(small[..., 3:], 1), 0)
    return np.rint(small).astype(np.uint8)


def art(n):
    """A round thing with coloured marks as pixel art, one pixel a cell."""
    rng = np.random.default_rng(0)
    out = np.zeros((n, n, 4), np.uint8)
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    away = np.hypot(x, y)
    out[away < n * .45] = (*INK, 255)
    out[away < n * .45 - 1] = (*FILL, 255)
    for _ in range(n // 2):
        (left, top), (w, h) = rng.integers(n // 5, n * 7 // 10, 2), rng.integers(1, 5, 2)
        out[top:top + h, left:left + w, :3] = rng.integers(0, 255, 3)
    return out


def ink(pixels):
    return (pixels[..., 3] == 255) & (np.abs(pixels[..., :3].astype(int) - INK).max(-1) < 30)


def rim(pixels):
    on = np.pad(pixels[..., 3] == 255, 1)
    return (on & ~ndimage.binary_erosion(on))[1:-1, 1:-1]


class DrawnLines(unittest.TestCase):
    def test_a_line_thinner_than_a_cell_closes_wherever_the_grid_falls(self):
        for size in (32, 48):
            for shift in (0, 3, 6):
                with self.subTest(size=size, shift=shift):
                    out, facts = pixelize.pixelize_array(thing(6, at=(253 + shift, 248 + shift)), size=size, colors=6)
                    self.assertTrue(facts["source_outline"])
                    self.assertTrue(ink(out)[rim(out)].all())
                    rest = out[(out[..., 3] == 255) & ~ink(out)][:, :3].astype(int)
                    self.assertLess(np.abs(rest - FILL).max(), 12)      # nothing mixed beside it

    def test_an_inner_line_wins_or_loses_as_a_whole(self):
        # Six pixels on cells of 10.7, sinking by one row on its way: the plain vote breaks it.
        picture = thing(extra=[((150, 286), (360, 296), 6)])
        plain = transform_grid.downscale_grid(picture, transform_grid.resolve_target_grid(picture, 48))
        self.assertFalse(ink(plain)[25:30, 16:32].any(0).all())
        for width, wins in ((6, True), (2, False)):
            with self.subTest(width=width):
                out, _ = pixelize.pixelize_array(thing(extra=[((150, 286), (360, 296), width)]), size=48, colors=6)
                row = ink(out)[25:30, 16:32].any(0)
                self.assertEqual(row.all(), wins)
                self.assertEqual(row.any(), wins)

    def test_a_soft_outline_is_laid_as_it_was_found(self):
        hard = thing(9)
        depth = ndimage.distance_transform_edt(hard[..., 3] > 0)
        feathered, sheer = hard.copy(), hard.copy()
        feathered[..., 3] = np.minimum(hard[..., 3], np.clip(depth * 255 / 8, 0, 255))
        sheer[..., 3] = np.where(ink(hard), 220, hard[..., 3])
        for name, picture, threshold in (("feathered", feathered, 128), ("sheer", sheer, 128), ("threshold", feathered, 200), ("hard", hard, 200)):
            with self.subTest(name):
                out, facts = pixelize.pixelize_array(picture, size=48, colors=6, alpha_threshold=threshold)
                self.assertTrue(facts["source_outline"])
                self.assertTrue(ink(out)[rim(out)].all())
        # A line that lies outside the threshold is not there any more, and not claimed.
        faint = hard.copy()
        faint[..., 3] = np.where(ink(np.dstack([hard[..., :3], np.full(hard.shape[:2], 255, np.uint8)])) & (hard[..., 3] > 0), 180, hard[..., 3])
        self.assertEqual(len(pixel_lines.drawn_outline(faint, 128)), 1)
        self.assertEqual(pixel_lines.drawn_outline(faint, 200), [])

    def test_a_thing_cut_off_at_the_border_gets_no_line_there(self):
        for turn, y in ((0, 345), (1, 345), (2, 360), (3, 360)):
            with self.subTest(turn=turn):
                cut = thing(9, at=(256, y))
                out, facts = pixelize.pixelize_array(np.rot90(cut, turn).copy(), size=48, colors=6)
                self.assertTrue(facts["source_outline"])
                held = ink(np.rot90(out, -turn))[-1]
                drawn = [ink(cut)[501:, int(k * 512 / 48):int((k + 1) * 512 / 48)].mean() for k in range(48)]
                self.assertTrue(held.any())
                self.assertGreater(min(share for share, dark in zip(drawn, held) if dark), .25)
        whole = thing(9)
        ys, xs = np.nonzero(whole[..., 3])                  # cut close, but not off: the line lies along the border
        close = whole[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out, _ = pixelize.pixelize_array(close, size=48, colors=6)
        self.assertTrue(ink(out)[rim(out)].all())

    def test_two_things_keep_their_own_line_colours(self):
        small = thing(9)[::2, ::2]
        both = np.zeros((512, 512, 4), np.uint8)
        inks = (18, 28, 70), (65, 32, 16)
        for k, colour in enumerate(inks):
            one = small.copy()
            one[ink(one), :3] = colour
            both[128:384, k * 256:k * 256 + 256] = one
        out, facts = pixelize.pixelize_array(both, size=64, colors=8)
        named = [tuple(bytes.fromhex(name[1:])) for name in facts["source_outline"].split(", ")]
        self.assertEqual(len(named), 2)
        for k, colour in enumerate(inks):
            self.assertLess(min(np.abs(np.subtract(name, colour)).max() for name in named), 8)
            half = out[:, k * 32:k * 32 + 32]
            self.assertLess(np.abs(half[rim(half)][:, :3].astype(int) - colour).max(), 8)

    def test_two_outline_colours_are_named_whatever_their_share_and_sampler(self):
        def side_by_side(inks, scales):
            both = np.zeros((512, 1024, 4), np.uint8)
            for k, (colour, scale) in enumerate(zip(inks, scales)):
                one, at = thing(9), (np.arange(int(512 * scale)) / scale).astype(int)
                one[ink(one), :3] = colour
                both[512 - len(at):, k * 512:k * 512 + len(at)] = one[at][:, at]
            return both

        one_thing = thing(9)
        left = ink(one_thing) & (np.arange(512) < 330)
        right = ink(one_thing) & ~left
        one_thing[left, :3], one_thing[right, :3] = (18, 40, 90), (74, 36, 16)
        blue_red, own = ((16, 32, 80), (72, 20, 24)), ((18, 28, 70), (65, 32, 16))
        for name, inks, picture in (("equal", blue_red, side_by_side(blue_red, (1, 1))),
                                    ("small second", blue_red, side_by_side(blue_red, (1, .45))),
                                    ("small first", blue_red, side_by_side(blue_red, (.4, 1))),
                                    ("another pair", own, side_by_side(own, (1, .5))),
                                    ("one thing", ((18, 40, 90), (74, 36, 16)), one_thing)):
            for sampler in ("mode", "median"):
                with self.subTest(name, sampler=sampler):
                    facts = pixelize.pixelize_array(picture, size=96, colors=12, sampler=sampler)[1]
                    named = [tuple(bytes.fromhex(tone[1:])) for tone in (facts["source_outline"] or "#ffffff").split(", ")]
                    self.assertEqual(len(named), 2)
                    for colour in inks:
                        self.assertLess(min(np.abs(np.subtract(tone, colour)).max() for tone in named), 12)

    def test_several_outline_colours_are_all_named_and_a_shaded_one_is_not_split_into_several(self):
        whole = thing(9)
        line, inks = ink(whole), ((18, 32, 88), (88, 22, 24), (20, 74, 28), (80, 20, 84))
        along = np.cumsum(line.sum(0)) / line.sum()
        for shares in ((1 / 3,) * 3, (.5, .3, .2), (.25,) * 4):
            picture, start = whole.copy(), 0
            for colour, share in zip(inks, shares):
                picture[line & (along > start) & (along <= start + share + 1e-9), :3] = colour
                start += share
            for sampler in ("mode", "median"):
                with self.subTest(shares=shares, sampler=sampler):
                    facts = pixelize.pixelize_array(picture, size=96, colors=12, sampler=sampler)[1]
                    named = [tuple(bytes.fromhex(tone[1:])) for tone in (facts["source_outline"] or "#ffffff").split(", ")]
                    self.assertEqual(len(named), len(shares))
                    for colour in inks[:len(shares)]:
                        self.assertLess(min(np.abs(np.subtract(tone, colour)).max() for tone in named), 12)
        y, x = np.mgrid[:512, :512]
        way = ((x + y - 120) / 760).clip(0, 1)[..., None]
        for one, other in (((18, 35, 90), (85, 42, 16)), ((20, 22, 35), (70, 58, 45)), ((72, 20, 82), (16, 70, 68))):
            with self.subTest(shaded=one):
                shaded = whole.copy()
                shaded[line, :3] = (np.array(one) * (1 - way) + np.array(other) * way)[line]
                self.assertEqual(len(pixel_lines.drawn_outline(shaded)), 1)

    def test_what_has_no_drawn_outline_keeps_the_plain_vote(self):
        bare = thing(0)
        shaded = thing(0)
        depth = ndimage.distance_transform_edt(bare[..., 3] >= 128)
        shaded[..., :3] = (shaded[..., :3] * np.clip(.55 + depth / 90, 0, 1)[..., None]).astype(np.uint8)
        for name, picture in (("bare", bare), ("shaded", shaded), ("opaque", np.dstack([bare[..., :3], np.full((512, 512), 255, np.uint8)]))):
            with self.subTest(name):
                self.assertEqual(pixel_lines.drawn_outline(picture), [])

    def test_true_pixel_art_is_only_read(self):
        small, _ = pixelize.pixelize_array(thing(), size=40, colors=6)
        big = transform_grid.upscale_nearest(small, 12)
        out, facts = pixelize.pixelize_array(big, colors=6)
        self.assertTrue(facts["grid"]["detected"])
        self.assertNotIn("x_edges", facts["grid"])
        np.testing.assert_array_equal(out, small)

    def test_cells_of_wandering_size_are_read_one_to_one(self):
        small, _ = pixelize.pixelize_array(thing(), size=40, colors=6)
        for seed, low, high in ((1, 12, 18), (2, 9, 14), (3, 16, 22)):
            with self.subTest(low=low, high=high):
                rng = np.random.default_rng(seed)
                wide, tall = (rng.integers(low, high, n) for n in (small.shape[1], small.shape[0]))
                big = np.repeat(np.repeat(small, tall, 0), wide, 1)
                soft = big.copy()
                soft[..., :3] = cv2.GaussianBlur(big[..., :3], (3, 3), 0)
                out, facts = pixelize.pixelize_array(soft, colors=6)
                self.assertIn("x_edges", facts["grid"])
                where = [np.nonzero((a[..., 3] == 255).any(axis))[0] for a in (small, out) for axis in (0, 1)]
                want, got = (a[y[0]:y[-1] + 1, x[0]:x[-1] + 1] for a, x, y in ((small, *where[:2]), (out, *where[2:])))
                # Where nothing is drawn across many cells their number stays open by one.
                self.assertLessEqual(max(abs(want.shape[k] - got.shape[k]) for k in (0, 1)), 1)
                if want.shape == got.shape:
                    self.assertGreater((ink(want) == ink(got)).mean(), .97)

    def test_a_line_half_a_cell_off_its_row_is_kept_and_the_rest_stays(self):
        art = np.zeros((30, 30, 4), np.uint8)
        art[3:27, 3:27] = (*INK, 255)
        art[4:26, 4:26] = (*FILL, 255)
        for x in range(6, 24, 3):                       # marks that hold the rows and columns where they are
            art[6 + x % 5, x] = art[20 + x % 4, x] = (*INK, 255)
        for turned in (False, True):
            with self.subTest(turned=turned):
                big = np.repeat(np.repeat(art, 14, 0), 14, 1)
                plain = big.copy()
                big[15 * 14 - 6:15 * 14 + 6, 10 * 14:18 * 14] = (*INK, 255)     # 12 px high, across the boundary at row 15
                grid = {"x_edges": [[i * 14, i * 14 + 14] for i in range(30)], "y_edges": [[i * 14, i * 14 + 14] for i in range(30)]}
                if turned:
                    big, plain = (np.swapaxes(a, 0, 1).copy() for a in (big, plain))
                want = np.swapaxes(art, 0, 1) if turned else art
                np.testing.assert_array_equal(uneven_grid.keep_lines(plain, grid, want), want)
                out = uneven_grid.keep_lines(big, grid, want)
                changed = np.argwhere((out != want).any(-1))
                self.assertEqual(len(changed), 8)
                self.assertEqual(len(set(changed[:, 1 if turned else 0])), 1)       # one row, not split over two
                self.assertTrue(ink(out)[tuple(changed.T)].all())

    def test_the_cell_is_read_and_not_a_half_or_a_third_of_it(self):
        small = art(32)
        for cell in (12, 14, 17, 18, 20, 21, 24, 25, 32):
            with self.subTest(cell=cell):
                out, facts = pixelize.pixelize_array(transform_grid.upscale_nearest(small, cell), colors=32)
                self.assertEqual((facts["grid"]["cell_w"], facts["grid"]["cell_h"]), (cell, cell))
                self.assertEqual(out.shape, small.shape)
        for cell, quality in ((6, 95), (12, 85), (20, 95), (20, 85)):
            with self.subTest(cell=cell, quality=quality):
                big = transform_grid.upscale_nearest(small, cell)
                _, code = cv2.imencode(".jpg", big[..., 2::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
                noisy = np.dstack([cv2.imdecode(code, cv2.IMREAD_COLOR)[..., ::-1], big[..., 3]])
                self.assertEqual(transform_grid.detect_grid(noisy)["cell_w"], cell)
        for low, high in ((18, 25), (30, 40)):
            with self.subTest(low=low, high=high):
                rng = np.random.default_rng(1)
                big = np.repeat(np.repeat(small, rng.integers(low, high, 32), 0), rng.integers(low, high, 32), 1)
                grid = uneven_grid.read(big)
                self.assertEqual((grid["w"], grid["h"]), (32, 32))

    def test_cells_that_are_not_square_are_read_on_each_axis(self):
        small = art(32)
        for wide, high in ((10, 18), (18, 10), (20, 24), (8, 16), (10, 11), (12, 13), (10, 12), (14, 15), (10, 14), (16, 17)):
            with self.subTest(wide=wide, high=high):
                out, _ = pixelize.pixelize_array(np.repeat(np.repeat(small, high, 0), wide, 1), colors=32)
                self.assertEqual(out.shape, small.shape)

    def test_square_cells_stay_square_where_rows_are_empty(self):
        # Only a few rows carry an edge, so a longer step across them looks as good as the true one.
        small = np.zeros((32, 32, 4), np.uint8)
        small[4:28, 6:26], small[5:27, 7:25], small[15, 7:25:2] = (*INK, 255), (*FILL, 255), (230, 200, 60, 255)
        for turned in (small, np.swapaxes(small, 0, 1)):
            for cell in (12, 16, 17, 19, 20, 21, 24, 25):
                with self.subTest(cell=cell, turned=turned is not small):
                    out, _ = pixelize.pixelize_array(transform_grid.upscale_nearest(turned, cell), colors=8)
                    self.assertEqual(out.shape, small.shape)
                    self.assertGreater((out == turned).all(-1).mean(), .99)

    def test_stretched_cells_are_counted_right(self):
        small = art(32)
        for share in (3, 5, 8, 10):
            for resample in (Image.Resampling.NEAREST, Image.Resampling.BILINEAR):
                with self.subTest(share=share, resample=resample):
                    big = Image.fromarray(transform_grid.upscale_nearest(small, 12)).resize((round(384 * (1 + share / 100)), 384), resample)
                    out, _ = pixelize.pixelize_array(np.asarray(big), colors=32)
                    self.assertEqual(out.shape, small.shape)

    def test_a_grid_that_explains_nothing_is_not_claimed_and_a_faint_one_is_said(self):
        rng = np.random.default_rng(3)
        colours = rng.integers(20, 120, (60, 3), dtype=np.uint8)
        y, x = np.mgrid[:384, :384]
        stripes = np.dstack([colours[x // 12] + colours[30 + y // 17], np.full((384, 384), 255, np.uint8)])
        self.assertFalse(transform_grid.detect_grid(stripes)["detected"])
        for wide, high in ((5, 9), (10, 18), (10, 11)):
            with self.subTest(wide=wide, high=high):
                self.assertFalse(transform_grid.detect_grid(np.repeat(np.repeat(art(32), high, 0), wide, 1))["detected"])
        clear = transform_grid.upscale_nearest(art(32), 16)
        clear[clear[..., 3] == 0] = (200, 200, 205, 255)
        faint = clear.copy()
        faint[..., :3] = cv2.GaussianBlur(clear[..., :3], (0, 0), 3.2)
        with tempfile.TemporaryDirectory() as folder:
            source, dest = Path(folder) / "a.png", Path(folder) / "out"
            for picture, size, said in ((faint, None, True), (clear, None, False), (faint, 32, False)):
                with self.subTest(size=size, said=said):
                    Image.fromarray(picture).save(source)
                    pixelize.pixelize({"input": "a.png", **({"size": size} if size else {})}, dest, lambda _: source, None)
                    facts = json.loads((dest / "pixelize.json").read_text())
                    self.assertEqual((facts["size"]["w"], facts["size"]["h"]), (32, 32))
                    notes = pixelize.warnings(dest)
                    self.assertEqual("faint signs" in " ".join(notes), said)
                    self.assertEqual([("Cells of" in note, "`size`" in note, "32 x 32" in note) for note in notes],
                                     [] if size else [(True, True, True)])       # a grid that was read is always said

    def test_a_page_and_a_cloth_are_not_pixel_art(self):
        rng = np.random.default_rng(2)
        threads = [rng.integers(30, 230, (4, 3))[np.repeat(np.arange(40) % 4, rng.integers(12, 19, 40))[:500]] for _ in "xy"]
        cloth = np.dstack([(threads[0][None] + threads[1][:, None]) // 2, np.full((500, 500), 255)]).astype(np.uint8)
        page = np.full((480, 640, 4), 255, np.uint8)
        for _ in range(14):
            x, y, w, h = rng.integers((0, 0, 40, 16), (560, 420, 200, 60))
            cv2.rectangle(page, (int(x), int(y)), (int(x + w), int(y + h)), (*map(int, rng.integers(0, 255, 3)), 255), -1)
            cv2.rectangle(page, (int(x), int(y)), (int(x + w), int(y + h)), (20, 20, 20, 255), 1)
            cv2.putText(page, "Some label", (int(x) + 5, int(y) + 14), 0, .4, (0, 0, 0, 255), 1)
        comic = np.full((600, 600, 4), 255, np.uint8)
        for x, y in ((10, 10), (305, 10), (10, 305), (305, 305)):
            cv2.rectangle(comic, (x, y), (x + 285, y + 285), (*map(int, rng.integers(120, 255, 3)), 255), -1)
            cv2.circle(comic, (x + 140, y + 160), 50, (*map(int, rng.integers(0, 255, 3)), 255), -1)
            cv2.circle(comic, (x + 140, y + 160), 50, (0, 0, 0, 255), 3)
            cv2.rectangle(comic, (x, y), (x + 285, y + 285), (0, 0, 0, 255), 6)
        for name, picture in (("cloth", cloth), ("page", page), ("comic", comic)):
            with self.subTest(name):
                self.assertIsNone(uneven_grid.read(picture))

    def test_a_large_picture_needs_little_memory(self):
        big = transform_grid.upscale_nearest(art(64), 32)      # 2048 x 2048, 16 MB
        for read in (transform_grid.edge_lines, uneven_grid.read, transform_grid.detect_grid):
            with self.subTest(read.__name__):
                tracemalloc.start()
                try:
                    read(big)
                    self.assertLess(tracemalloc.get_traced_memory()[1], 8 * big.nbytes)
                finally:
                    tracemalloc.stop()

    def test_a_painted_thing_has_no_cells(self):
        for line in (0, 9):
            self.assertIsNone(uneven_grid.read(thing(line)))
        self.assertIsNone(uneven_grid.read(np.zeros((300, 300, 4), np.uint8)))
        self.assertIsNone(uneven_grid.read(np.full((300, 300, 4), 255, np.uint8)))

    def test_a_second_outline_is_drawn_and_said(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "a.png"
            for line, said in ((9, True), (0, False)):
                Image.fromarray(thing(line)).save(source)
                pixelize.pixelize({"input": "a.png", "size": 48, "outline": "#ffffff"}, Path(folder) / "out", lambda _: source, None)
                notes = " ".join(pixelize.warnings(Path(folder) / "out"))
                self.assertEqual("already has a drawn outline" in notes, said)
                facts = json.loads((Path(folder) / "out/pixelize.json").read_text())
                self.assertEqual(bool(facts["source_outline"]), said)


if __name__ == "__main__":
    unittest.main()
