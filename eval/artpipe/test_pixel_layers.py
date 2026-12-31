"""Pixel art on the way of a layer: one measure of the source, and every cell of a layer one colour, there or not."""
import io
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import layer_cleanup  # noqa: E402
import layer_fill_flat_pixel as lffp  # noqa: E402
import layer_rounds  # noqa: E402
import layerset  # noqa: E402
import pixel_layers  # noqa: E402

COLOURS = np.array([[245, 240, 230], [150, 90, 40], [70, 40, 20], [200, 40, 40], [110, 30, 60], [60, 120, 70], [20, 20, 25]], np.uint8)


def drawing(size=48):
    """A small pixel picture: brown planks with dark lines, a red box in front of them, some green. (cells RGB, planks, box)"""
    pick = np.random.default_rng(5)
    index = np.zeros((size, size), int)
    y, x = np.mgrid[:size, :size]
    index[pick.random((size, size)) < .06] = 5
    planks = (y > 14 + x // 9) & (y < 36 + x // 11) & (x > 6) & (x < 41)
    index[planks] = 1
    index[planks & ((y - x // 9) % 5 == 0)] = 2
    index[planks & (pick.random((size, size)) < .08)] = 6
    box = (y > 20) & (y < 45) & (x > 22) & (x < 34)
    index[box] = 3
    index[box & ((x + y) % 6 == 0)] = 4
    return COLOURS[index], planks, box


def grown(cells, step):
    n = cells.shape[0]
    return np.asarray(Image.fromarray(cells).resize((round(n * step),) * 2, 0))


def counted(rgba, style):
    """(cells of more than one colour, cells that are partly clear)"""
    grid = pixel_layers.Cells(style, rgba.shape)
    alpha, there = rgba[..., 3], grid.any(rgba[..., 3] > 0)
    mixed = np.zeros(there.shape, bool)
    for c in range(3):
        value = np.where(alpha > 0, rgba[..., c].astype(int), -1)
        low = grid._by(np.minimum, np.where(alpha > 0, rgba[..., c].astype(int), 999))
        mixed |= grid._by(np.maximum, value) > low
    return int((there & mixed).sum()), int((there & (grid._by(np.minimum, alpha) < 255)).sum())


class MeasureTest(unittest.TestCase):
    def jpeg(self, picture, quality=88):
        file = io.BytesIO()
        Image.fromarray(picture).save(file, "JPEG", quality=quality)
        return np.asarray(Image.open(file).convert("RGB"))

    def test_whole_and_broken_cells_with_noise(self):
        cells = drawing(96)[0]
        for step in (3, 4, 2.5, 3.3, 4.37):
            clean = grown(cells, step)
            noise = np.clip(clean + np.random.default_rng(1).normal(0, 3, clean.shape), 0, 255).round().astype(np.uint8)
            for kind, picture in (("clean", clean), ("noise", noise), ("jpeg", self.jpeg(clean))):
                with self.subTest(step=step, kind=kind):
                    style = pixel_layers.measured(picture)
                    self.assertIsNotNone(style)
                    ys, xs = lffp.cell_starts(style, picture.shape)
                    self.assertAlmostEqual(np.diff(xs).mean(), step, delta=.06)
                    want = np.flatnonzero(np.any(clean[:, 1:] != clean[:, :-1], axis=(0, 2))) + 1
                    self.assertLessEqual(set(want.tolist()), set(xs.tolist()))
                    self.assertEqual(counted(np.dstack([clean, np.full(clean.shape[:2], 255, np.uint8)]), style), (0, 0))

    def test_an_offset_is_measured(self):
        picture = grown(drawing(96)[0], 4)[3:, 1:]
        ys, xs = lffp.cell_starts(pixel_layers.measured(picture), picture.shape)
        self.assertEqual((ys[:3].tolist(), xs[:3].tolist()), ([0, 1, 5], [0, 3, 7]))

    def test_flat_vector_art_is_none(self):
        import cv2

        flat = np.full((420, 560, 3), 240, np.uint8)
        for k in range(18):
            shade = tuple(int(v) for v in COLOURS[1 + k % 6])
            cv2.rectangle(flat, (17 * k + 5, 23 * k % 300), (17 * k + 60 + 3 * k, 23 * k % 300 + 41 + k), shade, -1)
            cv2.circle(flat, (31 * k % 540, 47 * k % 400), 9 + k, shade, -1)
        wall = np.full((480, 640, 3), 190, np.uint8)         # a tiled wall repeats, but its tiles are no pixels
        wall[::40], wall[:, ::53] = 90, 90
        for name, picture in (("shapes", flat), ("tiles", wall)):
            with self.subTest(name):
                self.assertIsNone(pixel_layers.measured(picture))
                self.assertIsNone(pixel_layers.handed(picture))

    def test_fine_stripes_are_none(self):
        """Edges in nearly every second row and column fit any small cell, if a border may give way by a pixel."""
        import cv2

        for sigma in (.6, 1., 1.5):
            for seed in range(1, 4):
                pick = np.random.default_rng(seed)
                across, down = (cv2.GaussianBlur(pick.normal(0, 1, (1, n)), (0, 0), sigma) for n in (640, 512))
                picture = np.clip(128 + across / across.std() * 35 + (down / down.std() * 35).T, 0, 255).astype(np.uint8)
                self.assertIsNone(pixel_layers.measured(np.dstack([picture] * 3)), (sigma, seed))

    def test_the_word_of_the_caller_wins_and_a_measure_goes_along(self):
        picture = grown(drawing(96)[0], 4)
        self.assertIsNone(pixel_layers.measured(picture, False))
        flat = np.full_like(picture, 128)
        self.assertIsNotNone(pixel_layers.measured(flat, True))
        style = pixel_layers.measured(picture)
        self.assertEqual(pixel_layers.measured(flat, style)["grid_size"], 4)     # an emptied picture is not measured again


class CellsTest(unittest.TestCase):
    def setUp(self):
        cells, planks, box = drawing(96)
        self.picture, up = grown(cells, 4), lambda m: np.kron(m, np.ones((4, 4), bool))
        self.planks, self.box = up(planks), up(box)
        self.style = pixel_layers.measured(self.picture)

    def ragged(self):
        """The stack as a finder and a learned matte give it: outlines through the cells, a soft mauve rim."""
        import cv2

        h, w = self.box.shape
        layers = layerset.LayerSet(w, h)
        put = lambda rgb, a: np.dstack([rgb, a]).astype(np.uint8)  # noqa: E731
        box = np.roll(self.box, 1, axis=1)
        planks = self.planks & ~box
        layers.add("ground", put(self.picture, 255 * ~(planks | box)), role="background", z=0)
        layers.add("planks", put(self.picture, 255 * planks), z=1)
        layers.add("box", put(self.picture, 255 * box), z=2)
        layers.tree = {"parts": [{"name": "ground", "role": "scene"}, {"name": "planks", "role": "object"}, {"name": "box", "role": "object"}]}
        soft = cv2.GaussianBlur((self.planks * 255).astype(np.uint8), (0, 0), 1.6)
        paint = np.where((soft < 250)[..., None], [140, 100, 150], self.picture)
        paint = np.where(box[..., None], cv2.GaussianBlur(self.picture, (0, 0), 1.2), paint)
        return layers, put(paint, soft), box

    def test_settle_makes_whole_cells_and_keeps_the_rest(self):
        import layer_cleanup

        layers, full, box = self.ragged()
        planks = layer_cleanup.writable(layers.get("planks"))
        planks.rgba[box] = full[box]
        planks.made = (box & (planks.alpha > 0)).astype(np.uint8)
        self.assertGreater(sum(sum(counted(la.rgba, self.style)) for la in layers.layers), 50)
        got = pixel_layers.settle(layers, self.picture)
        self.assertIn("planks", got["changed"])
        for la in layers.layers:
            self.assertEqual(counted(la.rgba, self.style), (0, 0), la.name)
        self.assertEqual(layer_cleanup.rest_error(layers, self.picture)["max"], 0)
        self.assertEqual(pixel_layers.settle(layers, self.picture)["changed"], [])

    def test_only_the_named_layers_change_and_who_takes_a_cell_they_leave(self):
        layers = self.ragged()[0]
        before = layers.get("ground").rgba.copy(), layers.get("box").rgba.copy()
        had = layers.get("planks").alpha > 0
        pixel_layers.settle(layers, self.picture, {"planks"})
        self.assertEqual(counted(layers.get("planks").rgba, self.style), (0, 0))
        cells = pixel_layers.Cells(self.style, had.shape)
        left = cells.whole(had) & (layers.get("planks").alpha == 0)
        np.testing.assert_array_equal(layers.get("ground").rgba[~left], before[0][~left])
        np.testing.assert_array_equal(layers.get("box").rgba, before[1])
        self.assertEqual(sum((la.alpha > 0).astype(int) for la in layers.layers if not layers.rest_patch_carrier(la)).min(), 1)

    def test_noise_of_the_source_stays_at_rest(self):
        import layer_cleanup

        clean = self.picture
        self.picture = np.clip(clean + np.random.default_rng(2).integers(-3, 4, clean.shape), 0, 255).astype(np.uint8)
        layers = self.ragged()[0]
        pixel_layers.settle(layers, self.picture)
        self.assertEqual(layer_cleanup.rest_error(layers, self.picture)["max"], 0)
        for la in layers.layers:
            self.assertEqual(counted(la.rgba, self.style)[1], 0, la.name)

    def test_whole_lays_cells_without_a_word_from_the_caller(self):
        import layer_work

        layers, full, box = self.ragged()
        draft = self.picture.copy()
        draft[box] = full[box, :3]
        got, report = layer_work.run(layers, self.picture, "whole", "planks", covers=["box"], behind_rgb=draft, mask=full[..., 3] / 255, seam="off")
        self.assertEqual(counted(got.get("planks").rgba, self.style), (0, 0))
        self.assertGreater((got.get("planks").alpha > 0).sum(), (layers.get("planks").alpha > 0).sum())
        for name in set(got.names()) - set(layers.names()):
            self.assertEqual(counted(got.get(name).rgba, self.style), (0, 0), name)
        self.assertLessEqual(report["rest"]["max"], 1)

    def test_a_painted_cell_takes_a_near_colour_of_the_source_only(self):
        near, far = np.array([[[152, 92, 43]]], np.uint8), np.array([[[20, 200, 250]]], np.uint8)
        self.assertEqual(pixel_layers.near_palette(near, self.style)[0, 0].tolist(), [150, 90, 40])
        self.assertEqual(pixel_layers.near_palette(far, self.style)[0, 0].tolist(), [20, 200, 250])

    def test_a_picture_that_is_no_pixel_art_stays_byte_for_byte(self):
        import cv2
        import seam_cut

        self.picture = cv2.GaussianBlur(self.picture, (0, 0), 3)
        self.assertIsNone(pixel_layers.measured(self.picture))
        layers, full, box = self.ragged()
        before = [la.rgba.copy() for la in layers.layers]
        self.assertIsNone(pixel_layers.settle(layers, self.picture))
        for la, was in zip(layers.layers, before):
            np.testing.assert_array_equal(la.rgba, was)
        want = seam_cut.find_seam(self.picture, full[..., :3], box, mode="under")
        got = layer_rounds.connected_whole_plate(self.picture, full[..., :3], box)
        np.testing.assert_array_equal(want["out_rgb"], got["out_rgb"])
        np.testing.assert_array_equal(want["take_draft"], got["take_draft"])


    def test_switched_off_it_gives_the_bytes_of_the_way_without_pixel_art(self):
        from unittest import mock
        import layer_fill_flat_pixel as lffp
        import layer_work
        from layer_move import Stack

        layers, full, box = self.ragged()
        draft = self.picture.copy()
        draft[box] = full[box, :3]
        real = lffp.detect_fill_style
        plain = lambda rgb, **k: real(rgb, pixel_art=False)  # noqa: E731
        sets = []
        for off, look in ((False, real), (None, plain)):
            with mock.patch.object(lffp, "detect_fill_style", look):
                got, report = layer_work.run(layers.copy(), self.picture, "whole", "planks", covers=["box"], behind_rgb=draft,
                                             mask=full[..., 3] / 255, seam="off", pixel_art=off)
                sets.append((got, Stack(got).moved("planks", {}, {"planks": (1.5, 0)})))
        (a, moved), (b, moved_b) = sets
        self.assertEqual([la.name for la in a.ordered()], [la.name for la in b.ordered()])
        for la, lb in zip(a.ordered(), b.ordered()):
            np.testing.assert_array_equal(la.rgba, lb.rgba, la.name)
        np.testing.assert_array_equal(moved[0], moved_b[0])


class LightPartsTest(unittest.TestCase):
    def test_pale_metal_between_dark_lines_stays_and_an_opening_stays_open(self):
        colours = np.full((30, 40, 3), (250, 242, 220), np.uint8)
        colours[2, 5] = (160, 150, 135)                                      # a speck on the wall in the colour of the metal
        found = np.zeros((30, 40), bool)
        found[4:26, 8:14] = found[4:26, 20:34] = True
        colours[found] = (20, 40, 30)
        stem, hole, notch = (np.zeros((30, 40), bool) for _ in range(3))
        stem[6:24, 10:12] = True
        hole[8:20, 23:30] = True                                             # the wall seen through a ring, its rim cells softer
        notch[24:26, 24:26] = True                                           # open to the outside
        colours[stem], colours[notch] = (160, 150, 135), (160, 150, 135)
        colours[8, 23:30] = (180, 175, 160)
        colours[9:20, 23:30] = (250, 242, 220)
        part, ask = pixel_layers.light_parts(found & ~stem & ~hole & ~notch, found, colours)
        np.testing.assert_array_equal(part, stem)
        np.testing.assert_array_equal(ask, stem)

    def test_what_the_colour_cannot_say_stays_and_is_asked(self):
        colours = np.full((30, 40, 3), (240, 238, 230), np.uint8)
        found = np.zeros((30, 40), bool)
        found[4:26, 4:36] = True
        colours[found] = (20, 40, 30)
        for name, at, tone, stays in (("teeth, nearly the ground's colour", np.s_[10:14, 8:16], (245, 242, 235), True),
                                      ("another ground through an arch", np.s_[8:17, 20:26], (70, 135, 80), True),
                                      ("a pale stem that runs to the outline", np.s_[4:19, 30:32], (170, 160, 150), True),
                                      ("the ground itself", np.s_[18:24, 8:16], (240, 238, 230), False)):
            with self.subTest(name):
                gap, now = np.zeros_like(found), colours.copy()
                gap[at], now[at] = True, tone
                part, ask = pixel_layers.light_parts(found & ~gap, found, now)
                self.assertEqual((int(part[gap].sum()), int(ask.sum())), (int(gap.sum()),) * 2 if stays else (0, 0))


class RimTest(unittest.TestCase):
    """A dark outlined ring before two pale grounds, reduced from a fine drawing: its border cells are soft steps."""

    THING, LINE, SKY, WALL = (np.array(c, float) for c in ((130, 80, 30), (10, 8, 8), (190, 228, 246), (165, 160, 158)))

    def ring(self, edge=None, size=48, fine=8):
        """(cells, how much of each cell the ring covers, ground alone). `edge`: colour of a line of its own round the outside."""
        y, x = (np.mgrid[:size * fine, :size * fine] + .5) / fine
        far = np.hypot(y - size / 2, x - size / 2)
        ground = np.where((x < size / 2)[..., None], self.SKY, self.WALL)
        big = ground.copy()
        big[(far < 18) & (far > 8)] = self.LINE
        big[(far < 16.5) & (far > 9.5)] = self.THING
        small = lambda a: a.reshape(size, fine, size, fine, -1).mean(axis=(1, 3))  # noqa: E731
        cells, cover = small(big), small(((far < 18) & (far > 8)).astype(float))[..., 0]
        if edge is not None:                            # drawn cell by cell, as a hand does
            from scipy import ndimage

            solid = ndimage.binary_fill_holes(cover > .5)
            line = ndimage.binary_dilation(solid, np.ones((3, 3))) & ~solid
            cells[~line & ~solid] = small(ground)[~line & ~solid]
            cells[line], cover[line] = edge, 1
            return cells.round().astype(np.uint8), cover, line
        return cells.round().astype(np.uint8), cover, small(ground)

    def test_soft_steps_go_out_or_take_the_things_colour(self):
        cells, cover, ground = self.ring()
        there = cover > .15                             # a finder that took the soft cells too, also in the opening
        out, own = pixel_layers.rim_mixes(cells, there, cells)
        mixed = there & (cover < .85)
        self.assertGreater(mixed.sum(), 60)
        left = there & ~out
        pale = np.linalg.norm(own - self.LINE, axis=2) > 60
        self.assertEqual((left & mixed & pale & (np.linalg.norm(own - self.THING, axis=2) > 60)).sum(), 0)
        self.assertEqual((out & (cover > .65)).sum(), 0)        # mostly the thing: stays
        self.assertEqual((left & (cover < .35)).sum(), 0)       # mostly ground: goes
        whole = there & (cover == 1)
        np.testing.assert_array_equal(own[whole], cells[whole])

    def test_a_light_edge_of_its_own_stays(self):
        for name, edge in (("gold", (250, 205, 90)), ("glow", (120, 250, 190)), ("pale line between dark and sky", (105, 124, 133))):
            with self.subTest(name):
                cells, cover, line = self.ring(edge)
                there = cover > .5
                out, own = pixel_layers.rim_mixes(cells, there, cells)
                self.assertFalse((out & line).any())
                np.testing.assert_array_equal(own[line], cells[line])

    def test_a_highlight_on_the_border_stays(self):
        cells, cover, _ = self.ring()
        there = cover > .5
        spot = there & (np.abs(np.arange(48) - 24)[:, None] < 4) & (np.arange(48) < 9)
        cells[spot] = (255, 214, 120)
        out, own = pixel_layers.rim_mixes(cells, there, cells)
        self.assertFalse((out & spot).any())
        np.testing.assert_array_equal(own[spot], cells[spot])

    def test_a_line_one_cell_wide_stays(self):
        cells = np.tile(self.SKY.astype(np.uint8), (30, 30, 1))
        there = np.zeros((30, 30), bool)
        there[4:12, 4:26] = True
        cells[there] = self.LINE
        spoke = np.zeros_like(there)
        spoke[12:26, 9] = True
        spoke[np.arange(12, 26), np.arange(12, 26)] = True
        cells[spoke] = (105, 124, 133)
        out, own = pixel_layers.rim_mixes(cells, there | spoke, cells)
        self.assertLessEqual((spoke & (out | np.any(own != cells, axis=2))).sum(), 1)

    def test_a_dark_line_beside_the_thing_is_no_ground(self):
        cells = np.tile(self.SKY.astype(np.uint8), (30, 30, 1))
        there = np.zeros((30, 30), bool)
        there[10:22, 6:24] = True
        cells[there] = (170, 130, 95)
        cells[10, 6:24] = (90, 69, 52)                  # a shade of its own under an outline that the finder left out
        cells[9, 6:24] = self.LINE
        out, own = pixel_layers.rim_mixes(cells, there, cells)
        self.assertFalse(out[10, 7:23].any())

    def test_settle_takes_the_halo_and_keeps_the_rest(self):
        import layer_cleanup

        cells, cover, _ = self.ring(size=96)
        up = lambda a: np.kron(a, np.ones((4, 4) + (1,) * (a.ndim - 2), a.dtype))  # noqa: E731
        picture, mask = up(cells), up(cover > .15)
        layers = layerset.LayerSet(384, 384)
        layers.add("ground", np.dstack([picture, np.uint8(255) * ~mask]), role="background", z=0)
        layers.add("ring", np.dstack([picture, np.uint8(255) * mask]), z=1)
        layers.tree = {"parts": [{"name": "ground", "role": "scene"}, {"name": "ring", "role": "object"}]}
        style = pixel_layers.measured(picture, True)
        style = {**style, "grid_size": 4, "grid_offset": (0, 0)}
        got = pixel_layers.settle(layers, picture, pixel_art=style)
        self.assertGreater(got["rims"], 40)
        self.assertEqual(layer_cleanup.rest_error(layers, picture)["max"], 0)
        rgba = layers.get("ring").rgba[::4, ::4]
        seen = rgba[rgba[..., 3] > 0][:, :3].astype(float)
        self.assertLess(seen.min(axis=1).max(), 60)     # nothing pale is left on it
        self.assertEqual(pixel_layers.settle(layers, picture, pixel_art=style)["changed"], [])


def bare_beside(layers):
    """For each layer: pixels that are clear when it is away, though it did not lie there."""
    real = [la for la in layers.ordered() if not layers.rest_patch_carrier(la)]
    return {la.name: int((~np.any([o.alpha > 0 for o in real if o is not la], axis=0) & (la.alpha == 0)).sum()) for la in real}


class OwnerTest(unittest.TestCase):
    """Things on one ground whose outlines run through cells."""

    COLOURS = {"ground": (225, 215, 190), "red": (170, 40, 35), "green": (30, 95, 50), "blue": (40, 50, 130)}

    def build(self, edges, size=24, cell=4, tree=False):
        """`edges`: name -> box in pixels, back to front. The picture gives each cell to the thing that holds its middle."""
        n = size * cell
        masks = {k: np.zeros((n, n), bool) for k in edges}
        for k, (x0, y0, x1, y1) in edges.items():
            masks[k][y0:y1, x0:x1] = True
        ys = xs = np.arange(size) * cell + cell // 2
        cells = np.tile(np.uint8(self.COLOURS["ground"]), (size, size, 1))
        for k, m in masks.items():
            cells[m[np.ix_(ys, xs)]] = self.COLOURS[k]
        picture = np.kron(cells, np.ones((cell, cell, 1), np.uint8))
        layers, free = layerset.LayerSet(n, n), np.ones((n, n), bool)
        own = {}
        for k in reversed(masks):
            own[k] = masks[k] & free
            free &= ~masks[k]
        layers.add("ground", np.dstack([picture, np.uint8(255) * free]), role="background", z=0)
        for z, k in enumerate(masks, 1):
            layers.add(k, np.dstack([picture, np.uint8(255) * own[k]]), z=z)
        if tree:
            layers.tree = {"parts": [{"name": k, "role": "object" if z else "scene"} for z, k in enumerate(layers.names())]}
        style = pixel_layers.measured(picture, True)
        return layers, picture, {**style, "grid_size": cell, "cell": cell, "grid_offset": (0, 0)}

    def settled(self, *a, **k):
        import layer_cleanup

        layers, picture, style = self.build(*a, **k)
        got = pixel_layers.settle(layers, picture, pixel_art=style)
        self.assertEqual(layer_cleanup.rest_error(layers, picture)["max"], 0)
        cells = pixel_layers.Cells(style, picture.shape)
        real = [la for la in layers.ordered() if not layers.rest_patch_carrier(la)]
        for la in real:
            self.assertFalse(((cells.sum(la.alpha) > 0) & (cells.sum(la.alpha) < 255 * cells.area)).any(), la.name)
        self.assertEqual(set(bare_beside(layers).values()), {0})
        names = layers.names()
        self.assertEqual(pixel_layers.settle(layers, picture, pixel_art=style)["changed"], [])
        self.assertEqual(layers.names(), names)
        return layers, cells, got

    def test_a_cover_that_stays_keeps_its_paint_under_made_up_cloth(self):
        """The belt stays on the figure when the coat is hidden: the coat's paint there is made up, so what the picture shows is the belt's."""
        n, coat, belt = 96, np.zeros((96, 96), bool), np.zeros((96, 96), bool)
        coat[16:80, 24:72], belt[40:56, 24:72] = True, True
        behind = np.tile(np.uint8(self.COLOURS["ground"]), (n, n, 1))
        behind[belt] = self.COLOURS["red"]
        picture = np.where((coat & ~belt)[..., None], np.uint8(self.COLOURS["blue"]), behind)
        layers = layerset.LayerSet(n, n)
        layers.add("ground", np.dstack([behind, np.full((n, n), 255, np.uint8)]), role="background", z=0)
        layers.add("coat", np.dstack([np.tile(np.uint8(self.COLOURS["blue"]), (n, n, 1)), np.uint8(255) * coat]), z=1, made=belt.astype(np.uint8), ways=[{"way": "redraw"}])
        layers.tree = {"parts": [{"name": "ground", "role": "scene"}, {"name": "coat", "role": "object"}]}
        style = pixel_layers.measured(picture, True)
        pixel_layers.settle(layers, picture, pixel_art={**style, "grid_size": 4, "cell": 4, "grid_offset": (0, 0)})
        np.testing.assert_array_equal(layers.get("ground").rgba[belt][:, :3], behind[belt])

    def test_two_that_share_a_cell_half_and_half(self):
        for turn in (1, -1):
            layers, cells, _ = self.settled(dict([("red", (16, 16, 42, 60)), ("green", (42, 16, 80, 60))][::turn]))
            on = {la.name: cells.any(la.alpha > 0)[8, 10] for la in layers.layers if not layers.rest_patch_carrier(la)}
            self.assertTrue(on["green" if turn == 1 else "red"])            # the front one, always
            rgba = layers.get("green").rgba
            self.assertTrue((rgba[rgba[..., 3] > 0][:, :3] == self.COLOURS["green"]).all())

    def test_three_that_meet_in_one_cell(self):
        layers, cells, _ = self.settled({"red": (16, 16, 42, 42), "green": (42, 16, 80, 42), "blue": (16, 42, 80, 80)})
        there = [la.name for la in layers.ordered() if cells.any(la.alpha > 0)[10, 10] and not layers.rest_patch_carrier(la)]
        self.assertEqual(there[-1], "blue")

    def test_a_thing_left_with_a_sliver_of_each_cell(self):
        self.settled({"red": (17, 17, 63, 63), "green": (63, 15, 81, 66)})
        self.settled({"red": (15, 15, 65, 65), "green": (31, 31, 33, 33)})

    def test_one_correction_for_each_thing_and_one_in_the_file(self):
        layers, picture, style = self.build({"red": (17, 17, 63, 63), "green": (62, 15, 81, 66)})
        for _ in range(3):                              # drawn at anew between
            la = layers.get("green")
            la.rgba = la.rgba.copy()
            la.rgba[14:18, 61:70] = 0
            pixel_layers.settle(layers, picture, pixel_art=style)
        on = [layers.rest_patch_carrier(la) for la in layers.rest_patches()]
        self.assertEqual(len(on), len(set(on)))
        self.assertLessEqual(sum(n.startswith("At rest") for n in layers.one_rest_layer().names()), 1)


class DrawnTest(unittest.TestCase):
    """What the colour alone cannot say is asked."""

    def disc(self, edge):
        sky, line, thing = np.uint8((190, 228, 246)), np.uint8((10, 8, 8)), np.uint8((130, 80, 30))
        cells, there = np.tile(sky, (40, 40, 1)), np.zeros((40, 40), bool)
        there[8:32, 8:32] = True
        cells[there] = line
        cells[10:30, 10:30] = thing
        mix = (line * .45 + sky * .55).round().astype(np.uint8)      # between line and sky by chance
        at = np.zeros_like(there)
        if edge == "highlight":
            at[8, 12:20] = True
        elif edge == "dither":
            at[8, 9:31:2] = True
        elif edge == "glow":
            at[6:8, 6:34] = at[32:34, 6:34] = at[6:34, 6:8] = at[6:34, 32:34] = True
        cells[at] = mix
        return cells, there | at, at

    def test_a_drawn_edge_is_asked_and_stays(self):
        for edge in ("highlight", "dither", "glow"):
            with self.subTest(edge):
                cells, there, at = self.disc(edge)
                up = lambda a: np.kron(a, np.ones((4, 4) + (1,) * (a.ndim - 2), a.dtype))  # noqa: E731
                picture, mask = up(cells), up(there)
                layers = layerset.LayerSet(160, 160)
                layers.add("ground", np.dstack([picture, np.uint8(255) * ~mask]), role="background", z=0)
                layers.add("disc", np.dstack([picture, np.uint8(255) * mask]), z=1)
                layers.tree = {"parts": [{"name": "ground", "role": "scene"}, {"name": "disc", "role": "object"}]}
                style = {**pixel_layers.measured(picture, True), "grid_size": 4, "cell": 4, "grid_offset": (0, 0)}
                taken = pixel_layers.rim_mixes(cells, there, cells)
                gone = (taken[0] | np.any(taken[1] != cells, axis=2)) & at
                got = pixel_layers.settle(layers, picture, pixel_art=style)
                self.assertTrue((layers.get("disc").alpha[up(at)] == 255).all())
                np.testing.assert_array_equal(layers.get("disc").rgba[up(at)][:, :3], picture[up(at)])
                if gone.any():
                    self.assertEqual(got["asked"]["disc"], ["P1"])          # also the teeth of a dithered edge are one place
                    point = next(o for o in layers.tree["parts"][1]["open"] if o["check"] == "may_open")
                    self.assertTrue(all(p["cells"] == "rim" and p["mask"] for p in point["places"]))
                again = pixel_layers.settle(layers, picture, pixel_art=style)
                self.assertEqual((again["changed"], again.get("asked")), ([], None))        # asked once

    def test_the_answer_to_an_asked_edge(self):
        import tempfile
        from pathlib import Path
        import layer_work

        cells, there, at = self.disc("highlight")
        up = lambda a: np.kron(a, np.ones((4, 4) + (1,) * (a.ndim - 2), a.dtype))  # noqa: E731
        picture, mask = up(cells), up(there)
        layers = layerset.LayerSet(160, 160)
        layers.add("ground", np.dstack([picture, np.uint8(255) * ~mask]), role="background", z=0)
        layers.add("disc", np.dstack([picture, np.uint8(255) * mask]), z=1)
        layers.tree = {"parts": [{"name": "ground", "role": "scene"}, {"name": "disc", "role": "object"}]}
        style = {**pixel_layers.measured(picture, True), "grid_size": 4, "cell": 4, "grid_offset": (0, 0)}
        pixel_layers.settle(layers, picture, pixel_art=style)
        self.assertIn("one colour", layers.tree["parts"][1]["open"][0]["say"])
        with tempfile.TemporaryDirectory() as folder:
            import layer_steps

            self.assertTrue((Path(folder) / layer_steps.openings_sheets(picture, layers, folder)["disc"]).is_file())
            for way in ("keep", "drop"):
                with self.subTest(way):
                    got, report = layer_work.run(layers, picture, "gaps", "disc", places={"P1": way}, pixel_art=style, dest=folder)
                    self.assertEqual(report["rest"]["max"], 0)
                    self.assertFalse([o for o in got.tree["parts"][1].get("open") or () if o["check"] == "may_open"])
                    self.assertEqual(report["answered"]["kept" if way == "keep" else "opened"], ["P1"])
                    disc = got.get("disc").rgba[up(at)]
                    same = (disc[:, 3] == 255) & (disc[:, :3] == picture[up(at)]).all(axis=1)
                    self.assertTrue(same.all() if way == "keep" else not same.any())
                    self.assertEqual(set(bare_beside(got).values()), {0})
                    again = pixel_layers.settle(got, picture, pixel_art=style)
                    self.assertEqual((again["changed"], again.get("asked")), ([], None))


    def test_an_answer_changes_only_its_own_cells(self):
        import tempfile
        import layer_work

        y, x = np.mgrid[:160, :160]
        box = lambda a, b, c, d: (x >= a) & (x < c) & (y >= b) & (y < d)  # noqa: E731
        body, cut, far = box(24, 28, 136, 136), box(40, 48, 56, 64), box(108, 100, 124, 116)
        wall, thing = np.full((160, 160, 3), (206, 212, 195), np.uint8), np.full((160, 160, 3), (110, 46, 65), np.uint8)
        wall[~body & ((x // 4 + y // 4) % 7 == 0)] = (161, 192, 204)
        thing[cut], wall[far] = wall[cut], thing[far]
        alpha = np.uint8(255) * (body & ~(far & (x % 4 == 0)))          # cells far away that are not whole
        layers = layerset.LayerSet(160, 160)
        layers.add("wall", np.dstack([wall, np.full(x.shape, 255, np.uint8)]), z=0, role="background")
        layers.add("thing", np.dstack([thing, alpha]), z=1)
        layers.tree = {"parts": [{"name": "wall", "role": "scene"}, {"name": "thing", "role": "object"}], "orders": []}
        picture = layers.composite()
        style = {**pixel_layers.measured(picture[..., :3], True), "grid_size": 4, "cell": 4, "grid_offset": (0, 0)}
        self.assertEqual(pixel_layers.ask(layers, "thing", cut), ["P1"])
        with tempfile.TemporaryDirectory() as folder:
            for way in ("keep", "drop"):
                with self.subTest(way):
                    got, report = layer_work.run(layers, picture, "gaps", "thing", places={"P1": way}, pixel_art=style, dest=folder)
                    for la in layers.layers:
                        np.testing.assert_array_equal(got.get(la.name).rgba[~cut], la.rgba[~cut])
                    self.assertEqual(int((got.get("thing").alpha[cut] == 0).sum()), int(cut.sum()) * (way == "drop"))
                    self.assertEqual(report["rest"]["max"], 0)

    def test_a_pale_part_under_a_cover_is_shown_without_the_cover_and_opens(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        import layer_steps
        import layer_work

        layers, picture, style = OwnerTest().build({"red": (16, 16, 64, 64), "blue": (40, 40, 80, 80)}, tree=True)
        red = layers.get("red")
        red.rgba = red.rgba.copy()
        red.rgba[16:64, 16:64] = (*OwnerTest.COLOURS["red"], 255)
        pale = np.zeros((96, 96), bool)
        pale[44:52, 44:52] = True
        red.rgba[pale] = (240, 160, 250, 255)
        red.made = ((red.alpha > 0) & (layers.get("blue").alpha > 0)).astype(np.uint8)
        red.ways.append({"way": "peel"})
        self.assertEqual(pixel_layers.ask(layers, "red", pale, what="light"), ["P1"])
        with tempfile.TemporaryDirectory() as folder:
            sheet = Path(folder) / layer_steps.openings_sheets(picture, layers, folder)["red"]
            self.assertTrue((np.asarray(Image.open(sheet).convert("RGB")) == (240, 160, 250)).all(axis=2).any())
            for way in ("keep", "drop"):
                got, report = layer_work.run(layers, picture, "gaps", "red", places={"P1": way}, pixel_art=style, dest=folder)
                self.assertEqual((got.get("red").alpha[pale] > 0).all(), way == "keep")
                self.assertEqual((got.get("red").alpha[pale] > 0).any(), way == "keep")
                self.assertEqual(set(bare_beside(got).values()), {0} if way == "drop" else set(bare_beside(got).values()))
                self.assertEqual(report["rest"]["max"], 0)


class MoveTest(unittest.TestCase):
    """A thing of pixel art goes by whole cells, and no new colour comes up."""

    def build(self):
        from layer_move import Stack

        rng = np.random.default_rng(5)
        cells = np.tile(np.uint8((225, 215, 190)), (60, 60, 1))
        for _ in range(60):
            y, x = rng.integers(0, 52, 2)
            cells[y:y + rng.integers(1, 7), x:x + rng.integers(1, 7)] = rng.integers(0, 8, 3) * 32
        there = np.zeros((60, 60), bool)
        there[20:36, 22:38] = True
        cells[there] = (170, 40, 35)
        cells[24:26, 26:34] = (250, 200, 90)
        up = lambda a: np.kron(a, np.ones((4, 4) + (1,) * (a.ndim - 2), a.dtype))  # noqa: E731
        picture, mask = up(cells), up(there)
        layers = layerset.LayerSet(240, 240)
        layers.add("ground", np.dstack([np.where(mask[..., None], np.uint8((225, 215, 190)), picture), np.full((240, 240), 255, np.uint8)]), role="background", z=0)
        layers.add("box", np.dstack([picture, np.uint8(255) * mask]), z=1)
        layers.tree = {"parts": [{"name": "ground", "role": "scene"}, {"name": "box", "role": "object", "joint": {"x": 120, "y": 112}, "motion": {"kind": "turn", "range": [-40, 40]}}]}
        return Stack(layers), layers, picture

    def whole(self, p, box):
        full = np.zeros((240, 240, 4), np.float32)
        x0, y0, x1, y1 = np.clip(box, 0, 240)
        full[y0:y1, x0:x1] = p[y0 - box[1]:y1 - box[1], x0 - box[0]:x1 - box[0]]
        small = full[::4, ::4]
        np.testing.assert_array_equal(np.kron(small, np.ones((4, 4, 1), np.float32)), full)
        return full

    def test_a_shift_goes_by_whole_cells(self):
        stack, layers, picture = self.build()
        self.assertIsNotNone(stack.cells())
        rest = self.whole(*stack.moved("box", {}))
        for shift, want in (((9.3, -5), (8, -4)), ((1, 1), (0, 0)), ((-6.1, 2.2), (-8, 4))):
            got = self.whole(*stack.moved("box", {}, {"box": shift}))
            np.testing.assert_array_equal(got, np.roll(rest, want[::-1], axis=(0, 1)))

    def test_a_turn_makes_no_new_colour(self):
        stack, layers, picture = self.build()
        got = self.whole(*stack.moved("box", {"box": 23}))
        have = {tuple(c) for c in np.unique(got.reshape(-1, 4), axis=0).round(4).tolist()}
        want = {(0., 0., 0., 0.)} | {tuple(np.round([*(np.float32(c) / 255), 1], 4).tolist()) for c in ((170, 40, 35), (250, 200, 90))}
        self.assertLessEqual({tuple(np.round(c, 3)) for c in have}, {tuple(np.round(c, 3)) for c in want})
        self.assertGreater((got[..., 3] > 0).sum(), .8 * 64 * 64)

    def test_a_smooth_picture_moves_as_before(self):
        import cv2
        from layer_move import Stack

        _, layers, picture = self.build()
        for la in layers.layers:
            la.rgba = cv2.GaussianBlur(la.rgba, (0, 0), 3)
        stack = Stack(layers)
        self.assertIsNone(stack.cells())
        p, box = stack.moved("box", {}, {"box": (1.5, 0)})
        self.assertGreater(len(np.unique(p.reshape(-1, 4), axis=0)), 50)


class FrontGroupTest(unittest.TestCase):
    def test_the_front_comes_in_whole_cells_and_the_plate_stays(self):
        import tempfile
        from pathlib import Path
        import layer_cleanup
        import layer_steps

        _, layers, source = MoveTest().build()
        plate = layers.get("ground").rgba
        source = np.dstack([source, plate[..., 3]])
        front = layers.get("box").rgba.copy()
        front[79:82] = front[77:78]                      # its outline runs through cells
        front[:, 86:90, 3] = 0
        behind = layerset.LayerSet(240, 240)
        behind.add("ground", plate, role="background", z=0)
        behind.tree = None
        with tempfile.TemporaryDirectory() as folder:
            path, report = layer_steps.save_front_group(source, plate, behind, [{"name": "box", "rgba": front}], Path(folder))
            got = layerset.load(path)
        style = pixel_layers.measured(source[..., :3])
        self.assertEqual(counted(got.get("box").rgba, style), (0, 0))
        np.testing.assert_array_equal(got.get("ground").rgba, plate)
        self.assertEqual(layer_cleanup.rest_error(got, source)["max"], 0)
        self.assertEqual(report["behind"]["max"], 0)


class ClaimTest(unittest.TestCase):
    """What calls itself pixel art has cells of one colour; it moves by the cells that are there."""

    def test_a_printed_screen_is_no_pixel_art(self):
        y, x = np.mgrid[:512, :512]
        soft = cv2.GaussianBlur(np.random.default_rng(4).uniform(0, 255, (512, 512, 3)).astype(np.float32), (0, 0), 9)
        photo = np.clip((soft - soft.mean()) * 9 + 140, 0, 255)
        for size in (8, 12):                                # on so soft a picture 6 px dots are true blocks of 3 px
            dots = np.where((x % size - size // 2) ** 2 + (y % size - size // 2) ** 2 <= (size * .28) ** 2, .58, 1.)
            self.assertIsNone(pixel_layers.measured((photo * dots[..., None]).astype(np.uint8)), size)

    def test_pixel_art_saved_as_jpeg_stays_pixel_art(self):
        import io
        from PIL import Image
        cells, *_ = drawing(96)
        for scale in (4, 2.5):
            file = io.BytesIO()
            Image.fromarray(grown(cells, scale)).save(file, "JPEG", quality=90)
            self.assertIsNotNone(pixel_layers.measured(np.asarray(Image.open(file).convert("RGB"))), scale)

    def test_a_cell_of_two_and_a_half_pixels_moves(self):
        from layer_move import Stack
        cells, _, box = drawing(96)
        picture, mask = grown(cells, 2.5), grown(box, 2.5)
        layers = layerset.LayerSet(picture.shape[1], picture.shape[0])
        layers.add("ground", np.dstack([picture, np.full(mask.shape, 255, np.uint8)]), role="background", z=0)
        layers.add("sprite", np.dstack([picture, np.uint8(255) * mask]), z=1)
        moved, (x0, y0, x1, y1) = Stack(layers, source=picture).moved("sprite", {}, {"sprite": (5, 0)})
        there = np.zeros(mask.shape, bool)
        there[y0:y1, x0:x1] = moved[..., 3] > .5
        grid = pixel_layers.Cells(pixel_layers.measured(picture), mask.shape)
        np.testing.assert_array_equal(grid.most(there), there)
        at, to = (grid.sum(m) * 2 > grid.area for m in (mask, there))
        np.testing.assert_array_equal(to[:, 2:], at[:, :-2])

    def test_a_cut_through_a_cell_is_the_picture_s_own_at_rest_and_gone_in_motion(self):
        from layer_move import Stack
        cells, _, box = drawing(96)
        picture, mask = grown(cells, 4), grown(box, 4)
        alpha = np.uint8(255) * mask
        alpha[np.nonzero(mask)[0].min()] = 0
        layers = layerset.LayerSet(384, 384)
        layers.add("sprite", np.dstack([picture, alpha]), z=1)
        style = pixel_layers.measured(picture)
        source = np.dstack([picture, alpha])
        source[alpha == 0] = 0
        pixel_layers.settle(layers, source, pixel_art=style)
        self.assertEqual(layer_cleanup.rest_error(layers, source)["max"], 0)
        moved, _ = Stack(layers, source=picture).moved("sprite", {}, {"sprite": (8, 0)})
        there = np.zeros(mask.shape, bool)
        x0, y0, x1, y1 = _
        there[y0:y1, x0:x1] = moved[..., 3] > .5
        np.testing.assert_array_equal(pixel_layers.Cells(style, mask.shape).whole(there), there)

    def test_single_cells_on_a_hard_border_are_one_question(self):
        cells, there, _ = DrawnTest().disc("")
        spurs = np.zeros_like(there)
        spurs[7, 12] = spurs[6:8, 18] = True
        cells[spurs] = (105, 124, 133)
        picture, mask = (np.kron(m, np.ones((4, 4) + (1,) * (m.ndim - 2), m.dtype)) for m in (cells, there | spurs))
        layers = layerset.LayerSet(160, 160)
        layers.add("ground", np.dstack([picture, np.uint8(255) * ~mask]), role="background", z=0)
        layers.add("sprite", np.dstack([picture, np.uint8(255) * mask]), z=1)
        layers.tree = {"parts": [{"name": "ground", "role": "scene"}, {"name": "sprite", "role": "object"}]}
        got = pixel_layers.settle(layers, picture, pixel_art={**pixel_layers.measured(picture, True), "grid_size": 4, "cell": 4, "grid_offset": [0, 0]})
        self.assertEqual(got["asked"], {"sprite": ["P1"]})
        self.assertTrue((layers.get("sprite").alpha[::4, ::4][spurs] == 255).all())


class LiftPairTest(unittest.TestCase):
    def test_a_second_lift_from_pixel_art_has_whole_cells_and_leaves_the_first_as_it_was(self):
        import tempfile
        import layer_steps

        size, step = 48, 8
        cells, planks, box = drawing(size)
        flat = np.tile(COLOURS[0], (size, size, 1)).astype(np.uint8)
        flat[np.random.default_rng(5).random((size, size)) < .06] = COLOURS[5]
        middle = np.where(box[..., None] & planks[..., None], COLOURS[1], np.where(box[..., None], flat, cells)).astype(np.uint8)
        empty = np.where((planks | box)[..., None], flat, cells).astype(np.uint8)
        big = lambda m: np.kron(m, np.ones((step, step), m.dtype))  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, picture in (("source", cells), ("middle", middle), ("empty", empty)):
                Image.fromarray(grown(picture, step)).save(d / f"{name}.png")
            for name, mask in (("box", box), ("planks", planks)):
                rough = cv2.erode(np.uint8(big(mask.astype(np.uint8))), np.ones((3, 3), np.uint8)) * 255      # an outline off the cells
                Image.fromarray(rough).save(d / f"{name}.png")
            find = lambda p: Path(p)  # noqa: E731
            one = layer_steps.run_lift_pair({"input": str(d / "source.png"), "behind": str(d / "middle.png"), "mask": str(d / "box.png"), "layer": "box", "formats": []},
                                            d / "one", find)
            first = layerset.load(one)
            Image.fromarray(first.get("background").rgba).save(d / "middle_now.png")
            two = layerset.load(layer_steps.run_lift_pair({"input": str(d / "middle_now.png"), "behind": str(d / "empty.png"), "mask": str(d / "planks.png"), "layer": "planks",
                                                           "layerset": str(one), "formats": []}, d / "two", find))
        source = grown(cells, step)
        np.testing.assert_array_equal(two.composite()[..., :3], source)
        np.testing.assert_array_equal(two.get("box").rgba, first.get("box").rgba)
        style = pixel_layers.measured(source)
        for la in two.layers:
            self.assertEqual(counted(la.rgba, style)[1], 0, la.name)


if __name__ == "__main__":
    unittest.main()
