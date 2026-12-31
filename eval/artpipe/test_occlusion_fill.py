"""Withhold colours of known surfaces. Closing a foreground stack can hide a bad fill."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_finish
from occlusion_fill import complete_occlusion


def cases():
    """RGB on a continuous strip, with separate ground truth and observation."""
    y, x = np.indices((96, 112))
    mid = x - x.shape[1] // 2
    for i, (name, bend, width) in enumerate([
            ("striped strap", 0, 15),
            ("vertical trim", mid // 2, 7),
            ("wavy ribbon", 10 * np.sin(mid / 10), 12),
            ("shaded arc", mid**2 / 100, 13),
            ("tapered lock", -mid / 3, 15 - mid // 10),
            ("fine cord", mid * .7, 3),
            ("single thread", -mid * .6, 1),
            ("partial crossing", 7 * np.cos(mid / 7), 16),
            ("repeated crossings", mid / 4, 10),
            ("edge binding", 8 - y.shape[0] // 2, 16),
    ]):
        rng = np.random.default_rng(501 + i)
        offset = y - (y.shape[0] // 2 + np.rint(bend).astype(int) - width // 2)
        strip = (offset >= 0) & (offset < width)
        fraction = (offset + .5) / width
        bands = np.select([fraction < .2, fraction > .8, fraction < .5], [0, 1, 2], 3)
        palette = rng.integers(45, 205, (4, 3))
        palette[0] //= 4
        palette[1] = 255 - palette[0]
        light = mid[..., None] * rng.uniform(-.7, .7, 3) if i % 3 else 0
        truth = np.clip(np.rint(palette[bands] + light), 0, 255).astype(np.uint8)
        crossing = abs(mid + offset / 3) <= 6 + offset / 4
        if name == "partial crossing":
            crossing &= (fraction > .25) & (fraction < .9)
        if name == "repeated crossings":
            crossing = abs(abs(mid) - 17) < 6
        hidden = strip & crossing
        visible = strip & ~hidden
        rgb = rng.integers(0, 32, truth.shape, dtype=np.uint8)
        rgb[visible] = truth[visible]
        yield name, tuple(a.swapaxes(0, i % 2) for a in (rgb, visible, hidden, truth))

    # A bend whose natural cross sections are diagonal in the raster.
    along = mid + y - y.shape[0] // 2
    across = mid - (y - y.shape[0] // 2) + 2 * np.rint(along**2 / 32)
    strip = (across >= -10) & (across < 10)
    palette = np.random.default_rng(10).integers(0, 255, (3, 3), dtype=np.uint8)
    truth = palette[np.select([across < -6, across >= 6], [0, 1], 2)]
    hidden = strip & (abs(along) < 12)
    visible = strip & ~hidden
    yield "diagonal bend", (np.where(visible[..., None], truth, 0), visible, hidden, truth)


def observed(rgb, visible):
    rgba = np.zeros((*visible.shape, 4), np.uint8)
    rgba[visible, :3] = rgb[visible]
    rgba[visible, 3] = 255
    return rgba


def subpixel_strips():
    """Trim crosses pixel centres between columns even on a straight strip."""
    y, x = np.indices((80, 96))
    y -= y.shape[0] // 2
    x -= x.shape[1] // 2
    colours = np.random.default_rng(79).integers(48, 200, (3, 3))
    colours[0] //= 4
    colours[2] = 255 - colours[0]
    for width in (5, 9, 13):
        for centre in (x / 12, x / 4, 5 * np.sin(x / 7)):
            relative = (y - centre) / width + .5
            strip = (relative >= 0) & (relative < 1)
            band = np.select([relative < .15, relative > .8], [0, 2], 1)
            truth = np.clip(colours[band] + x[..., None] // 3, 0, 255).astype(np.uint8)
            hidden = strip & (abs(x) <= 8)
            visible = strip & ~hidden
            yield np.where(visible[..., None], truth, 0), visible, hidden, truth


def errors(rgba, rgb, visible, hidden, truth):
    return dict(hidden_mae=float(np.abs(rgba[hidden, :3].astype(int) - truth[hidden]).mean()),
                visible_changed=int(np.any(rgba[visible, :3] != rgb[visible], axis=1).sum()),
                opacity_errors=int((rgba[..., 3] != (visible | hidden) * 255).sum()))


class OcclusionFill(unittest.TestCase):
    def test_subpixel_stripes_and_bends(self):
        losses = []
        for i, (rgb, visible, hidden, truth) in enumerate(subpixel_strips()):
            with self.subTest(case=i):
                out = complete_occlusion(rgb, visible, hidden)
                np.testing.assert_array_equal(out["generated"], hidden)
                score = errors(out["rgba"], rgb, visible, hidden, truth)
                self.assertEqual(score["visible_changed"], 0)
                self.assertEqual(score["opacity_errors"], 0)
                losses.append(score["hidden_mae"])
                self.assertLessEqual(score["hidden_mae"], 7)
        self.assertLess(np.mean(losses), 4.5)

    def test_agreeing_ends_can_hide_a_shifted_stripe(self):
        rgb, visible, hidden, truth = next(subpixel_strips())
        # A shallow slope changes which pixels carry a stripe within both
        # visible ends. Matching the two end medians can still shift the trim.
        result = complete_occlusion(rgb, visible, hidden)
        self.assertEqual(result["status"], "uncertain")
        self.assertLess(errors(result["rgba"], rgb, visible, hidden, truth)["hidden_mae"], 5)
        rgb[~visible] ^= 255
        other = complete_occlusion(rgb, visible, hidden)
        np.testing.assert_array_equal(result["rgba"], other["rgba"])
        self.assertEqual(result["evidence"], other["evidence"])

    def test_unobserved_trim_width_is_a_preview(self):
        y, x = np.indices((24, 48))
        offset = abs(y - y.shape[0] // 2)
        gap = abs(x - x.shape[1] // 2) <= 5
        visible = ~gap & (offset <= 3)
        hidden = gap & (offset <= 4)
        rgb = np.repeat(((offset < 3) * 255).astype(np.uint8)[..., None], 3, axis=2)
        rgb[hidden] = 0
        result = complete_occlusion(rgb, visible, hidden)
        self.assertEqual(result["status"], "uncertain")
        np.testing.assert_array_equal(result["generated"], hidden)
        np.testing.assert_array_equal(result["rgba"][..., 3], (visible | hidden) * 255)

    def test_withheld_surfaces(self):
        for name, (rgb, visible, hidden, truth) in cases():
            with self.subTest(name=name):
                before = item_finish.continue_surface(observed(rgb, visible), hidden)
                baseline = errors(before, rgb, visible, hidden, truth)
                output = complete_occlusion(rgb, visible, hidden)
                json.dumps(output["evidence"], allow_nan=False)
                rgba = output["rgba"]
                self.assertEqual(rgba.dtype, np.uint8)
                self.assertEqual(output["generated"].dtype, bool)
                np.testing.assert_array_equal(output["generated"], hidden)
                self.assertFalse(rgba[~(visible | hidden)].any())
                after = errors(rgba, rgb, visible, hidden, truth)
                self.assertEqual(after["visible_changed"], 0)
                self.assertEqual(after["opacity_errors"], 0)
                self.assertLessEqual(after["hidden_mae"], 5)
                self.assertLessEqual(after["hidden_mae"], baseline["hidden_mae"])
                self.assertEqual(output["status"], "complete")

    def test_reassembly_blind_spot(self):
        _, (rgb, visible, hidden, truth) = next(cases())
        correct = observed(truth, visible | hidden)
        for mistake in ("flat", "copy", "transparent", "drift"):
            with self.subTest(mistake=mistake):
                wrong = correct.copy()
                if mistake == "flat":
                    wrong[hidden, :3] = np.median(rgb[visible], axis=0)
                elif mistake == "copy":
                    wrong[hidden, :3] = rgb[hidden]
                elif mistake == "transparent":
                    wrong[hidden, 3] = 0
                else:
                    wrong[visible, 0] ^= 1
                # Lay the opaque foreground back over each answer.
                stack = np.where(wrong[..., 3:] > 0, wrong[..., :3], rgb)
                stack[hidden] = rgb[hidden]
                score = errors(wrong, rgb, visible, hidden, truth)
                if mistake == "drift":
                    self.assertGreater(score["visible_changed"], 0)
                else:
                    np.testing.assert_array_equal(stack, rgb)
                    if mistake == "transparent":
                        self.assertEqual(score["opacity_errors"], hidden.sum())
                    else:
                        self.assertGreater(score["hidden_mae"], 20)

    def test_contact_stain_and_support(self):
        _, (rgb, visible, hidden, truth) = next(cases())
        for radius in (2, 4):
            with self.subTest(radius=radius):
                stain = visible & ndi.binary_dilation(hidden, iterations=radius)
                support = visible & ~stain if radius > 2 else None
                damaged = rgb.copy()
                damaged[stain] = 0
                original = damaged.copy()
                out = complete_occlusion(damaged, visible, hidden, support=support)
                np.testing.assert_array_equal(original, damaged)
                np.testing.assert_array_equal(out["rgba"][visible, :3], damaged[visible])
                np.testing.assert_array_equal(out["rgba"][hidden, :3], truth[hidden])
                damaged[~visible] ^= 255
                other = complete_occlusion(damaged, visible, hidden, support=support)
                np.testing.assert_array_equal(out["rgba"], other["rgba"])

    def test_broken_outline_uses_only_coherent_material(self):
        y, x = np.indices((33, 33)) - 16
        distance = np.maximum(abs(x), abs(y))
        hidden = distance <= 3
        # Small openings break the cross sections but leave two-sided support.
        openings = (abs(x) == 6) & (abs(y) == 6)
        visible = (distance < 14) & ~hidden & ~openings
        material = np.random.default_rng(80).integers(120, 255, 3, dtype=np.uint8)
        truth = np.broadcast_to(material, (*hidden.shape, 3))
        rgb = truth.copy()
        rgb[distance <= 5] = 0
        result = complete_occlusion(rgb, visible, hidden)
        self.assertEqual(result["status"], "uncertain")
        np.testing.assert_array_equal(result["generated"], hidden)
        np.testing.assert_array_equal(result["rgba"][hidden, :3], truth[hidden])
        np.testing.assert_array_equal(result["rgba"][~hidden], observed(rgb, visible)[~hidden])

    def test_ambiguous_or_absent_evidence(self):
        _, (rgb, visible, hidden, _) = next(cases())
        empty = np.zeros_like(hidden)
        self.assertEqual(complete_occlusion(rgb, visible, empty)["status"], "none")
        for support in (empty, hidden, visible & (np.indices(hidden.shape)[1] < hidden.shape[1] // 3)):
            result = complete_occlusion(rgb, visible, hidden, support=support)
            self.assertEqual(result["status"], "uncertain")
            np.testing.assert_array_equal(result["rgba"], observed(rgb, visible))
            self.assertFalse(result["generated"].any())
        conflict = rgb.copy()
        conflict[:, -rgb.shape[1] // 2:] ^= 255
        out = complete_occlusion(conflict, visible, hidden)
        self.assertEqual(out["status"], "uncertain")
        self.assertTrue(out["evidence"]["gaps"][0]["reason"])

    def test_only_edge_samples_do_not_prove_a_fill(self):
        hidden = np.ones((1, 9), bool)
        hidden[:, :2] = hidden[:, -2:] = False
        rgb = np.zeros((*hidden.shape, 3), np.uint8)
        result = complete_occlusion(rgb, ~hidden, hidden)
        self.assertEqual(result["status"], "uncertain")
        self.assertFalse(result["generated"][~hidden].any())

    def test_invalid_arrays(self):
        _, (rgb, visible, hidden, _) = next(cases())
        for args in ((rgb.astype(float), visible, hidden), (rgb[..., 0], visible, hidden),
                     (rgb, visible[:, 1:], hidden), (rgb, visible, hidden.astype(np.uint8))):
            with self.assertRaises(ValueError):
                complete_occlusion(*args)
        with self.assertRaises(ValueError):
            complete_occlusion(rgb, visible, hidden, support=hidden.T)

    def test_mixed_components_and_ownership_conflict(self):
        _, (rgb, visible, hidden, truth) = next(cases())
        requested = hidden | visible
        requested[0, 0] = True
        result = complete_occlusion(rgb, visible, requested)
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["evidence"]["overlap"], visible.sum())
        np.testing.assert_array_equal(result["rgba"], observed(truth, visible | hidden))
        np.testing.assert_array_equal(result["generated"], hidden)


if __name__ == "__main__":
    unittest.main()
