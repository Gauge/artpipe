"""Measured ownership and footprint checks for local crossed pieces."""
import json
import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from occlusion_split import split_occlusion  # noqa: E402


def strips(seed, *, scale=1, angle=0, tilt=0, width=7, taper=0, bend=0, aa=0,
           marks="visible", front=True, backing=True, noise=0, join=False):
    """Render independent foreground, object and backing masks at pixel centres."""
    rng = np.random.default_rng(seed)
    colours = rng.uniform(15, 240, (3, 3))
    while np.linalg.norm(colours[1] - colours[2]) < 95:
        colours[2] = rng.uniform(15, 240, 3)
    n = round(96 * scale)
    y, x = (np.indices((n, n)) - (n - 1) / 2) / scale
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    s = u * np.cos(tilt) - v * np.sin(tilt)
    t = u * np.sin(tilt) + v * np.cos(tilt)
    band = np.minimum(40 - abs(u), 6 - abs(v))
    cord = np.minimum(32 - abs(t), width / 2 + taper * t - abs(s - bend * (t / 32)**2))
    other = np.minimum(30 - abs(v), 4 - abs(u + 26)) if backing else np.full_like(u, -1)
    if join:
        other = np.maximum(other, np.minimum(3 - abs(v + 24), 13 - abs(u + 13)))
    obj, near, far = band >= 0, cord >= 0, other >= 0
    truth = near if front else np.zeros_like(obj)
    back = (far | near) & ~truth & ~obj
    visible = obj & ~truth
    hidden = obj & truth
    rgb = np.broadcast_to(colours[0], (*obj.shape, 3)).copy()
    for depth, colour in [(np.maximum(cord, other) if not front else other, colours[2]),
                          (band, colours[1]), (cord if front else None, colours[2])]:
        if depth is not None:
            mix = np.clip(.5 + depth * scale / aa, 0, 1) if aa else depth >= 0
            rgb += mix[..., None] * (colour - rgb)
    rgb = np.clip(rgb + rng.normal(0, noise, rgb.shape), 0, 255).round().astype(np.uint8)
    incomplete = (obj, (near | far) & ~obj) if front else (obj & ~near, near | back)
    marks_by_kind = {"visible": (visible, truth | back), "overlap": (obj, near | far),
                     "missing": incomplete, "hole": (obj & ~near, (near | far) & ~obj)}
    return (rgb, *marks_by_kind[marks]), dict(front=truth, behind=back, hidden=hidden)


def counts(actual, expected):
    return tuple(int(m.sum()) for m in (actual & expected, actual & ~expected, expected & ~actual))


def obstacle(seed, kind, angle=0., scale=1):
    """No through crossing. A tip, flush seam, aperture and conflicting marks."""
    (rgb, obj, cross), truth = strips(seed, marks="overlap", backing=False, angle=angle, scale=scale)
    base = np.median(rgb[~(obj | cross)], axis=0)
    a, b = [np.median(rgb[m], axis=0) for m in (obj & ~cross, cross & ~obj)]
    gap = truth["hidden"]
    y, x = (np.indices(obj.shape) - (len(obj) - 1) / 2) / scale
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    if kind == "tip":
        cross &= v < 0
    elif kind == "flush":
        cross &= obj
    elif kind == "touch":
        cross &= v < -6
    elif kind == "parallel":
        cross = (abs(u) < 32) & (v > 6) & (v < 14)
    elif kind == "disjoint":
        cross &= v < -14
    elif kind == "inset":
        cross &= v < -12
        rgb[obj] = a
        rgb[~obj] = base
        rgb[cross | (gap & (abs(v) < 4))] = b
        return rgb, obj, cross
    elif kind == "flat":
        rgb[cross] = a
        return rgb, obj & ~cross, cross
    elif kind == "conflict":
        rgb[gap] = a
        return rgb, obj & ~cross, cross
    elif kind == "shared":
        return rgb, obj | cross, obj | cross
    elif kind == "unknown":
        rgb[gap] = np.rint((a + b) / 2)
        return rgb, obj, cross
    else:
        raise ValueError(kind)
    rgb[:] = base
    rgb[obj] = a
    rgb[cross] = b
    return rgb, obj, cross


class Occlusion(unittest.TestCase):
    def verify(self, case, minimum=.90, negative="none"):
        args, truth = case
        saved = [x.copy() for x in args]
        out = split_occlusion(*args)
        self.assertEqual(out["status"], "confirmed" if truth["hidden"].any() else negative, out["evidence"])
        self.assertFalse((out["front"] & out["behind"]).any())
        self.assertFalse((out["hidden"] & ~out["front"]).any())
        json.dumps(out["evidence"], allow_nan=False)
        for mask, expected in truth.items():
            actual = out[mask]
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, bool)
            tp, fp, fn = counts(actual, expected)
            self.assertGreaterEqual(tp, minimum * (tp + fp), (mask, tp, fp))
            self.assertGreaterEqual(tp, minimum * (tp + fn), (mask, tp, fn))
        for data, before in zip(args, saved):
            np.testing.assert_array_equal(data, before)

    def test_mixed_depth_and_reverse(self):
        for front in (True, False):
            for marks in ("visible", "overlap", "missing", "hole"):
                with self.subTest(front=front, marks=marks):
                    self.verify(strips(23, front=front, marks=marks), 1,
                                negative="uncertain" if marks == "missing" else "none")

    def test_rotation_scale_and_antialiasing(self):
        for i, (scale, angle, tilt) in enumerate([(.7, .25, .2), (1, .55, -.45),
                                                 (2, 1.4, .5), (1.5, .8, 1.2)]):
            with self.subTest(i=i):
                self.verify(strips(i, angle=angle, tilt=tilt, scale=scale, aa=1, noise=3,
                                   taper=.04, bend=3, backing=False, marks="overlap"))

    def test_distinct_outlines_at_a_shared_mark(self):
        args, truth = strips(31, marks="overlap", backing=False)
        rgb, obj, cross = args
        for part in (obj & ~cross, cross):
            edge = part & (cv.erode(part.astype(np.uint8), None) == 0)
            rgb[edge] //= 4
        self.verify((args, truth), 1)

    def test_joined_crossing_does_not_take_the_backing(self):
        for angle in (0, .4, 1.3):
            with self.subTest(angle=angle):
                self.verify(strips(71, join=True, angle=angle))

    def test_thin_bank_corners_and_clipped_hull(self):
        for angle in (np.pi / 6, np.pi / 3):
            with self.subTest(angle=angle):
                self.verify(strips(71, angle=angle, width=2, scale=.7,
                                   marks="overlap", backing=False), 1)

    def test_ink_blend_at_a_crossing(self):
        args, truth = strips(71, marks="overlap", angle=np.pi / 6, backing=False)
        rgb, obj, cross = args
        inks = []
        for mark in (obj & ~cross, cross):
            edge = mark & (cv.erode(mark.astype(np.uint8), None) == 0)
            inks.append(np.median(rgb[mark], axis=0) / 3)
            rgb[edge] = inks[-1]
        shared_edge = obj & cross & (cv.erode(cross.astype(np.uint8), None) == 0)
        rgb[shared_edge] = .36 * inks[0] + .64 * inks[1]
        self.verify((args, truth), .97)

    def test_join_preserves_the_narrow_run(self):
        self.verify(strips(71, join=True, marks="overlap"), 1)
        self.verify(strips(71, join=True, angle=np.pi / 9, marks="overlap"), .97)

    def test_narrow_stripe_between_wider_ends_is_ambiguous(self):
        (rgb, obj, cross), truth = strips(71, width=6, angle=np.pi / 6,
                                         marks="missing", backing=False)
        edge = cv.erode(truth["front"].astype(np.uint8), None) == 0
        rgb[truth["hidden"] & edge] = np.median(rgb[obj & ~truth["hidden"]], axis=0)
        out = split_occlusion(rgb, obj, cross)
        self.assertEqual(out["status"], "uncertain")
        self.assertFalse(out["hidden"].any() or out["front"].any())

    def test_empty_seams_beside_a_marked_crossing(self):
        for angle in (0, np.pi / 6):
            (rgb, obj, cross), _ = strips(71, angle=angle, marks="overlap", backing=False)
            seam = obj & ~cross & (cv.dilate(cross.astype(np.uint8), None) > 0)
            obj[seam] = False
            rgb[seam] = np.median(rgb[cross], axis=0) * .92
            for mark in (obj, obj & ~cross):
                out = split_occlusion(rgb, mark, cross)
                self.assertFalse(out["hidden"].any() or out["front"].any())

    def test_offset_contacts_have_no_continuing_object(self):
        (rgb, obj, cross), _ = strips(71, width=12, marks="overlap", backing=False)
        material = np.median(rgb[obj & ~cross], axis=0)
        rgb[~cross] = np.median(rgb[~(obj | cross)], axis=0)
        _, x = np.indices(obj.shape)
        offset = round(.75 * obj.any(1).sum())
        shifted = np.where(x < obj.shape[1] / 2, np.roll(obj, -offset, 0), np.roll(obj, offset, 0))
        rgb[shifted & ~cross] = material
        out = split_occlusion(rgb, shifted & ~cross, cross)
        self.assertFalse(out["hidden"].any() or out["front"].any())

    def test_neighbouring_bands_do_not_bridge_diagonally(self):
        (rgb, obj, cross), _ = strips(19, marks="overlap", backing=False)
        material = np.median(rgb[obj & ~cross], axis=0)
        offset = int(obj.any(1).sum() * 2 / 3)
        both = np.roll(obj, offset, axis=0) | np.roll(obj, -offset, axis=0)
        rgb[both & ~cross] = material
        out = split_occlusion(rgb, both & ~cross, cross)
        np.testing.assert_array_equal(out["hidden"], both & cross)

    def test_touching_and_conflicting_evidence(self):
        for kind in ("touch", "parallel", "disjoint", "tip", "flush", "flat", "inset",
                     "conflict", "shared", "unknown"):
            with self.subTest(kind=kind):
                out = split_occlusion(*obstacle(39, kind))
                self.assertFalse(out["front"].any() or out["hidden"].any())
                self.assertEqual(out["status"], "none" if kind in ("touch", "parallel", "disjoint")
                                 else "uncertain", out["evidence"])
                json.dumps(out["evidence"], allow_nan=False)

    def test_support_blocks_continuation(self):
        args, truth = strips(37)
        valid = ~truth["hidden"]
        out = split_occlusion(*args, support=valid)
        self.assertFalse(out["front"].any() or out["hidden"].any())
        self.assertFalse((out["behind"] & ~valid).any())
        self.assertEqual(out["status"], "none")

    def test_unverified_island_is_locatable_without_promotion(self):
        rgb, obj, cross = obstacle(83, "inset", angle=.6)
        out = split_occlusion(rgb, obj, cross)
        self.assertEqual(out["status"], "uncertain")
        ambiguous = np.zeros_like(obj)
        for entry in out["evidence"]["candidates"]:
            for row, start, end in entry.get("runs", []):
                ambiguous[row, start:end] = True
        ink = np.median(rgb[cross], axis=0)
        np.testing.assert_array_equal(ambiguous, obj & (rgb == ink).all(2))
        self.assertFalse(out["front"].any() or out["hidden"].any())

    def test_empty_marks_and_input_validation(self):
        (rgb, obj, cross), _ = strips(17)
        out = split_occlusion(rgb, np.zeros_like(obj), cross)
        self.assertEqual(out["status"], "none")
        np.testing.assert_array_equal(out["behind"], cross)
        for inputs in [(rgb[:, :, 0], obj, cross), (rgb.astype(float), obj, cross),
                       (rgb, obj.astype(np.uint8), cross), (rgb, obj, cross[1:])]:
            with self.assertRaises(ValueError):
                split_occlusion(*inputs)
