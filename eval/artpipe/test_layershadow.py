"""Known cast shadows and competing material or lighting edges."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layershadow"))

from capabilities.layershadow import run
import layer_shadow
import layerset
from visibility import gate, keys


def setUpModule():
    note = patch.object(run, "left_out", return_value=None)      # a machine without SDXL adds a note of its own
    note.start()
    unittest.addModuleCleanup(note.stop)


SIZE = (160, 112)
Y, X = np.mgrid[:SIZE[1], :SIZE[0]]
TREE = ((X - 43) ** 2 + (Y - 36) ** 2 < 18 ** 2) | ((abs(X - 43) < 5) & (Y > 39) & (Y < 74))
CAST = ((X - 43 - (Y - 72) * 2) ** 2 / 22 ** 2 + (Y - 83) ** 2 / 12 ** 2 < 1)
ELEMENTS = [{"name": "tree", "id": "tree", "role": "figure", "mask": TREE, "contact": [43, 72]}]


def rgba(rgb):
    return np.concatenate([rgb, np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)


def key(style):
    rng = np.random.default_rng(365)
    shadow = CAST.astype(float)
    texture = np.zeros_like(X, dtype=float)
    plate = np.broadcast_to([184., 173., 151.], (*X.shape, 3)).copy()
    transmission = np.array([.63, .66, .72])
    if style in ("photo", "dapple", "two_surfaces"):
        texture = rng.normal(0, 6, X.shape) + 4 * np.sin(X * .7) * np.cos(Y * .3)
        shadow = ndimage.gaussian_filter(shadow, 2.5)
    if style == "dapple":
        # Disconnected soft sun/shade patches from a tree outside the canvas.
        canopy = ((X - 92) ** 2 + (Y - 74) ** 2 < 31 ** 2)
        openings = np.sin(X * .24) * np.cos(Y * .23) > -.35
        shadow = ndimage.gaussian_filter((canopy & openings).astype(float), 1.6)
        plate[:] = [135, 176, 91]
    if style == "tree_drop":
        ax = X - 43 - (Y - 72) * 2
        trunk = (abs(ax) < 3) & (Y >= 72) & (Y <= 88)
        crown = (ax / 13) ** 2 + ((Y - 88) / 9) ** 2 < 1
        branch = ((ax - 12) / 8) ** 2 + ((Y - 87) / 6) ** 2 < 1
        shadow = ndimage.gaussian_filter((trunk | crown | branch).astype(float), .65)
    if style == "tinted":
        transmission = np.array([.48, .64, .86])
    if style == "two_surfaces":
        plate[:, 62:] = [125, 165, 177]
        transmission = np.where((X >= 62)[..., None], [.74, .60, .57], transmission)
    plate = np.rint(plate + texture[..., None]).astype(np.uint8)
    source = np.rint(plate * (1 - shadow[..., None] * (1 - transmission))).astype(np.uint8)
    if style != "dapple":
        source[TREE] = plate[TREE] = [72, 117, 66]
        shadow[TREE] = 0
    return rgba(plate), rgba(source), np.rint(shadow * 255) / 255


def stack(src, style):
    ls = layerset.LayerSet(*SIZE)
    ls.add("background", src.copy(), role="background")
    if style == "two_surfaces":
        wall = src.copy()
        wall[:, :62, 3] = 0
        ls.get("background").rgba[:, 62:, 3] = 0
        ls.add("wall", wall, role="element")
    if style != "dapple":
        figure = src.copy()
        figure[..., 3] = TREE * 255
        ls.add("tree", figure, role="figure")
    return ls


class ShadowTest(unittest.TestCase):
    def test_soft_segmentation_support_and_explicit_opacity(self):
        plate, source, opacity = key("photo")
        support = opacity >= .5
        probabilities = np.where(support, .68, .16)
        layer, factor = layer_shadow.estimate(source[..., :3], np.ones_like(opacity), probabilities)
        binary, binary_factor = layer_shadow.estimate(source[..., :3], np.ones_like(opacity), support)
        np.testing.assert_array_equal(layer, binary)
        np.testing.assert_array_equal(factor, binary_factor)
        calibrated, _ = layer_shadow.estimate(source[..., :3], np.ones_like(opacity), opacity,
                                              mask_kind="opacity", clean_plate=plate[..., :3])
        self.assertGreater(np.count_nonzero(calibrated[..., 3] > 0), np.count_nonzero(binary[..., 3] > 0))
        with TemporaryDirectory() as work:
            from layer_discover import load_elements, save_elements

            path = save_elements([{"name": "cast", "role": "shadow", "mask": opacity,
                                   "mask_kind": "opacity"}], work, size=SIZE)
            rows, _ = load_elements(path)
            self.assertEqual(rows[0]["mask_kind"], "opacity")

    def test_shadow_name_matching_an_existing_layer_still_reports_detail(self):
        from layer_discover import save_elements

        plate, source, alpha = key("cel")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(source).save(root / "input.png")
            Image.fromarray(plate).save(root / "plate.png")
            elements = save_elements([{"name": "background", "role": "shadow", "mask": alpha}],
                                     root / "elements", size=SIZE)
            run.run({"input": "input.png", "elements": elements, "clean_plate": "plate.png"},
                    root / "result", root.joinpath, None)
            row = json.loads((root / "result/shadows.json").read_text())["shadows"][0]
            self.assertIn("lost_detail", row)

    def test_wide_probabilistic_support_reports_missing_lit_samples(self):
        source = rgba(np.full((*Y.shape, 3), 154, dtype=np.uint8))
        with TemporaryDirectory() as work:
            from layer_discover import save_elements

            work = Path(work)
            Image.fromarray(source).save(work / "source.png")
            elements = save_elements([{"name": "wide", "role": "shadow", "mask": np.full(Y.shape, .8)}],
                                     work / "input", size=SIZE)
            path = run.run({"input": work / "source.png", "elements": elements}, work / "result", Path, None)
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertEqual(report["status"], "unresolved_support")
            self.assertEqual(report["unresolved_supports"], [{"name": "wide", "reason": "no_lit_receiver_samples"}])
            with Image.open(path.parent / "shadow_support.png") as support:
                self.assertEqual(support.getextrema(), (255, 255))
            clean = rgba(np.full((*Y.shape, 3), 200, dtype=np.uint8))
            Image.fromarray(clean).save(work / "plate.png")
            path = run.run({"input": work / "source.png", "elements": elements, "clean_plate": work / "plate.png"},
                           work / "with_plate", Path, None)
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertEqual(report["status"], "shadows")
            self.assertEqual(report["unresolved_supports"], [])
            self.assertLessEqual(report["recomposite_max"], 1)
            with Image.open(path.parent / "clean.png") as receiver:
                self.assertLessEqual(int(np.abs(np.asarray(receiver).astype(int) - clean).max()), 1)

    def test_exact_support_preserves_texture_and_recovers_tint(self):
        for style in ("cel", "photo", "tinted", "two_surfaces", "dapple", "tree_drop"):
            with self.subTest(style=style):
                plate, src, alpha = key(style)
                pred, report = layer_shadow.split(stack(src, style), src, [
                    {"name": "cast", "mask": alpha, "mask_kind": "opacity",
                     "caster": None if style == "dapple" else "tree"},
                ])
                self.assertEqual(len(report), 1)
                self.assertEqual(report[0]["caster"], None if style == "dapple" else "tree")
                self.assertLessEqual(int(np.abs(pred.composite().astype(int) - src).max()), 1)
                pred, _ = layer_shadow.split(stack(src, style), src,
                                             [{"name": "cast", "mask": alpha, "mask_kind": "opacity"}], mode="remove")
                error = np.abs(pred.composite().astype(int) - plate)
                self.assertLess(float(error[alpha > .1, :3].mean()), 9)
                self.assertEqual(int(error[alpha == 0].max()), 0)

    def test_true_plate_splits_overlapping_supports(self):
        plate, _, alpha = key("dapple")
        second = np.roll(alpha, 6, axis=1)
        rgb = np.rint(plate[..., :3] * (1 - alpha[..., None] * .25) * (1 - second[..., None] * .32)).astype(np.uint8)
        src = rgba(rgb)
        masks = [{"name": "first", "mask": alpha, "mask_kind": "opacity"},
                 {"name": "second", "mask": second, "mask_kind": "opacity"}]
        pred, report = layer_shadow.split(stack(src, "dapple"), src, masks, clean_plate=plate)
        self.assertEqual(len(report), 2)
        self.assertLessEqual(int(np.abs(pred.composite().astype(int) - src).max()), 1)
        self.assertLessEqual(int(np.abs(pred.get("background").rgba.astype(int) - plate).max()), 2)

    def test_ground_under_a_black_shadow_is_built_again(self):
        rng = np.random.default_rng(5)
        grain = ndimage.gaussian_filter(rng.normal(size=(240, 320)), 1)
        ground = np.clip(np.array([120, 96, 80]) + 14 * (grain / grain.std())[..., None], 0, 255)
        cast = np.zeros(ground.shape[:2], bool)
        cast[80:150, 70:250] = True
        jar = np.zeros_like(cast)
        jar[100:140, 232:262] = True
        ground[jar] = 20, 24, 60
        # The second support stops 3 px short of the shadow: that rim must not stay behind.
        short = ndimage.binary_erosion(cast, iterations=3)
        for tint, support, rebuilt in (((.55, .6, .7), cast, False), ((0, .04, .16), short, True)):
            picture = np.where((cast & ~jar)[..., None], ground * tint, ground).astype(np.uint8)
            with TemporaryDirectory() as tmp, patch.object(layer_shadow, "sam_scene",
                                                           return_value=[([support], [jar.astype(float)], [support])]):
                root = Path(tmp)
                Image.fromarray(picture).save(root / "in.png")
                step = {"input": str(root / "in.png")}
                run.run(step, root / "out", Path, None)
                report = json.loads((root / "out/shadows.json").read_text())
                self.assertEqual(bool(report["shadows"][0].get("rebuilt")), rebuilt, tint)
                self.assertLessEqual(report["recomposite_max"], 1)
                self.assertEqual(run.warnings(step, root / "out"), [])
                clean = np.asarray(Image.open(root / "out/clean.png").convert("RGB")).astype(float)
            if rebuilt:
                on = cast & ~ndimage.binary_dilation(jar, iterations=2)
                self.assertLess(np.abs(clean[on].mean(axis=0) - ground[on].mean(axis=0)).max(), 5)
                self.assertGreater(clean[on].std(), .6 * ground[on].std())      # detail, not a flat patch
                self.assertGreater(np.quantile(clean[on].mean(axis=-1), .01), 50)   # no dark rim
                np.testing.assert_array_equal(clean[jar], picture[jar])

    def test_ground_that_does_not_come_back_is_named(self):
        cast = np.zeros(SIZE[::-1], bool)
        cast[30:90, 20:130] = True
        picture = np.full((*cast.shape, 3), (120, 96, 80), np.uint8)
        picture[cast] = 0, 4, 12
        with TemporaryDirectory() as tmp, patch.object(layer_shadow, "rebuild_ground", return_value=None):
            root = Path(tmp)
            Image.fromarray(picture).save(root / "in.png")
            Image.fromarray(cast.astype(np.uint8) * 255).save(root / "cast.png")
            step = {"input": str(root / "in.png"), "proposal": str(root / "cast.png")}
            run.run(step, root / "out", Path, None)
            self.assertEqual(len(run.warnings(step, root / "out")), 1)

    def test_a_black_patch_left_in_a_cast_is_named(self):
        rng = np.random.default_rng(5)
        clean = np.clip(90 + rng.normal(0, 6, (160, 200, 3)), 0, 255).astype(np.uint8)
        cast = np.zeros(clean.shape[:2], bool)
        cast[50:120, 40:160] = True
        self.assertFalse(layer_shadow.still_black(clean, cast))
        clean[80:120, 60:120] = 1
        self.assertTrue(layer_shadow.still_black(clean, cast))

    def test_a_whole_floor_is_no_shadow(self):
        rng = np.random.default_rng(9)
        h, w = 240, 320
        y = np.repeat(np.arange(h)[:, None], w, axis=1)
        behind = np.where(np.sin(np.arange(w) / 9) > .25, 145, 40)      # sunlit and dark trunks behind the floor
        floor = y > 120
        value = np.where(floor, 95 + 4 * rng.normal(size=(h, w)), behind)
        source = rgba(np.repeat(np.clip(value, 0, 255)[..., None], 3, axis=-1).astype(np.uint8))
        self.assertEqual(layer_shadow.model_support(source, [floor.astype(float)]), [])
        cast = np.zeros((h, w), bool)
        cast[150:200, 60:200] = True
        dark = source.copy()
        dark[cast, :3] = (dark[cast, :3] * .6).astype(np.uint8)
        rows = layer_shadow.model_support(dark, [cast.astype(float)])
        self.assertEqual(int(rows[0]["mask"].sum()), int(cast.sum()))

    def test_binary_outline_recovers_penumbra_over_coarse_texture(self):
        rng = np.random.default_rng(17417)
        grain = ndimage.gaussian_filter(rng.normal(size=X.shape), 1)
        grain *= 22 / grain.std()
        shading = ndimage.gaussian_filter(rng.normal(size=X.shape), 10)
        shading *= 8 / shading.std()
        texture = grain + shading + 6 * np.sin(X * .44 + Y * .19) + .08 * X
        opacity = np.rint(ndimage.gaussian_filter(CAST.astype(float), 4.5) * 255) / 255
        plate = np.rint(np.clip(np.array([158., 151., 126.]) + texture[..., None], 18, 242)).astype(np.uint8)
        source = np.rint(plate * (1 - opacity[..., None] * [.33, .36, .41])).astype(np.uint8)
        source[TREE] = plate[TREE] = [72, 117, 66]
        support = (opacity > 0) & ~TREE
        src = rgba(source)
        pred, report = layer_shadow.split(stack(src, "photo"), src, [{"name": "cast", "mask": support}])
        self.assertEqual(len(report), 1)
        np.testing.assert_array_equal(pred.composite(), src)
        error = np.abs(pred.get("background").rgba[..., :3].astype(int) - plate)
        self.assertLess(float(error[support].mean()), 5)
        self.assertEqual(int(error[~support].max()), 0)

    def test_dark_paint_ground_and_form_are_negative(self):
        plate, _, _ = key("cel")
        paint = plate.copy()
        paint[(X > 94) & (X < 125) & (Y > 52) & (Y < 74), :3] = [62, 69, 79]
        dark_ground = plate.copy()
        dark_ground[~TREE, :3] = [39, 35, 28]
        form = plate.copy()
        form[TREE, :3] = np.column_stack([60 + X[TREE], 50 + Y[TREE], 48 + X[TREE] / 2])
        for name, source in (("paint", paint), ("ground", dark_ground), ("form", form)):
            with self.subTest(plant=name):
                self.assertEqual(layer_shadow.detect(source, ELEMENTS), [])
                self.assertEqual(layer_shadow.detect(source), [])

    def test_hinted_cast_and_direction(self):
        for style in ("cel", "photo", "tree_drop"):
            with self.subTest(style=style):
                _, src, alpha = key(style)
                rows = layer_shadow.detect(src, ELEMENTS, direction=[2, 1])
                self.assertEqual([r["caster"] for r in rows], ["tree"])
                detected = rows[0]["mask"] >= .5
                expected = alpha >= .5
                self.assertGreater((detected & expected).sum() / (detected | expected).sum(), .5)
                self.assertEqual(layer_shadow.detect(src, ELEMENTS, direction=[-2, -1]), [])

    def test_unanchored_caster_does_not_claim_side_paint(self):
        plate, _, _ = key("cel")
        upper_paint = ((X - 64) / 13) ** 2 + ((Y - 36) / 9) ** 2 < 1
        upper_paint &= ~TREE
        plate[upper_paint, :3] = np.rint(plate[upper_paint, :3] * [.55, .72, .69])
        mask_only = [{"name": "tree", "role": "figure", "mask": TREE}]
        self.assertEqual(layer_shadow.detect(plate, mask_only), [])
        # An explicit contact can put a true cast on a wall next to the caster.
        wall = [{**mask_only[0], "contact": [59, 36]}]
        self.assertEqual([r["caster"] for r in layer_shadow.detect(plate, wall, direction=[1, 0])], ["tree"])

    def test_picture_only_contract_with_and_without_detection(self):
        with TemporaryDirectory() as work:
            work = Path(work)
            plate, src, alpha = key("cel")
            Image.fromarray(plate).save(work / "clear.png")
            Image.fromarray(src).save(work / "cast.png")
            Image.fromarray((alpha * 255).astype(np.uint8)).save(work / "hint.png")
            resolve = lambda path: work / path
            path = run.run({"input": "clear.png", "engine": "cpu"}, work / "negative", resolve, None)
            self.assertTrue(path.is_file())
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertEqual(report["status"], "no_cast_shadow")
            self.assertEqual(json.loads((path.parent / "supports" / "index.json").read_text())["supports"], [])
            np.testing.assert_array_equal(np.asarray(Image.open(path.parent / "clean.png")), plate)
            path = run.run({"input": "cast.png", "proposal": "hint.png"}, work / "positive", resolve, None)
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertEqual(report["status"], "shadows")
            self.assertEqual(report["recomposite_max"], 0)
            self.assertIsNone(report["shadows"][0]["caster"])
            self.assertTrue((path.parent / report["shadows"][0]["image"]).is_file())
            np.testing.assert_array_equal(np.asarray(Image.open(path.parent / "composite.png")), src)

    def test_surface_shade_near_a_bystander_is_not_a_second_direct_cast(self):
        cast, shade, subject, bystander = np.zeros((4, 256, 256), bool)
        subject[72:190, 140:174] = True
        bystander[52:140, 35:57] = True
        cast[190:238, 140:241] = True
        shade[140:184, :70] = True
        measured = shade.copy()
        measured[162:] = False  # the remaining dark strip is inferred from the measured shade
        picture = np.full((256, 256, 3), 200, np.uint8)
        picture[subject | bystander] = [180, 40, 35]
        picture[cast | shade] = 95

        def segment_batch(batch, **opts):
            folder = Path(batch[0]["out"])
            folder.mkdir(parents=True)
            parts = []
            for name, mask in (("cast_0", cast), ("surface_0", measured | cast), ("thing_0", subject | bystander)):
                Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f"{name}.png")
                parts.append({"name": name, "found": True, "mask": f"{name}.png"})
            return [{"parts": parts}]

        with TemporaryDirectory() as tmp, patch("segment.segment_batch", segment_batch):
            root = Path(tmp)
            Image.fromarray(picture).save(root / "street.png")
            for shadows, extend in (("own", True), ("all", True), ("own", False)):
                if not extend:
                    measured[:] = shade
                dest = root / f"{shadows}-{extend}"
                run.run({"input": "street.png", "shadows": shadows}, dest, root.joinpath, None)
                clean = np.array(Image.open(dest / "clean.png"))[..., :3]
                self.assertGreater(clean[cast].mean(), 160)
                if shadows == "own" and extend:
                    np.testing.assert_array_equal(clean[shade], picture[shade])
                    self.assertGreater(json.loads((dest / "shadows.json").read_text())["left_alone"], 0)
                else:
                    self.assertGreater(clean[shade].mean(), 160)

    def test_sam_batch_imports_aligned_masks(self):
        _, src, alpha = key("cel")

        def segment_batch(batch, **opts):
            self.assertEqual(len(batch), 1)
            self.assertEqual(opts["engine"], "sam3")
            self.assertIn("cast shadow", batch[0]["parts"]["cast_0"]["phrases"])
            folder = Path(batch[0]["out"])
            folder.mkdir(parents=True)
            Image.fromarray((alpha * 255).astype(np.uint8)).save(folder / "support.png")
            return [{"parts": [{"found": False}, {"found": True, "mask": "support.png"}]}]

        with TemporaryDirectory() as work, patch("segment.segment_batch", segment_batch):
            work = Path(work)
            Image.fromarray(src).save(work / "cast.png")
            path = run.run({"input": "cast.png"}, work / "sam", lambda p: work / p, None)
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertEqual(report["engine"], "auto")
            self.assertEqual(report["finder"], "sam3")
            self.assertEqual(report["shadows"][0]["source"], "sam3")

    def test_no_other_finder_takes_the_place_of_the_default(self):
        plate, _, _ = key("cel")
        with TemporaryDirectory() as work, patch.object(layer_shadow, "sam_scene",
                                                                 side_effect=FileNotFoundError):
            work = Path(work)
            Image.fromarray(plate).save(work / "clear.png")
            with patch.object(layer_shadow, "detect", side_effect=AssertionError("another finder ran")):
                with self.assertRaises(FileNotFoundError):
                    run.run({"input": "clear.png"}, work / "report", lambda p: work / p, None)
                with patch.object(layer_shadow, "sam_scene", return_value=[([], [], [])]):      # it ran and found nothing
                    path = run.run({"input": "clear.png"}, work / "none", lambda p: work / p, None)
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertEqual((report["finder"], report["status"]), ("sam3", "no_cast_shadow"))
            self.assertIn("None was found", run.warnings({"input": "clear.png"}, path.parent)[0])

    def test_plan_and_result_say_when_the_ground_is_not_drawn_again(self):
        import repaint
        from capabilities.layershadow import plan

        plate, source, alpha = key("cel")
        with TemporaryDirectory() as work, patch.object(run, "left_out", plan.left_out), \
                patch.object(layer_shadow, "sam_scene", return_value=[([alpha], [], [alpha])]):
            work = Path(work)
            Image.fromarray(source).save(work / "cast.png")
            for here in (True, False):
                with patch.object(repaint, "_installed_unet", return_value=here):
                    step = {"input": "cast.png"}
                    self.assertEqual(plan.draws(step), here)
                    self.assertEqual(len(plan.plan_notes(step)), 0 if here else 1)
                    for chosen in ({"ground": "rebuild"}, {"engine": "cpu"}, {"clean_plate": "p.png"}):
                        self.assertEqual(plan.plan_notes({**step, **chosen}), [])
                    path = run.run(step, work / f"out{here}", lambda p: work / p, None)
                    said = [w for w in run.warnings(step, path.parent) if "sdxl-inpaint" in w]
                    self.assertEqual(len(said), 0 if here else 1)

    def test_prompt_union_is_preserved_without_caster_hints(self):
        _, source, alpha = key("cel")
        first = alpha >= .5
        second = np.roll(first, 5, axis=1)
        rows = layer_shadow.model_support(source, [first, first, second])
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["caster"])
        np.testing.assert_array_equal(rows[0]["mask"], first | second)
        hints = layer_shadow.model_support(source, [first, first, second], ELEMENTS)
        np.testing.assert_array_equal(np.maximum.reduce([r["mask"] for r in hints]), (first | second) & ~TREE)

    def test_caster_split_requires_two_separate_contact_cores(self):
        source = rgba(np.full((*Y.shape, 3), 150, dtype=np.uint8))
        casters = [{"name": name, "role": "element", "contact": [x, 62],
                    "mask": (abs(X - x) <= 5) & (Y >= 37) & (Y <= 62)}
                   for name, x in (("left", 45), ("right", 108))]
        left = ((X - 45) / 13) ** 2 + ((Y - 78) / 17) ** 2 <= 1
        right = ((X - 108) / 13) ** 2 + ((Y - 78) / 17) ** 2 <= 1
        bridge = (X >= 45) & (X <= 108) & (abs(Y - 79) <= 1)
        merged = left | right | bridge
        rows = layer_shadow.model_support(source, [merged], casters, direction=[0, 1])
        self.assertEqual({r["caster"] for r in rows}, {"left", "right"})
        np.testing.assert_array_equal(np.maximum.reduce([r["mask"] for r in rows]),
                                      merged & ~casters[0]["mask"] & ~casters[1]["mask"])
        smooth = (X >= 34) & (X <= 119) & (Y >= 63) & (Y <= 89)
        rows = layer_shadow.model_support(source, [smooth], casters, direction=[0, 1])
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["caster"])

    def test_support_remains_available_when_receiver_recovery_fails(self):
        with TemporaryDirectory() as work:
            work = Path(work)
            flat = rgba(np.full((*Y.shape, 3), 190, dtype=np.uint8))
            Image.fromarray(flat).save(work / "flat.png")
            Image.fromarray(CAST.astype(np.uint8) * 255).save(work / "proposal.png")
            path = run.run({"input": "flat.png", "proposal": "proposal.png"}, work / "report",
                           lambda p: work / p, None)
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertEqual(report["status"], "unresolved_support")
            self.assertEqual(report["unresolved"], 1)
            np.testing.assert_array_equal(np.asarray(Image.open(path.parent / "shadow_support.png")) > 0, CAST)


class VisibilityTest(unittest.TestCase):
    def test_optional_faint_cast_is_excluded_from_both_sides_of_gate(self):
        bright = (X > 20) & (X < 35) & (Y > 20) & (Y < 35)
        faint = (X > 70) & (X < 85) & (Y > 20) & (Y < 35)
        scene = layerset.LayerSet(*SIZE)
        scene.add("background", rgba(np.full((*Y.shape, 3), 150, dtype=np.uint8)), role="background")
        for name, support, strength in (("bright", bright, 100), ("faint", faint, 8)):
            effect = np.zeros((*Y.shape, 4), np.uint8)
            effect[..., 3] = support * strength
            scene.add(name, effect, role="shadow", blend="multiply", source={"caster": name})
        rows, supports = keys(scene, scene.composite())
        required = [row["required"] for row in rows]
        self.assertEqual(required, [True, False])
        score = gate(supports, required, [bright | faint])
        self.assertTrue(score["union"])
        self.assertTrue(score["per_caster"])
        self.assertEqual(score["false_pixels"], 0)
        self.assertEqual(gate([faint], [False], [faint])["status"], "too_faint_to_require")

    def test_union_deduplicates_and_has_explicit_false_area_limit(self):
        mask = (X < 10) & (Y < 10)
        duplicate = gate([mask], [True], [mask, mask])
        self.assertTrue(duplicate["union"])
        self.assertFalse(duplicate["per_caster"])
        spill = gate([mask], [True], [(X < 16) & (Y < 10)])
        self.assertGreater(spill["union_iou"], .5)
        self.assertFalse(spill["union"])
        wrong_owner = gate([mask], [True], [mask], key_owners=["tree"], proposal_owners=["wall"])
        self.assertTrue(wrong_owner["per_caster"])
        self.assertFalse(wrong_owner["ownership"])

class GroundTests(unittest.TestCase):
    def test_uneven_ground_comes_back_without_fans(self):
        """Lit ground whose tone changes along the shadow's edge: no hard edge may appear inside the shadow."""
        h, w = 160, 160
        ground = np.full((h, w, 3), 150.0)
        ground += (20 * np.sin(np.arange(w) / 3))[None, :, None]
        inside = np.zeros((h, w), bool)
        inside[40:120, 40:120] = True
        source = np.dstack([np.rint(np.where(inside[..., None], ground * .6, ground)), np.full((h, w), 255)]).astype(np.uint8)
        known = ~inside
        field = layer_shadow._continued(source[..., :3].astype(np.float32) / 255, known, (2, 6, 16, 48))
        deep = ndimage.binary_erosion(inside, iterations=8)
        step = np.maximum(np.abs(np.diff(field, axis=0, prepend=field[:1])), np.abs(np.diff(field, axis=1, prepend=field[:, :1])))
        self.assertLess(step[deep].max(), 2 / 255)

    def test_a_dark_thing_in_the_shadow_leaves_no_smudge(self):
        """A chair leg as dark as the shadow it stands in is not lit ground."""
        source = np.full((200, 200, 4), 255, np.uint8)
        source[..., :3] = 200
        source[60:140, 40:160, :3] = 110
        source[20:110, 96:104, :3] = 90
        support = np.zeros((200, 200), bool)
        support[60:140, 40:160] = True
        support[20:110, 94:106] = False
        layers = layerset.LayerSet(200, 200)
        layers.add("background", source.copy(), role="background")
        out, _ = layer_shadow.split(layers, source, [{"mask": support.astype(float), "name": "cast"}])
        clean = layer_shadow._without_shadows(out).composite()[..., 0].astype(int)
        self.assertLess(abs(clean[90, 88] - clean[90, 50]), 12)
        self.assertGreater(clean[90, 88], 175)

    def test_an_outline_that_still_shows_is_measured_and_named(self):
        rng = np.random.default_rng(4)
        ground = np.clip(rng.normal((170, 160, 140), 6, (240, 240, 3)), 0, 255).astype(np.uint8)
        cast = np.zeros((240, 240), bool)
        cast[80:160, 60:190] = True
        free = np.ones_like(cast)
        self.assertLess(layer_shadow.edge_left(ground, cast, free), layer_shadow.EDGE)
        patch_left = ground.copy()
        patch_left[cast] = np.clip(patch_left[cast] * .9, 0, 255)
        self.assertGreater(layer_shadow.edge_left(patch_left, cast, free), layer_shadow.EDGE)
        smooth = ground.copy()
        smooth[cast] = 170, 160, 140          # the right colour without the grain of the ground
        self.assertGreater(layer_shadow.edge_left(smooth, cast, free), layer_shadow.EDGE)
        self.assertIsNone(layer_shadow.edge_left(ground, cast, ~free))
        with TemporaryDirectory() as tmp:
            for left, shows, count in ((9.0, True, 1), (3.5, False, 0), (None, False, 0)):
                Path(tmp, "shadows.json").write_text(json.dumps({
                    "mode": "remove", "supports": [{}], "shadows": [{"name": "cast", "edge_left": left, "edge_shows": shows}]}))
                found = run.warnings({}, Path(tmp))
                self.assertEqual(len(found), count)
                self.assertTrue(all("outline of cast" in text for text in found))

    def test_a_thing_standing_in_the_shadow_is_not_taken_for_shadow(self):
        picture = np.full((240, 240, 3), (222, 205, 180), np.uint8)
        picture[120:200, 40:200] = 120, 105, 92
        support = np.zeros((240, 240), bool)
        support[120:200, 40:200] = True
        leg = np.zeros_like(support)
        leg[60:180, 100:124] = True
        picture[leg] = 120, 66, 34
        support &= ~leg
        free = layer_shadow._without_things(picture, support, [])
        self.assertFalse(free[leg & (np.arange(240)[:, None] > 100)].any())      # as far as the shadow can grow
        self.assertTrue(free[support].all())
        # A thing the model named at the shadow is trusted instead of the guess.
        self.assertTrue(layer_shadow._without_things(picture, support, [np.roll(leg, 90, axis=1)])[leg].all())

    def test_redrawn_ground_changes_only_the_shadow(self):
        picture = np.full((240, 240, 4), (200, 180, 150, 255), np.uint8)
        jar, cast = np.zeros((240, 240), bool), np.zeros((240, 240), bool)
        jar[40:125, 90:130] = True
        cast[120:180, 60:200] = True
        cast &= ~jar
        picture[cast, :3] = 100, 90, 75
        picture[jar, :3] = 30, 60, 160
        layers = layerset.LayerSet(240, 240)
        layers.add("background", picture.copy(), role="background")
        given = []

        def redraw(start, area):
            given.append(area)
            return np.full_like(start, (200, 180, 150))
        out, report = layer_shadow.split(layers, picture, [{"mask": cast.astype(float), "name": "cast"}],
                                         things=[jar.astype(float)], redraw=redraw)
        clean = layer_shadow._without_shadows(out).composite()
        self.assertTrue(report[0]["redrawn"])
        self.assertTrue(given[0][cast].all())
        self.assertFalse(given[0][jar].any())
        np.testing.assert_array_equal(clean[~given[0]], picture[~given[0]])
        self.assertLessEqual(np.abs(clean[cast][:, :3].astype(int) - (200, 180, 150)).max(), 3)
        self.assertLessEqual(np.abs(out.composite().astype(int) - picture).max(), 1)

    def test_a_cast_named_like_a_picture_layer_is_redrawn_too(self):
        picture = np.full((240, 240, 4), (200, 180, 150, 255), np.uint8)
        cast = np.zeros((240, 240), bool)
        cast[120:180, 60:200] = True
        picture[cast, :3] = 100, 90, 75
        layers = layerset.LayerSet(240, 240)
        layers.add("background", picture.copy(), role="background")
        out, report = layer_shadow.split(layers, picture, [{"mask": cast.astype(float), "name": "background"}],
                                         redraw=lambda start, area: np.full_like(start, (200, 180, 150)))
        self.assertEqual((report[0]["name"], report[0]["support_name"]), ("background_2", "background"))
        self.assertTrue(report[0]["redrawn"])
        self.assertLessEqual(np.abs(layer_shadow._without_shadows(out).composite()[cast][:, :3].astype(int)
                                    - (200, 180, 150)).max(), 3)

    def test_ground_redraw_draws_the_area_and_falls_back_to_the_rebuilt_ground(self):
        picture = np.full((240, 240, 3), (200, 180, 150), np.uint8)
        cast = np.zeros((240, 240), bool)
        cast[120:180, 60:200] = True
        picture[cast] = 100, 90, 75
        jobs = []

        def paint(job, dest, resolve, render):
            jobs.append(job)
            with Image.open(job["input"]) as image:
                out = np.asarray(image.convert("RGB")).copy()
            with Image.open(job["mask"]) as image:
                out[np.asarray(image) > 0] = 200, 180, 150
            Image.fromarray(out).save(dest / "retouched.png")
            return dest / "retouched.png"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(picture).save(root / "in.png")
            Image.fromarray(cast.astype(np.uint8) * 255).save(root / "cast.png")
            step = {"input": str(root / "in.png"), "proposal": str(root / "cast.png"), "ground": "redraw", "seed": 5}
            with patch("repaint.run_repaint", side_effect=paint):
                run.run(step, root / "drawn", Path, Path)
            report = json.loads((root / "drawn/shadows.json").read_text())
            self.assertEqual((report["ground"], jobs[0]["engine"], jobs[0]["seed"]), ({"way": "redraw"}, "sdxl", 5))
            self.assertTrue(report["shadows"][0]["redrawn"])
            self.assertEqual(run.warnings(step, root / "drawn"), [])
            with patch("repaint.run_repaint", side_effect=RuntimeError("no card")):
                run.run(step, root / "kept", Path, Path)
            report = json.loads((root / "kept/shadows.json").read_text())
            self.assertEqual(report["ground"]["way"], "rebuild")
            self.assertIn("no card", run.warnings(step, root / "kept")[0])
            self.assertTrue((root / "kept/clean.png").exists())

    def test_a_shadow_apart_from_every_object_is_said(self):
        thing, at, away = (np.zeros((200, 200)) for _ in range(3))
        thing[80:120, 80:120] = 1
        at[118:150, 80:120] = 1
        away[:10, 20:80] = 1
        for masks, things, apart in (([away], [thing], True), ([away, at], [thing], False), ([away], [], False), ([], [thing], False)):
            rows = [{"name": f"cast_{i}", "mask": m} for i, m in enumerate(masks)]
            self.assertEqual(layer_shadow.none_touches(rows, things, (200, 200)), apart)
        with TemporaryDirectory() as tmp:
            Path(tmp, "shadows.json").write_text(json.dumps({
                "mode": "remove", "apart": True, "supports": [{}], "shadows": [{"name": "cast", "edge_left": 0}]}))
            self.assertIn("own shadow", run.warnings({}, Path(tmp))[0])

    def test_auto_keeps_what_shows_less(self):
        rng = np.random.default_rng(2)
        picture = np.dstack([np.clip(rng.normal(180, 12, (240, 240, 3)), 0, 255), np.full((240, 240), 255)]).astype(np.uint8)
        ground = picture.copy()
        cast = np.zeros((240, 240), bool)
        cast[120:180, 60:200] = True
        picture[cast, :3] = picture[cast, :3] * .5
        calls = []

        def draw(value):
            def redraw(start, area):
                calls.append(value)
                return ground[..., :3] if value == "good" else np.full_like(start, 197)      # near the ground, but off
            return redraw
        for value, limit, drawn, count in (("good", 0, True, 1), ("bad", 0, False, 1), ("good", 99, False, 0), ("bad", None, True, 1)):
            calls.clear()
            layers = layerset.LayerSet(240, 240)
            layers.add("background", picture.copy(), role="background")
            with patch.object(layer_shadow, "edge_left", side_effect=lambda clean, *_: float(
                    np.abs(clean[cast][:, :3].astype(int) - ground[cast][:, :3]).mean())):
                _, report = layer_shadow.split(layers, picture, [{"mask": cast.astype(float), "name": "cast"}],
                                               redraw=draw(value), redraw_from=limit)
            self.assertEqual((bool(report[0].get("redrawn")), len(calls)), (drawn, count), (value, limit))

    def test_ground_redraw_names_its_card_and_licence(self):
        from capabilities.layershadow import plan
        self.assertEqual(plan.needs({"ground": "redraw", "engine": "cpu"}), {"group": "comfy/sdxl"})
        self.assertEqual(plan.needs({"engine": "cpu"}), {})
        for there in (True, False):
            with patch("repaint._installed_unet", return_value=there):
                self.assertEqual(plan.draws({}), there)
        self.assertEqual(plan.licence({"ground": "redraw", "engine": "cpu"})["ground"]["engine"], "sdxl")
        with self.assertRaisesRegex(ValueError, "clean_plate"):
            plan.validate({"ground": "redraw", "clean_plate": "plate.png"})

    def test_the_plan_counts_the_drawing_whichever_finder_was_chosen(self):
        import job_fit
        import job_timing
        import steer
        from capabilities.layershadow import plan
        from segment import SAM3_VRAM_MIB

        def cost(**step):
            step = {"id": "s", "kind": "layershadow", "input": "a.png", **step}
            row, = job_timing.estimate([step], steer.backend, home=self.enterContext(TemporaryDirectory()))["steps"]
            return job_fit.declarations(step, steer.backend(step))[1], row["seconds"]
        with patch.object(plan, "draws", lambda step: step.get("ground", "auto") != "rebuild"):
            self.assertEqual(cost(engine="cpu", ground="redraw")[0], plan.DRAW_MIB)
            self.assertEqual(cost(engine="cpu", ground="rebuild")[0], 0)
            need, plain = cost(ground="rebuild")
            self.assertEqual((need, plain), (SAM3_VRAM_MIB, [60, 75]))
            need, drawn = cost()
            self.assertEqual((need, drawn[0]), (plan.DRAW_MIB, 60))
            self.assertGreaterEqual(drawn[1], 156 + 70)               # the longest run with one drawing, and a second one

    def test_a_pattern_is_no_trace_of_a_shadow(self):
        tiles = np.kron(np.random.default_rng(3).integers(110, 200, (16, 16, 1)), np.ones((20, 20, 3))).astype(np.uint8)
        cast = np.zeros((320, 320), bool)
        cast[100:220, 90:230] = True
        free = np.ones_like(cast)
        self.assertFalse(layer_shadow.trace(tiles, cast, free)[1])
        plain = np.full_like(tiles, 160)
        plain[cast] = 150
        self.assertTrue(layer_shadow.trace(plain, cast, free)[1])

    def _yard(self):
        """A lit yard: a post with its shadow in two pieces, and a step of the same shade with lines on it."""
        rng = np.random.default_rng(5)
        ground = np.clip(rng.normal((205, 190, 165), 3, (300, 300, 3)), 0, 255)
        post, first, second, step = (np.zeros((300, 300), bool) for _ in range(4))
        post[60:150, 130:160] = True
        first[150:200, 120:200] = True
        second[205:225, 200:260] = True
        step[150:170, 200:230] = True
        ground[first | second | step] *= .5
        ground[150:170:4, 200:230] = 60
        ground[post] = 150, 40, 40
        return ground.astype(np.uint8), post, first, second, step

    def test_unconfirmed_growth_cannot_outweigh_the_cast(self):
        picture = np.full((320, 320, 3), (215, 205, 185), np.uint8)
        patch, stock, post = np.zeros((3, 320, 320), bool)
        post[70:150, 110:140] = True
        patch[150:190, 110:155] = True
        stock[85:190, 155:258] = True
        picture[post] = [165, 35, 40]
        picture[patch | stock] //= 2
        rows = [{"name": "cast", "role": "shadow", "mask": patch.astype(float)}]
        grown, kept, stays = layer_shadow.complete(picture, rows, [post])
        self.assertFalse(grown[0]["mask"][stock].any())
        self.assertTrue(grown[0]["mask"][patch].all())
        self.assertTrue(any(mask[stock].any() for mask in kept))
        self.assertGreater(stays, 0)
        self.assertTrue(grown[0]["growth_limited"])

    def test_detail_removed_from_inside_a_cast_is_reported(self):
        source = np.full((150, 180, 3), 210, np.uint8)
        area = np.zeros(source.shape[:2], bool)
        area[30:110, 40:140] = True
        source[area] = 90
        source[44:98:4, 60:120] = 25
        clean = source.copy()
        clean[area] = 210
        self.assertGreater(layer_shadow.lost_detail(source, clean, area), 0)
        self.assertEqual(layer_shadow.lost_detail(source, source, area), 0)
        with TemporaryDirectory() as tmp:
            Path(tmp, "shadows.json").write_text(json.dumps({
                "mode": "remove", "shadows": [{"name": "cast", "lost_detail": 300}]}))
            self.assertIn("detail", " ".join(run.warnings({}, Path(tmp))))

    def test_the_mask_grows_by_the_share_of_light_the_shadow_takes(self):
        picture, post, first, second, step = self._yard()
        rows = [{"name": "cast_shadow_1", "role": "shadow", "mask": first.astype(np.float32)}]
        grown, kept, stays = layer_shadow.complete(picture, rows, [post.astype(float)])
        mask = grown[0]["mask"] > 0
        self.assertEqual(len(grown), 1)
        self.assertGreater(mask[second].mean(), .8)
        self.assertFalse(mask[post].any())
        self.assertLess(mask[step].mean(), .2)
        self.assertGreater(kept[0][step].mean(), .8)
        self.assertLess(mask[~(first | second | step)].mean(), .01)
        self.assertEqual(stays, 0)
        self.assertTrue(np.array_equal(rows[0]["mask"] > 0, first))       # the caller's row stays as it was

    def test_a_shadow_is_found_at_the_foot_of_a_thing(self):
        picture, post, first, second, step = self._yard()
        grown, _, _ = layer_shadow.complete(picture, [], [post.astype(float)])
        self.assertEqual((len(grown), grown[0]["source"]), (1, "measured"))
        self.assertGreater((grown[0]["mask"] > 0)[first].mean(), .8)
        plain = np.full((300, 300, 3), 180, np.uint8)
        plain[post] = 90
        self.assertEqual(layer_shadow.complete(plain, [], [post.astype(float)])[0], [])

    def test_a_dark_area_that_stays_is_said(self):
        with TemporaryDirectory() as tmp:
            for stays, count in ((.01, 1), (0, 0)):
                Path(tmp, "shadows.json").write_text(json.dumps({
                    "mode": "remove", "stays": stays, "supports": [{}], "shadows": [{"name": "cast"}]}))
                self.assertEqual(len(run.warnings({}, Path(tmp))), count)

    def test_lit_ground_in_the_mask_is_taken_out(self):
        picture, post, first, _, _ = self._yard()
        wide = first.copy()
        wide[165:200, 95:120] = True
        trimmed = layer_shadow.without_lit(picture, wide, [post.astype(float)])
        self.assertGreater(trimmed[first].mean(), .97)
        self.assertLess(trimmed[wide & ~first].mean(), .1)
        light = np.zeros_like(first)
        light[230:270, 30:90] = True
        picture[light] = (picture[light] * .8).astype(np.uint8)       # a second shadow, lighter than the first
        trimmed = layer_shadow.without_lit(picture, first | light, [post.astype(float)])
        self.assertGreater(trimmed[light].mean(), .95)

    def test_the_shadows_own_detail_is_no_brighter_than_the_lit_ground(self):
        rng = np.random.default_rng(4)
        cast = np.zeros((240, 240), bool)
        cast[60:180, 40:220] = True
        grain = rng.exponential(.12, cast.shape)        # dark pits on the lit ground, bright stones in the shadow
        ground = np.where(cast, 60 * np.exp(grain), 180 * np.exp(-grain))[..., None].repeat(3, -1).clip(0, 255)
        plate, _ = layer_shadow.rebuild_ground(ground.astype(np.uint8), cast, np.ones_like(cast))
        middle, bright = np.quantile(plate[90:150, 70:190], (.5, .9))
        self.assertLess(bright - middle, 22)

    def test_the_mask_of_a_thing_gets_its_missing_edge_back(self):
        picture, post, _, _, _ = self._yard()
        short = np.zeros_like(post)
        short[62:147, 133:157] = True
        grown = layer_shadow.snug(picture, short.astype(float))
        self.assertGreater(grown[post].mean(), .98)
        self.assertLess(grown[~post].mean(), .001)

    def test_a_drawing_with_an_object_in_it_is_made_again_and_then_dropped(self):
        picture, post, first, _, _ = self._yard()
        calls = []

        def drawing(things):
            def redraw(start, area):
                calls.append(1)
                out = start.copy()
                out[area] = 205, 190, 165
                if len(calls) <= things:
                    out[165:185, 140:180] = 30, 40, 160
                return out
            return redraw
        for things, count, drawn in ((0, 1, True), (1, 2, True), (2, 2, False)):
            calls.clear()
            layers = layerset.LayerSet(300, 300)
            layers.add("ground", np.dstack([picture, np.full(post.shape, 255, np.uint8)]), role="background")
            row = {"name": "cast", "role": "shadow", "mask": first.astype(np.float32)}
            out, report = layer_shadow.split(layers, picture, [row], mode="remove", things=[post.astype(float)],
                                             redraw=drawing(things))
            self.assertEqual((len(calls), bool(report[0].get("redrawn")), "drew_object" in report[0]),
                             (count, drawn, not drawn))
            self.assertLess(int(out.composite()[170, 160, 2]) - int(out.composite()[170, 160, 0]), 0)

    def test_ground_unlike_the_lit_ground_beside_it_is_said(self):
        rng = np.random.default_rng(6)
        stones = np.kron(rng.normal(0, 1, (75, 75, 3)), np.ones((4, 4, 1)))
        lit = np.clip(150 + 22 * stones, 0, 255)
        cast = np.zeros((300, 300), bool)
        cast[90:210, 60:240] = True
        grey, dark, flat = lit.copy(), lit.copy(), lit.copy()
        grey[cast] = lit[cast].mean(-1, keepdims=True)
        dark[cast] *= .7
        flat[cast] = 150
        for picture, what in ((lit, set()), (grey, {"colour"}), (dark, {"tone"}), (flat, {"grain", "colour"})):
            found = layer_shadow.unlike(picture.astype(np.uint8), cast, np.ones_like(cast))
            self.assertEqual(what - set(found), set(), (what, found))
            self.assertEqual(bool(found), bool(what), found)
        with TemporaryDirectory() as tmp:
            for unlike, words in (({}, None), ({"colour": 3.5}, "the colours within its grain")):
                Path(tmp, "shadows.json").write_text(json.dumps({"mode": "remove", "supports": [{}], "shadows": [
                    {"name": "cast", "unlike": unlike}]}))
                said = run.warnings({}, Path(tmp))
                self.assertEqual(len(said), int(words is not None))
                if words:
                    self.assertIn(words, said[0])

    def test_shade_of_the_room_is_left_alone(self):
        table, main, between, wall, corner = (np.zeros((400, 400), bool) for _ in range(5))
        table[100:140, 100:300] = True
        table[140:250, 100:120] = table[140:300, 200:225] = table[140:250, 280:300] = True
        main[230:330, 225:380] = True                 # touches two legs
        between[225:260, 120:200] = True              # touches the left leg only
        wall[140:160, 0:100] = True                   # touches the table, but no foot
        corner[370:, :60] = True
        rows = [{"name": "a", "mask": (main | wall).astype(np.float32)},
                {"name": "b", "mask": between.astype(np.float32)}, {"name": "c", "mask": corner.astype(np.float32)}]
        kept, alone = layer_shadow.own_shadows(rows, [table.astype(float)])
        self.assertEqual([r["name"] for r in kept], ["a", "b"])
        self.assertTrue(np.array_equal(kept[0]["mask"] > 0, main))
        self.assertAlmostEqual(alone, (wall | corner).mean(), 3)
        self.assertEqual(layer_shadow.own_shadows(rows[2:], [table.astype(float)]), (rows[2:], 0))    # nothing to go by
        self.assertEqual(layer_shadow.own_shadows(rows, []), (rows, 0))

    def test_the_drawn_edge_of_a_thing_stays(self):
        thing = np.zeros((200, 200), bool)
        thing[40:120, 80:120] = True
        share = np.clip(thing.astype(float), 0, 1)
        share[40:120, 120] = .5                         # the drawn edge: half thing, half shadow
        own, shade, lit = (np.array(c, float) for c in ((150, 60, 40), (50, 55, 80), (200, 200, 190)))
        source = share[..., None] * own + (1 - share[..., None]) * shade
        area = ~thing & (np.indices(thing.shape)[0] > 50)
        plate = source.copy()
        plate[area] = lit
        plate[40:120, 120] = source[40:120, 120]
        new, whole = layer_shadow.seam(np.rint(source).astype(np.uint8), np.rint(plate).astype(np.uint8), area, [thing])
        wanted = share[..., None] * own + (1 - share[..., None]) * lit
        self.assertLess(np.abs(new[70:110, 80:124] - wanted[70:110, 80:124]).max(), 6)
        self.assertTrue((whole | ~area).all())

    def test_seam_band_scales_with_canvas_longer_side(self):
        h, w = 80, 2048
        thing = np.zeros((h, w), bool)
        thing[:, 25:60] = True
        old = np.full((h, w, 3), (50, 55, 80), np.uint8)
        old[thing] = (150, 60, 40)
        old[:, 60:64] = (74, 56, 70)
        guide = ~thing
        plate = old.copy()
        plate[:, 64:] = (200, 200, 190)
        cleaned, _ = layer_shadow.seam(old, plate, guide, [thing])
        self.assertGreater(int(cleaned[40, 63, 0]), int(old[40, 63, 0]) + 20)

    def test_failed_redraw_records_the_cast_name_and_fallback(self):
        picture = np.full((120, 120, 4), (200, 180, 150, 255), np.uint8)
        cast = np.zeros(picture.shape[:2], bool)
        cast[40:80, 30:95] = True
        picture[cast, :3] //= 2
        stack = layerset.LayerSet(120, 120)
        stack.add("floor", picture.copy(), role="background")
        _, report = layer_shadow.split(stack, picture, [{"name": "awning_cast", "mask": cast}],
                                       redraw=lambda image, area: None)
        self.assertEqual(report[0]["name"], "awning_cast")
        self.assertIn("redraw_returned_no_image", report[0]["fallbacks"])

    def test_new_ground_takes_the_hues_of_the_lit_ground(self):
        rng = np.random.default_rng(8)
        stones = np.kron(rng.normal(0, 1, (60, 60)), np.ones((4, 4)))
        warm = np.stack([.16 * stones, .08 * stones, -.05 * stones], -1)     # bright stones warm, dark ones cold
        cast = np.zeros((240, 240), bool)
        cast[70:170, 60:200] = True
        faint = np.repeat(.12 * stones[..., None], 3, -1)
        ground = np.where(cast[..., None], 45 * np.exp(faint), 140 * np.exp(warm)).clip(0, 255)
        plate, _ = layer_shadow.rebuild_ground(ground.astype(np.uint8), cast, np.ones_like(cast))
        inner = np.s_[95:145, 85:175]
        hue = plate[inner][..., 0].astype(float) / np.maximum(plate[inner][..., 2], 1)
        self.assertGreater(np.corrcoef(hue.ravel(), stones[inner].ravel())[0, 1], .6)
        lit = ground[:60, :, 0] / ground[:60, :, 2]
        self.assertGreater(hue.std(), .35 * lit.std())

    def test_a_line_along_the_old_outline_shows(self):
        rng = np.random.default_rng(3)
        ground = np.clip(rng.normal(170, 5, (400, 400, 1)), 0, 255).repeat(3, -1)
        cast = np.zeros((400, 400), bool)
        cast[120:280, 100:300] = True
        every = np.ones_like(cast)
        self.assertFalse(layer_shadow.trace(ground.astype(np.uint8), cast, every)[1])
        lined = ground.copy()
        lined[cast & ~layer_shadow.ndimage.binary_erosion(cast, iterations=2)] = 90
        size, shows = layer_shadow.trace(lined.astype(np.uint8), cast, every)
        self.assertTrue(shows)
        self.assertGreater(size, 5)
        tiles = ground.copy()                                   # joints everywhere are no trace
        tiles[::20] = tiles[:, ::20] = 90
        self.assertFalse(layer_shadow.trace(tiles.astype(np.uint8), cast, every)[1])

    def test_the_whole_ground_is_no_cast_shadow(self):
        support = np.ones((120, 160), bool)
        support[30:90, 40:120] = False
        self.assertTrue(layer_shadow.is_ground(support))
        self.assertFalse(layer_shadow.is_ground(CAST))
        source = np.dstack([np.where(support[..., None], 70, 180).repeat(3, -1), np.full(support.shape, 255)]).astype(np.uint8)
        self.assertEqual(layer_shadow.model_support(source, [support.astype(float)]), [])

    def test_a_picture_without_shadow_says_so(self):
        with TemporaryDirectory() as tmp:
            for supports, words in (([], "None was found"), ([{}], "too faint")):
                Path(tmp, "shadows.json").write_text(json.dumps({"mode": "layer", "shadows": [], "supports": supports}))
                self.assertIn(words, run.warnings({}, Path(tmp))[0])


if __name__ == "__main__":
    unittest.main()
