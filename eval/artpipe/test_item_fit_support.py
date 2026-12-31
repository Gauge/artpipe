"""CPU tests for preserving declared generated support through step 2 fitting and export.

Exercises actual step 2 outputs (`object_VIEW.png`, `_large/VIEW.png`, `occlusion/VIEW/*`,
`mask_VIEW.png`, `unknown_VIEW.png`) at native size using real `occlusion_split`,
`occlusion_fill`, `item_occlusion`, `item_register` and `item_draw`.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_detail  # noqa: E402
import item_draw  # noqa: E402
import item_stage_folder  # noqa: E402
import item_register  # noqa: E402


def _save_rgba(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(path)


def _save_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def _read_rgba(path):
    return np.asarray(Image.open(path).convert("RGBA"))


def _read_mask(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def _gradient(shape, base_rgb, slope_x=0.10, slope_y=0.05):
    h, w = shape
    y, x = np.indices(shape, dtype=np.float32)
    rgb = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = base_rgb[c] + slope_x * (x - w / 2.0) + slope_y * (y - h / 2.0)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

setUpModule = item_stage_folder.away


class FitSupportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.edit = self.enterContext(patch.object(item_draw, "edit", side_effect=ValueError("offline")))

    def stage(self, name, *, shape=(160, 180), strip, front, backing=None, opening=None,
              partial=None, partial_alpha=172, low_partial=None, low_alpha=78,
              skin=None, strip_rgb=None, cord_rgb=(196, 70, 48), kind="cloth", form="object",
              extra_views=None, donor_take=None, prior_state=None):
        work = self.root / name / "work"
        h, w = shape
        if strip_rgb is None:
            strip_rgb = _gradient(shape, (78, 108, 86), 0.12, 0.06)
        cord_arr = _gradient(shape, cord_rgb, 0.04, -0.04) if isinstance(cord_rgb, tuple) else cord_rgb

        body = strip.copy()
        if opening is not None:
            body &= ~opening
        back = np.zeros(shape, bool) if backing is None else backing.copy()
        if opening is not None:
            back &= ~opening
        visible = body & ~front
        behind_vis = back & ~body & ~front

        sheet = np.zeros((h, w, 4), np.uint8)
        sheet[back, :3] = cord_arr[back]
        sheet[back, 3] = 255
        sheet[body, :3] = strip_rgb[body]
        sheet[body, 3] = 255
        pm = np.zeros(shape, bool)
        if partial is not None:
            pm = partial & visible & ~back
            sheet[pm, 3] = partial_alpha
        lpm = np.zeros(shape, bool)
        if low_partial is not None:
            lpm = low_partial & visible & ~back & ~pm
            sheet[lpm, 3] = low_alpha
        sheet[front, :3] = cord_arr[front]
        sheet[front, 3] = 255

        _save_rgba(work / "1-sheet/view_000.png", sheet)
        labels = work / "2-layers/_work/00-dressed/labels/000"
        _save_mask(labels / "garment.png", visible)
        if front.any() or behind_vis.any():
            _save_mask(labels / "cord.png", front | behind_vis)
        _save_mask(labels / "figure.png", sheet[..., 3] > 0)
        if skin is not None and skin.any():
            _save_mask(labels / "hand.png", skin)

        views_mode = "flat"
        if extra_views:
            views_mode = "two" if set(extra_views) == {"180"} else "four"
            for angle, vdata in extra_views.items():
                _save_rgba(work / f"1-sheet/view_{angle}.png", vdata["sheet"])
                ldir = work / f"2-layers/_work/00-dressed/labels/{angle}"
                _save_mask(ldir / "garment.png", vdata["label"])
                _save_mask(ldir / "figure.png", vdata["sheet"][..., 3] > 0)
                if vdata.get("crossing") is not None:
                    _save_mask(ldir / "cord.png", vdata["crossing"])

        layers = [dict(id="garment", name="garment", kind=kind, form=form, views=views_mode,
                       material="cotton" if kind == "cloth" else "wood", colour="#566c4e",
                       seed=17, under=["base"])]
        if prior_state is not None:
            layers.insert(0, dict(id="outer", name="outer", kind="cloth", form="object",
                                  views=views_mode, material="wool", colour="#334455",
                                  seed=11, under=["garment"]))
            pdir = work / "2-layers/outer"
            _save_rgba(pdir / "without_000.png", prior_state["image"])
            _save_mask(pdir / "labels/000/garment.png", prior_state["label"])
            _save_mask(pdir / "labels/000/figure.png", prior_state["image"][..., 3] > 0)
        if front.any() or behind_vis.any():
            layers.append(dict(id="cord", name="cord", kind="cloth", form="object",
                               views=views_mode, material="linen", colour="#c44630",
                               seed=19, under=["base"]))
        item_draw.write(work / "character.json", dict(layers=layers, seed=17))
        if donor_take is not None:
            _save_rgba(work / "2-layers/garment/_takes/000/donor.png", donor_take)
        return dict(work=work, layer=work / "2-layers/garment", sheet=sheet, body=body,
                    visible=visible, front=front, back=back, behind_vis=behind_vis,
                    opening=opening if opening is not None else np.zeros(shape, bool),
                    partial=pm, low_partial=lpm, strip_rgb=strip_rgb, cord_rgb=cord_arr)

    def check_delivered_support(self, case, answer, *, expect_two_reveals=False, max_rgb_diff=2):
        self.assertTrue(answer["ok"], answer)
        occ = answer["occlusion"]["000"]
        view = answer["view_evidence"]["000"]
        layer = case["layer"]
        # Without a backing there is no three-rank order. The same patch then
        # serves the ordinary drawing privately and nothing public claims it.
        public = bool(case["behind_vis"].any())
        self.assertEqual(occ["status"], "complete" if public else "uncertain")
        if public:
            applied, fit_status = occ["applied"], occ.get("fit_status")
            stack_dir = (layer / occ["record"]).parent
        else:
            applied, fit_status = view["ordinary_applied"], view.get("ordinary_fit_status")
            stack_dir = layer / view["ordinary_completion"]
            self.assertNotIn("applied", occ)
            self.assertNotIn("fit_status", occ)
            self.assertEqual(occ["generated_pixels"], 0)
            self.assertNotIn("bottom_to_top", json.loads((layer / occ["record"]).read_text()))
            self.assertFalse(any(f.startswith("occlusion/") and f.endswith(".png") for f in answer["files"]))
        self.assertTrue(applied)
        if answer["view_evidence"]["000"].get("placement_audit"):
            audit = answer["view_evidence"]["000"]["placement_audit"]
            self.assertEqual(audit["status"], "pass", audit)
            self.assertEqual(audit["generated_support"]["status"], "pass")
            self.assertEqual(audit["generated_support"]["dropped_pixels"], 0)
            self.assertEqual(audit["generated_support"]["non_opaque_pixels"], 0)
            self.assertEqual(fit_status, "verified")

        gen = _read_mask(stack_dir / "generated.png")
        local_obj = _read_rgba(stack_dir / "object.png")
        if public:
            back_gen = _read_mask(stack_dir / "behind-generated.png")
            local_behind = _read_rgba(stack_dir / "behind.png")
            local_front = _read_rgba(stack_dir / "front.png")
        else:
            back_gen = np.zeros_like(gen)
            local_behind = np.zeros_like(local_obj)
            local_front = np.where(case["front"][..., None], case["sheet"], 0).astype(np.uint8)
        placed = _read_rgba(layer / "object_000.png")

        self.assertTrue(gen.any())
        self.assertEqual(placed.shape, case["sheet"].shape)
        self.assertTrue((placed[gen, 3] == 255).all())
        rgb_diff = np.abs(placed[gen, :3].astype(int) - local_obj[gen, :3].astype(int))
        self.assertLessEqual(int(rgb_diff.max()), max_rgb_diff)

        # Reveal 1 (backing alone), Reveal 2 (backing + placed object), full reassembly
        if expect_two_reveals:
            self.assertEqual(occ.get("backing"), "complete")
            self.assertTrue(back_gen.any())
            self.assertTrue((local_behind[back_gen, 3] == 255).all())
        reveal2 = np.asarray(Image.alpha_composite(Image.fromarray(local_behind), Image.fromarray(placed)))
        self.assertTrue((reveal2[gen, 3] == 255).all())
        reassembled = np.asarray(Image.alpha_composite(Image.fromarray(reveal2), Image.fromarray(local_front)))
        np.testing.assert_array_equal(reassembled[case["front"]], case["sheet"][case["front"]])
        vis_diff = np.abs(reassembled[case["visible"]].astype(int) - case["sheet"][case["visible"]].astype(int))
        self.assertLessEqual(int(vis_diff.max()), max_rgb_diff)
        # Ensure study view was also delivered and non-empty
        self.assertTrue((layer / "_large/000.png").is_file())
        return placed, gen, local_obj, local_behind, local_front

    def test_tight_horizontal_crossing_with_two_reveals_keeps_all_support(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 16) & (y < 144) & (x >= 72) & (x < 108)
        front = (y >= 88) & (y < 100) & (x >= 32) & (x < 148)
        backing = (y >= 42) & (y < 54) & (x >= 32) & (x < 148)
        case = self.stage("tight_2reveal", shape=(h, w), strip=strip, front=front, backing=backing)
        answer = item_draw.draw(case["work"], "garment")
        placed, gen, local_obj, local_behind, local_front = self.check_delivered_support(
            case, answer, expect_two_reveals=True, max_rgb_diff=1)
        self.assertEqual(int(gen.sum()), 12 * 36)
        # Verify bad patch substitution still reassembles the front identically while failing truth
        wrong = placed.copy()
        wrong[gen] = case["sheet"][gen]
        comp = Image.alpha_composite(
            Image.alpha_composite(Image.fromarray(local_behind), Image.fromarray(wrong)),
            Image.fromarray(local_front),
        )
        np.testing.assert_array_equal(np.asarray(comp)[case["front"]], case["sheet"][case["front"]])
        self.assertGreater(int(np.abs(wrong[gen, :3].astype(int) - local_obj[gen, :3].astype(int)).max()), 40)

    def test_wide_oblique_crossing_thin_cord_and_clipped_edges(self):
        # Wide oblique crossing with two reveals (backing height/width within 5:1 split ratio)
        h, w = 204, 220
        y, x = np.indices((h, w))
        strip = (y >= 58) & (y < 146) & (x >= 26) & (x < 194)
        front = (np.abs((x - 132) - 0.55 * (y - 102)) <= 7) & (y >= 28) & (y < 176)
        backing = (x >= 52) & (x < 76) & (y >= 8) & (y < 196) & ~front
        wide = self.stage("wide_oblique", shape=(h, w), strip=strip, front=front, backing=backing)
        self.check_delivered_support(wide, item_draw.draw(wide["work"], "garment"), expect_two_reveals=True)

        # Angled strip + thin cord
        h, w = 180, 200
        y, x = np.indices((h, w))
        diag = (np.abs((y - 90) - 0.8 * (x - 100)) <= 18) & (x >= 28) & (x < 172) & (y >= 20) & (y < 160)
        thin = (np.abs((y - 90) + 0.8 * (x - 100)) <= 4) & (x >= 45) & (x < 155)
        angled = self.stage("thin_cord", shape=(h, w), strip=diag, front=thin)
        self.check_delivered_support(angled, item_draw.draw(angled["work"], "garment"))

        # Clipped double crossing near top and middle edges
        h, w = 170, 190
        y, x = np.indices((h, w))
        panel = (y >= 25) & (y < 145) & (x >= 45) & (x < 145)
        dbl = ((y >= 34) & (y < 44) & (x >= 20) & (x < 170)) | ((y >= 92) & (y < 104) & (x >= 20) & (x < 170))
        clipped = self.stage("clipped_double", shape=(h, w), strip=panel, front=dbl)
        self.check_delivered_support(clipped, item_draw.draw(clipped["work"], "garment"))

    def test_partial_alpha_and_legitimate_opening_preserved(self):
        h, w = 180, 200
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 160) & (x >= 35) & (x < 165)
        opening = (y >= 40) & (y < 66) & (x >= 80) & (x < 120)
        front = (y >= 98) & (y < 110) & (x >= 18) & (x < 182)
        case = self.stage("partial_open", shape=(h, w), strip=strip, front=front,
                          opening=opening, partial=(x == 35), partial_alpha=172,
                          low_partial=(x == 164), low_alpha=78)
        answer = item_draw.draw(case["work"], "garment")
        placed, _, _, _, _ = self.check_delivered_support(case, answer)
        np.testing.assert_array_equal(placed[case["partial"], 3], 172)
        np.testing.assert_array_equal(placed[case["low_partial"], 3], 78)
        self.assertEqual(int((placed[opening, 3] > 0).sum()), 0)

    def test_multiview_tone_balance_keeps_support_continuous(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 18) & (y < 142) & (x >= 55) & (x < 125)
        front = (y >= 92) & (y < 104) & (x >= 25) & (x < 155)
        backing = (y >= 38) & (y < 54) & (x >= 14) & (x < 166)
        back_sheet = np.zeros((h, w, 4), np.uint8)
        back_sheet[strip, :3] = _gradient((h, w), (92, 122, 100), 0.10, 0.04)[strip]
        back_sheet[strip, 3] = 255
        case = self.stage("multiview", shape=(h, w), strip=strip, front=front, backing=backing,
                          extra_views={"180": {"sheet": back_sheet, "label": strip}})
        answer = item_draw.draw(case["work"], "garment")
        # Both visible and generated shift together under balance_material (zero seam)
        placed, gen, local_obj, _, _ = self.check_delivered_support(
            case, answer, expect_two_reveals=True, max_rgb_diff=16)
        above = placed[90, 70:110, :3].astype(float).mean(axis=0)
        inside = placed[94, 70:110, :3].astype(float).mean(axis=0)
        self.assertLess(float(np.linalg.norm(inside - above)), 3.0)
        # The shared tone step is recorded, not mistaken for wrong paint.
        colour = answer["view_evidence"]["000"]["placement_audit"]["generated_support"]["colour"]
        self.assertEqual(colour["status"], "pass", colour)
        self.assertGreater(max(colour["tone_shift_lab"]), 1.0)

    def test_colour_audit_rejects_opaque_patches_of_the_wrong_colour(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 55) & (x < 125)
        gap = strip & (y >= 72) & (y < 86)
        cut = item_detail.layer_image(_gradient((h, w), (78, 108, 86)), strip)
        target, unknown = strip & ~gap, gap.copy()

        def check(image, expected=cut):
            return item_register.audit(image, target, unknown, None, support=gap, reference=(cut, expected))

        clean = check(cut.copy())
        self.assertEqual(clean["generated_support"]["status"], "pass", clean)
        self.assertEqual(clean["generated_support"]["colour"]["generated_max_change"], 0)
        limit = item_register.COLOUR_LIMIT
        magenta = cut.copy()
        magenta[gap, :3] = (255, 0, 255)
        shifted = cut.copy()
        shifted[gap, 0] += 28
        single = cut.copy()
        single[79, 90, 1] += limit + 1
        for image, count in ((magenta, int(gap.sum())), (shifted, int(gap.sum())), (single, 1)):
            result = check(image)
            self.assertEqual(result["status"], "fail")
            self.assertEqual(result["generated_support"]["dropped_pixels"], 0)
            self.assertEqual(result["generated_support"]["colour"]["generated_recoloured_pixels"], count)
            self.assertIn("changed the colour", result["generated_support"]["reason"])
        allowed = cut.copy()
        allowed[gap, 1] += limit
        self.assertEqual(check(allowed)["generated_support"]["status"], "pass")
        # Observed cloth is held to the same limit.
        observed = cut.copy()
        observed[40, 90, 2] += limit + 1
        result = check(observed)["generated_support"]
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["colour"]["observed_recoloured_pixels"], 1)
        # The rim may only carry the paint its own step gives it, and it is counted.
        rim = cut.copy()
        rim[20, 90, 0] += 6
        self.assertEqual(check(rim)["generated_support"]["status"], "fail")
        result = check(rim, expected=rim)["generated_support"]
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["colour"]["rim_repainted_pixels"], 1)
        self.assertEqual(result["colour"]["rim_max_change"], 6)

    def test_recoloured_patch_is_found_mended_and_cleared_by_the_same_check(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 55) & (x < 125)
        front = (y >= 72) & (y < 86) & (x >= 25) & (x < 155)
        backing = (y >= 34) & (y < 46) & (x >= 14) & (x < 166)
        fit = item_register.fit

        def recolour(image, target, unknown, *, support=None, preserve=None):
            result = fit(image, target, unknown, support=support, preserve=preserve)
            if support is not None:
                result[support, :3] = (255, 0, 255)
            return result

        for name, back in (("private", None), ("public", backing)):
            case = self.stage("recolour_" + name, shape=(h, w), strip=strip, front=front, backing=back)
            with patch.object(item_register, "fit", side_effect=recolour):
                answer = item_draw.draw(case["work"], "garment")
            view = json.loads((case["layer"] / "_work/isolation.json").read_text())["000"]
            audit = view["placement_audit"]
            self.assertIn("changed the colour", " ".join(audit["first_faults"]))
            self.assertEqual(audit["generated_support"]["colour"]["status"], "pass", audit)
            self.assertEqual([(t["kept"], t["left"]) for t in audit["repairs"]], [(True, [])])
            self.assertNotIn("faults", answer)
            placed = _read_rgba(case["layer"] / "object_000.png")
            self.assertFalse((placed[..., :3] == (255, 0, 255)).all(2).any())
            # When no mend helps, the drawing is delivered with its fault and never as applied.
            stuck = self.stage("stuck_" + name, shape=(h, w), strip=strip, front=front, backing=back)
            with patch.object(item_register, "fit", side_effect=recolour), \
                    patch.object(item_draw, "cloth_moves", return_value=[("did nothing", None, lambda image: image)]*5):
                answer = item_draw.draw(stuck["work"], "garment")
            view = json.loads((stuck["layer"] / "_work/isolation.json").read_text())["000"]
            self.assertTrue(answer["ok"])
            self.assertEqual(len(view["placement_audit"]["repairs"]), 3)
            self.assertEqual(view["placement_audit"]["generated_support"]["colour"]["status"], "fail")
            self.assertIn("changed the colour", answer["faults"]["000"][0])
            self.assertTrue((stuck["layer"] / "_large/000.png").exists())
            occ = view["occlusion"]
            applied, status, reason = ((view["ordinary_applied"], view["ordinary_fit_status"], view["ordinary_fit_reason"])
                                       if back is None else (occ["applied"], occ["fit_status"], occ["fit_reason"]))
            self.assertFalse(applied)
            self.assertEqual(status, "uncertain")
            self.assertIn("changed the colour", reason)

    def shaded_case(self, name):
        """Cloth with a broad shadow that the light step has to lift."""
        h, w = 170, 190
        y, x = np.indices((h, w))
        strip = (y >= 18) & (y < 150) & (x >= 50) & (x < 140)
        front = (y >= 88) & (y < 100) & (x >= 22) & (x < 170)
        backing = (y >= 42) & (y < 54) & (x >= 22) & (x < 170)
        cloth = _gradient((h, w), (120, 150, 128)).astype(float)
        cloth -= 60 * np.exp(-((x - 70) / 16.) ** 2)[..., None]
        return self.stage(name, shape=(h, w), strip=strip, front=front, backing=backing,
                          strip_rgb=np.rint(cloth.clip(0, 255)).astype(np.uint8))

    def test_lifted_shadow_is_not_a_wrong_colour(self):
        case = self.shaded_case("shaded")
        answer = item_draw.draw(case["work"], "garment")
        audit = answer["view_evidence"]["000"]["placement_audit"]
        self.assertEqual(audit["status"], "pass", audit)
        self.assertEqual(audit["generated_support"]["colour"]["generated_max_change"], 0)
        self.assertTrue(answer["occlusion"]["000"]["applied"])
        # The light step really changed this cloth, or the case proves nothing.
        placed = _read_rgba(case["layer"] / "object_000.png")
        self.assertGreater(int((placed[40, 64:76, :3].astype(int) - case["sheet"][40, 64:76, :3]).max()), 8)

    def test_wrong_paint_in_a_shadow_is_still_caught(self):
        gap = np.s_[90:98, 60:80]
        def paint(name):
            def change(image):
                if name == "magenta":
                    image[gap][..., :3] = (255, 0, 255)
                elif name == "black":
                    image[gap][..., :3] = 0
                elif name == "shift":
                    image[gap][..., 0] += 28
                else:
                    image[94, 70, 1] += 3
            return change
        fit, shade = item_register.fit, item_draw.level_shade
        for name in ("magenta", "black", "shift", "single"):
            for before in (True, False) if name != "single" else (False,):
                with self.subTest(paint=name, before_light=before):
                    case = self.shaded_case(f"{name}{before}")
                    calls = []
                    def spoiled_shade(image, panel):
                        calls.append(1)
                        if before and len(calls) == 2:      # the drawing itself, after its reference
                            image = image.copy()
                            paint(name)(image)
                        return shade(image, panel)
                    def spoiled_fit(*args, **kwargs):
                        result = fit(*args, **kwargs)
                        if not before:
                            paint(name)(result)
                        return result
                    with patch.object(item_draw, "level_shade", side_effect=spoiled_shade), \
                            patch.object(item_register, "fit", side_effect=spoiled_fit):
                        item_draw.draw(case["work"], "garment")
                    audit = json.loads((case["layer"] / "_work/isolation.json").read_text())["000"]["placement_audit"]
                    self.assertIn("changed the colour", " ".join(audit["first_faults"]))
                    self.assertTrue(audit["repairs"][0]["kept"])
                    self.assertEqual(audit["generated_support"]["colour"]["status"], "pass")
                    clean = self.shaded_case(f"{name}{before}clean")
                    item_draw.draw(clean["work"], "garment")
                    np.testing.assert_allclose(_read_rgba(case["layer"] / "object_000.png").astype(int),
                                               _read_rgba(clean["layer"] / "object_000.png"), atol=1)

    def test_trimmed_edge_repaint_is_counted_and_not_refused(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 55) & (x < 125)
        front = (y >= 72) & (y < 86) & (x >= 25) & (x < 155)
        rgb = _gradient((h, w), (78, 108, 86))
        rgb[(x < 56) | (x >= 124)] = (205, 200, 190)
        case = self.stage("trimmed_edge", shape=(h, w), strip=strip, front=front, strip_rgb=rgb)
        answer = item_draw.draw(case["work"], "garment")
        view = answer["view_evidence"]["000"]
        support = view["placement_audit"]["generated_support"]
        self.assertTrue(view["ordinary_applied"], support)
        self.assertEqual(support["colour"]["status"], "pass", support)
        self.assertGreater(support["colour"]["rim_repainted_pixels"], 0)

    def test_registered_cut_with_a_wider_outline_keeps_its_trim_paint(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 55) & (x < 125)
        gap = strip & (y >= 72) & (y < 86)
        rgb = _gradient((h, w), (78, 108, 86))
        rgb[(x // 6) % 2 == 0] = (190, 150, 60)
        cut = item_detail.layer_image(rgb, strip)
        target = strip & ~gap
        target[100:104, 125] = True
        fitted = item_register.fit(cut, target, gap, support=gap, preserve=cut)
        np.testing.assert_array_equal(fitted[strip, :3], cut[strip, :3])
        self.assertTrue((fitted[gap, 3] == 255).all())

    def test_donor_contamination_control_and_replacement_uncertainty(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 60) & (x < 120)
        front = (y >= 72) & (y < 86) & (x >= 25) & (x < 155)
        donor = np.zeros((h, w, 4), np.uint8)
        donor[strip & ~front, :3] = (190, 35, 190)
        donor[strip & ~front, 3] = 255
        case = self.stage("donor_ctrl", shape=(h, w), strip=strip, front=front, donor_take=donor)
        answer = item_draw.draw(case["work"], "garment")
        placed, _, _, _, _ = self.check_delivered_support(case, answer, max_rgb_diff=1)
        audit = answer["view_evidence"]["000"]["placement_audit"]
        self.assertEqual(audit["selection"]["source"], "current drawing")
        # Verify zero magenta donor contamination
        self.assertLess(float(placed[strip & ~front, 0].mean()), 110.0)

    def whole_under(self, placed, hand, cloth):
        """The refused patch is not used, and the cloth still runs on under the hand, in its own paint."""
        self.assertTrue((placed[hand & cloth, 3] >= 128).all())
        seen = placed[cloth & ~hand & (placed[..., 3] == 255), :3].astype(int)
        far = np.abs(placed[hand & cloth, :3].astype(int)-np.median(seen, axis=0)).max(axis=1)
        self.assertLess(np.median(far), np.percentile(np.abs(seen-np.median(seen, axis=0)).max(axis=1), 95)+8)

    def test_skin_overlap_reports_explicit_uncertainty_without_shrinking_mask(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 55) & (x < 125)
        front = (y >= 72) & (y < 86) & (x >= 25) & (x < 155)
        skin = (y >= 74) & (y < 84) & (x >= 80) & (x < 100)
        # A single crossing over marked skin refuses its private patch.
        case = self.stage("skin_marked", shape=(h, w), strip=strip, front=front, skin=skin)
        answer = item_draw.draw(case["work"], "garment")
        self.assertEqual(answer["occlusion"]["000"]["status"], "uncertain")
        self.assertEqual(answer["occlusion"]["000"]["generated_pixels"], 0)
        view = answer["view_evidence"]["000"]
        self.assertFalse(view["ordinary_applied"])
        self.assertEqual(view["ordinary_fit_status"], "uncertain")
        self.assertEqual(view["placement_audit"]["generated_support"]["skin_conflict_pixels"], 200)
        self.assertEqual(int(_read_mask(case["layer"] / view["ordinary_completion"] / "generated.png").sum()), 14 * 70)
        self.assertTrue(any("could not honor declared generated support" in n for n in answer["open"]))
        placed = _read_rgba(case["layer"] / "object_000.png")
        self.whole_under(placed, skin, strip)

        # Skin that only the fitting step sees still refuses the whole patch.
        backing = (y >= 34) & (y < 46) & (x >= 14) & (x < 166)
        case = self.stage("skin_conflict", shape=(h, w), strip=strip, front=front, backing=backing)
        with patch.object(item_draw.item_wrap_marks, "dressed_skin", return_value=skin):
            answer = item_draw.draw(case["work"], "garment")
        occ = answer["occlusion"]["000"]
        self.assertEqual(occ["status"], "complete")
        self.assertFalse(occ["applied"])
        self.assertEqual(occ["fit_status"], "uncertain")
        audit = answer["view_evidence"]["000"]["placement_audit"]
        self.assertEqual(audit["status"], "uncertain")
        self.assertEqual(audit["generated_support"]["status"], "uncertain")
        self.assertEqual(audit["generated_support"]["skin_conflict_pixels"], 200)
        # Declared mask on disk must NOT be shrunk to hide the conflict
        gen = _read_mask((case["layer"] / occ["record"]).with_name("generated.png"))
        self.assertEqual(int(gen.sum()), 14 * 70)
        placed = _read_rgba(case["layer"] / "object_000.png")
        self.whole_under(placed, skin, strip)
        self.assertTrue(any("could not honor declared generated support" in n for n in answer["open"]))

    def test_scale_change_fit_and_scale_limit_refusal(self):
        # Within SCALE_LIMIT (+7% scale & 3px shift)
        h, w = 170, 180
        y, x = np.indices((h, w))
        strip = (y >= 24) & (y < 136) & (x >= 50) & (x < 126)
        gap = (y >= 72) & (y < 86) & (x >= 50) & (x < 126)
        rgb = _gradient((h, w), (74, 102, 84), 0.08, 0.04)
        # Slightly smaller source drawing shifted by 3px
        src_mask = (y >= 27) & (y < 132) & (x >= 53) & (x < 124)
        drawing = item_detail.layer_image(rgb, src_mask)
        target = strip & ~gap
        unknown = gap.copy()
        fitted = item_register.fit(drawing, target, unknown, support=gap)
        self.assertTrue((fitted[gap, 3] == 255).all())
        audit = item_register.audit(fitted, target, unknown, None, support=gap)
        self.assertEqual(audit["edge"]["status"], "pass", audit)
        self.assertEqual(audit["generated_support"]["status"], "pass", audit)

        # Corrupting even 1 declared generated pixel must fail audit
        corrupted = fitted.copy()
        gy, gx = np.nonzero(gap)
        corrupted[gy[0], gx[0], 3] = 0
        bad_drop = item_register.audit(corrupted, target, unknown, None, support=gap)
        self.assertEqual(bad_drop["status"], "fail")
        self.assertEqual(bad_drop["generated_support"]["dropped_pixels"], 1)

        softened = fitted.copy()
        softened[gy[0], gx[0], 3] = 200
        bad_soft = item_register.audit(softened, target, unknown, None, support=gap)
        self.assertEqual(bad_soft["status"], "fail")
        self.assertEqual(bad_soft["generated_support"]["non_opaque_pixels"], 1)

        # Beyond SCALE_LIMIT (>15%) must refuse cleanly
        oversized_target = (y >= 10) & (y < 160) & (x >= 20) & (x < 160) & ~gap
        with self.assertRaisesRegex(ValueError, "redraw required"):
            item_register.fit(drawing, oversized_target, unknown, support=gap)

    def test_noop_and_noncloth_controls(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 50) & (x < 130)
        opening = (y >= 65) & (y < 95) & (x >= 75) & (x < 105)
        noop = self.stage("noop_open", shape=(h, w), strip=strip,
                          front=np.zeros((h, w), bool), opening=opening)
        ans = item_draw.draw(noop["work"], "garment")
        self.assertTrue(ans["ok"])
        self.assertNotIn("occlusion", ans)
        placed = _read_rgba(noop["layer"] / "object_000.png")
        self.assertEqual(int((placed[opening, 3] >= 128).sum()), 0)

        # Hard object with horizontal crossing + partial alpha
        front = (y >= 72) & (y < 86) & (x >= 25) & (x < 155)
        hard = self.stage("hard_ctrl", shape=(h, w), strip=strip, front=front,
                          partial=(x == 50), partial_alpha=172, kind="hard")
        ans_h = item_draw.draw(hard["work"], "garment")
        placed_h, _, _, _, _ = self.check_delivered_support(hard, ans_h, max_rgb_diff=0)
        np.testing.assert_array_equal(placed_h[hard["partial"], 3], 172)

        # Band form with crossing + partial alpha
        h_b, w_b = 140, 200
        yb, xb = np.indices((h_b, w_b))
        band_strip = (yb >= 54) & (yb < 86) & (xb >= 18) & (xb < 182)
        band_front = (xb >= 94) & (xb < 106) & (yb >= 20) & (yb < 120)
        band = self.stage("band_ctrl", shape=(h_b, w_b), strip=band_strip, front=band_front,
                          partial=(xb == 18), partial_alpha=172, kind="cloth", form="band")
        ans_b = item_draw.draw(band["work"], "garment")
        placed_b, _, _, _, _ = self.check_delivered_support(band, ans_b, max_rgb_diff=1)
        np.testing.assert_array_equal(placed_b[band["partial"], 3], 172)

    def test_replacement_take_and_refusal_report_uncertainty(self):
        h, w = 160, 180
        y, x = np.indices((h, w))
        strip = (y >= 20) & (y < 140) & (x >= 55) & (x < 125)
        front = (y >= 72) & (y < 86) & (x >= 25) & (x < 155)

        backing = (y >= 34) & (y < 46) & (x >= 14) & (x < 166)

        # Case A: replacement take used instead of patched sheet drawing
        case_a = self.stage("replace_take", shape=(h, w), strip=strip, front=front, backing=backing)
        orig_place = item_draw.place_registered

        def fake_replacement(*args, **kwargs):
            img, check = orig_place(*args, **kwargs)
            check["selection"] = {"source": "_takes/000/alt.png", "outline_overlap": 1.0,
                                  "reason": "Simulated replacement take"}
            return img, check

        with patch.object(item_draw, "place_registered", side_effect=fake_replacement):
            ans_a = item_draw.draw(case_a["work"], "garment")
        self.assertFalse(ans_a["occlusion"]["000"]["applied"])
        self.assertEqual(ans_a["occlusion"]["000"]["fit_status"], "uncertain")
        self.assertEqual(ans_a["view_evidence"]["000"]["placement_audit"]["status"], "uncertain")
        self.assertTrue(any("could not honor declared generated support" in n for n in ans_a["open"]))

        # The private patch of a single crossing reports the same outcome on its view.
        single = self.stage("replace_single", shape=(h, w), strip=strip, front=front)
        with patch.object(item_draw, "place_registered", side_effect=fake_replacement):
            ans_s = item_draw.draw(single["work"], "garment")
        self.assertNotIn("applied", ans_s["occlusion"]["000"])
        self.assertFalse(ans_s["view_evidence"]["000"]["ordinary_applied"])
        self.assertEqual(ans_s["view_evidence"]["000"]["ordinary_fit_status"], "uncertain")
        self.assertTrue(any("could not honor declared generated support" in n for n in ans_s["open"]))

        # Case B: placement refused (exceeds scale limit / failed audit)
        case_b = self.stage("refuse_fit", shape=(h, w), strip=strip, front=front, backing=backing)
        with patch.object(item_draw, "place_registered",
                          return_value=(case_b["sheet"], {"status": "fail", "reason": "scale limit"})):
            answer = item_draw.draw(case_b["work"], "garment")
        # The picture's own cut takes the place of the refused drawing and passes the check.
        audit = answer["view_evidence"]["000"]["placement_audit"]
        self.assertEqual(audit["first_faults"], ["scale limit"])
        self.assertEqual(audit["status"], "pass", audit)
        self.assertTrue(answer["occlusion"]["000"]["applied"])
        self.assertTrue((case_b["layer"] / "_large/000.png").exists())


if __name__ == "__main__":
    unittest.main()
