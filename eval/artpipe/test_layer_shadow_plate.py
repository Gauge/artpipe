"""Matched edit separation, linked effect layers and their motion."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import layer_motion
import layer_move
from layer_cleanup import rest_error
import layer_shadow
import layer_shadow_plate
import layer_tree
import layerset
from capabilities.layershadow import plan as shadow_plan, run as shadow_run


def rgba(rgb):
    return np.dstack([rgb.astype(np.uint8), np.full(rgb.shape[:2], 255, np.uint8)])


class PlateTest(unittest.TestCase):
    def test_texture_agreement_keeps_shadow_and_rejects_missed_paint(self):
        y, x = np.mgrid[:96, :140]
        ground = np.full((96, 140, 3), [205, 184, 157], dtype=np.uint8)
        ground += ((x // 7 + y // 4) % 12).astype(np.uint8)[..., None]
        cast = (x > 20) & (x < 62) & (y > 30) & (y < 74)
        weave = (x > 76) & (x < 117) & (y > 30) & (y < 74)
        old = ground.copy()
        old[cast] = np.rint(ground[cast] * [.86, .80, .74])
        old[weave] = np.where(((x[weave] + 2 * y[weave]) % 9 < 4)[:, None], [119, 63, 36], [52, 16, 13])
        kept, paint = layer_shadow.shadow_evidence(old, ground, cast | weave)
        self.assertTrue(kept[cast].all())
        self.assertFalse(kept[weave].any())
        self.assertTrue(paint[weave].all())

    def test_partially_tinted_cast_stays_whole_in_shadow_evidence(self):
        y, x = np.mgrid[:96, :140]
        ground = np.full((96, 140, 3), [190, 178, 156], dtype=np.uint8)
        cast = (x > 20) & (x < 100) & (y > 24) & (y < 76)
        old = ground.copy()
        # 65% mildly cool-tinted (col/br ~ 0.06), 35% slightly stronger cool tint (col/br ~ 0.095)
        mild = cast & (x < 72)
        stronger = cast & (x >= 72)
        old[mild] = np.rint(ground[mild] * [0.56, 0.61, 0.66])
        old[stronger] = np.rint(ground[stronger] * [0.49, 0.58, 0.66])
        kept, paint = layer_shadow.shadow_evidence(old, ground, cast)
        self.assertGreater(kept[stronger].mean(), 0.9)
        self.assertFalse(paint[stronger].any())

    def test_standalone_shadow_free_edit_runs_without_a_model(self):
        clean = rgba(np.full((80, 100, 3), [220, 209, 181]))
        source = clean.copy()
        source[20:61, 25:66, :3] //= 2
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            Image.fromarray(clean).save(dest / "lit.png")
            Image.fromarray(source).save(dest / "picture.png")
            step = {"input": "picture.png", "clean_plate": "lit.png", "engine": "difference"}
            shadow_plan.validate(step)
            self.assertEqual(shadow_plan.needs(step), {})
            path = shadow_run.run(step, dest / "result", lambda name: dest / name, None)
            saved = layerset.load(path)
            self.assertEqual(saved.layers[-1].blend, "multiply")
            self.assertEqual(saved.tree["parts"][-1]["shadow_move"], "auto")
            self.assertLessEqual(np.abs(saved.composite().astype(int) - source).max(), 1)

    def test_caster_removal_uses_only_its_shadow_outside_the_caster(self):
        ground = rgba(np.full((96, 140, 3), [219, 205, 186]))
        source = ground.copy()
        target = np.s_[28:59, 19:36]
        other = np.s_[28:59, 89:106]
        shadow = np.s_[58:80, 22:47]
        second_shadow = np.s_[58:80, 92:117]
        for box, colour in ((shadow, [100, 92, 85]), (second_shadow, [100, 92, 85]),
                            (target, [48, 73, 91]), (other, [60, 65, 85])):
            source[(*box, slice(3))] = colour
        edit = ground.copy()
        edit[other] = source[other]
        stack = layerset.LayerSet(140, 96)
        receiver = source.copy()
        for name, box in (("post", target), ("bollard", other)):
            part = np.zeros_like(source)
            part[box] = source[box]
            receiver[box] = 0
            stack.add(name, part, z=2, role="object")
        stack.add("ground", receiver, z=0, role="background")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            json_path = stack.save(dest / "stack")
            Image.fromarray(edit).save(dest / "lit.png")
            Image.fromarray(source).save(dest / "picture.png")
            step = {"input": "picture.png", "clean_plate": "lit.png", "engine": "difference",
                    "layerset": str(json_path), "removed_caster": "post"}
            shadow_plan.validate(step)
            path = shadow_run.run(step, dest / "result", lambda name: dest / name, None)
            report = json.loads((path.parent / "shadows.json").read_text())
            self.assertTrue(report["rest"]["ok"])
            self.assertGreater(report["evidence"]["rejected_pixels"], 200)
            self.assertEqual([(row["caster"], row["receiver"]) for row in report["shadows"]], [("post", "ground")])
            saved = layerset.load(path)
            np.testing.assert_array_equal(saved.get("post").rgba, stack.get("post").rgba)
            np.testing.assert_array_equal(saved.get("ground").rgba[second_shadow], receiver[second_shadow])
            self.assertGreater(saved.get("ground").rgba[70, 30, 0], 200)
            self.assertEqual(saved.get("ground").rgba[35, 31, 3], 0)

    def test_diagonal_seed_recovers_both_materials_and_soft_edge(self):
        y, x = np.mgrid[:112, :160]
        seam = x < 80
        material = np.where(seam[..., None], [179, 156, 127], [115, 152, 180])
        lit = rgba(material + ((x % 7) - (y % 3))[..., None])
        diagonal = (np.abs(x - (52 + .8 * y)) < 12) & (y > 18) & (y < 95)
        cast = ndimage.gaussian_filter(diagonal.astype(float), 2.2)
        drawn = lit.copy()
        drawn[..., :3] = np.rint(lit[..., :3] * (1 - .44 * cast[..., None]))
        edit = lit.copy()
        edit[..., :3] = np.rint(edit[..., :3] * .90 + 9)
        seed = diagonal & (x < 73)

        found, clean, _ = layer_shadow_plate.shadows(drawn, edit, proposal=seed)
        recovered = np.maximum.reduce([row["mask"] for row in found]) > 0
        self.assertGreater(recovered[cast > .15].mean(), .97)
        self.assertLess(recovered[cast < .01].mean(), .01)
        self.assertTrue(all(row["caster"] is None for row in found))
        np.testing.assert_array_equal(clean[~recovered], drawn[~recovered])

        stack = layerset.LayerSet(160, 112)
        for name, mask in (("planks", seam), ("mat", ~seam)):
            image = drawn.copy()
            image[..., 3] = mask * 255
            stack.add(name, image, role="background")
        found = layer_shadow.on_receivers(stack, found)
        stack, facts = layer_shadow.split(stack, drawn, found, clean_plate=clean)
        self.assertEqual({row["receiver"] for row in facts}, {"planks", "mat"})
        self.assertLessEqual(np.abs(stack.composite().astype(int) - drawn).max(), 1)
        stack.layers = [layer for layer in stack.layers if layer.role != "shadow"]
        self.assertLess(np.abs(stack.composite()[cast > .3].astype(int) - lit[cast > .3]).mean(), 2)

    def test_matching_removes_global_drift_without_claiming_dark_paint(self):
        y, x = np.mgrid[:80, :130]
        paint = 103 + (x * 2 + y) % 110 - 70 * ((x > 28) & (x < 44))
        drawn = rgba(np.stack([paint, paint - 3, paint + 5], axis=-1))
        edit = drawn.copy()
        edit[..., :3] = np.rint(.92 * edit[..., :3] + 9)
        found, plate, _ = layer_shadow_plate.shadows(drawn, edit)
        self.assertEqual(found, [])
        np.testing.assert_array_equal(plate, drawn)

    def test_aligned_clean_plate_fills_detected_shadow_without_touching_surround(self):
        lit = rgba(np.full((80, 110, 3), [227, 212, 192]))
        source, edit = lit.copy(), lit.copy()
        source[25:60, 35:75, :3] -= 60
        found, plate, _ = layer_shadow_plate.shadows(source, edit)
        self.assertEqual(len(found), 1)
        np.testing.assert_array_equal(plate, lit)

    def test_smoothed_attenuation_cannot_bleach_a_hard_cast_rim(self):
        y, x = np.indices((110, 160))
        texture = 160 + x // 8 % 2 * 16 + x % 3 * 11 + y % 4 * 4
        ground = rgba(np.repeat(texture[..., None], 3, axis=-1))
        silhouette = (x + .45 * y > 55) & (x + .45 * y < 112) & (y > 16) & (y < 94)
        cast = ndimage.gaussian_filter(silhouette.astype(float), .82)
        source, edit = ground.copy(), ground.copy()
        source[..., :3] = np.rint(ground[..., :3] * (1 - .73 * cast[..., None]))
        edited_colour = ndimage.gaussian_filter(ground[..., :3].astype(float), (.4, .35, 0))
        edit[..., :3] = np.rint(edited_colour + ((y % 4) - 1.5)[..., None])
        found, repaired, _ = layer_shadow_plate.shadows(source, edit)
        self.assertEqual(len(found), 1)
        rim = (cast > .01) & (cast < .8)
        self.assertLessEqual(np.abs(repaired[rim, :3].astype(int) - ground[rim, :3]).max(), 10)

    def test_zero_signal_can_take_the_texture_from_the_edited_plate(self):
        y, x = np.mgrid[:80, :100]
        pattern = 168 + (x % 7) * 4 + (y % 4) * 2
        lit = rgba(np.repeat(pattern[..., None], 3, axis=-1))
        source = lit.copy()
        source[20:64, 25:69, :3] = 0
        stack = layerset.LayerSet(100, 80)
        stack.add("floor", source.copy(), role="background")
        found, clean, _ = layer_shadow_plate.shadows(source, lit)
        stack, facts = layer_shadow.split(stack, source, found, clean_plate=clean)
        self.assertTrue(facts)
        np.testing.assert_array_equal(stack.get("floor").rgba[24:60, 28:65], lit[24:60, 28:65])
        self.assertLessEqual(np.abs(stack.composite().astype(int) - source).max(), 1)

    def test_particles_and_reflection_have_editable_order_and_caster_links(self):
        clean = rgba(np.full((32, 48, 3), [75, 104, 142]))
        source = clean.copy()
        source[22:28, 8:18, :3] = [125, 88, 64]
        source[3:6, 7:10, :3] = 243
        mirror = np.zeros((32, 48), np.float32)
        mirror[22:28, 8:18] = 1
        particles = np.zeros_like(mirror)
        particles[3:6, 7:10] = 1
        stack = layerset.LayerSet(48, 32)
        stack.add("water", source.copy(), role="background")
        jar = source.copy()
        jar[..., 3] = 0
        jar[2:15, 5:20, 3] = 255
        stack.add("jar", jar, role="element")
        rows = [{"name": "mirror", "role": "reflection", "mask": mirror, "caster": "jar", "receiver": "water"},
                {"name": "snow", "role": "effect", "mask": particles}]
        report, missing = layer_shadow_plate.split_normal(stack, source, clean, rows)
        self.assertEqual(missing, [])
        self.assertEqual([layer.name for layer in stack.ordered()], ["water", "mirror", "jar", "snow"])
        self.assertLessEqual(np.abs(stack.composite().astype(int) - source).max(), 1)
        for row in report:
            layer_shadow.attach_tree(stack, [row], role=row["role"])
        self.assertEqual(layer_tree.problems(stack.tree, stack), [])
        self.assertEqual(layer_move.Stack(stack).gone(["jar"]), {"jar", "mirror"})
        tree, remaining, _ = layer_tree.apply(stack.tree, [], [{"drop": "jar"}])
        self.assertEqual(set(layer_tree.row_map(tree)), {"water", "snow"})
        self.assertEqual(remaining, [])
        np.testing.assert_array_equal(stack.get("water").rgba[22:28, 8:18], clean[22:28, 8:18])

    def test_dense_particle_proposal_preserves_source_when_local_fill_has_no_context(self):
        y, x = np.mgrid[:32, :48]
        source = rgba(np.stack([x * 4, y * 6, x + y], axis=-1))
        support = (x > 2) & (y > 2)
        plate, found = layer_shadow_plate.falling(source, proposal=support)
        np.testing.assert_array_equal(found, support)
        np.testing.assert_array_equal(plate, source)

    def test_sliding_cast_follows_unless_held_in_place(self):
        tree = {"parts": [{"name": "jar", "box": [2, 2, 10, 16],
                           "motion": {"kind": "slide", "to": [16, 9], "range": [-8, 8]}},
                          {"name": "shadow", "role": "shadow", "of": "jar", "shadow_move": "stay"},
                          {"name": "mirror", "role": "reflection", "of": "jar"}]}
        vals = {"jar": 4}
        np.testing.assert_array_equal(layer_motion.shadow_motion(tree, "shadow", vals)["matrix"], np.eye(3))
        tree["parts"][1]["shadow_move"] = "auto"
        move = layer_motion.matrix(tree, "jar", vals)[:2, 2]
        np.testing.assert_allclose(layer_motion.shadow_motion(tree, "shadow", vals)["matrix"][:2, 2], move)
        np.testing.assert_allclose(layer_motion.shadow_motion(tree, "mirror", vals)["matrix"][:2, 2], move * [1, -1])

    def test_sheet_displacement_uses_the_same_shadow_policy(self):
        drawn = rgba(np.full((20, 40, 3), 150))
        layer = drawn.copy()
        layer[..., 3] = 0
        layer[10:12, 6:9] = [30, 30, 30, 255]
        stack = layerset.LayerSet(40, 20)
        stack.add("floor", drawn.copy(), role="background")
        stack.add("object", layer.copy(), role="element")
        stack.add("cast", layer, role="shadow", blend="multiply")
        tree = {"parts": [{"name": "object", "role": "object"},
                          {"name": "cast", "role": "shadow", "of": "object", "on": "floor", "shadow_move": "stay"}]}
        trial = layer_move.Stack(stack, tree)
        np.testing.assert_array_equal(trial.moved("cast", {}, {"object": (10, 0)})[0], trial.pix["cast"])
        tree["parts"][1]["shadow_move"] = "auto"
        trial = layer_move.Stack(stack, tree)
        pose = trial.stack({}, [0, 0, 40, 20], shift={"object": (10, 0)}, drop=["object"])
        self.assertLess(pose[10, 16, 0], .1)
        self.assertAlmostEqual(float(pose[10, 6, 0]), 150 / 255, places=5)

    def test_shared_front_colour_and_rest_with_one_three_and_ten_pixel_edges(self):
        y, x = np.mgrid[:20, :48]
        clean = rgba(np.stack([120 + x, 135 - 2 * y, 60 + y], axis=-1))
        for space in ("srgb", "linear"):
            for width in (1, 3, 10):
                with self.subTest(space=space, width=width):
                    ramp = np.clip((x - 5) / (width + 1), 0, 1) * np.clip((37 - x) / (width + 1), 0, 1)
                    original = rgba(np.full((20, 48, 3), [200, 48, 150]))
                    original[..., 3] = np.rint(ramp * 255).astype(np.uint8)
                    stack = layerset.LayerSet(48, 20, space=space)
                    stack.add("water", clean.copy())
                    stack.add("reflection", original)
                    source = stack.composite()
                    result, _ = layer_shadow_plate.normal_pixels(source, clean, ramp > 0, space=space,
                                                                 opacity=original[..., 3] / 255)
                    stack.get("reflection").rgba = result
                    self.assertTrue(rest_error(stack, source)["ok"])


if __name__ == "__main__":
    unittest.main()
