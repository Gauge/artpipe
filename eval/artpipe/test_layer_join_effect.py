"""Tests for moving an effect independently of the joined receiver via shared draft_join + goes_too."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import draft_join
from layer_join_effect import check_moved_still, extract, separate_joined


def scene():
    h, w = 128, 160
    yy, xx = np.indices((h, w))
    plate = np.full((h, w, 4), 255, np.uint8)
    plate[..., :3] = [190, 172, 154]
    plate[:, 93:, :3] = [225, 215, 205]
    plate[:, 92:94, :3] = [90, 85, 80]
    source = plate.copy()
    target = (xx >= 30) & (xx < 57) & (yy >= 27) & (yy < 70)
    shadow = (xx >= 48) & (xx < 131) & (yy >= 58) & (yy < 90)
    source[shadow, :3] = np.rint(plate[shadow, :3] * [.48, .54, .62])
    source[target, :3] = [80, 120, 60]
    return source, plate, target, shadow


class JoinedEffectTests(unittest.TestCase):
    def test_connected_change_passes_through_shared_draft_join_goes_too(self):
        source, plate, actor, shadow = scene()
        joined, _, weight, facts = draft_join.join(
            Image.fromarray(source), Image.fromarray(plate), exclude=actor, goes_too=shadow, follow_connected=True
        )
        self.assertGreater(facts["goes_too_pixels"], 0)
        self.assertTrue(np.all(np.asarray(weight)[actor] == 0))
        restored = np.asarray(weight) == 255
        self.assertTrue(np.array_equal(np.asarray(joined)[restored], source[restored]))

    def test_shadow_continues_under_caster_edge_with_no_bright_contact_gap(self):
        source, plate, actor, shadow = scene()
        stack, facts = separate_joined(source, plate, actor, caster_matte=actor, role="shadow")
        self.assertEqual(facts["status"], "separated")
        self.assertTrue(facts["rest"]["ok"])
        sh = stack.get("shadow")
        self.assertEqual(sh.blend, "normal")
        # Under the caster edge next to the shadow, shadow paint continues so no bright contact line opens.
        contact_under = actor & (np.arange(actor.shape[0])[:, None] >= 62) & (np.arange(actor.shape[1])[None, :] >= 48)
        self.assertGreater(int((sh.rgba[contact_under, 3] > 20).sum()), 0)

    def test_shifted_receiver_line_is_rejected_as_dipole_while_shadow_stays(self):
        source, plate, actor, shadow = scene()
        source[:, 91:96] = np.roll(source, 2, axis=1)[:, 91:96]
        domain = np.ones(actor.shape, bool)
        paint, blend, found = extract(source, plate, actor, domain, role="shadow")
        self.assertEqual(blend, "normal")
        a = paint[..., 3].astype(float) / 255
        self.assertTrue(np.any(found))
        self.assertGreater(a[73, 105], .20)
        self.assertLess(a[20, 93], .05)

    def test_glow_extracts_smooth_additive_light_and_exact_rest(self):
        source, plate, actor, _ = scene()
        source = plate.copy()
        yy, xx = np.indices(actor.shape)
        lit = np.exp(-(((xx - 55) / 22) ** 2 + ((yy - 70) / 14) ** 2))
        source[..., :3] = np.minimum(plate[..., :3] + lit[..., None] * [60, 32, 10], 255)
        source[actor, :3] = [72, 35, 18]
        stack, report = separate_joined(source, plate, actor, caster_matte=actor, role="glow")
        self.assertTrue(report["rest"]["ok"])
        self.assertEqual(stack.get("glow").blend, "add")
        self.assertEqual(next(r for r in stack.tree["parts"] if r["name"] == "glow")["parent"], "caster")

    def test_incomplete_removal_stops_before_effect(self):
        source, plate, actor, _ = scene()
        part = actor.copy()
        part[42:] = False
        plate[part] = source[part]
        stack, facts = separate_joined(source, plate, actor, caster_matte=actor,
                                       caster_parts=(("lid", part, True),))
        self.assertEqual(facts["status"], "not done")
        self.assertIn("lid: still present in empty place", facts["issues"])
        self.assertEqual([layer.name for layer in stack.layers], ["ground"])

    def test_repose_still_notes_snapback_without_refusal(self):
        from capabilities.layershadow.plan import validate
        from capabilities.layershadow.run import run

        source, plate, actor, _ = scene()
        # Object arrived at (+24, 0)
        arrived_still = plate.copy()
        shifted = np.roll(actor, 24, axis=1)
        arrived_still[shifted] = source[actor]
        ok = check_moved_still(source, arrived_still, actor, (24, 0))
        self.assertTrue(ok["arrived"])
        self.assertIsNone(ok["note"])
        # Object snapped back to (0, 0) instead of (+24, 0): note, never refusal
        snapped = check_moved_still(source, source, actor, (24, 0))
        self.assertFalse(snapped["arrived"])
        self.assertIn("snapped back", snapped["note"])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "repose"
            dest.mkdir()
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(source).save(root / "still.png")
            Image.fromarray(actor.astype(np.uint8) * 255).save(root / "matte.png")
            step = {
                "engine": "repose_still", "input": str(root / "source.png"),
                "clean_plate": str(root / "still.png"), "caster_matte": str(root / "matte.png"),
                "moved_shift": [24, 0],
            }
            validate(step)
            out = run(step, dest, Path, None)
            self.assertTrue(out.exists())
            facts = json.loads((dest / "shadows.json").read_text())
            self.assertEqual(facts["status"], "reposed")
            self.assertEqual(facts["issues"], [])
            self.assertTrue(any("snapped back" in n for n in facts["notices"]))

    @staticmethod
    def _save_plain(root, source, actor, shadow):
        plain = np.full_like(source, 255)
        plain[shadow, :3] = [120, 122, 126]
        plain[actor, :3] = source[actor, :3]
        Image.fromarray(plain).save(root / "plain.png")

    def test_capability_requires_plain_plate_for_a_movable_shadow(self):
        from capabilities.layershadow.plan import validate
        from capabilities.layershadow.run import run
        from layer_discover import save_elements

        source, plate, actor, shadow = scene()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "result"
            dest.mkdir()
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(plate).save(root / "empty.png")
            Image.fromarray(actor.astype(np.uint8) * 255).save(root / "matte.png")
            elements = save_elements([{"name": "pot", "role": "object", "mask": actor}], root,
                                     size=source.shape[1::-1])
            step = {"engine": "joined_edit", "input": str(root / "source.png"), "clean_plate": str(root / "empty.png"),
                    "elements": str(elements), "removed_caster": "pot", "caster_matte": str(root / "matte.png")}
            with self.assertRaisesRegex(ValueError, "plain_plate"):
                validate(step)
            with self.assertRaisesRegex(ValueError, "plain_plate"):
                run(step, dest, Path, None)
            self._save_plain(root, source, actor, shadow)
            step.update(plain_plate=str(root / "plain.png"), plain_matte=str(root / "matte.png"))
            validate(step)
            self.assertTrue(run(step, dest, Path, None).exists())
            self.assertTrue((dest / "clean.png").is_file())
            self.assertTrue((dest / "matched_draft.png").is_file())
            self.assertTrue((dest / "join_weight.png").is_file())

    def test_removed_engines_name_the_current_ways(self):
        import registry

        for engine in ("whole_edit", "white_edit"):
            with self.assertRaisesRegex(ValueError, r"removed.*joined_edit with plain_plate.*difference"):
                registry.validate({"kind": "layershadow", "engine": engine})

    def test_plain_plate_shadow_feathers_the_hidden_end(self):
        from layer_join_effect import extract_plain_shadow

        source, clean, actor, shadow = scene()
        plain = np.full_like(source, 255)
        plain[shadow, :3] = 110
        plain[actor, :3] = [80, 120, 60]
        matte = actor.astype(np.float32)
        painted, _, _ = extract_plain_shadow(source[..., :3], clean[..., :3], plain[..., :3], matte, matte)
        alpha = painted[..., 3]
        edge = alpha[63, 35:52]
        self.assertTrue(((edge > 0) & (edge < alpha[63, 54])).any())
        self.assertEqual(int(alpha[45, 29]), 0)
        self.assertEqual(int(alpha[63, 58]), int(alpha[63, 63]))

    def test_plain_plate_shadow_handles_dark_joint_shift_and_non_ground_object(self):
        from capabilities.layershadow.plan import validate
        from capabilities.layershadow.run import run
        from layer_discover import save_elements

        source, plate, actor, shadow = scene()
        # Add a dark 3-px ground joint line crossing right through the hard shadow at x=80..82
        plate[40:110, 80:83, :3] = [14, 14, 14]
        source[40:110, 80:83, :3] = [14, 14, 14]
        source[shadow & (np.arange(160)[None, :] >= 80) & (np.arange(160)[None, :] < 83), :3] = [7, 8, 9]

        # Build a plain-ground edit shifted by (+4, -3) px, with a dark standing fence above the caster
        plain = np.full_like(source, 255)
        plain[..., :3] = [242, 240, 234]
        plain[:24, :, :3] = [60, 80, 120]  # non-ground sky/fence band
        sh_p = np.roll(np.roll(shadow, 4, axis=1), -3, axis=0)
        act_p = np.roll(np.roll(actor, 4, axis=1), -3, axis=0)
        plain[sh_p, :3] = [120, 125, 130]
        plain[act_p, :3] = [80, 120, 60]

        stack, facts = separate_joined(
            source, plate, actor, caster_matte=actor, role="shadow",
            plain_plate=plain, plain_matte=act_p.astype(np.float32),
        )
        self.assertEqual(facts["status"], "separated")
        self.assertTrue(facts["rest"]["ok"])
        sh = stack.get("shadow").rgba
        cov = sh[..., 3].astype(float) / 255.0
        # Crisp edge aligned back onto source despite (+4, -3) px shift in plain edit
        self.assertLess(cov[54, 105], 0.08)
        self.assertGreater(cov[62, 105], 0.30)
        # Zero ground-joint hole at (y=74, x=81) with zero ground rules
        self.assertGreater(cov[74, 81], 0.30)
        # Non-ground band at top is excluded
        self.assertEqual(int((sh[:24, :, 3] > 10).sum()), 0)
        # Alignment metadata recorded
        pg = facts["effects"]["shadow"]["plain_ground"]
        self.assertGreater(pg["align"]["iou_after"], 0.90)
        self.assertFalse(pg["faint"])

        # Faint shadow (only ~8% darkening) is reported as 'faint', never refused
        faint_src = plate.copy()
        faint_src[shadow, :3] = np.rint(plate[shadow, :3] * [0.92, 0.92, 0.91])
        faint_src[actor, :3] = [80, 120, 60]
        f_stack, f_facts = separate_joined(
            faint_src, plate, actor, caster_matte=actor, role="shadow",
            plain_plate=plain, plain_matte=act_p.astype(np.float32), measure_only=True,
        )
        self.assertEqual(f_facts["status"], "separated")
        self.assertTrue(f_facts["effects"]["shadow"]["plain_ground"]["faint"])
        self.assertIn("faint", f_facts["notices"])

        # Also test touching neighbour shadow -> empty layer is never a result + touching_outline.png,
        # and exclude_boxes separates it BEFORE connected-component labeling!
        plain_touch = plain.copy()
        # A warm stone building wall surrounding the top and right, with a dark wall-base shadow
        # touching the right end of sh_p (like comic_hard): >65% of the merged perimeter borders the wall!
        plain_touch[:54, 48:, :3] = [215, 160, 75]
        plain_touch[54:60, 48:124, :3] = [105, 110, 115]
        plain_touch[:, 114:124, :3] = [105, 110, 115]
        plain_touch[:, 124:, :3] = [215, 160, 75]
        plain_touch[act_p, :3] = [80, 120, 60]
        draft_im = {}
        _, t_facts = separate_joined(
            source, plate, actor, caster_matte=actor, role="shadow",
            plain_plate=plain_touch, plain_matte=act_p.astype(np.float32),
            draft_images=draft_im,
        )
        self.assertEqual(t_facts["status"], "not done")
        self.assertEqual(t_facts["effect_pixels"], 0)
        self.assertIn("touching_outline", draft_im)
        self.assertTrue(any("touching_outline.png" in n for n in t_facts["notices"]))

        # Now exclude the building wall + wall shadow BEFORE pieces are formed -> shadow succeeds!
        excl_wall = np.zeros(actor.shape, dtype=bool)
        excl_wall[:60, 48:] = True
        excl_wall[:, 112:] = True
        e_stack, e_facts = separate_joined(
            source, plate, actor, caster_matte=actor, role="shadow",
            plain_plate=plain_touch, plain_matte=act_p.astype(np.float32),
            exclude_mask=excl_wall,
        )
        self.assertEqual(e_facts["status"], "separated")
        self.assertEqual(e_stack.get("shadow").blend, "normal")
        self.assertGreater(e_facts["effect_pixels"], 200)
        # Zero outside tabs above the shadow on the left side of the actor (y=40, x=25)
        self.assertEqual(int(e_stack.get("shadow").rgba[40, 25, 3]), 0)

        # Test cut_sides + flat geometric continuation via extend_shadow_px (no GPU drawing)
        src_cut, plate_cut, act_cut, _ = scene()
        sh_cut = (np.arange(160)[None, :] >= 48) & (np.arange(128)[:, None] >= 60) & (np.arange(128)[:, None] < 86)
        src_cut[sh_cut, :3] = np.rint(plate_cut[sh_cut, :3] * 0.45)
        src_cut[act_cut, :3] = [80, 120, 60]
        plain_cut = np.full_like(src_cut, 255)
        plain_cut[..., :3] = [242, 240, 234]
        plain_cut[sh_cut, :3] = [110, 115, 120]
        plain_cut[act_cut, :3] = [80, 120, 60]
        c_stack, c_facts = separate_joined(
            src_cut, plate_cut, act_cut, caster_matte=act_cut, role="shadow",
            plain_plate=plain_cut, plain_matte=act_cut.astype(np.float32),
            extend_shadow_px=40,
        )
        self.assertEqual(c_facts["status"], "separated")
        self.assertEqual(c_facts["cut_sides"], ["right"])
        self.assertEqual(c_stack.width, 200)
        self.assertEqual(c_stack.tree["picture"], [0, 0, 160, 128])
        self.assertGreater(int((c_stack.get("shadow").rgba[64:82, 165:195, 3] > 20).sum()), 300)

        # Also test through the layershadow capability fields
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "plain_cap"
            dest.mkdir()
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(plate).save(root / "empty.png")
            Image.fromarray(plain).save(root / "plain.png")
            Image.fromarray(actor.astype(np.uint8) * 255).save(root / "matte.png")
            Image.fromarray(act_p.astype(np.uint8) * 255).save(root / "pmatte.png")
            elements = save_elements([{"name": "pot", "role": "object", "mask": actor}], root, size=source.shape[1::-1])
            step = {
                "engine": "joined_edit", "input": str(root / "source.png"), "clean_plate": str(root / "empty.png"),
                "plain_plate": str(root / "plain.png"), "plain_matte": str(root / "pmatte.png"),
                "elements": str(elements), "removed_caster": "pot", "caster_matte": str(root / "matte.png"),
            }
            validate(step)
            self.assertTrue(run(step, dest, Path, None).exists())
            f_cap = json.loads((dest / "shadows.json").read_text())
            self.assertEqual(f_cap["status"], "separated")
            self.assertIn("plain_ground", f_cap["effects"]["shadow"])

            Image.fromarray(plain_touch).save(root / "touch.png")
            dest = root / "touch_cap"
            dest.mkdir()
            run({**step, "plain_plate": str(root / "touch.png")}, dest, Path, None)
            reply = json.loads((dest / "shadows.json").read_text())
            self.assertEqual(reply["status"], "not done")
            self.assertTrue((dest / reply["touching_outline"]).is_file())
            self.assertEqual(reply["touching_retry"]["exclude_boxes_origin_on_outline"], [0, 0])
            self.assertIn("only the other shadow or object", reply["touching_retry"]["instruction"])

    def test_signed_multi_effect_emits_both_glow_and_shadow_moving_with_caster(self):
        import layer_move

        source, plate, actor, _ = scene()
        source = plate.copy()
        yy, xx = np.indices(actor.shape)
        # Warm glow above and around caster (brighter than plate)
        lit = np.exp(-(((xx - 44) / 24) ** 2 + ((yy - 40) / 18) ** 2))
        source[..., :3] = np.minimum(source[..., :3].astype(np.float32) + lit[..., None] * [75, 45, 12], 255).astype(np.uint8)
        # Dark contact shadow ring below caster (darker than plate)
        sh_ring = (xx >= 26) & (xx < 72) & (yy >= 70) & (yy < 88)
        source[sh_ring, :3] = np.rint(plate[sh_ring, :3] * [0.45, 0.48, 0.52]).astype(np.uint8)
        source[actor, :3] = [220, 160, 60]

        stack, facts = separate_joined(source, plate, actor, caster_matte=actor, roles=("glow", "shadow"))
        self.assertEqual(facts["status"], "separated")
        self.assertTrue(facts["rest"]["ok"])
        self.assertEqual(stack.get("shadow").blend, "normal")
        self.assertEqual(stack.get("glow").blend, "add")
        self.assertGreater(facts["effects"]["shadow"]["effect_pixels"], 100)
        self.assertGreater(facts["effects"]["glow"]["effect_pixels"], 200)
        # Moving caster shifts BOTH shadow and glow cleanly
        mover = layer_move.Stack(stack, stack.tree)
        moved = mover.stack({}, [0, 0, stack.width, stack.height], shift={"caster": (24, 0)})
        self.assertEqual(moved.shape[:2], source.shape[:2])

    def test_glow_continues_at_full_strength_up_to_emitter_edge_without_dark_ring(self):
        source, plate, actor, _ = scene()
        source = plate.copy()
        yy, xx = np.indices(actor.shape)
        lit = np.exp(-(((xx - 44) / 26) ** 2 + ((yy - 48) / 22) ** 2))
        source[..., :3] = np.minimum(plate[..., :3].astype(np.float32) + lit[..., None] * [90, 50, 15], 255).astype(np.uint8)
        source[actor, :3] = [245, 220, 140]
        stack, facts = separate_joined(source, plate, actor, caster_matte=actor, role="glow")
        self.assertTrue(facts["rest"]["ok"])
        gl = stack.get("glow").rgba
        # Right outside emitter edge (x=59, y=48) and just inside emitter edge (x=55, y=48) must stay strong
        rim_out = float(gl[48, 60, 3])
        rim_edge = float(gl[48, 57, 3])
        rim_in = float(gl[48, 54, 3])
        self.assertGreater(rim_out, 30.0)
        self.assertGreater(rim_edge, 0.80 * rim_out)
        self.assertGreater(rim_in, 0.80 * rim_out)

    def test_exclude_boxes_and_measure_only_drops_unwanted_region(self):
        from capabilities.layershadow.plan import validate
        from capabilities.layershadow.run import run
        from layer_discover import save_elements

        source, plate, actor, _ = scene()
        source = plate.copy()
        yy, xx = np.indices(actor.shape)
        lit = np.exp(-(((xx - 44) / 28) ** 2 + ((yy - 48) / 20) ** 2))
        source[..., :3] = np.minimum(plate[..., :3].astype(np.float32) + lit[..., None] * [70, 40, 15], 255).astype(np.uint8)
        source[actor, :3] = [230, 180, 70]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            d1, d2 = root / "pass1", root / "pass2"
            d1.mkdir(); d2.mkdir()
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(plate).save(root / "empty.png")
            Image.fromarray(actor.astype(np.uint8) * 255).save(root / "matte.png")
            elements = save_elements([{"name": "lamp", "role": "object", "mask": actor}], root, size=source.shape[1::-1])
            step1 = {"engine": "joined_edit", "effect": "glow", "input": str(root / "source.png"),
                     "clean_plate": str(root / "empty.png"), "elements": str(elements),
                     "removed_caster": "lamp", "caster_matte": str(root / "matte.png")}
            validate(step1)
            run(step1, d1, Path, None)
            # Re-measure only using saved clean.png + join_weight.png with an exclusion box on the right
            step2 = {
                "engine": "joined_edit", "effect": "glow", "measure_only": True,
                "input": str(root / "source.png"), "clean_plate": str(d1 / "clean.png"),
                "join_weight": str(d1 / "join_weight.png"), "elements": str(elements),
                "removed_caster": "lamp", "caster_matte": str(root / "matte.png"),
                "exclude_boxes": [[70, 0, 160, 128]],
            }
            validate(step2)
            run(step2, d2, Path, None)
            f2 = json.loads((d2 / "shadows.json").read_text())
            self.assertTrue(f2["draft_join"]["measure_only"])
            self.assertTrue(f2["rest"]["ok"])
            clean = np.asarray(Image.open(d2 / "clean.png").convert("RGBA"))
            np.testing.assert_array_equal(clean[:, 70:], source[:, 70:])
            gl_path = next((d2 / "layers").glob("*glow*.png"))
            gl = np.asarray(Image.open(gl_path).convert("RGBA"))
            self.assertEqual(int((gl[:, 75:, 3] > 10).sum()), 0)

    def test_extended_canvas_picture_rect_auto_pads_and_preserves_oversized_shadow(self):
        from capabilities.layershadow.plan import validate
        from capabilities.layershadow.run import run
        from layer_discover import save_elements
        import layerset

        # Original picture is 160x128; widened on the left by 40 px -> 200x128 canvas, picture=[40, 0, 200, 128]
        h, w_orig, pad_l = 128, 160, 40
        w_ext = w_orig + pad_l
        yy, xx = np.indices((h, w_ext))
        plate = np.full((h, w_ext, 4), 255, np.uint8)
        plate[..., :3] = [195, 180, 165]
        source = plate.copy()
        actor_orig = np.zeros((h, w_orig), dtype=bool)
        actor_orig[30:72, 20:52] = True
        # Shadow runs from caster leftward OUT of the original picture (x=40) into the extended strip (x=10..70)
        shadow_ext = (xx >= 10) & (xx < 72) & (yy >= 58) & (yy < 90)
        source[shadow_ext, :3] = np.rint(plate[shadow_ext, :3] * [0.5, 0.54, 0.60])
        source[30:72, pad_l + 20:pad_l + 52, :3] = [160, 60, 50]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "ext_res"
            dest.mkdir()
            Image.fromarray(source).save(root / "ext_source.png")
            Image.fromarray(plate).save(root / "ext_empty.png")
            Image.fromarray(actor_orig.astype(np.uint8) * 255).save(root / "orig_matte.png")
            self._save_plain(root, source, np.pad(actor_orig, ((0, 0), (pad_l, 0))), shadow_ext)
            elements = save_elements([{"name": "bench", "role": "object", "mask": actor_orig}], root, size=(w_orig, h))
            step = {
                "engine": "joined_edit", "effect": "shadow",
                "input": str(root / "ext_source.png"), "clean_plate": str(root / "ext_empty.png"),
                "elements": str(elements), "removed_caster": "bench",
                "caster_matte": str(root / "orig_matte.png"),
                "plain_plate": str(root / "plain.png"), "plain_matte": str(root / "orig_matte.png"),
                "extend_pad": [pad_l, 0, 0, 0],
            }
            validate(step)
            ls_path = run(step, dest, Path, None)
            ls = layerset.load(ls_path)
            self.assertEqual((ls.width, ls.height), (w_ext, h))
            self.assertEqual(ls.tree["picture"], [pad_l, 0, w_ext, h])
            # Oversized shadow layer actually extends into x < pad_l (outside original picture)
            sh = ls.get("shadow").rgba
            self.assertGreater(int((sh[:, :pad_l, 3] > 20).sum()), 200)

    def test_optional_outputs_prevent_post_success_crash_in_dispatch(self):
        import os
        import subprocess
        import registry

        spec_outputs = registry.outputs({"kind": "layershadow", "engine": "joined_edit"})
        for opt in ("touching_outline.png", "matched_draft.png", "join_weight.png", "plain_matte.png"):
            self.assertTrue(spec_outputs[opt].get("optional"), opt)

        root_repo = Path(__file__).resolve().parents[2]
        scratch = root_repo / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        source, plate, actor, shadow = scene()
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            d = Path(directory)
            Image.fromarray(source).save(d / "source.png")
            Image.fromarray(plate).save(d / "clean.png")
            Image.fromarray(actor.astype(np.uint8) * 255).save(d / "matte.png")
            self._save_plain(d, source, actor, shadow)
            (d / "masks").mkdir()
            Image.fromarray(actor.astype(np.uint8) * 255).save(d / "masks/caster.png")
            parts = {
                "schema": "artpipe.segment/1", "size": [source.shape[1], source.shape[0]], "image": "source.png",
                "parts": [{"name": "caster", "found": True, "mask": "masks/caster.png"}],
            }
            (d / "parts.json").write_text(json.dumps(parts), encoding="utf-8")
            rel = lambda name: (d / name).relative_to(root_repo).as_posix()
            home = d / "home"          # it runs a job, so not in the installation
            home.mkdir()
            # 1) Normal joined_edit writes no touching_outline.png -> must succeed (ok=True)
            # 2) measure_only=true writes no matched_draft.png -> must succeed (ok=True)
            job = json.dumps({"steps": [
                {"id": "sh_ok", "kind": "layershadow", "engine": "joined_edit",
                 "input": rel("source.png"), "clean_plate": rel("clean.png"),
                 "elements": rel("parts.json"), "removed_caster": "caster",
                 "caster_matte": rel("matte.png"), "plain_plate": rel("plain.png"), "plain_matte": rel("matte.png")},
                {"id": "sh_mo", "kind": "layershadow", "engine": "joined_edit", "measure_only": True,
                 "input": rel("source.png"), "clean_plate": "@sh_ok/clean.png",
                 "elements": rel("parts.json"), "removed_caster": "caster",
                 "caster_matte": rel("matte.png"), "plain_plate": rel("plain.png"), "plain_matte": rel("matte.png")},
            ]})
            done = subprocess.run(
                [sys.executable, "-B", str(root_repo / "art.py"), "run", job],
                capture_output=True, text=True, cwd=root_repo,
                env={**os.environ, "ARTPIPE_HOME": str(home)},
            )
            ans = json.loads(done.stdout)
            self.assertTrue(ans.get("ok"), ans)
            run_dir = (home / ans["manifest"]).parent
            self.assertFalse((run_dir / "sh_ok/touching_outline.png").exists())
            self.assertFalse((run_dir / "sh_mo/matched_draft.png").exists())

    def test_segment_parts_multipart_caster_and_neighbours_list(self):
        from capabilities.layershadow.plan import inputs as ls_inputs, validate
        from capabilities.layershadow.run import run
        import registry

        source, plate, actor, shadow = scene()
        h, w = actor.shape
        yy, xx = np.indices((h, w))
        # Split the caster into two parts (body + held frame) and add two neighbour masks
        body = actor & (xx < 46)
        held = actor & (xx >= 44)
        nb1 = (xx >= 5) & (xx < 20) & (yy >= 10) & (yy < 40)
        nb2 = (xx >= 135) & (xx < 155) & (yy >= 10) & (yy < 45)
        source[nb1, :3] = [140, 70, 50]
        source[nb2, :3] = [50, 90, 150]
        # Slightly shift neighbours in the raw removal draft to verify neighbours list protects both!
        draft = plate.copy()
        draft[nb1, :3] = [200, 200, 200]
        draft[nb2, :3] = [200, 200, 200]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "masks").mkdir()
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(draft).save(root / "draft.png")
            Image.fromarray(actor.astype(np.uint8) * 255).save(root / "matte.png")
            for name, m in (("body", body), ("held_frame", held), ("nb1", nb1), ("nb2", nb2)):
                Image.fromarray(m.astype(np.uint8) * 255).save(root / f"masks/{name}.png")
            parts = {
                "schema": "artpipe.segment/1", "size": [w, h], "image": "source.png",
                "parts": [{"name": n, "found": True, "mask": f"masks/{n}.png"}
                          for n in ("body", "held_frame", "nb1", "nb2")],
            }
            self._save_plain(root, source, actor, shadow)
            (root / "parts.json").write_text(json.dumps(parts), encoding="utf-8")

            # (a) Multi-part removed_caster + neighbours as a list of part names from parts.json
            dest_names = root / "by_names"
            dest_names.mkdir()
            step_names = {
                "kind": "layershadow", "engine": "joined_edit",
                "input": str(root / "source.png"), "clean_plate": str(root / "draft.png"),
                "elements": str(root / "parts.json"),
                "removed_caster": ["body", "held_frame"],
                "neighbours": ["nb1", "nb2"],
                "caster_matte": str(root / "matte.png"),
                "plain_plate": str(root / "plain.png"), "plain_matte": str(root / "matte.png"),
            }
            validate(step_names)
            self.assertEqual(list(ls_inputs(step_names)), [])
            ls_path = run(step_names, dest_names, Path, None)
            self.assertTrue(ls_path.exists())
            clean = np.asarray(Image.open(dest_names / "clean.png").convert("RGBA"))
            np.testing.assert_array_equal(clean[nb1], source[nb1])
            np.testing.assert_array_equal(clean[nb2], source[nb2])
            facts = json.loads((dest_names / "shadows.json").read_text())
            self.assertEqual(facts["status"], "separated")

            # (b) neighbours as a list of image paths
            dest_paths = root / "by_paths"
            dest_paths.mkdir()
            step_paths = {
                **step_names,
                "neighbours": [str(root / "masks/nb1.png"), str(root / "masks/nb2.png")],
            }
            validate(step_paths)
            self.assertEqual(len(list(ls_inputs(step_paths))), 2)
            run(step_paths, dest_paths, Path, None)
            clean_p = np.asarray(Image.open(dest_paths / "clean.png").convert("RGBA"))
            np.testing.assert_array_equal(clean_p[nb1], source[nb1])
            np.testing.assert_array_equal(clean_p[nb2], source[nb2])

            # Validation uses the actual engine name (Mend 5) and describe names the guide and draft count
            with self.assertRaisesRegex(ValueError, "^joined_edit requires clean_plate, elements and removed_caster$"):
                validate({"engine": "joined_edit", "input": str(root / "source.png")})
            ls_info = registry.detail(registry.PLUGINS["layershadow"])
            self.assertEqual(ls_info.get("guide"), "tools/artpipe/capabilities/layershadow/README.md")
            self.assertIn("Inspect each movable shadow", ls_info.get("limitations", ""))
            self.assertIn("fails most on soft pale shadows", ls_info.get("limitations", ""))
            eng_enum = registry.PLUGINS["layershadow"]["options"]["engine"]["enum"]
            self.assertNotIn("whole_edit", eng_enum)
            self.assertNotIn("white_edit", eng_enum)

    def test_empty_shadow_always_has_explanatory_note_in_words(self):
        from capabilities.layershadow.run import run, warnings as ls_warnings

        source, plate, actor, _ = scene()
        # No shadow at all: source == plate everywhere outside the caster
        no_shadow_src = plate.copy()
        no_shadow_src[actor, :3] = [80, 120, 60]
        plain_no_shadow = np.full_like(no_shadow_src, 240)
        plain_no_shadow[..., 3] = 255
        plain_no_shadow[actor, :3] = [80, 120, 60]

        # 1. plain_plate with zero darkened shadow pixels
        _, f_plain = separate_joined(
            no_shadow_src, plate, actor, caster_matte=actor, role="shadow",
            plain_plate=plain_no_shadow, plain_matte=actor.astype(np.float32),
        )
        self.assertEqual(f_plain["status"], "not done")
        self.assertEqual(f_plain["effect_pixels"], 0)
        p_notes = f_plain["effects"]["shadow"]["plain_ground"]["notes"]
        self.assertTrue(any("empty shadow:" in n and "plain_plate" in n for n in p_notes), p_notes)
        self.assertTrue(any("empty shadow:" in n for n in f_plain["notices"]), f_plain["notices"])

        # 2. plain_plate with a dark patch that does NOT touch the caster
        plain_far = plain_no_shadow.copy()
        plain_far[10:25, 130:150, :3] = 100
        _, f_far = separate_joined(
            no_shadow_src, plate, actor, caster_matte=actor, role="shadow",
            plain_plate=plain_far, plain_matte=actor.astype(np.float32),
        )
        self.assertEqual(f_far["status"], "not done")
        far_notes = f_far["effects"]["shadow"]["plain_ground"]["notes"]
        self.assertTrue(any("did not touch the caster" in n for n in far_notes), far_notes)

        # 3. joined_edit without plain_plate when source == clean_plate outside caster
        _, f_direct = separate_joined(
            no_shadow_src, plate, actor, caster_matte=actor, role="shadow",
        )
        self.assertEqual(f_direct["status"], "not done")
        self.assertTrue(any("empty shadow:" in n for n in f_direct["notices"]), f_direct["notices"])

        # 4. CPU engine on a picture with no shadow writes explanatory notice in shadows.json & warnings()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "cpu_empty"
            dest.mkdir()
            Image.fromarray(no_shadow_src).save(root / "source.png")
            step = {"engine": "cpu", "input": str(root / "source.png")}
            run(step, dest, Path, None)
            doc = json.loads((dest / "shadows.json").read_text())
            self.assertEqual(doc["status"], "no_cast_shadow")
            self.assertTrue(any("empty shadow:" in n for n in doc.get("notices", [])), doc)
            self.assertTrue(ls_warnings(step, dest))


if __name__ == "__main__":
    unittest.main()
