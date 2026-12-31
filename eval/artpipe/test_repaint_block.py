"""Comprehensive fast unit tests for Building Block 6 (`repaint`, including `extend`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))

import capabilities.repaint.plan as repaint_plan
import capabilities.repaint.run as repaint_run
import design_views
import registry
import repaint
from picture_choice import made_by  # noqa: E402


def _make_textured_rgba(w: int = 128, h: int = 128, *, alpha: bool = True) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip(90 + 45 * np.sin(xx / 9.0) + 20 * np.cos(yy / 11.0), 0, 255).astype(np.uint8)
    g = np.clip(110 + 35 * np.cos(xx / 10.0) + 25 * np.sin(yy / 8.0), 0, 255).astype(np.uint8)
    b = np.clip(140 + 30 * np.sin((xx + yy) / 12.0), 0, 255).astype(np.uint8)
    if not alpha:
        return Image.fromarray(np.stack([r, g, b], axis=-1), "RGB")
    a = np.full((h, w), 255, dtype=np.uint8)
    a[:10, :] = 0
    a[10:18, :] = ((yy[10:18, :] - 10) * 31).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b, a], axis=-1), "RGBA")


def _fake_render_factory(out_dir: Path, *, shift_rgb=(12, -8, 10)):
    calls = []

    def _render(graph):
        calls.append(graph)
        load_paths = [
            node["inputs"]["image"]
            for node in graph.values()
            if node["class_type"] == "LoadImage" and "mask" not in str(node["inputs"]["image"]).lower()
        ]
        # Infer target output size from EmptyFlux2LatentImage, EmptySD3LatentImage, or source.png
        w, h = 128, 128
        for node in graph.values():
            if node["class_type"] in ("EmptyFlux2LatentImage", "EmptySD3LatentImage", "EmptyLatentImage"):
                w = int(node["inputs"]["width"])
                h = int(node["inputs"]["height"])
                break
        else:
            if load_paths and Path(load_paths[0]).is_file():
                with Image.open(load_paths[0]) as src_im:
                    w, h = src_im.size
        if load_paths and Path(load_paths[0]).is_file():
            with Image.open(load_paths[0]) as src_im:
                arr = np.asarray(src_im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.int16)
        else:
            arr = np.full((h, w, 3), 120, dtype=np.int16)
        arr[..., 0] = np.clip(arr[..., 0] + shift_rgb[0], 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] + shift_rgb[1], 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] + shift_rgb[2], 0, 255)
        out_path = out_dir / f"render-{len(calls):02d}.png"
        Image.fromarray(arr.astype(np.uint8), "RGB").save(out_path)
        return out_path

    return _render, calls


class TestRepaintBlock(unittest.TestCase):
    def test_sdxl_fill_uses_surroundings_diffusion_and_keeps_source_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = np.full((129, 161, 4), (50, 128, 80, 255), np.uint8)
            source[40:85, 55:105, :3] = (220, 0, 0)
            Image.fromarray(source).save(root / "picture.png")
            step = {"id": "fill", "kind": "repaint", "method": "fill", "engine": "sdxl", "seed": 2,
                    "input": "picture.png", "box": [55, 40, 105, 85], "prompt": "green cloth",
                    "strength": 0.57, "work_pixels": 128 * 128}
            repaint.set_method(step)
            render, graphs = _fake_render_factory(root)
            result = repaint.run_repaint(step, root, root.joinpath, render)
            graph = {node["class_type"]: node["inputs"] for node in graphs[0].values()}
            self.assertIn("SetLatentNoiseMask", graph)
            self.assertIn("DifferentialDiffusion", graph)
            self.assertNotIn("VAEEncodeForInpaint", graph)
            self.assertEqual(graph["KSampler"]["denoise"], 0.57)
            staged = np.asarray(Image.open(root / "crop/source.png"))
            np.testing.assert_array_equal(staged[staged.shape[0]//2, staged.shape[1]//2], [50, 128, 80])
            mask = np.asarray(Image.open(root / "mask.png"))
            np.testing.assert_array_equal(np.asarray(Image.open(result))[mask == 0], source[mask == 0])
            report = json.loads((root / "paste.json").read_text())
            self.assertIn("join", report["fill"])

    def test_mask_growth_does_not_switch_source_fill_to_grey_encoding(self):
        job = {"kind": "inpaint", "engine": "sdxl", "method": "fill", "mask": "mask.png",
               "input": "source.png", "prompt": "continue the background", "grow": 4, "denoise": .9}
        step = repaint.repair_recipe(job)
        self.assertEqual((step | repaint.block_defaults(step, "sdxl"))["inpaint_latent"], "noise_mask")
        self.assertEqual(repaint.repair_recipe({**job, "method": "paint"})["inpaint_latent"], "vae_inpaint")

    def test_registered_draft_prefills_only_the_masked_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (96, 80), (50, 128, 80)).save(root / "picture.png")
            Image.new("RGB", (96, 80), (20, 30, 220)).save(root / "draft.png")
            step = {"id": "fill", "kind": "repaint", "method": "fill", "engine": "sdxl", "seed": 2,
                    "input": "picture.png", "fill_draft": "draft.png", "box": [24, 18, 70, 60],
                    "prompt": "cloth", "strength": 0.35, "work_pixels": 96 * 80}
            render, graphs = _fake_render_factory(root)
            repaint.run_repaint(step, root, root.joinpath, render)
            im = Image.open(root / "crop/source.png")
            self.assertEqual(im.getpixel((im.width//2, im.height//2)), (20, 30, 220))
            self.assertEqual(im.getpixel((0, 0)), (50, 128, 80))
            Image.new("RGB", (7, 5)).save(root / "draft.png")
            with self.assertRaisesRegex(ValueError, "must have the source image"):
                repaint.run_repaint(step, root, root.joinpath, render)
            self.assertEqual(len(graphs), 1)

    def test_mask_ramps_are_inward_and_outpaint_keeps_unpadded_sides(self):
        raw = np.zeros((9, 11), np.uint8)
        raw[2:7, 2:9] = 255
        mask = Image.fromarray(raw)
        self.assertEqual(np.asarray(repaint.soften(mask, 2))[4].tolist(), [0, 0, 66, 189, 255, 255, 255, 189, 66, 0, 0])
        self.assertEqual(np.asarray(repaint.ramp(mask, 3))[4].tolist(), [0, 0, 85, 170, 255, 255, 255, 170, 85, 0, 0])
        edit, blend = repaint.outpaint_masks((8, 7), (3, 0, 0, 2), overlap=1, feather=2)
        self.assertEqual((edit.size, blend.size), ((11, 9), (11, 9)))
        self.assertEqual(np.asarray(edit)[0].tolist(), [255] * 4 + [0] * 7)
        self.assertEqual(np.asarray(blend)[0].tolist(), [255, 255, 189, 66] + [0] * 7)
        self.assertEqual(np.asarray(blend)[:, -1].tolist(), [0] * 6 + [66, 189, 255])
        with self.assertRaisesRegex(ValueError, "feather must fit each padded side"):
            repaint.outpaint_masks((8, 7), (1, 0, 0, 0), overlap=0, feather=2)

    def test_selection_subtracts_protection_and_uses_segmented_element(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.png"
            protect = root / "protect.png"
            segment_mask = Image.new("L", (12, 8))
            segment_mask.paste(255, (2, 1, 10, 7))
            protection = Image.new("L", segment_mask.size)
            protection.paste(255, (7, 0, 12, 8))
            protection.save(protect)
            with mock.patch.object(repaint, "resolve_element_mask", return_value=segment_mask) as resolve:
                result = repaint.resolve_selection(
                    {"input": str(source), "element": "panel", "element_grow": 2, "protect": str(protect)},
                    Path, segment_mask.size, dest=root,
                )
            resolve.assert_called_once_with(source, "panel", root, grow=2, predictor=None)
            self.assertEqual(result.getbbox(), (2, 1, 7, 7))
            mask_path = root / "mask.png"
            segment_mask.save(mask_path)
            result = repaint.resolve_selection({"mask": str(mask_path), "protect": str(protect)}, Path, segment_mask.size)
            self.assertEqual(result.getbbox(), (2, 1, 7, 7))

    def test_named_openings_need_explicit_protection_and_survive_paste(self):
        source = Image.new("RGBA", (100, 100), "#824431")
        draw = ImageDraw.Draw(source)
        draw.rectangle((24, 28, 38, 70), fill="#e4dac6")   # visible backdrop
        draw.rectangle((61, 28, 75, 70), fill="#e4dac6")   # same shade, a bright stripe on the subject
        fresh = Image.new("RGBA", source.size, "#22706d")
        guessed = Image.new("L", source.size)
        ImageDraw.Draw(guessed).rectangle((16, 14, 83, 85), fill=255)
        chosen = Image.new("L", source.size)
        ImageDraw.Draw(chosen).rectangle((24, 28, 38, 70), fill=255)
        step = {"id": "panel", "kind": "repaint", "input": "picture.png", "element": "panel",
                "method": "surface", "prompt": "Repaint the panel in teal enamel.", "seed": 7}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source.save(root / "picture.png")
            chosen.save(root / "openings.png")
            # Simulate a named SAM selection that covers both the real opening and the stripe.
            with mock.patch.object(repaint, "resolve_element_mask", return_value=guessed):
                default = repaint.resolve_selection(step, lambda p: root / p, source.size, dest=root)
                explicit = {**step, "protect": "openings.png"}
                protected = repaint.resolve_selection(explicit, lambda p: root / p, source.size, dest=root)
            self.assertEqual(default.tobytes(), guessed.tobytes())
            import main
            with (mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"),
                  mock.patch.object(repaint, "missing_model_note", return_value="helper missing")):
                plan = main.plan({"steps": [step]})
                covered = main.plan({"steps": [explicit]})
            advice = plan["selection_notes"]["panel"]
            self.assertIn("protect", advice)
            self.assertEqual(registry.detail(registry.PLUGINS["repaint"])["conditions"]["openings"], advice)
            self.assertNotIn("selection_notes", covered)
            self.assertIn("panel: helper missing", plan["warnings"])
            self.assertFalse(any("openings" in warning for warning in plan["warnings"]))
            result = np.asarray(repaint.paste_layer(source, fresh, repaint.soften(protected, 4)))
            old = np.asarray(source)
            self.assertTrue(np.array_equal(result[28:71, 24:39], old[28:71, 24:39]))
            self.assertFalse(np.array_equal(result[28:71, 61:76], old[28:71, 61:76]))
            (root / "paste.json").write_text(json.dumps({"selection_note": advice, "model_note": "helper missing"}))
            self.assertEqual(repaint.warnings(root), ["helper missing"])

    def test_reference_same_crop_uses_scaled_source_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = root / "reference.png"
            output = root / "crop.png"
            pixels = np.zeros((64, 120, 4), np.uint8)
            pixels[..., 0] = np.arange(120, dtype=np.uint8)
            pixels[..., 1] = np.arange(64, dtype=np.uint8)[:, None]
            pixels[..., 3] = 198
            Image.fromarray(pixels).save(reference)
            path, report = repaint.cut_reference(
                reference, "same", (60, 32), (7, 5, 18, 17), (5, 3, 23, 19), (36, 32), output, Path,
            )
            self.assertEqual(path, output)
            self.assertEqual(report, {"mode": "same", "box": [10, 6, 46, 38], "size": [36, 32], "scale": 2.0})
            with Image.open(path) as cropped:
                np.testing.assert_array_equal(np.asarray(cropped), pixels[6:38, 10:46])

    def test_paste_patch_uses_rectangular_box_and_binary_mask(self):
        source = Image.new("RGB", (11, 10), (7, 20, 90))
        patch = Image.new("RGB", (3, 2), (150, 80, 15))
        mask = np.array([[False, True, True], [False, True, False]])
        result = repaint.paste_patch(source, patch, [5, 4, 8, 6], mask, feather=0)
        expected = np.asarray(source).copy()
        expected[4:6, 5:8][mask] = (150, 80, 15)
        np.testing.assert_array_equal(np.asarray(result), expected)

    def test_leak_measure_removes_global_drift_and_ignores_single_pixels(self):
        mask = Image.new("L", (64, 64))
        mask.paste(255, (24, 24, 40, 40))
        before = Image.new("RGB", mask.size, (100, 110, 120))
        after = Image.new("RGB", mask.size, (105, 115, 125))
        after.paste((195, 115, 125), (0, 0, 8, 4))
        after.putpixel((63, 63), (230, 115, 125))
        self.assertEqual(repaint.measure_leak(after, before, mask), {
            "leak_share": .0088, "outside_share": .0088, "border_share": 0.0, "leak_pixels": 32,
        })
        self.assertEqual(repaint.measure_leak(after, before, Image.new("L", mask.size, 255)), {
            "leak_share": 0.0, "outside_share": 0.0, "border_share": 0.0, "leak_pixels": 0,
        })
        after.paste((195, 115, 125), (8, 0, 9, 2))
        self.assertEqual(repaint.measure_leak(after, before, mask)["outside_share"], .0094)

    def test_repaint_validation_preserves_engine_specific_constraints(self):
        base = {"kind": "repaint", "engine": "zimage", "mask": "mask.png"}
        with self.assertRaises(ValueError) as raised:
            repaint.check_repaint_capabilities({**base, "cfg": 2.5})
        payload = raised.exception.unsupported_payload
        self.assertEqual(payload["unsupported"]["field"], "cfg")
        self.assertEqual(payload["facts"], "Z-Image Turbo repairs require cfg=1.0.")
        self.assertEqual(payload["alternatives"], [{"engine": "sdxl", "support": "native"}])
        self.assertEqual(repaint.check_repaint_capabilities({**base, "cfg": 1.0})["engine"], "zimage")
        with self.assertRaisesRegex(ValueError, "differential needs inpaint_latent noise_mask"):
            repaint.check_repaint_capabilities({
                **base, "engine": "sdxl", "differential": 8, "inpaint_latent": "vae_inpaint",
            })
        with self.assertRaisesRegex(ValueError, "control_type and control_strength"):
            repaint.validate_zimage({**base, "engine": "sdxl", "control_strength": .5})
        with self.assertRaisesRegex(ValueError, "control_strength is 0 to 2"):
            repaint.validate_zimage({**base, "control_strength": -.1})

    def test_crop_validation_accepts_zero_limits_and_rejects_ambiguous_references(self):
        base = {"kind": "repaint", "mask": "mask.png", "references": ["reference.png"]}
        repaint.validate_crop_options({**base, "crop_context": 4, "max_leak": 0, "check_paste": {"seam_band": 0}})
        repaint.validate_crop_options({**base, "reference_crops": "same"})
        repaint.validate_crop_options({**base, "reference_crops": [{"box": [0, 0, 20, 20], "mirror": True}]})
        repaint_plan.validate({**base, "engine": "sdxl", "prompt": "polish", "paste_limits": {"seam_mean": 1.0}})
        repaint.validate_crop_options({**base, "match_edge": 64})
        for overrides, message in (
            ({"crop_context": 4.1}, "crop_context is a fraction"),
            ({"reference_crops": [{"box": [0, 0, 20, 20], "mirror": 1}]}, "mirror must be boolean"),
            ({"reference_crops": [{"box": [0, 0, 20, 20], "mask": "mask.png"}]}, "exactly one"),
            ({"max_leak": 1.01}, "max_leak is a fraction from 0 to 1 and needs crop_context"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                repaint.validate_crop_options({**base, **overrides})

    def test_zimage_gray_control_wires_detector_and_latent_mask(self):
        base = {"kind": "inpaint", "mode": "inpaint", "engine": "zimage", "prompt": "repair", "seed": 17}
        graph = repaint.repair_graph({**base, "control_type": "gray", "control_strength": .7}, Path("fixture"))
        nodes = {key: node for key, node in graph.items()}
        ctrl = next(node["inputs"] for node in nodes.values() if node["class_type"] == "ZImageFunControlnet")
        self.assertEqual(ctrl["strength"], .7)
        patch_node = nodes[ctrl["model_patch"][0]]
        self.assertEqual(patch_node["class_type"], "ModelPatchLoader")
        self.assertEqual(patch_node["inputs"]["name"], repaint.ZIMAGE_PATCH)
        mask = nodes[ctrl["mask"][0]]
        self.assertEqual((mask["class_type"], mask["inputs"]["channel"]), ("ImageToMask", "red"))
        self.assertEqual(Path(nodes[mask["inputs"]["image"][0]]["inputs"]["image"]).name, "mask.png")
        gray = nodes[ctrl["image"][0]]
        self.assertEqual(gray["class_type"], "MaskToImage")
        self.assertEqual(nodes[gray["inputs"]["mask"][0]]["inputs"]["channel"], "green")
        latent = next(node["inputs"] for node in nodes.values() if node["class_type"] == "SetLatentNoiseMask")
        self.assertEqual(latent["mask"], ctrl["mask"])

    def test_preflight_forwards_identity_sampling_and_extend_defaults(self):
        with (mock.patch("visual.visual", return_value={"graph": "edit"}) as build,
              mock.patch.object(repaint, "block_defaults", return_value={})):
            graph = repaint.preflight_graph({
                "id": "repair", "kind": "repaint", "engine": "klein", "input": "source.png", "mask": "mask.png",
                "prompt": "retain shape", "seed": 27, "steps": 6, "references": ["ref.png"],
            })
        self.assertEqual(graph, {"graph": "edit"})
        self.assertEqual(build.call_args.args[0], {
            "id": "repair", "kind": "edit", "engine": "klein", "input": "source.png", "prompt": "retain shape",
            "seed": 27, "size": [1024, 1024], "steps": 6, "references": ["ref.png"],
        })
        with (mock.patch.object(repaint, "_installed_controlnet", return_value=False),
              mock.patch.object(repaint, "repair_graph", return_value={"graph": "extend"}) as build):
            graph = repaint.preflight_graph({
                "kind": "repaint", "engine": "sdxl", "input": "source.png", "pad": [16, 0, 0, 0],
                "prompt": "extend", "seed": 19, "control_type": "pose",
            })
        self.assertEqual(graph, {"graph": "extend"})
        self.assertEqual(build.call_args.args[0], {
            "id": "repaint_preflight", "kind": "outpaint", "mode": "outpaint", "engine": "sdxl",
            "input": "source.png", "prompt": "extend", "seed": 19, "prefill": "reflect", "control_type": "pose",
        })

    def test_promoted_tuned_metadata_and_mask_threshold_survive_boundary_values(self):
        with mock.patch("model_profiles.load_tuned_profile", return_value={
            "promoted": True, "recommended_settings": {"steps": 19}, "confidence": .73,
        }):
            self.assertEqual(repaint.tuned_profile_record({"engine": "sdxl", "model": "example"}), {
                "profile_id": "example", "promoted": True, "recommended_settings": {"steps": 19}, "confidence": .73,
            })
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = Image.new("RGB", (3, 2), (54, 90, 124))
            mask = Image.new("L", source.size)
            mask.putdata([0, 127, 128, 129, 254, 255])
            repaint.write_inpaint_control(root, source, mask)
            with Image.open(root / "inpaint_control.png") as result:
                np.testing.assert_array_equal(np.asarray(result).reshape(-1, 3), [(54, 90, 124)] * 2 + [(0, 0, 0)] * 4)

    def test_klein_latent_graph_trims_the_requested_denoise_schedule(self):
        graph = repaint.repair_graph({
            "kind": "repaint", "engine": "klein", "latent_mask": True, "prompt": "repair brass",
            "seed": 29, "strength": .6, "source_reference": False, "steps": 7,
        }, Path("fixture"))
        sample = next(node["inputs"] for node in graph.values() if node["class_type"] == "SamplerCustomAdvanced")
        self.assertEqual(sample["sigmas"][1], 1)
        split = graph[sample["sigmas"][0]]
        self.assertEqual(split["class_type"], "SplitSigmasDenoise")
        self.assertEqual(split["inputs"]["denoise"], .6)
        self.assertEqual(graph[split["inputs"]["sigmas"][0]]["inputs"], {"steps": 7, "width": 1024, "height": 1024})

    def test_seam_band_measures_added_boundary_colour_step(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[12:52, 12:52] = True
        before = np.zeros((64, 64, 3), dtype=np.float32)
        after = before.copy()
        after[mask, 0] = 12.0
        self.assertEqual(repaint.seam_band(after, before, mask, 2), {"seam_band": 12.0, "seam_band_share": 1.0})
        self.assertEqual(repaint.seam_band(after, after, mask, 2), {"seam_band": 0.0, "seam_band_share": 0.0})
        after[mask, 0] = 6.0
        self.assertEqual(repaint.seam_band(after, before, mask, 2), {"seam_band": 6.0, "seam_band_share": 0.0})
        after[mask, 0] = 6.54321
        self.assertEqual(repaint.seam_band(after, before, mask, 2), {"seam_band": 6.543, "seam_band_share": 1.0})

    def test_portrait_composite_writes_full_image_and_blink_overlay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = Image.new("RGBA", (6, 4), (8, 42, 63, 155))
            raw = root / "raw.png"
            Image.new("RGB", (3, 2), (56, 80, 123)).save(raw)
            mask = Image.new("L", source.size)
            mask.paste(255, (1, 1, 5, 3))
            outside = np.asarray(mask) == 0

            def drift(a, b, pixels):
                return {"changed": int(np.any(np.asarray(a)[pixels] != np.asarray(b)[pixels], axis=1).sum())}

            final, raw_outside, protected = repaint.portraitset_paste(
                source, raw, mask, alpha=source.getchannel("A"), outside=outside,
                dest_file=root / "final.png", blink_dest=root / "blink.png", drift_fn=drift,
            )
            self.assertEqual(raw_outside, {"changed": 16})
            self.assertTrue(protected)
            with Image.open(root / "final.png") as saved:
                np.testing.assert_array_equal(np.asarray(saved), np.asarray(final))
                self.assertEqual(saved.getpixel((1, 1)), (56, 80, 123, 155))
                self.assertEqual(saved.getpixel((0, 0)), (8, 42, 63, 155))
            with Image.open(root / "blink.png") as saved:
                np.testing.assert_array_equal(np.asarray(saved.getchannel("A")), np.asarray(mask))

    def test_emulated_repaint_and_extension_forward_edit_options(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "source.png"
            Image.new("RGB", (48, 64), (90, 110, 130)).save(src)
            edit_calls = []
            reference = "@prior:source/primary"

            def resolve_input(value):
                return src if value == reference else Path(value)

            def edit(job, work, resolve, render):
                edit_calls.append(job)
                path = work / "edited.png"
                Image.new("RGB", job["size"], (100, 120, 140)).save(path)
                return path

            shared = {
                "id": "fixture", "kind": "repaint", "engine": "qwenedit", "input": reference, "seed": 17,
                "prompt": "polish metal", "steps": 9, "lora_weight": .55, "use_tuned_profile": False,
                "work_pixels": 4096,
            }
            render = mock.Mock()
            with mock.patch("visual.visual", side_effect=edit):
                for name, selection in (
                    ("crop", {"box": [10, 15, 34, 39], "ramp": 4}),
                    ("extend", {"pad": [8, 0, 0, 0], "overlap": 2, "feather": 0}),
                ):
                    dest = root / name
                    dest.mkdir()
                    result = repaint.run_repaint({**shared, **selection}, dest, resolve_input, render)
                    report = json.loads((dest / "paste.json").read_text())
                    self.assertEqual(report["outside_changed"], 0)
                    with Image.open(result) as after:
                        self.assertEqual(after.getpixel((25, 50)), (90, 110, 130, 255))
                        if name == "crop":
                            self.assertEqual(report["ramp"], 4)
                            self.assertEqual(after.getpixel((22, 27)), (100, 120, 140, 255))
                        else:
                            self.assertEqual(report["overlap"], 2)
                            # the model came out 10 lighter everywhere: next to the edge that step is taken out
                            self.assertEqual(after.getpixel((7, 45)), (90, 110, 130, 255))
                            self.assertLess(after.getpixel((0, 45))[0], 95)
            self.assertEqual(len(edit_calls), 2)
            render.assert_not_called()
            for job in edit_calls:
                self.assertEqual((job["kind"], job["steps"], job["lora_weight"], job["use_tuned_profile"]),
                                 ("edit", 9, .55, False))

    @mock.patch.object(repaint, "_installed_unet", return_value=True)
    def test_a_line_mask_leaves_nothing_of_the_mark(self, _):
        """A crease three pixels wide under a thin mask: the model never sees it and no blend brings it back."""
        clean = _make_textured_rgba(alpha=False)
        worn, mask = clean.copy(), Image.new("L", clean.size)
        ImageDraw.Draw(worn).line((4, 60, 124, 70), fill=(250, 245, 235), width=3)
        ImageDraw.Draw(mask).line((4, 60, 124, 70), fill=255, width=7)
        truth, hole = np.asarray(clean, np.int16), np.asarray(mask) > 0
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            worn.save(dest / "worn.png")
            mask.save(dest / "worn-mask.png")
            render, graphs = _fake_render_factory(dest, shift_rgb=(0, 0, 0))
            step = {"kind": "repaint", "engine": "sdxl", "input": "worn.png", "mask": "worn-mask.png", "seed": 1,
                    "prompt": "Repair the scratch."}
            out = repaint.run_repaint(step, dest, lambda p: dest / p if not Path(p).is_absolute() else Path(p), render)
            result = np.asarray(Image.open(out).convert("RGB"), np.int16)
            doc = json.loads((dest / "paste.json").read_text())
            self.assertLess(np.abs(result - truth)[hole].mean(), 6)
            self.assertTrue((result == np.asarray(worn, np.int16))[~hole].all())
            texts = [n["inputs"]["text"] for n in graphs[0].values() if n["class_type"] == "CLIPTextEncode"]
            self.assertIn(step["prompt"], texts)
            self.assertEqual(repaint.warnings(dest), [])
            self.assertIn("fill", doc["mend"])
            self.assertEqual(doc["outside_changed"], 0)

    def test_method_never_guesses_from_prompt_words_and_works_in_any_language(self):
        import choice
        made = "One teapot made of solid granite, coloured teal, matching the surrounding light"

        def way(prompt, **more):
            step = {"id": "a", "kind": "repaint", "mask": "@m", "prompt": prompt, **more}
            picked = repaint.choose_method(step)
            repaint.set_method(step)
            return step, picked, repaint.way_note(step)

        for kind in ("repaint", "inpaint", "repair"):
            for prompt in ("A deep crack in the wall", "Remove the hat", "aus gehämmertem Kupfer", "叩いた銅製にする"):
                step, picked, note = way(prompt, kind=kind)
                self.assertIsNone(picked)
                self.assertNotIn("method", step)
                self.assertIsNone(note)
                self.assertTrue(repaint.needs_method(step))
            # Missing method on a masked step stops choice.settle identically in English, German, and Japanese.
            for prompt in ("made of hammered copper", "aus gehämmertem Kupfer", "叩いた銅製にする"):
                doc = {"steps": [{"id": "a", "kind": kind, "input": "i.png", "mask": "m.png", "prompt": prompt, "seed": 1}]}
                answer, _, _ = choice.settle(doc, lambda: None)
                self.assertEqual(answer["code"], "choose_method")
                self.assertEqual(answer["field"], "method")
                self.assertEqual(set(answer["choices"]), set(repaint.METHODS))
        # Paint-only options or non-Klein engine imply paint without asking.
        self.assertFalse(repaint.needs_method({"id": "a", "kind": "repaint", "mask": "m.png", "engine": "sdxl", "prompt": "x"}))
        self.assertFalse(repaint.needs_method({"id": "a", "kind": "repaint", "mask": "m.png", "strength": 0.6, "prompt": "x"}))
        self.assertFalse(repaint.needs_method({"id": "a", "kind": "repaint", "pad": [8, 0, 0, 0], "prompt": "x"}))
        self.assertTrue(repaint.needs_method({"id": "a", "kind": "repaint", "mask": "m.png", "engine": "klein", "prompt": "x"}))
        self.assertIn("Goal edit", way("A watercolor", kind="img2img")[2])
        self.assertIsNone(way("A watercolor", kind="img2img", denoise=.3)[2])
        for method, words in (("fill", "is a hole in the picture"), ("mend", "Repair the damaged spot"), ("surface", "exact shape"),
                              ("reshape", "Keep everything else")):
            for kind in ("repaint", "inpaint"):
                step, _, note = way(made, kind=kind, method=method)
                self.assertEqual((step["engine"], step["prompt"], note), ("klein", made, None))
                self.assertIn(made + ".", repaint.worded(step))
                self.assertIn(words, repaint.worded(step))
                self.assertEqual(repaint.worded({**step, "added_words": False}), made)
        for more, said in (({"engine": "sdxl"}, "runs on engine klein"), ({"strength": .5}, "strength"), ({"latent_mask": True}, "latent_mask"),
                           ({"method": "wish"}, "must be one of"), ({"mask": None, "pad": [8, 8, 8, 8]}, "extension")):
            with self.assertRaisesRegex(ValueError, said):
                way(made, **{"method": "mend", **more})

    def test_repaint_remove_refuses_with_the_valid_edit_form(self):
        import main

        cases = (
            ({"mask": "m.png"}, {"remove_target": "m.png", "element": "name of the thing"}),
            ({"element": "hat"}, {"element": "hat"}),
            ({"box": [8, 8, 24, 24]}, {"box": [8, 8, 24, 24]}),
            ({}, {"element": "name of the thing"}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (64, 64), (100, 120, 140)).save(root / "x.png")
            mask = Image.new("L", (64, 64))
            ImageDraw.Draw(mask).rectangle((8, 8, 23, 23), fill=255)
            mask.save(root / "m.png")
            with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"), \
                    mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []}):
                for target, expected in cases:
                    with self.subTest(target=target):
                        brief = {"goal": "repaint", "method": "remove", "input": "x.png",
                                 "prompt": "Retire le chapeau.", **target}
                        with self.assertRaisesRegex(ValueError, 'repaint has no method "remove"') as caught:
                            main.plan(brief, save="obsolete")
                        self.assertFalse((root / main.JOB_DIRECTORY / "obsolete.json").exists())
                        replacement = json.loads(str(caught.exception).split("plan this edit: ", 1)[1])
                        self.assertEqual({k: replacement[k] for k in expected}, expected)
                        self.assertEqual(replacement["prompt"], brief["prompt"])
                        self.assertEqual(replacement["input"], brief["input"])
                        result = main.plan(replacement)
                        self.assertTrue(result["ok"], result)
                        self.assertEqual([(step["kind"], step["operation"]) for step in result["steps"]],
                                         [("edit", "remove")])

    def test_saved_repaint_remove_is_refused_before_repainting(self):
        step = {"id": "old", "kind": "repaint", "method": "remove", "input": "missing.png"}
        with tempfile.TemporaryDirectory() as tmp:
            render = mock.Mock(side_effect=AssertionError("must not draw"))
            with self.assertRaisesRegex(ValueError, 'repaint has no method "remove"'):
                repaint.run_repaint(step, Path(tmp), Path, render)
            render.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_saved_mend_plan_is_unchanged(self):
        import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (64, 64), (100, 120, 140)).save(root / "in.png")
            mask = Image.new("L", (64, 64), 0)
            ImageDraw.Draw(mask).line((4, 32, 60, 32), fill=255, width=5)
            mask.save(root / "mask.png")
            brief = {
                "goal": "repaint", "input": "in.png", "mask": "mask.png",
                "prompt": "Repair the scratch", "method": "mend", "engine": "klein",
                "steps": 4, "sampler": "euler", "scheduler": "simple", "seed": 17,
            }
            original = dict(brief)
            with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"), \
                    mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []}):
                result = main.plan(brief, save="x10_mend_plan")
                self.assertTrue(result["saved"], result)
                saved = json.loads((root / main.JOB_DIRECTORY / "x10_mend_plan.json").read_text())
            self.assertEqual(saved, {
                "steps": [{
                    "id": "asset", "kind": "repaint", "seed": 17,
                    "input": "in.png", "mask": "mask.png", "prompt": "Repair the scratch",
                    "method": "mend", "engine": "klein", "steps": 4,
                    "sampler": "euler", "scheduler": "simple", "latent_mask": False,
                }],
                "briefs": {"asset": original},
            })

    def test_palette_validation_is_available_without_site_packages(self):
        import subprocess

        code = """import recolour
assert recolour.parse_palette([' #AA99Bb ']) == ['#aa99bb']
for bad in ('123456', '#fff', '#11223z', None):
    try:
        recolour.parse_palette([bad])
    except ValueError:
        continue
    raise AssertionError(bad)
"""
        subprocess.run([sys.executable, "-S", "-c", code], cwd=Path(repaint.__file__).parent, check=True)

    def test_palette_does_not_switch_an_old_paint_to_fill_or_surface(self):
        import main

        for prompt in ("A glass vase", "One vase made of glazed ceramic, coloured turquoise."):
            job = dict(kind="repaint", id="asset", input="$source", element="vase", seed=42,
                       intended_colours=["#357856"], prompt=prompt)
            for method in ("paint", "surface", "fill"):
                step = main.validate({"steps": [dict(job, method=method)]}, slots={})["steps"][0]
                self.assertEqual(step["prompt"], prompt)
                self.assertEqual(step["method"], method)
                self.assertEqual(step.get("engine", "sdxl"), "klein" if method != "paint" else "sdxl")

    def test_named_methods_accept_palette_colour_mode(self):
        for method in ("surface", "fill", "mend", "reshape"):
            with self.subTest(method=method):
                step = {"kind": "repaint", "method": method, "colour_mode": "lock"}
                repaint.set_method(step)
                self.assertEqual((step["engine"], step["latent_mask"], step["colour_mode"]),
                                 ("klein", False, "lock"))

    def test_surface_reports_when_a_requested_change_is_missing(self):
        old = Image.new("RGB", (80, 80), "#957052")
        mask = Image.new("L", old.size, 255)
        self.assertIn("almost unchanged", repaint.surface_check(old, old, mask)["note"])
        teal = Image.new("RGB", old.size, "#267b81")
        facts = repaint.surface_check(old, teal, mask)
        self.assertNotIn("note", facts)
        self.assertIn("visual review", facts["assessment"])

    def test_a_pale_rim_is_detected_without_discarding_whole_white_or_sky_edges(self):
        from PIL import ImageOps

        interior = Image.new("RGB", (240, 180), "#587946")
        source = ImageOps.expand(interior, border=(9, 11, 13, 7), fill="#fdfaf8")
        self.assertEqual(repaint.pale_rim(source), {"left": 9, "top": 11, "right": 13, "bottom": 7})
        self.assertFalse(repaint.pale_rim(Image.new("RGB", source.size, "white")))
        single = ImageOps.expand(interior, border=(0, 12, 0, 0), fill="#fff")
        self.assertFalse(repaint.pale_rim(single))

    def test_explicit_overlap_blanks_paper_in_the_guide_and_keeps_the_core(self):
        from PIL import ImageOps
        import visual

        interior = Image.new("RGB", (240, 180), "#587946")
        source = ImageOps.expand(interior, border=10, fill="#fdfcf9")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source.save(root / "input.png")
            resolve = lambda p: root / p
            step = {"kind": "repaint", "input": "input.png", "prompt": "A mossy hill.",
                    "engine": "klein", "method": "fill", "pad": [40] * 4, "seed": 17}

            def render_blank(guide_step, folder, resolve_guide, _render):
                with Image.open(resolve_guide(guide_step["input"])) as guide:
                    self.assertEqual(guide.getpixel((45, 100)), repaint.HOLE_COLOURS["magenta"])
                    fresh = Image.new("RGB", guide.size, "#587946")
                    fresh.save(folder / "fake.png")
                return folder / "fake.png"

            repaint.set_method(step)
            self.assertIn("With overlap 24 ", repaint.way_note(step, resolve))      # what the run takes by itself
            self.assertIn("pale border", repaint.way_note(step, resolve))
            self.assertIsNone(repaint.way_note({**step, "overlap": 40}, resolve))
            with mock.patch.object(visual, "visual", side_effect=render_blank):
                result = repaint.run_repaint({**step, "overlap": 40, "work_pixels": 0},
                                             root, resolve, mock.Mock())
            report = json.loads((root / "paste.json").read_text())
            self.assertTrue(report["source_rim"]["blanked_in_guide"])
            self.assertFalse(report["source_rim"]["remaining"])
            self.assertEqual(report["outside_changed"], 0)
            with Image.open(result) as out:
                self.assertEqual(out.getpixel((45, 100))[:3], (88, 121, 70))

    def test_fill_names_its_own_tinted_hole_and_respects_pink(self):
        import visual

        for prompt, ground, tint, warn in (
            ("Remove the courier", "ivory", (183, 64, 163), True),
            ("Empty road", "ivory", (255, 0, 255), True),
            ("Pink roses", "ivory", (219, 92, 183), False),
            ("Fabric", "magenta", (255, 0, 255), False),
            ("Wooden table", "ivory", (142, 98, 62), False),
        ):
            with self.subTest(prompt=prompt), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                Image.new("RGB", (128, 128), ground).save(dest / "in.png")
                mask = Image.new("L", (128, 128))
                mask.paste(255, (16, 16, 112, 112))
                mask.save(dest / "m.png")

                def edit(job, folder, *_):
                    with Image.open(job["input"]) as given:
                        done = Image.new("RGB", given.size, ground)
                    w, h = done.size
                    done.paste(tint, (w * 2 // 5, h * 2 // 5, w * 3 // 5, h * 3 // 5))
                    done.save(folder / "raw.png")
                    return folder / "raw.png"

                step = {"id": "a", "kind": "repaint", "method": "fill", "mask": "m.png",
                        "input": "in.png", "prompt": prompt, "seed": 1}
                repaint.set_method(step)
                with mock.patch.object(visual, "visual", side_effect=edit) as draw:
                    repaint.run_repaint(step, dest, lambda p: dest / p, None)
                notes = " ".join(repaint.warnings(dest)).lower()
                self.assertEqual("the hole was not filled" in notes, warn)
                self.assertNotIn("the flaw is still there", notes)
                self.assertEqual(draw.call_count, 1)
                if warn:
                    self.assertIn("name the material", notes)
                    fill = json.loads((dest / "paste.json").read_text())["fill"]
                    self.assertGreater(fill["hole_colour_share"], .03)
                    self.assertLess(fill["hole_colour_share"], .1)

    def test_fill_distinguishes_the_guide_from_existing_colour(self):
        mask = Image.new("L", (32, 32), 255)
        for colour, rgb in repaint.HOLE_COLOURS.items():
            patch = Image.new("RGB", mask.size, rgb)
            for original, warn in ((patch, False), (Image.new("RGB", mask.size, "grey"), True)):
                with self.subTest(colour=colour, warn=warn):
                    fill = {"hole": colour}
                    repaint.check_hole_colour({"prompt": "Empty road"}, fill, original, patch, mask)
                    self.assertEqual(fill["hole_colour_share"], 1)
                    self.assertEqual("hole_note" in fill, warn)

    def test_fill_counts_a_pale_guide_but_not_existing_foliage(self):
        mask = Image.new("L", (64, 64), 255)
        faded = Image.new("RGB", mask.size, (164, 187, 151))
        for source, prompt, warn in (("grey", "Empty road", True), ("green", "Empty road", False),
                                     ("grey", "Green leaves", False)):
            fill = {"hole": "bright green"}
            repaint.check_hole_colour({"prompt": prompt}, fill, Image.new("RGB", mask.size, source), faded, mask)
            self.assertEqual(fill["hole_colour_share"], 1)
            self.assertEqual("hole_note" in fill, warn)

    def test_fill_blanks_the_old_thing_and_says_when_the_new_one_is_cut_off(self):
        import visual
        old, new = (200, 30, 30), (30, 60, 200)
        for ground, hole, wide in (((120, 140, 110), "magenta", False), ((120, 140, 110), "magenta", True),
                                   ((250, 10, 250), "bright green", False)):
            picture, mask = Image.new("RGB", (256, 256), ground), Image.new("L", (256, 256))
            picture.paste(old, (80, 80, 176, 176))
            mask.paste(255, (76, 76, 180, 180))
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                picture.save(dest / "in.png")
                mask.save(dest / "m.png")
                seen = []

                def edit(job, folder, *_):
                    given = Image.open(job["input"]).convert("RGB")
                    seen.append((job["prompt"], np.asarray(given)))
                    k = given.width / 256
                    done = Image.new("RGB", given.size, ground)
                    done.paste(new, tuple(round(v * k) for v in ((40, 100, 216, 150) if wide else (96, 96, 160, 160))))
                    done.save(folder / "raw.png")
                    return folder / "raw.png"
                step = {"id": "a", "kind": "repaint", "method": "fill", "mask": "m.png", "input": "in.png", "prompt": "A blue bowl", "seed": 1}
                repaint.set_method(step)
                with mock.patch.object(visual, "visual", side_effect=edit):
                    out = repaint.run_repaint(step, dest, lambda p: Path(p) if Path(p).is_absolute() else dest / p, None)
                (prompt, given), = seen
                self.assertIn(f"The flat {hole} area", prompt)
                self.assertIn("this: A blue bowl.", prompt)
                self.assertGreater(np.abs(given.astype(int) - old).sum(-1).min(), 100)      # the model never sees the old thing
                got = np.asarray(Image.open(out).convert("RGB")).astype(int)
                self.assertLess(np.abs(got[128, 128] - new).max(), 12)
                self.assertLess(np.abs(got[84, 84] - ground).max(), 12)
                doc = json.loads((dest / "paste.json").read_text())
                self.assertEqual((doc["outside_changed"], doc["fill"]["hole"], doc["painted_prompt"]), (0, hole, prompt))
                self.assertEqual("If the new object is clipped" in " ".join(repaint.warnings(dest)), wide)

    def test_a_filled_extension_meets_lines_that_the_model_moved(self):
        """An edit model redraws the whole picture a few pixels off and a little darker. Lines and tone still meet the source."""
        import visual
        yy, xx = np.mgrid[0:256, 0:384]

        def scene(up):
            bars = 60 + 130 * (np.sin((yy + up + xx / 6) / 7) > 0)
            return np.stack([bars, bars * 0.9 + 10, bars * 0.8 + 20], -1).astype(np.uint8)
        for kind in ("repaint", "outpaint"):
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                Image.fromarray(scene(0)[:, :256]).save(dest / "in.png")
                seen = []

                def edit(job, folder, *_):
                    seen.append((job["prompt"], np.asarray(Image.open(job["input"]).convert("RGB")).copy()))
                    Image.fromarray(np.clip(scene(4).astype(int) - 8, 0, 255).astype(np.uint8)).resize(tuple(job["size"])).save(folder / "raw.png")
                    return folder / "raw.png"
                step = {"id": "a", "kind": kind, "method": "fill", "pad": [0, 0, 128, 0], "input": "in.png", "prompt": "bars", "seed": 1}
                repaint.set_method(step)
                step = registry.normalize(step) if kind == "repaint" else repaint.repair_recipe(step)      # as a job runs it
                run = repaint.run_repair_recipe if kind == "outpaint" else repaint.run_repaint
                with mock.patch.object(visual, "visual", side_effect=edit):
                    out = run(step, dest, lambda p: Path(p) if Path(p).is_absolute() else dest / p, None)
                (prompt, given), = seen
                self.assertIn("blurred outer margins", prompt)
                self.assertIn(": bars.", prompt)
                self.assertFalse(((given[:, 256:, 0] > 240) & (given[:, 256:, 1] < 20) & (given[:, 256:, 2] > 240)).any())
                got = np.asarray(Image.open(out).convert("RGB")).astype(int)
                self.assertTrue((got[:, :232] == scene(0)[:, :232]).all())
                doc = json.loads((dest / "paste.json").read_text())
                self.assertEqual((doc["way"], doc["overlap"], doc["fill"]["hole"], doc["painted_prompt"]), ("fill", 24, "blur", prompt))
                self.assertGreater(doc["fill"]["moved_px"], 2)
                self.assertLess(np.abs(got[20:-20, 250:266] - scene(0)[20:-20, 250:266]).mean(), 12)
                self.assertLessEqual(doc["extend_check"]["extend_seam_ratio"], 1.35)
        with self.assertRaisesRegex(ValueError, "not on an extension"):
            repaint.check_method({"kind": "outpaint", "method": "mend", "pad": [0, 0, 8, 0]})
        with self.assertRaisesRegex(ValueError, "prefill"):
            repaint.check_method({"kind": "outpaint", "method": "fill", "prefill": "gray"})

    def test_a_figure_drawn_smaller_is_noticed(self):
        ground, coat = (180, 190, 200), (60, 60, 70)

        def figure(size, box, dark=0):
            im = Image.new("RGBA", size, (*(v - dark for v in ground), 255))
            im.paste((*coat, 255), box)
            return im
        source, pad = figure((256, 256), (60, 80, 200, 256)), (0, 0, 0, 128)
        for box, dark, wrong in (((60, 80, 200, 384), 8, False), ((100, 80, 160, 384), 0, True)):
            share = repaint.redrawn_share(source, figure((256, 384), box, dark), pad)
            self.assertEqual(share > repaint.REDRAWN_SHARE, wrong, share)

    def test_an_overlap_keeps_the_corrected_tone(self):
        source = Image.new("RGBA", (128, 128), (100, 120, 140, 255))
        fresh = Image.new("RGBA", (192, 128), (112, 132, 152, 255))
        got = np.asarray(repaint.level_join(source, fresh, (0, 0, 64, 0))).astype(int)
        self.assertLess(np.abs(got[:, 100:132, :3] - (100, 120, 140)).max(), 3)

    def test_an_extension_says_when_its_helper_is_missing(self):
        for step in ({"kind": "repaint", "pad": [8, 0, 8, 0]}, {"kind": "outpaint"}, {"kind": "repair", "mode": "outpaint"}):
            for installed in (True, False):
                with mock.patch.object(repaint, "_installed_controlnet", return_value=installed):
                    self.assertEqual("without it" in (repaint.missing_model_note(step) or ""), not installed, step)
        self.assertIn(repaint.EXTEND_HELPER_FETCH, (Path(repaint.__file__).parent / "capabilities/repaint/README.md").read_text())

    def test_a_method_that_cannot_run_stops_and_names_the_other_ways(self):
        import installation
        import model_registry
        import main
        step = {"id": "a", "kind": "inpaint", "method": "mend", "input": "i.png", "mask": "m.png", "prompt": "Remove the hat", "seed": 1}
        repaint.set_method(step)
        with mock.patch.object(installation, "target", lambda home, name: (Path("/nonexistent") / name, False)):
            plan = installation.Plan(main.runtime_home, model_registry.Registry(main.locks()), [step], lambda names: [])
            with self.assertRaisesRegex(RuntimeError, "method=mend, engine=klein cannot run here.*engine=sdxl .*loses:"):
                plan.require()
        import ways
        with mock.patch.object(ways, "to_install", lambda step: None if step["engine"] == "sdxl" else "./art install X"):
            text = ways.message(step, "it is not installed")
        ready, later = text.split("Ways to install first: ")
        self.assertIn("engine=sdxl (good for", ready)
        for method in ("fill", "surface", "reshape"):       # they need Klein as well
            self.assertIn(f"method={method}, engine=klein (good for", later)
        with mock.patch.object(ways, "to_install", lambda step: None):
            strength = ways.message({**step, "method": "paint", "engine": "sdxl", "denoise": .5}, "it is not installed")
            for method in ("fill", "mend", "surface", "reshape"):     # they do not take denoise, so they are not offered
                self.assertNotIn(f"method={method}, engine=klein (good for", strength)
            self.assertIn("engine=anime (good for", strength)
        for step, aim in (({"kind": "repaint", "pad": [8, 0, 0, 0]}, "outpaint"), ({"kind": "repaint", "mask": "m"}, "inpaint"),
                          ({"kind": "repair", "mode": "img2img"}, "img2img"), ({"kind": "repair", "mask": "m"}, "inpaint")):
            self.assertEqual(ways.goal_of(step), aim)

    def test_another_shape_is_drawn_first_and_pasted_where_it_came_out(self):
        step = {"id": "a", "kind": "repaint", "method": "reshape", "element": "sleeves", "prompt": "Change the short sleeves to long sleeves"}
        self.assertIn("Keep the colour ivory", repaint.worded(step, kept_colour="ivory"))
        step = {"id": "a", "kind": "repaint", "method": "reshape", "element": "hat", "prompt": "A grey wool hood"}
        repaint.set_method(step)
        self.assertEqual((step["engine"], step["latent_mask"]), ("klein", False))
        self.assertTrue(repaint.worded(step).startswith("Turn the hat into this: A grey wool hood."))
        registry.validate(step)
        before = _make_textured_rgba(256, 256, alpha=False)
        after = before.copy()
        ImageDraw.Draw(after).ellipse((60, 40, 170, 200), fill=(200, 30, 30))       # the new thing, wider than the mask
        ImageDraw.Draw(after).ellipse((215, 215, 245, 245), fill=(30, 200, 30))     # and a change elsewhere
        mask = Image.new("L", before.size)
        ImageDraw.Draw(mask).rectangle((90, 60, 140, 110), fill=255)
        ImageDraw.Draw(mask).rectangle((10, 220, 30, 240), fill=255)        # selected as well, and nothing changed there
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            before.save(dest / "in.png")
            mask.save(dest / "m.png")
            import visual
            def edit(job, folder, *_):
                after.resize(job["size"]).save(folder / "raw.png")
                return folder / "raw.png"
            with mock.patch.object(visual, "visual", side_effect=edit) as drawn:
                out = repaint.run_repaint({**step, "element": None, "mask": "m.png", "input": "in.png", "seed": 1}, dest,
                                          lambda p: Path(p) if Path(p).is_absolute() else dest / p, None)
            drawn.assert_called_once()
            result, was = (np.asarray(Image.open(x).convert("RGB")).astype(int) for x in (out, dest / "in.png"))
            self.assertLess(np.abs(result[180, 115] - [200, 30, 30]).max(), 12)     # outside the mask, the new thing
            self.assertEqual(np.asarray(Image.open(dest / "mask.png").convert("L"))[230, 20], 0)
            self.assertTrue((result[215:246, 215:246] == was[215:246, 215:246]).all())
            doc = json.loads((dest / "paste.json").read_text())
            self.assertEqual(doc["outside_changed"], 0)
            self.assertGreater(doc["reshape"]["outside_selection"], .5)
            self.assertIn("only the area", " ".join(repaint.warnings(dest)))

    def test_a_kept_thing_is_asked_for_in_its_own_colour(self):
        for rgb, name in (((250, 250, 250), "white to very light grey"), ((20, 20, 20), "black"), ((200, 30, 30), "red"),
                          ((40, 140, 60), "green"), ((20, 30, 70), "dark blue"), ((232, 209, 173), None)):
            flat = Image.new("RGB", (20, 20), rgb)
            self.assertEqual(repaint.colour_name(repaint.own_colour(flat, Image.new("L", (20, 20), 255))), name, rgb)
        striped = Image.new("RGB", (20, 20), (200, 30, 30))
        striped.paste((30, 60, 200), (0, 0, 20, 10))
        self.assertIsNone(repaint.own_colour(striped, Image.new("L", (20, 20), 255)))
        import visual
        source, mask = Image.new("RGBA", (256, 256), (40, 140, 60, 255)), Image.new("L", (256, 256))
        source.paste((250, 250, 250, 255), (80, 80, 140, 120))
        mask.paste(255, (80, 80, 140, 120))
        with tempfile.TemporaryDirectory() as tmp:
            def edit(job, folder, *_):
                new = Image.open(job["input"]).convert("RGB")
                new.paste((250, 250, 250), tuple(round(v * new.width / 256) for v in (80, 80, 220, 120)))
                new.save(folder / "raw.png")
                return folder / "raw.png"
            with mock.patch.object(visual, "visual", side_effect=edit):
                _, facts = repaint.redraw_shape({"engine": "klein", "method": "reshape", "prompt": "Make the flag longer", "seed": 1}, source, mask, Path(tmp), None, None)
            self.assertIn("Keep the colour white", facts["prompt"])

            caller = "Make it longer. Keep the colour and the material of the flag as they were."
            with mock.patch.object(visual, "visual", side_effect=edit):
                _, facts = repaint.redraw_shape({"engine": "klein", "method": "reshape", "prompt": caller,
                                                 "added_words": False, "seed": 1}, source, mask, Path(tmp), None, None)
            self.assertEqual(facts["prompt"], caller)

    def test_plan_shows_colour_dependent_words(self):
        import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (128, 128), "magenta").save(root / "picture.png")
            Image.new("L", (128, 128), 255).save(root / "mask.png")
            jobs = [dict(id=method, kind="repaint", input="picture.png", mask="mask.png",
                         method=method, prompt=text, seed=1) for method, text in
                    (("fill", "A flag"), ("reshape", "Make the flag longer"))]
            with mock.patch.object(main, "ROOT", root), mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []}):
                plan = main.plan({"steps": jobs})
            self.assertIn("bright green", plan["prompt_additions"]["fill"]["when"])
            self.assertIn("Keep the colour [colour]", plan["prompt_additions"]["reshape"]["prompt"])

    def test_the_models_own_colour_drift_is_learned_beside_the_mask(self):
        before = Image.new("RGBA", (200, 200), (250, 134, 44, 255))
        before.paste((255, 255, 255, 255), (100, 0, 200, 200))
        mask = Image.new("L", before.size)
        ImageDraw.Draw(mask).ellipse((60, 60, 140, 140), fill=255)
        drifted = Image.fromarray(np.clip(np.asarray(before).astype(int) + [0, 9, 10, 0], 0, 255).astype(np.uint8), "RGBA")
        ImageDraw.Draw(drifted).rectangle((90, 95, 96, 101), fill=(20, 40, 200, 255))   # a colour not found beside it
        out = np.asarray(repaint.undo_drift(drifted, before, mask)).astype(int)
        self.assertLessEqual(np.abs(out[100, 70] - [250, 134, 44, 255]).max(), 1)
        self.assertLessEqual(np.abs(out[98, 93] - [20, 40, 200, 255]).max(), 6)
        self.assertTrue((out[5, 5] == np.asarray(drifted)[5, 5]).all())

    def test_the_flaw_check_tells_a_kept_flaw_and_a_smear_from_a_repair(self):
        rng = np.random.default_rng(1)
        clean = Image.fromarray(np.clip(rng.normal(128, 14, (300, 300, 1)).repeat(3, 2), 0, 255).astype(np.uint8))
        worn, mask = clean.copy(), Image.new("L", clean.size)
        for x in (110, 130, 150):
            ImageDraw.Draw(worn).line((x, 100, x + 20, 190), fill=(255, 255, 255), width=3)
        ImageDraw.Draw(mask).rectangle((90, 90, 190, 200), fill=255)
        smear = worn.copy()
        smear.paste((128, 128, 128), (90, 90, 191, 201))
        self.assertNotIn("note", repaint.flaw_check(worn, clean, mask))
        self.assertIn("still there", repaint.flaw_check(worn, worn, mask)["note"])
        self.assertIn("smoother", repaint.flaw_check(worn, smear, mask)["note"])

    def test_a_smaller_patch_with_the_old_flaw_colours_is_flagged(self):
        clean = Image.new("RGB", (200, 200), "#888")
        mask = Image.new("L", clean.size)
        ImageDraw.Draw(mask).rectangle((50, 50, 149, 149), fill=255)
        start, result = clean.copy(), clean.copy()
        ImageDraw.Draw(start).rectangle((60, 80, 99, 144), fill="#e02157")
        ImageDraw.Draw(result).rectangle((68, 84, 94, 140), fill="#e02157")
        facts = repaint.flaw_check(start, result, mask)
        self.assertLess(facts["strange"][1], repaint.STRANGE_SHARE)
        self.assertIn("original flaw", facts["note"])

    def test_a_repair_writes_its_mask_at_the_size_of_the_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            Image.new("RGB", (1400, 1100), "#5b6d7c").save(dest / "in.png")
            mask = Image.new("L", (1400, 1100))
            mask.paste(255, (40, 40, 80, 80))
            mask.save(dest / "given.png")
            (dest / "out").mkdir()
            render, _ = _fake_render_factory(dest / "out")
            step = dict(kind="inpaint", engine="klein", method="mend", input="in.png", mask="given.png", prompt="Repair it.", seed=1)
            repaint.run_repair_recipe(repaint.repair_recipe(step), dest / "out",
                                      lambda p: Path(p) if Path(p).is_absolute() else dest / p, render)
            with Image.open(dest / "out/crop/mask.png") as piece, Image.open(dest / "out/mask.png") as whole:
                self.assertLess(piece.width, 1400)
                self.assertEqual(whole.size, (1400, 1100))
                self.assertEqual(whole.getpixel((60, 60)), 255)

    def test_native_outpaint_delivers_canvas_size_source_and_blend_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "out"
            dest.mkdir()
            original = Image.new("RGBA", (48, 64), (90, 110, 130, 240))
            original.save(root / "in.png")
            render, _ = _fake_render_factory(dest)
            step = dict(kind="outpaint", engine="sdxl", input="in.png", pad=[5, 0, 0, 0],
                        prompt="Extend the picture.", seed=1, work_pixels=0, overlap=1, feather=1)
            with mock.patch.object(repaint, "_installed_controlnet", return_value=False):
                result = repaint.run_repair_recipe(repaint.repair_recipe(step), dest, root.joinpath, render)
            with (Image.open(result) as output, Image.open(dest / "source.png") as source,
                  Image.open(dest / "mask.png") as mask, Image.open(dest / "ext_edit_mask.png") as model_mask):
                self.assertEqual((output.size, source.size, mask.size), ((53, 64),) * 3)
                self.assertEqual(source.crop((5, 0, 53, 64)).tobytes(), original.tobytes())
                self.assertEqual(mask.getpixel((5, 32)), 128)
                self.assertEqual(model_mask.size, (64, 64))
            with Image.open(dest / "extend_work/source.png") as model_source:
                self.assertEqual(model_source.size, (64, 64))

    def test_scratches_that_stay_after_the_stain_went_are_named(self):
        clean = Image.new("RGB", (400, 400), "#5b6d7c")
        mask = Image.new("L", clean.size)
        ImageDraw.Draw(mask).ellipse((60, 60, 340, 340), fill=255)
        scratches = clean.copy()
        for x in (130, 170, 210):
            ImageDraw.Draw(scratches).line((x, 90, x + 40, 300), fill="white", width=8)
        worn = scratches.copy()
        ImageDraw.Draw(worn).rectangle((110, 130, 290, 270), fill="#a03070")
        for x in (130, 170, 210):
            ImageDraw.Draw(worn).line((x, 90, x + 40, 300), fill="white", width=8)
        facts = repaint.flaw_check(worn, scratches, mask)
        self.assertLess(facts["strange"][1], repaint.STRANGE_SHARE)
        self.assertIn("part of the flaw stayed", facts["note"])
        left, top, right, bottom = facts["kept_box"]
        self.assertTrue(120 <= left <= 135 and 80 <= top <= 95 and 245 <= right <= 260 and 295 <= bottom <= 310)
        # A small thing that belongs there, such as a button, is no rest of the flaw.
        button = clean.copy()
        for picture in (button, worn):
            ImageDraw.Draw(picture).ellipse((300, 180, 315, 195), fill="#e8d060")
        self.assertNotIn("note", repaint.flaw_check(worn, button, mask))

    def test_a_second_untouched_mark_keeps_the_warning(self):
        clean = Image.new("RGB", (256, 256), "#555555")
        mask = Image.new("L", clean.size)
        mask.paste(255, (48, 48, 208, 208))
        worn = clean.copy()
        for x in (70, 160):
            worn.paste("white", (x, 90, x + 18, 108))
        half = worn.copy()
        half.paste("#555555", (70, 90, 88, 108))
        self.assertIn("still there", repaint.flaw_check(worn, half, mask)["note"])
        self.assertNotIn("note", repaint.flaw_check(worn, clean, mask))

    def test_a_small_repair_on_a_pale_surface_counts_even_in_a_large_box(self):
        mask = Image.new("L", (256, 256))
        mask.paste(255, (48, 48, 208, 208))
        for base, stripe, end_y in (("#222255", "#d7cd99", 154), ("#86627e", "#b1e6df", 160)):
            clean = Image.new("RGB", mask.size, base)
            ImageDraw.Draw(clean).rectangle((44, 79, 211, 165), stripe)
            worn = clean.copy()
            ImageDraw.Draw(worn).line((80, 87, 172, end_y), "white", width=13)
            self.assertNotIn("note", repaint.flaw_check(worn, clean, mask))
            noise = worn.copy()
            for x in range(50, 205, 10):
                for y in range(50, 205, 10):
                    noise.putpixel((x, y), (130, 130, 130))
            half = worn.copy()
            half.paste(clean.crop((48, 48, 123, 208)), (48, 48))
            tinted = clean.copy()
            ImageDraw.Draw(tinted).line((80, 87, 172, end_y), "#ffe0ff", width=13)
            for failed in (worn, noise, half, tinted):
                self.assertIn("still there", repaint.flaw_check(worn, failed, mask)["note"])

    def test_mend_keeps_a_colour_that_continues_across_the_box(self):
        clean = Image.new("RGB", (256, 256), "#b7a384")
        ImageDraw.Draw(clean).rectangle((43, 62, 127, 190), fill="#a52b4c")
        mask = Image.new("L", clean.size)
        mask.paste(255, (48, 50, 208, 206))
        worn = clean.copy()
        ImageDraw.Draw(worn).line((87, 86, 178, 145), fill="white", width=12)
        facts = repaint.flaw_check(worn, clean, mask)
        self.assertNotIn("note", facts)
        foreign = clean.copy()
        ImageDraw.Draw(foreign).rectangle((138, 58, 197, 191), fill="#22aaff")
        self.assertIn("something new", repaint.flaw_check(worn, foreign, mask)["note"])
        self.assertIn("still there", repaint.flaw_check(worn, worn, mask)["note"])

    @made_by()
    def test_inpaint_plan_without_image_packages(self):
        import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (160, 120), "gray").save(root / "photo.png")
            Image.new("L", (160, 120), 255).save(root / "mask.png")
            step = dict(id="fix", kind="inpaint", input="photo.png", mask="mask.png", method="paint", prompt="Sunlight", seed=23)
            hardware = dict(devices=[], ram_mib=8192, ram_available_mib=8192, device_resolution={})
            for missing in ("PIL", "numpy"):
                with (self.subTest(missing=missing), mock.patch.dict(sys.modules, {missing: None}),
                      mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"),
                      mock.patch.object(main, "diagnostic_hardware", return_value=hardware)):
                    self.assertEqual(main.plan({"steps": [step]})["steps"][0]["prompt"], "Sunlight")

    @made_by()
    def test_inpaint_plan_names_what_a_large_mask_can_redraw(self):
        import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (160, 120), "gray").save(root / "photo.png")
            for name, box in (("large", (16, 12, 144, 108)), ("small", (64, 48, 96, 72))):
                mask = Image.new("L", (160, 120))
                mask.paste(255, box)
                mask.save(root / f"{name}.png")
            step = {"kind": "inpaint", "input": "photo.png", "method": "paint", "prompt": "Soft evening sunlight.", "seed": 23}
            hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192, "device_resolution": {}}
            with (mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"),
                  mock.patch.object(main, "diagnostic_hardware", return_value=hardware)):
                plan = main.plan({"steps": [{**step, "id": size, "mask": f"{size}.png"}
                                           for size in ("large", "small")]})
            self.assertEqual([step["prompt"]] * 2, [row["prompt"] for row in plan["steps"]])
            warnings = [warning for warning in plan.get("warnings", ()) if "people" in warning]
            self.assertEqual(len(warnings), 1)
            self.assertIn("large: The mask covers 64%", warnings[0])
            self.assertIn("Everything under the mask is redrawn, people included", warnings[0])
            self.assertIn("outside the mask", warnings[0])
            with (mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"),
                  mock.patch.object(main, "diagnostic_hardware", return_value=hardware)):
                rp = main.plan({"steps": [
                    {"id": "rp_large", "kind": "repaint", "input": "photo.png", "mask": "large.png",
                     "method": "paint", "prompt": "Soft evening sunlight.", "seed": 23},
                    {"id": "rp_prot", "kind": "repaint", "input": "photo.png", "mask": "large.png",
                     "protect": "small.png", "method": "paint", "prompt": "Soft evening sunlight.", "seed": 23},
                ]})
            rp_warnings = [w for w in rp.get("warnings", ()) if "people included" in w]
            self.assertEqual(len(rp_warnings), 1)
            self.assertIn("rp_large: The mask covers 64%", rp_warnings[0])
            self.assertNotIn("outside the mask", repaint.large_mask_note(root / "large.png", "reshape"))
            self.assertIn("use repaint", warnings[0])
            self.assertIn("protect", warnings[0])
            self.assertIn("white", warnings[0])

    def test_an_edit_engine_only_fills_a_line_and_says_so(self):
        worn, mask = _make_textured_rgba(alpha=False), Image.new("L", (128, 128))
        ImageDraw.Draw(worn).line((4, 60, 124, 70), fill=(250, 245, 235), width=3)
        ImageDraw.Draw(mask).line((4, 60, 124, 70), fill=255, width=7)
        with tempfile.TemporaryDirectory() as tmp:
            dest, render = Path(tmp), mock.Mock()
            worn.save(dest / "worn.png")
            mask.save(dest / "worn-mask.png")
            step = {"kind": "repair", "method": "mend", "input": "worn.png", "mask": "worn-mask.png", "seed": 1,
                    "prompt": "Remove the scratch."}
            repaint.set_method(step)
            repaint.run_repair_recipe(repaint.repair_recipe(step), dest,
                                      lambda p: Path(p) if Path(p).is_absolute() else dest / p, render)
            render.assert_not_called()
            self.assertIn("nothing was drawn", repaint.warnings(dest)[0])
            doc = json.loads((dest / "paste.json").read_text())
            self.assertFalse(doc["mend"]["drawn"])
            self.assertEqual(doc["outside_changed"], 0)
            self.assertNotIn("band", doc["mend"])

    def test_line_plan_distinguishes_removal_from_drawing(self):
        import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (128, 128), "blue").save(root / "in.png")
            mask = Image.new("L", (128, 128))
            ImageDraw.Draw(mask).line((4, 60, 124, 70), fill=255, width=7)
            mask.save(root / "line.png")
            Image.new("L", mask.size, 255).save(root / "area.png")
            sdxl_s = dict(steps=20, cfg=5, sampler="euler", scheduler="normal")
            klein_s = dict(steps=4, sampler="euler", scheduler="simple")
            base = dict(kind="inpaint", input="in.png", mask="line.png", seed=17, prompt="Remove the scratch.", **klein_s)
            steps = [dict(base, id="line", method="mend"), dict(base, id="area", method="mend", mask="area.png"),
                     dict(base, id="paint", engine="sdxl", method="paint", **sdxl_s), dict(base, id="latent", kind="repaint", engine="klein", method="paint"),
                     dict(base, id="keep", kind="repair", method="mend", prompt="Entferne den Kratzer."),
                     dict(base, id="draw", engine="klein", method="paint", prompt="Paint a gold seam along the crack.")]
            with mock.patch.object(main, "ROOT", root), mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []}):
                plan = main.plan({"steps": steps})
            notes = [w for w in plan["warnings"] if "filled from both sides" in w]
            self.assertEqual([w.split(":")[0] for w in notes], ["line", "keep"])
            self.assertIn("prompt will not be sent", notes[0])
            self.assertIn("sdxl", notes[0])
            self.assertIsNone(repaint.line_fill_note(dict(base, method="mend", protect="area.png"), lambda p: root / p))
            self.assertIsNone(repaint.line_fill_note(dict(base, method="mend", mask="@later"), lambda p: root / p))
            self.assertNotIn("line", plan["added_words"])
            self.assertIn("area", plan["added_words"])

    def test_line_fill_has_no_model_inventory_or_preflight(self):
        import comfy_graphs
        import job_fit
        import main
        import steer

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "ROOT", Path(tmp)), \
                mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []}):
            root = Path(tmp)
            Image.new("RGB", (128, 128), "blue").save(root / "in.png")
            mask = Image.new("L", (128, 128))
            ImageDraw.Draw(mask).line((4, 60, 124, 70), fill=255, width=7)
            mask.save(root / "line.png")
            base = dict(input="in.png", mask="line.png", prompt="Remove the scratch.")
            steps = [dict(base, kind="inpaint", id="line", method="mend", lora="example.safetensors"),
                     dict(base, kind="repair", id="repair", method="mend"),
                     dict(base, kind="repaint", id="mend", method="mend")]
            plan = main.plan({"steps": steps})
            self.assertEqual(plan["needs"], ["cpu"])
            self.assertEqual(plan["download_bytes"], 0)
            for step in plan["steps"]:
                self.assertFalse(job_fit.needs_card(step))
                self.assertIsNone(comfy_graphs.build(step))
                needs = steer.dependencies([step], main.locks())
                self.assertFalse(needs["files"] or needs["nodes"])
                self.assertTrue({"PIL", "scipy", "numpy", "cv2"} <= set(needs["packages"]))
            with mock.patch.object(main.art_config, "endpoint_probes", return_value={}), \
                    mock.patch.object(main, "api", side_effect=AssertionError("no ComfyUI")):
                doctor = main.doctor(False, steps=plan["steps"])
            self.assertEqual(doctor["models"], [])
            self.assertEqual(doctor["batches"], [])
            future = main.plan({"steps": [dict(kind="cutout", id="mask", input="in.png", engine="flat"),
                                          dict(base, kind="inpaint", id="fill", mask="@mask", method="mend")]})
            self.assertIn("comfy/klein", future["needs"])
            self.assertIn("selection is not available", " ".join(future["warnings"]))
            # Validation must classify the current mask again, even with the same job.
            Image.new("L", mask.size, 255).save(root / "line.png")
            self.assertEqual(main.plan({"steps": plan["steps"]})["needs"], ["comfy/klein"])

    def test_line_removals_and_additions_decide_by_method_not_language(self):
        mask = Image.new("L", (128, 128))
        ImageDraw.Draw(mask).line((4, 60, 124, 70), fill=255, width=7)
        for prompt in ("Remove the scratch", "Entferne den dünnen Kratzer", "細い傷を消して", "Paint a gold seam"):
            for method, want in (("mend", True), ("paint", False), ("fill", False), (None, False)):
                with self.subTest(prompt=prompt, method=method):
                    step = dict(prompt=prompt, method=method, engine="klein", latent_mask=False)
                    self.assertEqual(repaint.line_fill_only(step, "klein"), want)
                    self.assertEqual("prompt" in repaint.mend_plan(step, mask), want)

    def test_a_line_edit_reaches_the_model(self):
        for prompt in ("Paint a gold seam along the crack.", "Remove the scratch and paint a gold seam."):
            with self.subTest(prompt=prompt), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                _make_textured_rgba(alpha=False).save(dest / "in.png")
                mask = Image.new("L", (128, 128))
                ImageDraw.Draw(mask).line((4, 60, 124, 70), fill=255, width=7)
                mask.save(dest / "mask.png")
                render, graphs = _fake_render_factory(dest)
                step = dict(kind="inpaint", engine="klein", input="in.png", mask="mask.png", prompt=prompt, seed=1)
                repaint.run_repair_recipe(repaint.repair_recipe(step), dest, lambda p: dest / p, render)
                self.assertFalse((dest / "filled.png").exists())
                self.assertEqual(len(graphs), 1)
                self.assertIn(prompt, [n["inputs"]["text"] for n in graphs[0].values() if n["class_type"] == "CLIPTextEncode"])
                self.assertEqual(json.loads((dest / "paste.json").read_text())["outside_changed"], 0)

    def test_a_missing_inpainting_model_is_said_before_and_after_the_run(self):
        import main
        steps = [{"id": "a", "kind": "repaint", "mask": "m"}, {"id": "b", "kind": "repair", "mask": "m"},
                 {"id": "c", "kind": "repaint", "engine": "klein", "mask": "m"},
                 {"id": "d", "kind": "repaint", "pad": [8, 8, 8, 8]},
                 {"id": "e", "kind": "repaint", "mask": "m", "inpaint_controlnet": "x"}]
        for unet, helper, said in ((True, True, ["a:", "b:", "d:"]), (False, True, ["a:", "b:", "d:"]), (True, False, ["a:", "b:", "d:"])):
            with (mock.patch.object(repaint, "_installed_unet", return_value=unet),
                  mock.patch.object(repaint, "_installed_controlnet", return_value=helper)):
                notes = main.inpaint_model_notes(steps)
                self.assertEqual([n[:2] for n in notes], said)
                if unet:
                    self.assertIn("inpaint_model=", notes[0])
                else:
                    self.assertIn("not installed", notes[0])
                if helper:
                    self.assertIn("inpaint_controlnet=", notes[2])
                else:
                    self.assertIn("without it", notes[2])
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "paste.json").write_text(json.dumps({"model_note": "said"}))
            self.assertEqual(repaint.warnings(Path(tmp)), ["said"])
            for seam, said in ((1.0, 0), (2.3, 1)):
                Path(tmp, "paste.json").write_text(json.dumps({"extend_check": {"extend_seam_ratio": seam}}))
                self.assertEqual(len(repaint.warnings(Path(tmp))), said)

    def test_flat_fill_ground_removes_the_paper_colour_but_keeps_the_object(self):
        ground, paper = (221, 201, 166), (229, 221, 208)
        source = Image.new("RGB", (240, 200), ground)
        mask = Image.new("L", source.size)
        ImageDraw.Draw(mask).rectangle((28, 26, 212, 174), fill=255)
        ImageDraw.Draw(source).ellipse((90, 45, 150, 153), fill="#454648")
        candidate = Image.new("RGB", source.size, paper)
        ImageDraw.Draw(candidate).rectangle((75, 67, 165, 133), fill="#454648")
        ImageDraw.Draw(candidate).rectangle((80, 72, 160, 128), fill=paper)
        fixed, facts = repaint.restore_flat_fill_ground(candidate, source, mask)
        self.assertEqual(facts["source_rgb"], list(ground))
        self.assertEqual(fixed.getpixel((66, 90))[:3], ground)
        self.assertEqual(fixed.getpixel((75, 100))[:3], (69, 70, 72))
        self.assertEqual(fixed.getpixel((100, 100))[:3], paper)
        self.assertEqual(repaint.cut_share(source, fixed, mask), 0)
        patterned = source.copy()
        for y in range(0, 200, 20):
            ImageDraw.Draw(patterned).rectangle((0, y, 239, y + 9), fill="navy")
        unchanged, facts = repaint.restore_flat_fill_ground(candidate, patterned, mask)
        self.assertIs(unchanged, candidate)
        self.assertIsNone(facts)

    def test_fill_reports_a_failed_join_and_names_mask_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "paste.json").write_text(json.dumps({
                "way": "fill", "fill": {"hole": "magenta"},
                "paste_check": {"ok": False, "reasons": ["seam_band 7.1 > 3.5"]},
            }))
            warning, = repaint.warnings(path)
            self.assertIn("seam_band 7.1", warning)
            self.assertIn("entire old object", warning)

    def test_only_narrow_long_masks_count_as_lines_and_a_mark_past_its_mask_is_said(self):
        def drawn(shape, *args, **more):
            mask = Image.new("L", (400, 300))
            getattr(ImageDraw.Draw(mask), shape)(*args, fill=255, **more)
            return mask
        self.assertGreater(repaint.line_width(drawn("line", (10, 20, 390, 260), width=8)), 3)
        self.assertEqual(repaint.line_width(drawn("rectangle", (100, 100, 180, 160))), 0)
        self.assertEqual(repaint.line_width(drawn("ellipse", (100, 100, 108, 108))), 0)
        self.assertIsNone(repaint.mend_plan({"method": "mend", "prompt": "Remove the scratch"}, drawn("rectangle", (100, 100, 180, 160))))
        gold = repaint.mend_plan({"method": "paint", "prompt": "a gold ribbon"}, drawn("line", (10, 20, 390, 260), width=8))
        self.assertNotIn("prompt", gold)
        line = drawn("line", (10, 20, 390, 260), width=8)
        for wanted in ("a deep crack in the wall", "a clean blue line, no shadow", "a healthy vine"):
            self.assertNotIn("prompt", repaint.mend_plan({"method": "paint", "prompt": wanted}, line), wanted)
        full = {"method": "mend", "prompt": "Repair the scratch", "strength": 1.0}
        self.assertNotIn("strength", repaint.mend_plan(full, line))  # the caller's own choice
        self.assertEqual(repaint.mend_plan(full, line, {"strength": 1.0})["strength"], repaint.MEND_STRENGTH)  # a default
        for asked in ("Continue the local texture, tone and color.", "Entferne den Kratzer", "細い傷を消して"):
            self.assertEqual(repaint.mend_plan({"method": "mend", "prompt": asked}, line)["prompt"], asked)
        for kind in ("repair", "inpaint", "repaint"):
            step = {"kind": kind, "method": "mend", "prompt": "remove the scratch", "added_words": False}
            self.assertEqual(repaint.mend_plan(step, line)["prompt"], step["prompt"], kind)
        paper = np.full((300, 400, 3), 120, np.uint8)
        paper[140:152] = 240
        self.assertEqual(repaint.mark_past_mask(paper, drawn("rectangle", (0, 138, 399, 153))), 0)
        self.assertEqual(repaint.mark_past_mask(paper, drawn("rectangle", (0, 143, 399, 148))), 3)

    def test_no_prefill_reaches_an_extension(self):
        rng = np.random.default_rng(3)
        picture = Image.fromarray(rng.integers(0, 255, (128, 128, 3), np.uint8)).resize((256, 256))
        painted = Image.new("RGB", (384, 256), (40, 160, 90))
        for more in ({}, {"feather": 24}, {"overlap": 16}, {"prefill": "grey"}):
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)
                picture.save(dest / "in.png")

                def render(graph):
                    with Image.open(dest / "source.png") as given:      # keeps the source, paints the new area
                        new = painted.resize(given.size)
                        k = given.width / 384
                        new.paste(given.convert("RGB").crop((round(64 * k), 0, round(320 * k), given.height)), (round(64 * k), 0))
                    new.save(dest / "pass-01.png")
                    return dest / "pass-01.png"
                with mock.patch.object(repaint, "_installed_controlnet", return_value=False):
                    out = repaint.run_repaint({"kind": "repaint", "engine": "sdxl", "input": str(dest / "in.png"), "prompt": "x",
                                               "pad": [64, 0, 64, 0], "seed": 1, **more}, dest, Path, render)
                self.assertIn("without it", " ".join(repaint.warnings(dest)))       # the missing helper, in the result too
                got = np.asarray(Image.open(out).convert("RGB")).astype(int)
                for area in (got[:, 8:60], got[:, 324:376]):        # clear of the resize at the very edge
                    self.assertLess(np.abs(area - [40, 160, 90]).max(), 40, more)
                    self.assertLess(area.std(1).max(), 12, more)
                ov = json.loads((dest / "paste.json").read_text())["overlap"]
                self.assertTrue((got[:, 64 + ov : 320 - ov] == np.asarray(picture).astype(int)[:, ov : 256 - ov]).all())

    def test_native_extend_keeps_render_mask_separate_from_blend_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "source.png"
            Image.new("RGBA", (48, 64), (90, 110, 130, 240)).save(src)
            dest = root / "extend"
            dest.mkdir()
            render, graphs = _fake_render_factory(dest, shift_rgb=(5, 7, 9))
            with mock.patch.object(repaint, "_installed_controlnet", return_value=False):
                result = repaint.run_repaint({
                    "kind": "repaint", "engine": "sdxl", "input": str(src), "pad": [5, 0, 0, 0],
                    "overlap": 1, "feather": 2, "prompt": "extend", "seed": 19, "steps": 12,
                    "scheduler": "karras", "work_pixels": 0,
                }, dest, Path, render)
            with Image.open(dest / "ext_edit_mask.png") as model_mask:
                self.assertEqual(model_mask.size, (64, 64))
                self.assertEqual(model_mask.getpixel((5, 32)), 255)
                self.assertEqual(model_mask.getpixel((6, 32)), 0)
            with Image.open(dest / "mask.png") as blend:
                self.assertEqual(blend.size, (53, 64))
                self.assertEqual(blend.getpixel((5, 32)), 128)      # the blend stays inside the one pixel of overlap
                self.assertEqual(blend.getpixel((4, 32)), 255)
                self.assertEqual(blend.getpixel((6, 32)), 0)
            with Image.open(result) as after:
                self.assertEqual(after.getpixel((6, 32)), (90, 110, 130, 240))
            sampler = next(node["inputs"] for node in graphs[0].values() if node["class_type"] == "KSampler")
            self.assertEqual((sampler["steps"], sampler["scheduler"]), (12, "karras"))

    def test_cropped_edit_uses_feather_or_ramp_in_output_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "source.png"
            Image.new("RGB", (64, 64), (20, 20, 20)).save(src)
            mask = root / "mask.png"
            alpha = Image.new("L", (64, 64))
            alpha.paste(255, (16, 16, 48, 48))
            alpha.save(mask)
            render = mock.Mock()

            def inner(job, crop, resolve, render_arg):
                self.assertIs(render_arg, render)
                with Image.open(resolve(job["input"])) as image:
                    out = crop / "output.png"
                    Image.new("RGB", image.size, (220, 220, 220)).save(out)
                return out

            for options, edge, name in (({"feather": 2}, 72, "feather"), ({"ramp": 3}, 87, "ramp")):
                with self.subTest(name=name):
                    dest = root / name
                    path = repaint.run_cropped({
                        "kind": "edit", "input": str(src), "mask": str(mask), "crop_context": .5,
                        "work_pixels": 4096, **options,
                    }, dest, Path, render, inner, "final.png")
                    report = json.loads((dest / "crop.json").read_text())
                    self.assertEqual(report[name], options[name])
                    with Image.open(path) as after:
                        self.assertEqual(after.getpixel((15, 32)), (20, 20, 20, 255))
                        self.assertEqual(after.getpixel((16, 32)), (edge, edge, edge, 255))
                        self.assertEqual(after.getpixel((32, 32)), (220, 220, 220, 255))
            render.assert_not_called()

            def blanked(job, crop, resolve, render_arg):
                Image.new("RGB", (32, 32), "magenta").save(crop / "hole.png")
                return inner(job, crop, resolve, render_arg)

            # Only a redraw by a model that saw neither mask nor hole reaches the check.
            for kind, paint, seen in (("edit", inner, True), ("edit", blanked, False), ("inpaint", inner, False)):
                with self.subTest(kind=kind, seen=seen), mock.patch.object(
                        repaint, "paste_check", return_value={"ok": True, "reasons": []}) as check:
                    facts = {}
                    repaint.run_cropped({"kind": kind, "input": str(src), "mask": str(mask), "crop_context": .5,
                                         "work_pixels": 4096}, root / f"{kind}-{seen}", Path, render, paint, "final.png", facts=facts)
                    self.assertEqual(check.call_args.kwargs["redraw"] is not None, seen)
                    self.assertIs(facts["redraw"], check.call_args.kwargs["redraw"])

    def test_a_redraw_excuses_no_join_where_it_ends_or_where_its_colours_were_changed(self):
        def seam(name, model, box=(64, 64, 320, 320), **job):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                src, mask = root / "source.png", root / "mask.png"
                Image.new("RGB", (384, 384), "#a99584").save(src)
                area = Image.new("L", (384, 384))
                area.paste(255, box)
                area.save(mask)

                def inner(sub, crop, resolve, render):
                    Image.new("RGB", tuple(sub["size"]), model).save(crop / "drawn.png")
                    return crop / "drawn.png"

                real, used = repaint.paste_check, []
                with mock.patch.object(repaint, "paste_check", side_effect=lambda *a, **k: used.append(k["redraw"]) or real(*a, **k)):
                    repaint.run_cropped({"kind": "edit", "input": str(src), "mask": str(mask), "work_pixels": 65536, "feather": 0,
                                         "crop_context": .5, **job}, root / name, Path, None, inner, "edited.png")
                report = json.loads((root / name / "crop.json").read_text())["paste_check"]
                return report["seam_band"], used[0] is not None

        for name, more, used in (("wide", {}, True), ("tight", {"crop_context": 0}, False),
                                 ("frame", {"box": (0, 64, 200, 320)}, True)):
            with self.subTest(name):
                value, seen = seam(name, "#b9a594", **more)
                self.assertGreater(value, 3.5)
                self.assertEqual(seen, used)
        value, seen = seam("lock", "#a99584", intended_colours=["#2047bd"], colour_mode="lock")
        self.assertTrue(seen)
        self.assertGreater(value, 3.5)

    def test_legacy_extend_rejects_zero_padding_before_render(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "source.png"
            Image.new("RGB", (32, 32)).save(src)
            render = mock.Mock()
            with self.assertRaisesRegex(ValueError, r"pad is \[left, top, right, bottom\] in pixels"):
                repaint.run_legacy_repair({
                    "kind": "outpaint", "input": str(src), "engine": "sdxl", "pad": [0, 0, 0, 0],
                }, root, Path, render)
            render.assert_not_called()

    def test_mask_array_preserves_binary_pixels_with_and_without_resize(self):
        hard = np.array([[True, False], [False, True]])
        expected = np.array([[255, 0], [0, 255]], dtype=np.uint8)
        for mask in (hard, Image.fromarray(expected)):
            with self.subTest(type=type(mask)):
                np.testing.assert_array_equal(repaint._as_mask_array(mask), expected)
                np.testing.assert_array_equal(repaint._as_mask_array(mask, (4, 4)),
                                              np.repeat(np.repeat(expected, 2, axis=0), 2, axis=1))

    def test_measure_requires_both_outside_metrics_and_checks_alpha_independently(self):
        with tempfile.TemporaryDirectory() as temp:
            artifact = Path(temp) / "retouched.png"
            report = artifact.with_name("paste.json")
            for changed, maximum, alpha, expected in (
                (0, 0, 0, (True, True)),
                (1, 0, 0, (False, True)),
                (0, 1, 0, (False, True)),
                (0, 0, 1, (True, False)),
            ):
                with self.subTest(changed=changed, maximum=maximum, alpha=alpha):
                    report.write_text(json.dumps({"outside_changed": changed, "outside_max": maximum,
                                                  "alpha_max": alpha}))
                    self.assertEqual(repaint_run.measure({}, artifact),
                                     dict(zip(("outside_unchanged", "alpha_preserved"), expected)))

    def test_plugin_contract_and_engine_table(self):
        self.assertNotIn("repaint", registry.ERRORS)
        spec = registry.PLUGINS["repaint"]
        self.assertEqual(spec["primary"], "retouched.png")
        engines = {"sdxl", "klein", "anime", "zimage", "qwenedit", "flux1", "krea2", "chroma", "sd15"}
        self.assertEqual(set(spec["models"]), engines)
        table = repaint.load_engine_table()
        self.assertEqual(table["schema"], "artpipe.engines/1")
        self.assertEqual(set(table["engines"]), engines)
        self.assertEqual({name: table["engines"][name]["commercial_use"] for name in ("flux1", "krea2", "chroma")},
                         {"flux1": "no", "krea2": "conditional", "chroma": "yes"})
        needs = repaint_plan.needs({"engine": "zimage", "element": "lantern"})
        self.assertEqual(needs["group"], "comfy/zimage")
        self.assertEqual(needs["packages"], ["PIL", "numpy", "scipy", "cv2", "torch", "safetensors"])
        self.assertCountEqual(needs["nodes"], [
            "LoadImage", "SaveImage", "VAEDecode", "CLIPTextEncode", "VAEEncode",
            "ImageToMask", "SetLatentNoiseMask", "ModelPatchLoader", "ZImageFunControlnet",
        ])

    def test_capability_table_rejections_carry_alternatives(self):
        cases = [
            ({"kind": "repaint", "engine": "flux1", "mask": "m.png", "references": ["r.png"], "prompt": "fix"}, "references", "klein"),
            ({"kind": "repaint", "engine": "chroma", "mask": "m.png", "control": "c.png", "prompt": "fix"}, "control", "sdxl"),
            ({"kind": "repaint", "engine": "zimage", "pad": [64, 0, 0, 0], "prompt": "extend"}, "extend", "sdxl"),
            (
                {"kind": "repaint", "engine": "anime", "mask": "m.png", "references": ["r.png"], "prompt": "fix"},
                "references",
                "klein",
            ),
            (
                {"kind": "repaint", "engine": "klein", "mask": "m.png", "negative": "blur", "prompt": "fix"},
                "negative",
                "sdxl",
            ),
            (
                {"kind": "repaint", "engine": "klein", "mask": "m.png", "strength": 0.4, "prompt": "fix"},
                "partial_strength",
                "sdxl",
            ),
        ]
        for step, expected_field, expected_alt in cases:
            with self.assertRaises(ValueError) as ctx:
                repaint_plan.validate(step)
            err = ctx.exception
            payload = getattr(err, "unsupported_payload", None)
            self.assertIsNotNone(payload, msg=f"missing payload for {step}")
            self.assertEqual(payload["unsupported"]["field"], expected_field)
            alt_engines = {a["engine"] for a in payload["alternatives"]}
            self.assertIn(expected_alt, alt_engines)

        with self.assertRaises(ValueError):
            repaint_plan.validate({"kind": "repaint", "engine": "sdxl", "prompt": "no selection"})
        with self.assertRaises(ValueError):
            repaint_plan.validate(
                {"kind": "repaint", "engine": "sdxl", "mask": "m.png", "box": [0, 0, 32, 32], "prompt": "two"}
            )

    def test_lora_stack_reaches_the_graph_in_order(self):
        base = {"id": "stack", "kind": "repaint", "engine": "sdxl", "box": [8, 8, 40, 40], "prompt": "p", "seed": 3,
                "work_pixels": 4096}
        with self.assertRaisesRegex(ValueError, "use loras or lora"):
            repaint_plan.validate({**base, "lora": "a.safetensors", "loras": [{"file": "b.safetensors", "weight": 1}]})
        with self.assertRaisesRegex(ValueError, "file and weight"):
            repaint_plan.validate({**base, "loras": [{"file": "b.safetensors"}]})
        stack = [{"file": "a.safetensors", "weight": 0.6}, {"file": "b.safetensors", "weight": 0.3}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "s.png"
            _make_textured_rgba(48, 48, alpha=False).save(src)
            graphs = []
            for name, extra in (("single", {"lora": "a.safetensors", "lora_weight": 0.6}), ("stack", {"loras": stack})):
                dest = root / name
                dest.mkdir()
                render_fn, calls = _fake_render_factory(dest)
                step = {**base, "input": str(src), **extra}
                repaint_plan.validate(step)
                repaint_run.run(step, dest, Path, render_fn)
                graphs.append([(n["inputs"]["lora_name"], n["inputs"]["strength_model"])
                               for n in calls[0].values() if n["class_type"] == "LoraLoaderModelOnly"])
        self.assertEqual(graphs[0], [("a.safetensors", 0.6)])
        self.assertEqual(graphs[1], [("a.safetensors", 0.6), ("b.safetensors", 0.3)])

    def test_mask_box_and_element_modes_preserve_outside_and_alpha_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(128, 128, alpha=True)
            src_path = root / "src.png"
            src.save(src_path)

            mask_im = Image.new("L", (128, 128), 0)
            ImageDraw.Draw(mask_im).ellipse([36, 36, 92, 92], fill=255)
            mask_path = root / "mask.png"
            mask_im.save(mask_path)

            # 1. Mask mode on native SDXL
            d_mask = root / "out_mask"
            d_mask.mkdir()
            render_fn, calls = _fake_render_factory(d_mask)
            step_mask = {
                "id": "rp_mask",
                "kind": "repaint",
                "engine": "sdxl",
                "input": str(src_path),
                "mask": str(mask_path),
                "prompt": "restore textured ceramic pattern",
                "seed": 17,
                "work_pixels": 65536,
            }
            repaint_plan.validate(step_mask)
            out_file = repaint_run.run(step_mask, d_mask, Path, render_fn)
            self.assertTrue(out_file.is_file())
            self.assertEqual(len(calls), 1)
            measured = repaint_run.measure(step_mask, out_file)
            self.assertEqual(measured, {"outside_unchanged": True, "alpha_preserved": True})

            with Image.open(out_file) as out_im:
                out_arr = np.asarray(out_im.convert("RGBA"), dtype=np.uint8)
            src_arr = np.asarray(src, dtype=np.uint8)
            outside = np.asarray(mask_im, dtype=np.uint8) == 0
            self.assertTrue(np.array_equal(out_arr[outside], src_arr[outside]))
            self.assertTrue(np.array_equal(out_arr[..., 3], src_arr[..., 3]))

            paste_doc = json.loads((d_mask / "paste.json").read_text())
            inputs_doc = json.loads((d_mask / "inputs.json").read_text())
            self.assertEqual(paste_doc["outside_changed"], 0)
            self.assertEqual(paste_doc["alpha_max"], 0)
            self.assertIsNone(paste_doc["tuned_profile"])
            self.assertEqual(inputs_doc["applied"]["repaint"]["support"], "native")

            # 2. Box mode on emulated Klein + colour_mode='lock'
            d_box = root / "out_box"
            d_box.mkdir()
            render_box, _ = _fake_render_factory(d_box, shift_rgb=(40, -30, 20))
            step_box = {
                "id": "rp_box",
                "kind": "repaint",
                "engine": "klein",
                "input": str(src_path),
                "box": [40, 40, 88, 88],
                "feather": 0,
                "intended_colours": ["#5a6e8c", "#788ca8"],
                "colour_mode": "lock",
                "prompt": "repaint central tile",
                "seed": 23,
                "work_pixels": 65536,
            }
            repaint_plan.validate(step_box)
            out_box = repaint_run.run(step_box, d_box, Path, render_box)
            with Image.open(out_box) as ob:
                ob_arr = np.asarray(ob.convert("RGBA"), dtype=np.uint8)
            box_mask = np.zeros((128, 128), dtype=bool)
            box_mask[40:88, 40:88] = True
            self.assertTrue(np.array_equal(ob_arr[~box_mask], src_arr[~box_mask]))
            self.assertTrue(np.array_equal(ob_arr[..., 3], src_arr[..., 3]))

            # 3. Element mode with the segment block stubbed
            d_el = root / "out_el"
            d_el.mkdir()
            render_el, _ = _fake_render_factory(d_el)

            def _fake_segment(image, element, out_dir, *, predictor=None, **_kw):
                self.assertEqual(element, "ceramic handle")
                m_out = Path(out_dir) / "el_mask.png"
                mask_im.save(m_out)
                return m_out

            with mock.patch("segment.segment_element_mask", side_effect=_fake_segment):
                step_el = {
                    "id": "rp_el",
                    "kind": "repaint",
                    "engine": "sdxl",
                    "input": str(src_path),
                    "element": "ceramic handle",
                    "element_grow": 2,
                    "prompt": "repaint ceramic handle",
                    "seed": 31,
                    "work_pixels": 65536,
                }
                repaint_plan.validate(step_el)
                out_el = repaint_run.run(step_el, d_el, Path, render_el)
            self.assertTrue(out_el.is_file())
            el_paste = json.loads((d_el / "paste.json").read_text())
            self.assertEqual(el_paste["selection"], "element")
            self.assertEqual(el_paste["outside_changed"], 0)

    def test_extend_1side_and_2sides_preserve_core_and_record_tuned_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(96, 80, alpha=False)
            src_path = root / "scene.png"
            src.save(src_path)

            for idx, (eng, pad) in enumerate([("sdxl", [32, 0, 0, 0]), ("klein", [32, 0, 32, 16])]):
                dest = root / f"ext_{idx}"
                dest.mkdir()
                render_fn, _ = _fake_render_factory(dest, shift_rgb=(4, -3, 5))
                step = {
                    "id": f"ext_{eng}",
                    "kind": "repaint",
                    "engine": eng,
                    "input": str(src_path),
                    "pad": pad,
                    "overlap": 8,
                    "feather": 12,
                    "prompt": "extend textured stone wall",
                    "seed": 19 + idx,
                    "work_pixels": 65536,
                }
                repaint_plan.validate(step)
                fake_tuned = {
                    "promoted": True,
                    "confidence": "high",
                    "recommended_settings": {"steps": 28, "cfg": 6.0},
                }
                with mock.patch("model_profiles.load_tuned_profile", create=True, return_value=fake_tuned):
                    out_path = repaint_run.run(step, dest, Path, render_fn)
                with Image.open(out_path) as out_im:
                    out_arr = np.asarray(out_im.convert("RGB"), dtype=np.uint8)
                self.assertEqual(out_arr.shape[1], 96 + pad[0] + pad[2])
                self.assertEqual(out_arr.shape[0], 80 + pad[1] + pad[3])
                paste_doc = json.loads((dest / "paste.json").read_text())
                self.assertEqual(paste_doc["mode"], "extend")
                self.assertEqual(paste_doc["outside_changed"], 0)
                self.assertEqual(paste_doc["outside_max"], 0)
                self.assertTrue(paste_doc["tuned_profile"]["promoted"])

    def test_requested_palette_at_an_existing_outline_does_not_raise_a_seam_alarm(self):
        before = Image.new("RGB", (384, 384), "#a99584")
        mask = Image.new("L", before.size)
        box = (64, 64, 320, 320)
        before.paste("#827762", box)
        mask.paste(255, box)
        colour = "#2047bd"
        after = before.copy()
        after.paste(colour, box)
        options = {"feather": 0, "intended_colours": [colour], "check_outside": True}
        self.assertIn("seam_band", " ".join(repaint.paste_check(after, before, mask, feather=0)["reasons"]))
        self.assertTrue(repaint.paste_check(after, before, mask, **options)["ok"])
        padded = {**options, "intended_colours": [" " + colour + " "]}
        self.assertTrue(repaint.paste_check(after, before, mask, **padded)["ok"])
        wrong_palette = {**options, "intended_colours": ["#e84613"]}
        self.assertIn("foreign_share", " ".join(repaint.paste_check(after, before, mask, **wrong_palette)["reasons"]))
        soft = repaint.soften(mask, 6)
        feathered = repaint.paste_layer(before, after, soft)
        self.assertTrue(repaint.paste_check(feathered, before, soft, **{**options, "feather": 6})["ok"])
        repaint.check_method({"kind": "repaint", "method": "surface", "intended_colours": [colour]})

        # The same requested colour cannot excuse a seam through the subject's interior.
        inside = (100, 100, 284, 284)
        mask_inside = Image.new("L", before.size)
        mask_inside.paste(255, inside)
        cut = before.copy()
        cut.paste(colour, inside)
        cut_report = repaint.paste_check(cut, before, mask_inside, **options)
        self.assertIn("seam_band", " ".join(cut_report["reasons"]))
        left, top, right, bottom = cut_report["seam_band_box"]
        self.assertTrue(0 <= left < right <= before.width and 0 <= top < bottom <= before.height)
        self.assertTrue(any(left <= x < right or top <= x < bottom for x in (100, 283)))
        self.assertLess(min(right - left, bottom - top), 20)
        halo = after.copy()
        ImageDraw.Draw(halo).rectangle((65, 65, 318, 318), outline="white", width=7)
        self.assertIn("seam_band", " ".join(repaint.paste_check(halo, before, mask, **options)["reasons"]))
        # On a dark colour a black rim is no shade of it, and a rim of the old paint is no reflection.
        for rim, feather in (("black", 0), ("black", 6), ("#303030", 0), ("#303030", 6), ("#827762", 6)):
            with self.subTest(rim=rim, feather=feather):
                halo.paste("#1f5a3c", box)
                ImageDraw.Draw(halo).rectangle((65, 65, 318, 318), outline=rim, width=7)
                rimmed = repaint.paste_check(halo, before, mask, feather=feather, intended_colours=["#1f5a3c"])
                self.assertIn("seam_band", " ".join(rimmed["reasons"]))
        after.putpixel((0, 0), (0, 0, 0))
        self.assertIn("outside_leak", " ".join(repaint.paste_check(after, before, mask, **options)["reasons"]))

    def test_seam_check_measures_what_the_paste_added_to_the_redraw(self):
        before = Image.new("RGB", (384, 384), "#a99584")
        box, wide = (64, 64, 320, 320), (64, 64, 352, 320)
        mask = Image.new("L", before.size)
        mask.paste(255, box)

        def check(redraw, seen=True, **options):
            after = repaint.paste_layer(before.convert("RGBA"), redraw.convert("RGBA"), mask)
            return repaint.paste_check(after, before, mask, feather=0, redraw=redraw if seen else None, **options)

        # A new thing that ends at the mask in the redraw too is no join.
        thing = before.copy()
        thing.paste("#827762", box)
        self.assertGreater(check(thing, seen=False)["seam_band"], 3.5)
        self.assertEqual(check(thing)["seam_band"], 0)
        # A redraw brighter than the picture everywhere leaves a visible patch.
        self.assertGreater(check(Image.new("RGB", before.size, "#b9a594"))["seam_band"], 3.5)
        # A thing larger than the mask leaves its edge behind; the redraw without it does not excuse that.
        dark = before.copy()
        dark.paste("#202020", (48, 48, 336, 336))
        kept = repaint.paste_layer(dark.convert("RGBA"), before.convert("RGBA"), mask)
        self.assertGreater(repaint.paste_check(kept, dark, mask, feather=0, redraw=before)["seam_band"], 3.5)

        # Paint that runs on past the mask is cut there, also in a declared colour along an old outline.
        old = before.copy()
        old.paste("#827762", box)
        painted = old.point(lambda v: v + 1)
        painted.paste("#2047bd", wide)
        after = repaint.paste_layer(old.convert("RGBA"), painted.convert("RGBA"), mask)
        options = {"feather": 0, "intended_colours": ["#2047bd"]}
        self.assertEqual(repaint.paste_check(after, old, mask, **options)["seam_band"], 0)
        self.assertGreater(repaint.paste_check(after, old, mask, redraw=painted, **options)["seam_band"], 3.5)
        # A redraw that painted the whole picture in it does not show where the thing ends.
        flood = Image.new("RGB", before.size, "#2047bd")
        after = repaint.paste_layer(old.convert("RGBA"), flood.convert("RGBA"), mask)
        self.assertEqual(repaint.paste_check(after, old, mask, redraw=flood, **options)["seam_band"], 0)

    def test_paste_check_allows_prompt_requested_colour_and_catches_unasked_colour(self):
        before = Image.new("RGB", (384, 384), "#a99584")
        mask = Image.new("L", before.size)
        box = (64, 64, 320, 320)
        before.paste("#827762", box)
        mask.paste(255, box)
        blue_after = before.copy()
        blue_after.paste("#2047bd", box)
        # Brief asks for blue in prompt without hex intended_colours: passes paste_check.
        asked = repaint.paste_check(
            blue_after, before, mask, feather=0, prompt="Change the brown box to blue. Keep everything else the same.",
            check_outside=True,
        )
        self.assertTrue(asked["ok"], asked)
        # Unasked colour change (hot magenta when blue was asked, or blue when removing a scratch) is still caught.
        magenta_after = before.copy()
        magenta_after.paste("#fa14be", box)
        unasked = repaint.paste_check(
            magenta_after, before, mask, feather=0, prompt="Change the brown box to blue.", check_outside=True,
        )
        self.assertFalse(unasked["ok"])
        self.assertIn("foreign_share", " ".join(unasked["reasons"]))
        no_colour_asked = repaint.paste_check(
            blue_after, before, mask, feather=0, prompt="Remove the blue stain on the surface.", check_outside=True,
        )
        self.assertFalse(no_colour_asked["ok"])
        self.assertIn("foreign_share", " ".join(no_colour_asked["reasons"]))
        # Interior seam with the requested colour is still caught.
        inside = (100, 100, 284, 284)
        mask_inside = Image.new("L", before.size)
        mask_inside.paste(255, inside)
        cut = before.copy()
        cut.paste("#2047bd", inside)
        self.assertIn("seam_band", " ".join(repaint.paste_check(
            cut, before, mask_inside, feather=0, prompt="Change the box to blue.", check_outside=True,
        )["reasons"]))
        # prompt_recipe target colour is honoured without admitting source colour.
        recipe_swatches = repaint.prompt_colours(
            "Change the red parts to blue. No red is left.",
            {"instruction": "recolour", "source": "red", "colour": "blue"},
        )
        self.assertTrue(recipe_swatches)
        self.assertNotIn("#c82828", recipe_swatches)

    def test_a_colour_the_words_keep_or_point_at_is_not_asked_for(self):
        swatches = repaint.PROMPT_COLOUR_SWATCHES
        for prompt, asked in {
            "Paint the door blue, keep the red roof red.": {"blue"},
            "Make the car green but leave the yellow stripes.": {"green"},
            "Change the box to blue while keeping the red lid unchanged.": {"blue"},
            "Don\u2019t touch the red roof. Paint the wall white.": {"white"},
            "Turn the wall blue except the red door.": {"blue"},
            "Make the red car blue.": {"blue"},
            "Change the shirt to blue instead of red.": {"blue"},
            "Turn red, green and yellow parts into blue.": {"blue"},
            "A blue vase next to the red chair.": {"blue"},
            "Remove the red stain and paint the wall white.": {"white"},
            "Give the woman a red coat with white buttons.": {"red", "white"},
            "Paint the hull blue and white.": {"blue", "white"},
            "Remove the blue stain.": set(),
        }.items():
            found = set(repaint.prompt_colours(prompt))
            self.assertEqual(found, {shade for name in asked for shade in swatches[name]}, prompt)
        self.assertEqual(repaint.prompt_colours("Change the box to #2047BD."), ["#2047bd"])
        before = Image.new("RGB", (384, 384), "#a99584")
        box = (64, 64, 320, 320)
        before.paste("#827762", box)
        mask = Image.new("L", before.size)
        mask.paste(255, box)
        for colour, ok in (("#2047bd", True), ("#c82828", False)):
            after = before.copy()
            after.paste(colour, box)
            got = repaint.paste_check(after, before, mask, feather=0, prompt="Paint the box blue, keep the red lid as it is.")
            self.assertEqual(got["ok"], ok, got["reasons"])

    def test_shaded_subject_in_a_loose_mask_keeps_its_own_outline(self):
        """A photographed pot: soft edge, shade, reflections, and a mask that lies a few pixels outside it."""
        y, x = np.mgrid[:384, :384].astype(np.float32)
        body = np.hypot(x - 192, y - 192) - 120
        cover = np.clip(.5 - body / 3, 0, 1)[..., None]
        light = np.clip(1.05 - (x + y - 130) / 700, .35, 1)[..., None]
        shine = 90 * np.exp(-((x - 150) ** 2 + (y - 140) ** 2) / 900)[..., None]
        room = np.stack([150 - y / 8, 140 - y / 8, 125 - y / 7], axis=-1)

        def photo(rgb):
            pot = np.asarray(rgb, np.float32) * light + shine
            return np.clip(room * (1 - cover) + pot * cover, 0, 255).astype(np.uint8)

        def soft(select):
            return repaint.soften(Image.fromarray((select * 255).astype(np.uint8)), 6)

        def report(new, mask):
            before = Image.fromarray(photo((236, 232, 226)))
            after = repaint.paste_layer(before, Image.fromarray(new), mask)
            return repaint.paste_check(after, before, mask, feather=6, intended_colours=["#1f5a3c", "#357856"])

        green, loose = photo((31, 90, 60)), soft(body < 4)
        self.assertEqual(report(green, loose)["reasons"], [])
        light = light ** 3                                  # velvet: most of it far darker than the colour named
        self.assertEqual(report(photo((31, 90, 60)), loose)["reasons"], [])
        spill = photo((236, 232, 226))
        spill[:] = (31, 90, 60)
        for name, new, mask in (("through the subject", green, soft(body < -30)), ("round the subject", spill, soft(body < 25)),
                                ("one half only", green, soft((body < 4) & (x < 190)))):
            with self.subTest(name):
                self.assertIn("seam_band", " ".join(report(new, mask)["reasons"]))

    def test_paste_check_and_extend_check_catch_all_eight_known_bads(self):
        before = np.asarray(_make_textured_rgba(160, 160, alpha=False), dtype=np.uint8)
        mask = np.zeros((160, 160), dtype=np.uint8)
        mask[48:112, 48:112] = 255
        soft = np.asarray(repaint.soften(Image.fromarray(mask, "L"), 6), dtype=np.uint8)

        # Clean baseline passes
        clean = before.copy()
        res_clean = repaint.paste_check(clean, before, soft, feather=6, check_outside=True)
        self.assertTrue(res_clean["ok"], msg=res_clean)
        self.assertEqual((res_clean["seam_mean"], res_clean["boundary_grad_p90"], res_clean["outside_changed"]),
                         (0.0, 0.0, 0))

        # 1. Seam at mask edge
        seamed = before.copy()
        seamed[mask > 0] = np.clip(seamed[mask > 0].astype(np.int16) + 75, 0, 255).astype(np.uint8)
        r1 = repaint.paste_check(seamed, before, soft, feather=6)
        self.assertFalse(r1["ok"])
        self.assertGreater(r1["seam_band"], repaint.PASTE_LIMITS["seam_band"])
        self.assertEqual((r1["seam_mean"], r1["seam_p90"], r1["seam_arc"], r1["seam_band"]), (12.12, 27.12, .516, 28.061))
        self.assertEqual(r1["seam_band_share"], .706)
        self.assertEqual((r1["boundary_grad_mean"], r1["boundary_grad_p90"]), (3.49, 8.78))

        # 2. Flat backdrop patch inside textured region
        bg_patch = before.copy()
        bg_patch[60:100, 60:100] = np.array([115, 130, 145], dtype=np.uint8)
        r2 = repaint.paste_check(bg_patch, before, soft, feather=6)
        self.assertFalse(r2["ok"])
        self.assertGreater(r2["backdrop_patch_share"], repaint.PASTE_LIMITS["backdrop_patch_share"])
        self.assertEqual((r2["backdrop_patch_px"], r2["backdrop_patch_share"]), (176, .056))

        # 3. Detached island floating on flat backdrop
        flat_scene = np.full((160, 160, 3), 242, dtype=np.uint8)
        flat_scene[20:140, 20:62] = np.array([70, 95, 150], dtype=np.uint8)
        island_after = flat_scene.copy()
        island_after[70:108, 76:108] = np.array([70, 95, 150], dtype=np.uint8)
        r3 = repaint.paste_check(island_after, flat_scene, soft, feather=6)
        self.assertFalse(r3["ok"])
        self.assertGreater(r3["detached_island_px"], repaint.PASTE_LIMITS["detached_island_px"])
        self.assertEqual(r3["detached_island_px"], 1216)

        # 4. Foreign colour (blocked without intended_colours, allowed with intended_colours)
        foreign = before.copy()
        alpha_f = (soft.astype(np.float32) / 255.0)[..., None]
        hot = np.zeros_like(before)
        hot[..., 0], hot[..., 1], hot[..., 2] = 250, 20, 190
        foreign = np.clip(np.rint(before * (1 - alpha_f) + hot * alpha_f), 0, 255).astype(np.uint8)
        r4 = repaint.paste_check(foreign, before, soft, feather=6)
        self.assertGreater(r4["foreign_share"], repaint.PASTE_LIMITS["foreign_share"])
        r4_allowed = repaint.paste_check(foreign, before, soft, feather=6, intended_colours=["#fa14be"])
        self.assertLessEqual(r4_allowed["foreign_share"], repaint.PASTE_LIMITS["foreign_share"])
        self.assertEqual((r4["foreign_share"], r4_allowed["foreign_share"]), (1.0, 0.0))

        # 5. Detail surge (high-frequency noise inside mask)
        rng = np.random.default_rng(7)
        noise = np.clip(
            before.astype(np.int16) + rng.integers(-85, 86, size=before.shape),
            0,
            255,
        ).astype(np.uint8)
        surged = np.clip(np.rint(before * (1 - alpha_f) + noise * alpha_f), 0, 255).astype(np.uint8)
        r5 = repaint.paste_check(surged, before, soft, feather=6)
        self.assertFalse(r5["ok"])
        self.assertGreater(r5["detail_surge"], repaint.PASTE_LIMITS["detail_surge"])
        self.assertEqual(r5["detail_surge"], 26.41)

        # 6. Leak outside the mask
        leaked = before.copy()
        leaked[5:20, 5:20] = 255
        r6 = repaint.paste_check(leaked, before, soft, feather=6, check_outside=True)
        self.assertFalse(r6["ok"])
        self.assertGreater(r6["outside_changed"], 0)
        self.assertEqual((r6["outside_changed"], r6["outside_max"]), (225, 145))

        # 7 & 8. Extend grey fill and repeated tile (crop 48 px off a 208x160 wave scene, then restore)
        full_scene = np.asarray(_make_textured_rgba(208, 160, alpha=False), dtype=np.uint8)
        before_crop_ext = full_scene[:, 48:, :]
        pad = (48, 0, 0, 0)
        _, blend_m = repaint.outpaint_masks((160, 160), pad, overlap=0, feather=8)
        core_ext = repaint.extend_edges(Image.fromarray(before_crop_ext, "RGB"), pad)
        smooth_ext = np.asarray(
            repaint.paste_layer(core_ext, Image.fromarray(full_scene, "RGB"), blend_m, preserve_alpha=False),
            dtype=np.uint8,
        )
        ec_ok = repaint.extend_check(smooth_ext, before_crop_ext, pad, overlap=0, feather=8)
        self.assertTrue(ec_ok["ok"], msg=ec_ok)
        self.assertEqual((ec_ok["extend_seam_ratio"], ec_ok["grey_fill_share"], ec_ok["tile_repeat_score"]),
                         (1.0344, 0.0, .2929))

        grey_ext = smooth_ext.copy()
        grey_ext[:, :44, :] = 128
        ec_grey = repaint.extend_check(grey_ext, before_crop_ext, pad, overlap=0, feather=8)
        self.assertFalse(ec_grey["ok"])
        self.assertGreater(ec_grey["grey_fill_share"], repaint.EXTEND_LIMITS["grey_fill_share"])
        self.assertEqual(ec_grey["grey_fill_share"], .875)

        tiled_ext = smooth_ext.copy()
        tiled_ext[:, :48, :] = before_crop_ext[:, :48, :]
        ec_tile = repaint.extend_check(tiled_ext, before_crop_ext, pad, overlap=0, feather=0)
        self.assertFalse(ec_tile["ok"])
        self.assertGreater(ec_tile["tile_repeat_score"], repaint.EXTEND_LIMITS["tile_repeat_score"])
        self.assertEqual(ec_tile["tile_repeat_score"], 1.0)

    def test_paste_layer_through_compose_matches_composite_and_keeps_alpha(self):
        rng = np.random.default_rng(3)
        for mode in ("RGBA", "RGB"):
            src = Image.fromarray(rng.integers(0, 256, (40, 52, len(mode)), dtype=np.uint8), mode)
            fresh = Image.fromarray(rng.integers(0, 256, (40, 52, 3), dtype=np.uint8), "RGB").convert("RGBA")
            mask = Image.fromarray(rng.integers(0, 256, (40, 52), dtype=np.uint8), "L")
            new = repaint.paste_layer(src, fresh, mask, preserve_alpha=True)
            src_rgba = src.convert("RGBA")
            fresh.putalpha(src_rgba.getchannel("A"))
            old = Image.composite(fresh, src_rgba, mask)
            self.assertEqual(np.asarray(new).tobytes(), np.asarray(old).tobytes(), mode)
            outside = np.asarray(mask) == 0
            self.assertTrue((np.asarray(new)[outside] == np.asarray(src_rgba)[outside]).all())

    def test_inpaint_latent_option_selects_the_latent_node(self):
        base = {"kind": "inpaint", "mode": "inpaint", "engine": "sdxl", "prompt": "p", "seed": 1}
        node = lambda j: {n["class_type"] for n in repaint.repair_graph(j, Path(".")).values()}
        self.assertIn("SetLatentNoiseMask", node(dict(base, denoise=0.95)))
        self.assertIn("VAEEncodeForInpaint", node(dict(base, denoise=0.95, inpaint_latent="vae_inpaint")))
        self.assertIn("SetLatentNoiseMask", node(dict(base, denoise=0.7)))
        got = node(dict(base, denoise=1.0, inpaint_latent="noise_mask"))
        self.assertIn("SetLatentNoiseMask", got)
        self.assertNotIn("VAEEncodeForInpaint", got)
        out_base = {"kind": "outpaint", "mode": "outpaint", "engine": "sdxl", "prompt": "p", "seed": 1, "denoise": 0.88}
        for pf in ("reflect", "edge"):
            pf_nodes = node(dict(out_base, prefill=pf))
            self.assertIn("SetLatentNoiseMask", pf_nodes)
            self.assertNotIn("VAEEncodeForInpaint", pf_nodes)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(64, 64, alpha=False)
            src_path = root / "s.png"
            src.save(src_path)
            dest = root / "ext_edge"
            dest.mkdir()
            render_fn, calls = _fake_render_factory(dest)
            step = {
                "id": "ext_edge",
                "kind": "repaint",
                "engine": "sdxl",
                "input": str(src_path),
                "pad": [32, 0, 0, 0],
                "prefill": "edge",
                "prompt": "extend",
                "seed": 7,
                "work_pixels": 16384,
            }
            repaint_run.run(step, dest, Path, render_fn)
            g_nodes = {n["class_type"] for n in calls[0].values()}
            self.assertIn("SetLatentNoiseMask", g_nodes)
            self.assertNotIn("VAEEncodeForInpaint", g_nodes)

    def test_differential_ramps_the_model_mask_and_keeps_outside_bytes(self):
        base = {"kind": "inpaint", "mode": "inpaint", "engine": "sdxl", "prompt": "p", "seed": 1, "denoise": 1.0}
        nodes = {n["class_type"] for n in repaint.repair_graph(dict(base, differential=16), Path(".")).values()}
        self.assertIn("DifferentialDiffusion", nodes)
        self.assertIn("SetLatentNoiseMask", nodes)
        self.assertNotIn("VAEEncodeForInpaint", nodes)
        with self.assertRaises(ValueError):
            repaint.check_repaint_capabilities({"kind": "repaint", "engine": "klein", "differential": 8})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(96, 96, alpha=False)
            src.save(root / "s.png")
            m = np.zeros((96, 96), np.uint8)
            m[30:70, 30:70] = 255
            Image.fromarray(m).save(root / "m.png")
            dest = root / "out"
            dest.mkdir()
            render_fn, calls = _fake_render_factory(dest)
            step = {"id": "dd", "kind": "repaint", "engine": "sdxl", "input": str(root / "s.png"),
                    "mask": str(root / "m.png"), "prompt": "p", "seed": 3, "differential": 12, "work_pixels": 16384}
            out = repaint_run.run(step, dest, Path, render_fn)
            self.assertIn("DifferentialDiffusion", {n["class_type"] for n in calls[0].values()})
            model_mask = np.asarray(Image.open(dest / "crop" / "mask.png").convert("L"))
            self.assertGreater(len(np.unique(model_mask)), 4)  # a ramp, not a hard mask
            after = np.asarray(Image.open(out).convert("RGBA"))
            self.assertTrue((after[m == 0] == np.asarray(src.convert("RGBA"))[m == 0]).all())

    def test_inpaint_model_and_controlnet_paths(self):
        base = {"kind": "inpaint", "mode": "inpaint", "engine": "sdxl", "prompt": "p", "seed": 1, "denoise": 1.0}
        graph = repaint.repair_graph(dict(base, inpaint_model="x/unet.safetensors"), Path("."))
        nodes = {n["class_type"] for n in graph.values()}
        self.assertTrue({"UNETLoader", "InpaintModelConditioning"} <= nodes)
        self.assertNotIn("VAEEncodeForInpaint", nodes)
        import model_profiles

        real = model_profiles.metadata
        fake = {"family": "xinsir-union", "files": {"controlnet": "c.safetensors"}}
        with mock.patch("model_profiles.metadata", side_effect=lambda mid, *a, **k: fake if mid == "promax" else real(mid, *a, **k)):
            graph = repaint.repair_graph(dict(base, inpaint_controlnet="promax"), Path("."))
        types = {n["inputs"].get("type") for n in graph.values() if n["class_type"] == "SetUnionControlNetType"}
        self.assertEqual(types, {"repaint"})
        self.assertIn("SetLatentNoiseMask", {n["class_type"] for n in graph.values()})
        self.assertEqual(repaint.block_defaults({"inpaint_model": "x"}, "sdxl"), {"differential": 32, "strength": 1.0})
        with self.assertRaises(ValueError):
            repaint.check_repaint_capabilities({"kind": "repaint", "engine": "klein", "inpaint_model": "x"})

    def test_block_defaults_never_inject_optional_weights_from_disk(self):
        for installed in (False, True):
            with mock.patch.object(repaint, "_installed_unet", return_value=installed), \
                    mock.patch.object(repaint, "_installed_controlnet", return_value=installed):
                inpaint = repaint.block_defaults({}, "sdxl")
                extend = repaint.block_defaults({"pad": [8, 0, 0, 0]}, "sdxl")
                self.assertNotIn("inpaint_model", inpaint)
                self.assertNotIn("inpaint_controlnet", extend)
                self.assertEqual(inpaint["differential"], 32)
                self.assertEqual(extend["prefill"], "reflect")
                self.assertNotIn("differential", repaint.block_defaults({"inpaint_latent": "vae_inpaint"}, "sdxl"))
        self.assertEqual(repaint.block_defaults({}, "klein"),
                         {"latent_mask": True, "differential": 32, "source_reference": False})
        self.assertEqual(repaint.block_defaults({"latent_mask": False}, "klein"), {})
        self.assertEqual(repaint.block_defaults({}, "qwenedit"), {})

    def test_klein_latent_mask_graph(self):
        j = {"kind": "inpaint", "mode": "inpaint", "engine": "klein", "prompt": "p", "seed": 1, "latent_mask": True,
             "differential": 16}
        nodes = [n["class_type"] for n in repaint.repair_graph(j, Path(".")).values()]
        for name in ("SetLatentNoiseMask", "ReferenceLatent", "DifferentialDiffusion", "SamplerCustomAdvanced"):
            self.assertIn(name, nodes)
        self.assertEqual(repaint.check_repaint_capabilities({"kind": "repaint", "engine": "klein", "latent_mask": True,
                                                             "differential": 16})["applied"]["repaint"]["support"], "native")
        with self.assertRaises(ValueError):
            repaint.check_repaint_capabilities({"kind": "repaint", "engine": "sdxl", "latent_mask": True})

    def test_design_views_part_edit_delegates_to_repaint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base_views"
            base_dir.mkdir()
            front = np.full((128, 128, 4), 255, dtype=np.uint8)
            front[:, :, :3] = 240
            front[24:116, 44:84, :3] = [60, 100, 160]
            back = front.copy()
            back[24:116, 44:84, :3] = [50, 80, 130]
            Image.fromarray(front, "RGBA").save(base_dir / "front.png")
            Image.fromarray(back, "RGBA").save(base_dir / "back.png")
            views_json = {
                "schema": design_views.SCHEMA,
                "reference": "front.png",
                "sheet": "sheet.png",
                "camera": {"projection": "orthographic", "orbit": "ccw", "yaw_90_side": "left"},
                "scale": {
                    "canvas": [128, 128],
                    "figure_height_px": 92,
                    "ground_y_px": 116,
                    "center_x_px": 64,
                    "figure_height_ratio": 0.7188,
                    "pixels_per_unit": 46.0,
                },
                "views": [
                    {"name": "front", "file": "front.png", "yaw": 0.0, "normalized": True},
                    {"name": "back", "file": "back.png", "yaw": 180.0, "normalized": True},
                ],
            }
            base_manifest = base_dir / "views.json"
            base_manifest.write_text(json.dumps(views_json))

            out_dir = root / "edited_views"
            out_dir.mkdir()
            render_fn, _ = _fake_render_factory(out_dir, shift_rgb=(35, -15, 10))
            job = {
                "id": "edit_part",
                "kind": "character",
                "engine": "klein",
                "seed": 41,
                "base": str(base_manifest),
                "views": [
                    {
                        "name": "front",
                        "box": [48, 40, 80, 72],
                        "feather": 0,
                        "prompt": "add brass buckle on chest",
                    }
                ],
            }
            design_views.validate_step(job)
            out_manifest = design_views.run_views(job, out_dir, Path, render_fn)
            self.assertTrue(out_manifest.is_file())
            self.assertEqual((out_dir / "back.png").read_bytes(), (base_dir / "back.png").read_bytes())
            with Image.open(out_dir / "front.png") as ef:
                ef_arr = np.asarray(ef.convert("RGBA"), dtype=np.uint8)
            box_m = np.zeros((128, 128), dtype=bool)
            box_m[40:72, 48:80] = True
            self.assertTrue(np.array_equal(ef_arr[~box_m], front[~box_m]))


class RepaintPlanningTests(unittest.TestCase):
    def test_repaint_help_explains_selection_and_engine_limits(self):
        self.assertEqual(registry.detail(registry.PLUGINS["repaint"])["conditions"], {
            "selection": "Supply exactly one of mask, box, element or pad.",
            "openings": repaint.OPENINGS_NOTE,
            "box": "[x0, y0, x1, y1] in source pixels with 0 <= x0 < x1 and 0 <= y0 < y1.",
            "pad": "[left, top, right, bottom] nonnegative pixels with at least one positive side.",
            "loop": "Needs pad. The pads of a looped axis become one painted gap; with zero pads, set overlap.",
            "alpha": "Needs pad. extend continues the layer's silhouette; sides it does not reach stay transparent.",
            "capabilities": "Unsupported engine + option combinations fail before execution; see workflows/artpipe/engines.json.",
        })

    def test_selector_and_optional_colour_grain_and_paste_validation(self):
        step = {"kind": "repaint", "engine": "sdxl", "prompt": "repair a sleeve"}
        cases = (
            ({}, "got none"), ({"box": [0, 0, 3, 2], "mask": "m.png"}, r"got \['mask', 'box'\]"),
            ({"box": [0, 1, 0, 9]}, r"box must be \[x0, y0, x1, y1\]"),
            ({"pad": [0, 0, 0, 0]}, "nonnegative integers with at least one positive side"),
            ({"element": 4}, "element must be a nonempty part or subject name"),
            ({"element": "   "}, "element must be a nonempty part or subject name"),
            ({"pad": [2, 0, 0, 0], "ramp": 4}, "use feather with pad"),
            ({"mask": "m.png", "context": -1}, "crop_context is a fraction"),
            ({"mask": "m.png", "context": 5}, "crop_context is a fraction"),
            ({"mask": "m.png", "context": 0, "batch_size": 2}, "crop_context takes a single take"),
            ({"mask": "m.png", "intended_colours": ["#000000"]*257}, "intended_colours"),
            ({"mask": "m.png", "grain_patches": [[0, 0, 15, 16]]}, "grain_patches needs"),
        )
        for extra, message in cases:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                repaint_plan.validate(dict(step, **extra))
        for limits in ([], {}, {"no_such_measure": 0}, {"seam_mean": -1}, {"seam_mean": "0"}, {"seam_mean": float("inf")}):
            with self.subTest(limits=limits), self.assertRaisesRegex(ValueError, "paste_limits expects nonnegative numbers"):
                repaint_plan.validate(dict(step, mask="m.png", paste_limits=limits))
        repaint_plan.validate(dict(step, box=[0, 1, 8, 10], feather=2, context=0,
                                   grain_patches=[[0, 0, 16, 16]], intended_colours=["#223344", "#997755"],
                                   paste_limits={"seam_mean": 0, "seam_arc": .1}))
        repaint_plan.validate(dict(step, pad=[2, 0, 0, 0], feather=2))

    def test_engine_options_and_resolved_engine_reach_specific_validators(self):
        base = {"kind": "repaint", "mask": "m.png", "prompt": "repair a sleeve"}
        with self.assertRaisesRegex(ValueError, "distill is a true/false option of engine qwenedit"):
            repaint_plan.validate(dict(base, engine="sdxl", distill=False))
        repaint_plan.validate(dict(base, engine="qwenedit", distill=False))
        with self.assertRaisesRegex(ValueError, "control_type is one of"):
            repaint_plan.validate(dict(base, model="zimage", control_type="unavailable"))
        with self.assertRaisesRegex(ValueError, "control_strength is 0 to 2"):
            repaint_plan.validate(dict(base, engine="zimage", control_strength=3))
        with mock.patch.object(repaint, "validate_crop_options", wraps=repaint.validate_crop_options) as crop:
            repaint_plan.validate(base)
            crop.assert_called_once_with(dict(base, crop_context=.5))
        without_kind = {"engine": "sdxl", "mask": "m.png", "prompt": "repair a sleeve", "feather": 2}
        repaint_plan.validate(without_kind)

    def test_preflight_lists_exact_nodes_for_each_engine_and_only_segment_inputs_need_weights(self):
        common = ["LoadImage", "SaveImage", "VAEDecode"]
        inpaint = ["CLIPTextEncode", "VAEEncode", "ImageToMask", "VAEEncodeForInpaint", "SetLatentNoiseMask"]
        extras = {
            "sdxl": inpaint, "anime": inpaint,
            "zimage": ["CLIPTextEncode", "VAEEncode", "ImageToMask", "SetLatentNoiseMask", "ModelPatchLoader", "ZImageFunControlnet"],
            "klein": ["CLIPTextEncode", "ConditioningZeroOut", "ImageScale", "ImageScaleToTotalPixels", "VAEEncode", "KSamplerSelect"],
            "qwenedit": [],
        }
        for engine, nodes in extras.items():
            for selected in ({"element": "sleeve"}, {"mask": "m.png"}):
                with self.subTest(engine=engine, selection=selected):
                    packages = ["PIL", "numpy", "scipy", "cv2"] + (["torch", "safetensors"] if "element" in selected else [])
                    self.assertEqual(repaint_plan.needs(dict(selected, engine=engine)), {
                        "group": "comfy/" + engine, "packages": packages, "nodes": common + nodes,
                    })
        step = {"kind": "repaint", "mask": "m.png", "input": "art.png", "prompt": "repair a sleeve", "engine": "sdxl"}
        for installed in (False, True):
            with mock.patch.object(repaint, "_installed_unet", return_value=installed):
                graph = repaint_plan.preflight(step)
            self.assertIn("SetLatentNoiseMask", {node["class_type"] for node in graph.values()})
            self.assertNotIn("InpaintModelConditioning", {node["class_type"] for node in graph.values()})
        graph = repaint_plan.preflight({**step, "inpaint_model": repaint.INPAINT_UNET["sdxl"]})
        self.assertIn("InpaintModelConditioning", {node["class_type"] for node in graph.values()})


class MaskFileTests(unittest.TestCase):
    def test_mask_path_preserves_native_pixels_without_resize(self):
        pixels = np.array([[0, 255, 0], [127, 0, 255]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.png"
            Image.fromarray(pixels).save(path)
            result = repaint._as_mask_array(path)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result, pixels)


class MultiInstanceDetailTests(unittest.TestCase):
    def _two_face_mask(self, size=(256, 128)):
        # Two clearly separated faces: left [24, 32, 64, 72] and right [184, 36, 224, 76]
        m = Image.new("L", size, 0)
        ImageDraw.Draw(m).rectangle([24, 32, 64, 72], fill=255)
        ImageDraw.Draw(m).rectangle([184, 36, 224, 76], fill=255)
        return m

    def test_multi_face_detail_repairs_each_in_its_own_crop_never_one_wide_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(256, 128, alpha=False)
            src_path = root / "couple.png"
            src.save(src_path)
            two_mask_path = root / "two_faces.png"
            self._two_face_mask().save(two_mask_path)

            def fake_seg(image_path, element, seg_dir, **kw):
                return two_mask_path

            # 1. Default: repairs each face in turn (2 separate tight crops, left-to-right), never one wide box
            d_all = root / "all"
            d_all.mkdir()
            crop_boxes = []
            prompts_seen = []

            def fake_render(graph):
                for node in graph.values():
                    if node.get("class_type") == "CLIPTextEncode" and node["inputs"].get("text"):
                        prompts_seen.append(node["inputs"]["text"])
                        break
                out = d_all / f"gen_{len(crop_boxes)}.png"
                Image.new("RGB", (64, 64), (200, 120, 80)).save(out)
                return out

            orig_box = repaint.box
            def spy_box(mask, context, minimum=64):
                b = orig_box(mask, context, minimum)
                crop_boxes.append(b)
                return b

            step = {
                "id": "faces", "kind": "repaint", "method": "paint", "engine": "sdxl",
                "input": str(src_path), "element": "face", "strength": 0.4,
                "prompt": "sharp portrait face", "seed": 11, "work_pixels": 4096,
            }
            with mock.patch("segment.segment_element_mask", side_effect=fake_seg), \
                 mock.patch.object(repaint, "box", side_effect=spy_box):
                repaint_plan.validate(step)
                out_all = repaint_run.run(step, d_all, Path, fake_render)

            self.assertEqual(len(crop_boxes), 2, f"expected 2 separate crops, got {crop_boxes}")
            # Neither crop box may span across both faces (x span < 120, whereas combined would be > 200)
            for b in crop_boxes:
                self.assertLess(b[2] - b[0], 140, f"single wide box spanned both faces: {b}")
            self.assertLess(crop_boxes[0][0], crop_boxes[1][0], "instances must be processed left-to-right")
            paste = json.loads((d_all / "paste.json").read_text())
            self.assertEqual([i["number"] for i in paste["instances"]], [1, 2])
            self.assertTrue(all(i["repaired"] for i in paste["instances"]))
            self.assertLess(paste["instances"][0]["box"][0], paste["instances"][1]["box"][0])
            self.assertEqual(paste["outside_changed"], 0)

            # 2. Repair only one face (#1), leaving face #2 byte-identical
            d_one = root / "one"
            d_one.mkdir()
            crop_boxes.clear()
            step_one = {**step, "instances": 1}
            with mock.patch("segment.segment_element_mask", side_effect=fake_seg), \
                 mock.patch.object(repaint, "box", side_effect=spy_box):
                repaint_plan.validate(step_one)
                out_one = repaint_run.run(step_one, d_one, Path, fake_render)
            self.assertEqual(len(crop_boxes), 1)
            paste_one = json.loads((d_one / "paste.json").read_text())
            self.assertEqual([(i["number"], i["repaired"]) for i in paste_one["instances"]], [(1, True), (2, False)])
            with Image.open(out_one) as im_one:
                # Right face centre (204, 56) must be byte-identical to source
                self.assertEqual(im_one.convert("RGB").getpixel((204, 56)), src.convert("RGB").getpixel((204, 56)))

            # 3. Repair each with its own words via instances dict
            d_words = root / "words"
            d_words.mkdir()
            prompts_seen.clear()
            crop_boxes.clear()
            step_words = {**step, "instances": {"1": "bearded man face", "2": "woman in beret face"}}
            with mock.patch("segment.segment_element_mask", side_effect=fake_seg), \
                 mock.patch.object(repaint, "box", side_effect=spy_box):
                repaint_plan.validate(step_words)
                repaint_run.run(step_words, d_words, Path, fake_render)
            self.assertEqual(len(crop_boxes), 2)
            self.assertIn("bearded man face", prompts_seen[0])
            self.assertIn("woman in beret face", prompts_seen[1])
            paste_w = json.loads((d_words / "paste.json").read_text())
            self.assertEqual(paste_w["instances"][0]["prompt"], "bearded man face")
            self.assertEqual(paste_w["instances"][1]["prompt"], "woman in beret face")

            # 4. Single face stays unchanged (no multi-instance split)
            one_mask = Image.new("L", (256, 128), 0)
            ImageDraw.Draw(one_mask).rectangle([24, 32, 64, 72], fill=255)
            one_mask_path = root / "one_face.png"
            one_mask.save(one_mask_path)
            d_single = root / "single"
            d_single.mkdir()
            crop_boxes.clear()
            with mock.patch("segment.segment_element_mask", return_value=one_mask_path), \
                 mock.patch.object(repaint, "box", side_effect=spy_box):
                repaint_run.run(step, d_single, Path, fake_render)
            self.assertEqual(len(crop_boxes), 1)
            paste_s = json.loads((d_single / "paste.json").read_text())
            self.assertNotIn("instances", paste_s)

    def test_plan_names_multiple_faces_left_to_right_with_number_and_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(256, 128, alpha=False)
            src_path = root / "couple.png"
            src.save(src_path)
            mask = Image.new("L", (256, 128), 0)
            ImageDraw.Draw(mask).rectangle([24, 32, 63, 71], fill=255)
            ImageDraw.Draw(mask).rectangle([184, 36, 223, 75], fill=255)
            mask_path = root / "faces_mask.png"
            mask.save(mask_path)
            step = {"id": "asset", "kind": "repaint", "input": str(src_path), "mask": str(mask_path), "instances": [1, 2]}
            found, note = repaint.plan_instances(step, Path)
            self.assertEqual(found, [
                {"number": 1, "box": [24, 32, 64, 72]},
                {"number": 2, "box": [184, 36, 224, 76]},
            ])
            self.assertIn("#1 [24, 32, 64, 72]", note)
            self.assertIn("#2 [184, 36, 224, 76]", note)

    def test_face_finder_never_paints_outside_mask_or_adds_unselected_face(self):
        """Finding 1: face_find seeing a second face outside the mask must NEVER paint outside the mask."""
        import face_find
        from capabilities.repaint import run as repaint_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(256, 128, alpha=False)
            src_path = root / "scene.png"
            src.save(src_path)
            # SAM mask selects ONLY the left face [24, 32, 64, 72]
            mask = Image.new("L", (256, 128), 0)
            ImageDraw.Draw(mask).rectangle([24, 32, 64, 72], fill=255)
            mask_path = root / "one_selected.png"
            mask.save(mask_path)
            # face_find also sees a face in a wall painting at [184, 32, 224, 72] far outside the mask!
            fake_faces = {
                "schema": "artpipe.faces/1", "size": [256, 128],
                "faces": [
                    {"box": [24.0, 32.0, 64.0, 72.0]},
                    {"box": [184.0, 32.0, 224.0, 72.0]},
                ],
            }
            renders = []
            def fake_render(graph):
                renders.append(graph)
                out = root / f"r_{len(renders)}.png"
                Image.new("RGB", (64, 64), (220, 40, 40)).save(out)
                return out

            dest = root / "out"
            dest.mkdir()
            step = {
                "id": "faces", "kind": "repaint", "method": "paint", "engine": "sdxl",
                "input": str(src_path), "element": "face", "strength": 0.4,
                "prompt": "sharp face", "seed": 11, "work_pixels": 4096,
            }
            with mock.patch("segment.segment_element_mask", return_value=mask_path), \
                 mock.patch.object(face_find, "find", return_value=fake_faces):
                out_path = repaint_run.run(step, dest, Path, fake_render)

            self.assertEqual(len(renders), 1, f"expected 1 render, got {len(renders)}")
            with Image.open(out_path) as out_im:
                # Wall-painting face at (204, 52) MUST be byte-identical to source
                self.assertEqual(out_im.convert("RGB").getpixel((204, 52)), src.convert("RGB").getpixel((204, 52)))
            paste = json.loads((dest / "paste.json").read_text())
            self.assertNotIn("instances", paste)

    def test_only_detail_face_hand_or_explicit_instances_splits_and_hair_cut_face_stays_one(self):
        """Finding 3: 12 windows and a face split by a 14 px hair strand stay 1 render."""
        from capabilities.repaint import run as repaint_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(256, 128, alpha=False)
            src_path = root / "scene.png"
            src.save(src_path)

            # 12 separate window rectangles
            win_mask = Image.new("L", (256, 128), 0)
            draw = ImageDraw.Draw(win_mask)
            for i in range(12):
                x = 4 + (i % 6) * 40
                y = 10 + (i // 6) * 60
                draw.rectangle([x, y, x + 20, y + 30], fill=255)
            win_mask_path = root / "windows.png"
            win_mask.save(win_mask_path)

            renders = []
            def fake_render(graph):
                renders.append(graph)
                out = root / f"r_{len(renders)}.png"
                Image.new("RGB", (64, 64), (180, 140, 100)).save(out)
                return out

            # (a) 12 windows with element='windows' -> 1 render, not 12
            d_win = root / "win"
            d_win.mkdir()
            step_win = {
                "id": "w", "kind": "repaint", "method": "paint", "engine": "sdxl",
                "input": str(src_path), "element": "windows", "strength": 0.4,
                "prompt": "stained glass windows", "seed": 11, "work_pixels": 4096,
            }
            with mock.patch("segment.segment_element_mask", return_value=win_mask_path):
                repaint_run.run(step_win, d_win, Path, fake_render)
            self.assertEqual(len(renders), 1, f"12 windows should render once, got {len(renders)}")

            # (c) One 100x100 face cut vertically by a 14 px hair strand -> stays 1 face (1 render)
            hair_mask = Image.new("L", (256, 128), 0)
            ImageDraw.Draw(hair_mask).rectangle([60, 14, 102, 114], fill=255)
            ImageDraw.Draw(hair_mask).rectangle([118, 14, 160, 114], fill=255)  # 15 px gap after grow=0
            hair_mask_path = root / "hair.png"
            hair_mask.save(hair_mask_path)
            renders.clear()
            d_hair = root / "hair"
            d_hair.mkdir()
            step_hair = {
                "id": "hf", "kind": "repaint", "method": "paint", "engine": "sdxl",
                "input": str(src_path), "element": "face", "element_grow": 0, "strength": 0.4,
                "prompt": "clean face", "seed": 11, "work_pixels": 4096,
            }
            with mock.patch("segment.segment_element_mask", return_value=hair_mask_path), \
                 mock.patch("face_find.find", side_effect=FileNotFoundError("no face model")):
                repaint_run.run(step_hair, d_hair, Path, fake_render)
            self.assertEqual(len(renders), 1, f"one face cut by hair must stay 1 render, got {len(renders)}")

    def _crowd(self, root):
        """Two large faces, a far one left of them and a speck-sized one right of them, as a search returns them."""
        src = root / "crowd.png"
        _make_textured_rgba(256, 128, alpha=False).save(src)
        found = Image.new("L", (256, 128), 0)
        for box in ([4, 90, 13, 101], [70, 20, 109, 63], [150, 24, 185, 61], [240, 90, 244, 94]):
            ImageDraw.Draw(found).rectangle(box, fill=255)
        found.save(root / "found.png")
        return src, root / "found.png"

    def test_outline_only_numbers_every_face_and_the_next_call_takes_the_numbers_without_a_search(self):
        from capabilities.repaint import run as repaint_run

        with tempfile.TemporaryDirectory() as tmp, mock.patch("face_find.find", side_effect=FileNotFoundError("no face model")):
            root = Path(tmp)
            src, found = self._crowd(root)
            graphs = []

            def render(graph):
                graphs.append(graph)
                out = root / f"r{len(graphs)}.png"
                Image.new("RGB", (64, 64), (180, 140, 100)).save(out)
                return out

            base = {"kind": "repaint", "method": "paint", "engine": "sdxl", "input": str(src), "seed": 3}
            sheet = {**base, "id": "who", "element": "face", "outline_only": True}
            repaint_plan.validate(sheet)
            (root / "who").mkdir()
            with mock.patch("segment.segment_element_mask", return_value=found):
                out = repaint_run.run(sheet, root / "who", Path, render)
            self.assertEqual((out.name, graphs), ("outline-preview.png", []))
            listed = json.loads((root / "who/instances.json").read_text())["instances"]
            self.assertEqual([row["number"] for row in listed], [1, 2, 3, 4])
            self.assertEqual([row["box"][0] for row in listed], [0, 66, 146, 236])      # the small ones are there too
            note = json.loads((root / "who/paste.json").read_text())["instances_note"]
            self.assertLess(note.index("#2 ["), note.index("#3 ["))
            self.assertLess(note.index("#3 ["), note.index("#1 ["))                     # largest first
            self.assertIn("who/target.png", note)

            asked = {"2": "an old man", "3": "a young woman"}
            paint = {**base, "id": "two", "mask": str(root / "who/target.png"), "instances": asked, "strength": .4,
                     "prompt": "faces", "work_pixels": 4096}
            repaint_plan.validate(paint)
            rows, said = repaint.plan_instances(paint, Path)
            self.assertEqual([row["box"] for row in rows], [row["box"] for row in listed])
            self.assertIn("#2 [66, 16, 114, 68]", said)
            (root / "two").mkdir()
            with mock.patch("segment.segment_element_mask", side_effect=AssertionError("searched again")), \
                 mock.patch.object(repaint, "find_instances", side_effect=AssertionError("counted again")):
                repaint_run.run(paint, root / "two", Path, render)
            done = json.loads((root / "two/paste.json").read_text())["instances"]
            self.assertEqual({str(row["number"]): row["prompt"] for row in done if row["repaired"]}, asked)
            self.assertEqual(len(graphs), 2)

            # The same as one call with the part: the same pixels are let go.
            direct = {**paint, "id": "one", "element": "face"}
            direct.pop("mask")
            (root / "one").mkdir()
            with mock.patch("segment.segment_element_mask", return_value=found):
                repaint_run.run(direct, root / "one", Path, render)
            self.assertEqual((root / "one/mask.png").read_bytes(), (root / "two/mask.png").read_bytes())

    def test_outline_only_refuses_what_it_cannot_use_and_needs_no_model_or_words(self):
        import flow

        base = {"id": "who", "kind": "repaint", "method": "paint", "input": "a.png", "seed": 3, "outline_only": True}
        with self.assertRaisesRegex(ValueError, "exactly one selection"):
            repaint_plan.validate(base)
        with self.assertRaisesRegex(ValueError, "outline_only"):
            repaint_plan.validate({**base, "box": [0, 0, 9, 9]})
        with self.assertRaisesRegex(ValueError, "instances"):
            repaint_plan.validate({**base, "element": "face", "instances": [1]})
        self.assertFalse(repaint_plan.uses_profile({**base, "element": "face"}))
        self.assertIsNone(flow.needed({"goal": "detail", "input": "a.png", "part": "face", "outline_only": True}))
        self.assertIsNotNone(flow.needed({"goal": "detail", "input": "a.png", "part": "face"}))

    def test_mask_outline_plans_and_runs_without_a_painting_method_or_model(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            Image.new("RGB", (32, 24), "gray").save(root / "source.png")
            mask = Image.new("L", (32, 24))
            mask.paste(255, (8, 6, 24, 18))
            mask.save(root / "mask.png")
            job = {"steps": [{"id": "outline", "kind": "repaint", "outline_only": True,
                              "input": "source.png", "mask": "mask.png"}]}
            with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"):
                planned = main.plan(job)
                self.assertTrue(planned["ok"], planned.get("error"))
                self.assertEqual(planned["download_bytes"], 0)
                result = main.run(main.chosen(job))
            self.assertTrue(result["ok"], result)
            preview = root / result["results"]["outline"]
            self.assertEqual(preview.name, "outline-preview.png")
            self.assertTrue(preview.is_file())

    def test_repaint_paints_where_the_outline_of_a_turned_photo_showed(self):
        from capabilities.repaint.run import run
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            image = Image.new("RGB", (96, 64), "blue")
            exif = image.getexif()
            exif[274] = 6
            image.save(root / "photo.jpg", exif=exif)
            step = {"id": "spot", "kind": "repaint", "method": "fill", "engine": "sdxl", "seed": 2, "input": "photo.jpg",
                    "prompt": "red cloth", "strength": 0.6, "work_pixels": 128 * 128}
            (root / "outline").mkdir()
            run({**step, "box": [8, 60, 40, 90], "outline_only": True}, root / "outline", root.joinpath, None)
            (root / "paint").mkdir()
            render, _ = _fake_render_factory(root / "paint", shift_rgb=(200, 0, 0))
            step["mask"] = "outline/target.png"
            repaint.set_method(step)
            out = run(step, root / "paint", root.joinpath, render)
            with Image.open(out) as painted:
                self.assertEqual(painted.size, (64, 96))
                self.assertGreater(painted.getpixel((24, 75))[0], 100)
                self.assertLess(painted.getpixel((56, 20))[0], 10)

    def test_cpu_picture_edits_use_masks_in_display_coordinates(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            image = Image.new("RGB", (24, 16), "blue")
            exif = image.getexif()
            exif[274] = 6
            image.save(root / "photo.jpg", exif=exif)
            mask = Image.new("L", (16, 24))
            mask.paste(255, (2, 2, 8, 8))
            mask.save(root / "mask.png")
            steps = [{"id": "outline", "kind": "repaint", "outline_only": True,
                      "input": "photo.jpg", "mask": "mask.png"},
                     {"id": "colour", "kind": "edit", "input": "photo.jpg",
                      "recolor": [{"name": "paint", "mask": "mask.png", "color": "#dd2233"}]}]
            with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"):
                for step in steps:
                    with self.subTest(kind=step["kind"]):
                        result = main.run(main.chosen({"steps": [step]}))
                        path = root / result["results"][step["id"]]
                        if step["kind"] == "repaint":
                            path = path.with_name("target.png")
                        with Image.open(path) as output:
                            self.assertEqual(output.size, (16, 24))
                            if step["kind"] == "edit":
                                self.assertEqual(output.getpixel((4, 4)), (221, 34, 51, 255))
                                self.assertGreater(output.getpixel((12, 12))[2], 240)
                            else:
                                self.assertEqual((output.getpixel((4, 4)), output.getpixel((12, 12))), (255, 0))

    def test_touching_faces_have_disjoint_masks_and_first_is_never_painted_over(self):
        """Finding 5: touching faces get disjoint masks and instance 2 never paints over instance 1."""
        import face_find
        from capabilities.repaint import run as repaint_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(256, 128, alpha=False)
            src_path = root / "couple.png"
            src.save(src_path)
            # Single connected mask spanning two touching faces [40..200, 24..104]
            mask = Image.new("L", (256, 128), 0)
            ImageDraw.Draw(mask).rectangle([40, 24, 200, 104], fill=255)
            mask_path = root / "touching.png"
            mask.save(mask_path)
            # Overlapping face boxes sharing strip x=110..130
            fake_faces = {
                "schema": "artpipe.faces/1", "size": [256, 128],
                "faces": [
                    {"box": [40.0, 24.0, 130.0, 104.0]},
                    {"box": [110.0, 24.0, 200.0, 104.0]},
                ],
            }
            calls = []
            def fake_render(graph):
                calls.append(graph)
                out = root / f"t_{len(calls)}.png"
                colour = (220, 20, 20) if len(calls) == 1 else (20, 20, 220)
                Image.new("RGB", (64, 64), colour).save(out)
                return out

            dest = root / "touch"
            dest.mkdir()
            step = {
                "id": "faces", "kind": "repaint", "method": "paint", "engine": "sdxl",
                "input": str(src_path), "element": "face", "element_grow": 0,
                "feather": 0, "strength": 0.5, "prompt": "sharp face",
                "seed": 11, "work_pixels": 4096,
            }
            with mock.patch("segment.segment_element_mask", return_value=mask_path), \
                 mock.patch.object(face_find, "find", return_value=fake_faces):
                out_path = repaint_run.run(step, dest, Path, fake_render)

            self.assertEqual(len(calls), 2)
            # Instance 1 and instance 2 masks must be strictly disjoint
            m1 = np.asarray(Image.open(dest / "instance-01/instance_mask.png").convert("L")) > 0
            m2 = np.asarray(Image.open(dest / "instance-02/instance_mask.png").convert("L")) > 0
            self.assertEqual(int((m1 & m2).sum()), 0, "touching face instance masks must not overlap")
            # Every pixel painted by instance 1 must stay red (never painted over by instance 2)
            after1 = np.asarray(Image.open(dest / "instance-01/retouched.png").convert("RGB"))
            final = np.asarray(Image.open(out_path).convert("RGB"))
            self.assertEqual(int(np.any(final[m1] != after1[m1], axis=-1).sum()), 0,
                             "instance 2 painted over pixels already painted by instance 1")
            # And instances.json was written for the run
            self.assertTrue((dest / "instances.json").is_file())

    def test_plan_and_run_share_one_mask_list_scale_time_and_name_tiny_pieces(self):
        """Findings 2 & 4: plan says counted-when-it-runs for element, scales time with count, names tiny pieces."""
        import job_timing
        import main
        from capabilities.repaint import run as repaint_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_textured_rgba(256, 128, alpha=False)
            src_path = root / "couple.png"
            src.save(src_path)

            # (a) element='face' (and 'hand') without mask yet -> plan says "counted when it runs" (never mismatched face_find)
            for elem in ("face", "hand"):
                brief = {
                    "goal": "detail", "input": str(src_path), "part": elem, "denoise": 0.4,
                    "engine": "sdxl", "prompt": f"sharp {elem}", "steps": 20, "cfg": 5.0,
                    "sampler": "dpmpp_2m", "scheduler": "karras", "seed": 11,
                }
                with mock.patch.object(main, "local", lambda p: Path(p)):
                    p1 = main.plan(brief, brief=True)
                    p3 = main.plan({**brief, "instances": [1, 2, 3]}, brief=True)
                self.assertTrue(any("counted when it runs" in w.lower() for w in (p1.get("warnings") or ())), p1.get("warnings"))
                # Timing MUST grow when 3 instances are selected!
                self.assertGreater(p3["timing"]["steps"][0]["seconds"][1], p1["timing"]["steps"][0]["seconds"][1] * 2.0)

            # (b) Tiny piece under 1% of largest is NAMED (not silently dropped)
            mask = Image.new("L", (256, 128), 0)
            ImageDraw.Draw(mask).rectangle([24, 32, 74, 82], fill=255)   # 2500 px
            ImageDraw.Draw(mask).rectangle([160, 32, 210, 82], fill=255) # 2500 px
            ImageDraw.Draw(mask).rectangle([4, 4, 6, 6], fill=255)       # 9 px tiny speck (< 1%)
            mask_path = root / "with_speck.png"
            mask.save(mask_path)

            inst_before_render = {}
            def fake_render(graph):
                inst_before_render["existed"] = (d_speck / "instances.json").is_file()
                out = root / f"s_{len(inst_before_render)}.png"
                Image.new("RGB", (64, 64), (150, 150, 150)).save(out)
                return out

            d_speck = root / "speck"
            d_speck.mkdir()
            step = {
                "id": "faces", "kind": "repaint", "method": "paint", "engine": "sdxl",
                "input": str(src_path), "element": "face", "element_grow": 0,
                "strength": 0.4, "prompt": "sharp face", "seed": 11, "work_pixels": 4096,
            }
            with mock.patch("segment.segment_element_mask", return_value=mask_path):
                repaint_run.run(step, d_speck, Path, fake_render)
            self.assertTrue(inst_before_render.get("existed"), "instances.json must be written before painting")
            notes_text = " ".join(repaint.warnings(d_speck)).lower()
            self.assertIn("tiny", notes_text)
            self.assertIn("[4, 4, 7, 7]", " ".join(repaint.warnings(d_speck)))

    def test_a_face_the_finder_missed_between_two_others_is_not_cut_in_half(self):
        mask = Image.new("L", (512, 256), 0)
        ImageDraw.Draw(mask).rectangle([20, 60, 379, 179], fill=255)
        boxes = [[20, 60, 140, 180], [260, 60, 380, 180]]
        found, _ = repaint.find_instances(mask, face_boxes=boxes, is_face=True)
        self.assertEqual(len(found), 3)
        for item, (low, high) in zip(found, ((20, 140), (140, 260), (260, 380))):     # a pixel in the middle may go to either
            self.assertLessEqual(max(abs(item["box"][0] - low), abs(item["box"][2] - high)), 1, item["box"])
        whole = sum((np.asarray(item["mask"]) > 0).astype(int) for item in found)
        np.testing.assert_array_equal(whole, (np.asarray(mask) > 0).astype(int))
        # The selection is a little larger than the boxes when it was grown.
        grown = Image.new("L", (512, 256), 0)
        ImageDraw.Draw(grown).rectangle([16, 56, 383, 183], fill=255)
        found, _ = repaint.find_instances(grown, face_boxes=boxes, is_face=True)
        self.assertEqual(len(found), 3)
        for item, (low, high) in zip(found, ((16, 140), (140, 260), (260, 384))):
            self.assertLess(abs(item["box"][0] - low) + abs(item["box"][2] - high), 16, item["box"])
        # A line one pixel wide between two faces is no face.
        thin = Image.new("L", (512, 256), 0)
        for box in ([20, 60, 139, 179], [260, 60, 379, 179], [139, 120, 260, 120]):
            ImageDraw.Draw(thin).rectangle(box, fill=255)
        self.assertEqual(len(repaint.find_instances(thin, face_boxes=boxes, is_face=True)[0]), 2)

    def _run(self, root, rects, **more):
        src_path, mask_path = root / "src.png", root / "mask.png"
        _make_textured_rgba(256, 128, alpha=False).save(src_path)
        mask = Image.new("L", (256, 128), 0)
        for rect in rects:
            ImageDraw.Draw(mask).rectangle(rect, fill=255)
        mask.save(mask_path)

        def render(graph):
            Image.new("RGB", (64, 64), (200, 120, 80)).save(root / "r.png")
            return root / "r.png"

        dest = root / "out"
        dest.mkdir()
        step = {"id": "x", "kind": "repaint", "method": "paint", "engine": "sdxl", "input": str(src_path), "strength": 0.4,
                "prompt": "p", "seed": 11, "work_pixels": 4096, **more}
        with mock.patch("segment.segment_element_mask", return_value=mask_path), \
             mock.patch("face_find.find", side_effect=FileNotFoundError("no face model")):
            repaint_run.run(step, dest, Path, render)
        return json.loads((dest / "paste.json").read_text()), repaint.warnings(dest)

    def test_a_speck_painted_with_the_only_face_is_not_called_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            paste, notes = self._run(Path(tmp), ([24, 20, 104, 110], [200, 8, 202, 10]), element="face", element_grow=0)
        self.assertNotIn("dropped_pieces", paste)
        self.assertFalse([note for note in notes if "Ignored" in note])

    def test_two_hands_without_a_passing_try_say_so_and_count_as_not_repaired(self):
        failed = {"ok": False, "rank_score": 0.0, "failed": ["fingers"], "finger_count": 0, "second_finger_count": 0, "confidence": 0,
                  "flip_error": 0, "finger_ratios": [], "ghost_sliver_px": 0, "hand_outline": None}
        with tempfile.TemporaryDirectory() as tmp, mock.patch("hand_check.measure", return_value=failed):
            paste, notes = self._run(Path(tmp), ([24, 32, 64, 72], [184, 36, 224, 76]), element="hand", hand_repair={"tries": 2})
        self.assertEqual([item["repaired"] for item in paste["instances"]], [False, False])
        self.assertTrue([note for note in notes if note.startswith("#1, #2: None of the 2")], notes)

    def test_hand_repair_runs_on_every_engine_that_plan_lets_through(self):
        import hand_repair

        failed = {"ok": False, "rank_score": 0.0, "failed": ["fingers"], "finger_count": 0, "second_finger_count": 0, "confidence": 0,
                  "flip_error": 0, "finger_ratios": [], "ghost_sliver_px": 0, "hand_outline": None}
        for engine in ("klein", "sdxl", "zimage", "qwenedit"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp, mock.patch("hand_check.measure", return_value=failed):
                step = {"kind": "repaint", "method": "paint", "engine": engine, "element": "hand", "hand_repair": {"tries": 1}, "prompt": "p", "seed": 1,
                        "input": "x.png"}
                repaint_plan.validate(step)
                paste, _ = self._run(Path(tmp), ([24, 32, 64, 72],), element="hand", hand_repair={"tries": 1}, engine=engine, strength=None)
                self.assertEqual((paste["way"], paste["engine"]), ("hand_repair", engine))
                self.assertTrue(hand_repair.has_guide(step))
                self.assertTrue((Path(tmp) / "out/hand_guide.png").is_file())
        with self.assertRaisesRegex(ValueError, "leave latent_mask out"):
            repaint_plan.validate({**step, "engine": "klein", "latent_mask": True})

    def test_several_faces_have_one_before_and_one_sheet(self):

        with tempfile.TemporaryDirectory() as tmp:
            self._run(Path(tmp), ([24, 32, 64, 72], [184, 36, 224, 76]), element="face", element_grow=0)
            out = Path(tmp) / "out"
            for leaf in repaint_plan.outputs({"element": "face"}):
                self.assertTrue((out / leaf).is_file(), leaf)
            with Image.open(out / "before.png") as before, Image.open(Path(tmp) / "src.png") as source:
                self.assertTrue(np.array_equal(np.asarray(before.convert("RGB")), np.asarray(source.convert("RGB"))))


if __name__ == "__main__":
    unittest.main()
