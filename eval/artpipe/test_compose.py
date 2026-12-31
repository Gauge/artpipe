"""Tiny known-answer unit tests for tools/artpipe/compose.py and capabilities/compose/
(the full corpus bench is `tools/dev/art-dev bench compose`). Includes a 5-case shared harness subset.
"""

from __future__ import annotations

import json
from zipfile import ZipFile
from xml.etree import ElementTree
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/compose"))

from capabilities.compose import plan as cap_plan  # noqa: E402
from capabilities.compose import run as cap_run  # noqa: E402
import compose  # noqa: E402
import harness  # noqa: E402
import pixel_edits  # noqa: E402
import raster_layers  # noqa: E402
import transform  # noqa: E402
import w3c_ref  # noqa: E402


def _solid_rgba(w: int, h: int, rgba: tuple[int, int, int, int], *, bits: int = 8):
    dt = np.uint16 if bits == 16 else np.uint8
    px = np.empty((h, w, 4), dtype=dt)
    px[:] = np.array(rgba, dtype=dt)
    return transform.Raster(px, "RGBA")


def _png(path: Path, w: int, h: int, rgba: tuple[int, int, int, int]) -> Path:
    transform.save(_solid_rgba(w, h, rgba), path)
    return path


def _archive(td: Path, *, size: tuple[int, int] = (10, 10), rgba=(200, 30, 30, 255)) -> Path:
    """A tiny OpenRaster archive written by the block itself, to feed back as an `input`."""
    src = td / "source"
    src.mkdir()
    _, ora, _ = compose.write_composition(src, [{"image": _solid_rgba(size[0], size[1], rgba)}], size=list(size))
    return ora


class ValidationTests(unittest.TestCase):
    def test_rejects_bad_blend_opacity_and_unknown_fields(self):
        with self.assertRaises(ValueError):
            compose.validate_layers([])
        with self.assertRaises(ValueError):
            compose.validate_layers([{"image": "a.png", "blend": "bogus"}])
        with self.assertRaises(ValueError):
            compose.validate_layers([{"image": "a.png", "opacity": 1.5}])
        with self.assertRaises(ValueError):
            compose.validate_layers([{"image": "a.png", "unknown_key": 1}])
        with self.assertRaises(ValueError):
            compose.validate_layers([{"image": "a.png", "x": 1, "at": [2, 0]}])
        specs = compose.validate_layers(["bg.png", {"image": "fg.png", "x": -3, "y": 5, "z": 2, "blend": "plus", "group": "FX"}])
        self.assertEqual(specs[1]["blend"], "add")
        self.assertEqual(specs[1]["groups"], ["FX"])


class CapabilityPlanTests(unittest.TestCase):
    """plan.inputs/plan.validate contract: which step fields are path slots, and what each rejects."""

    def test_inputs_reports_every_path_slot_and_its_kind(self):
        layers = ["bg.png", {"image": "fg.png"}, {"input": "legacy.png", "mask": "m.png", "protect": "p.png"}]
        found = [(entry, key, kind) for entry, key, kind in cap_plan.inputs({"layers": layers})]
        self.assertEqual(found, [
            (layers, 0, "images"),
            (layers[1], "image", "images"),
            (layers[2], "input", "images"),
            (layers[2], "mask", "masks"),
            (layers[2], "protect", "masks"),
        ])

    def test_validate_accepts_a_step_with_only_input(self):
        cap_plan.validate({"input": "comp.ora"})

    def test_validate_requires_layers_or_input(self):
        with self.assertRaises(ValueError):
            cap_plan.validate({})

    def test_validate_requires_input_for_unpack(self):
        with self.assertRaises(ValueError):
            cap_plan.validate({"layers": ["bg.png"], "unpack": True})

    def test_validate_rejects_unusable_options(self):
        cap_plan.validate({"layers": ["bg.png"], "size": [8, 8], "space": "linear", "alpha": "premultiplied",
                           "output_alpha": "premultiplied", "background": "#ff0000", "bits": 16,
                           "keep_base_alpha": True})
        for key, value in (("size", [0, 4]), ("space", "lab"), ("alpha", "bogus"), ("output_alpha", "bogus"),
                           ("background", "not-a-colour"), ("bits", 12), ("keep_base_alpha", "yes")):
            with self.subTest(**{key: value}):
                with self.assertRaises(ValueError):
                    cap_plan.validate({"layers": ["bg.png"], key: value})

    def test_validate_rejects_layers_that_are_not_a_nonempty_list(self):
        for bad in ([], {}, 5, "bg.png"):
            with self.subTest(layers=bad):
                with self.assertRaises(ValueError):
                    cap_plan.validate({"layers": bad})

    def test_validate_accepts_an_integer_index_into_images(self):
        cap_plan.validate({"layers": [{"image": 0}], "images": ["a.png"]})
        cap_plan.validate({"layers": [{"input": 0}], "images": ["a.png"]})

    def test_validate_rejects_an_image_index_out_of_range(self):
        with self.assertRaises(ValueError):
            cap_plan.validate({"layers": [{"image": 1}], "images": ["a.png"]})
        with self.assertRaises(ValueError):
            cap_plan.validate({"layers": [{"image": 0}]})

    def test_validate_rejects_an_image_that_is_not_a_path_or_index(self):
        with self.assertRaises(ValueError):
            cap_plan.validate({"layers": [{"image": 1.5}]})

    def test_validate_accepts_a_null_mask_or_protect(self):
        cap_plan.validate({"layers": [{"image": "bg.png", "mask": None, "protect": None}]})

    def test_validate_accepts_an_index_into_masks(self):
        cap_plan.validate({"layers": [{"image": "bg.png", "mask": 0, "protect": 0}], "masks": ["m.png"]})

    def test_validate_rejects_a_mask_index_out_of_range(self):
        with self.assertRaises(ValueError):
            cap_plan.validate({"layers": [{"image": "bg.png", "mask": 1}], "masks": ["m.png"]})
        with self.assertRaises(ValueError):
            cap_plan.validate({"layers": [{"image": "bg.png", "protect": 1}], "masks": ["m.png"]})


class CapabilityRunTests(unittest.TestCase):
    """capabilities/compose/run.py: how a step's fields bind to the files it composites."""

    def test_a_bare_string_layer_is_composited_and_sets_the_canvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _png(td / "bg.png", 10, 10, (200, 30, 30, 255))
            _png(td / "fg.png", 6, 6, (30, 30, 200, 255))
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"layers": [str(td / "bg.png"), {"image": str(td / "fg.png"), "x": 2, "y": 2}]},
                              dest, Path, None)
            comp = transform.load(out)
            self.assertEqual(comp.size, (10, 10))
            self.assertEqual(tuple(int(v) for v in comp.px[0, 0]), (200, 30, 30, 255))
            self.assertEqual(tuple(int(v) for v in comp.px[4, 4]), (30, 30, 200, 255))

    def test_a_legacy_input_key_names_the_layer_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"layers": [{"input": str(_png(td / "fg.png", 6, 6, (30, 30, 200, 255)))}]},
                              dest, Path, None)
            comp = transform.load(out)
            self.assertEqual(comp.size, (6, 6))
            self.assertEqual(tuple(int(v) for v in comp.px[0, 0]), (30, 30, 200, 255))

    def test_an_integer_image_index_selects_the_listed_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            blue = _png(td / "blue.png", 8, 8, (30, 30, 200, 255))
            amber = _png(td / "amber.png", 8, 8, (200, 120, 30, 255))
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"layers": [{"image": 0}, {"image": 1, "x": 4, "y": 4}],
                               "images": [str(blue), str(amber)]}, dest, Path, None)
            comp = transform.load(out)
            self.assertEqual(tuple(int(v) for v in comp.px[1, 1]), (30, 30, 200, 255))
            self.assertEqual(tuple(int(v) for v in comp.px[5, 5]), (200, 120, 30, 255))

    def test_integer_mask_and_protect_indices_select_the_listed_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            white = td / "white.png"
            black = td / "black.png"
            Image.fromarray(np.full((4, 4), 255, dtype=np.uint8), "L").save(white)
            Image.fromarray(np.zeros((4, 4), dtype=np.uint8), "L").save(black)
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({
                "layers": [
                    {"image": str(_png(td / "base.png", 8, 8, (30, 30, 200, 255)))},
                    {"image": str(_png(td / "red.png", 4, 4, (200, 30, 30, 255))), "mask": 0},
                    {"image": str(_png(td / "green.png", 4, 4, (30, 200, 60, 255))), "x": 4, "y": 4,
                     "protect": 1},
                ],
                "masks": [str(white), str(black)],
            }, dest, Path, None)
            comp = transform.load(out)
            # masks[0] is white, so the masked layer shows everywhere; masks[1] is black, so nothing is protected.
            self.assertEqual(tuple(int(v) for v in comp.px[1, 1]), (200, 30, 30, 255))
            self.assertEqual(tuple(int(v) for v in comp.px[5, 5]), (30, 200, 60, 255))
            self.assertEqual(tuple(int(v) for v in comp.px[7, 0]), (30, 30, 200, 255))

    def test_the_bits_option_sets_the_output_bit_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = _png(td / "src.png", 4, 4, (1, 2, 3, 255))
            for bits, expected in ((None, 8), (16, 16)):
                step = {"layers": [{"image": str(src)}]}
                if bits is not None:
                    step["bits"] = bits
                dest = td / f"run{bits}"
                dest.mkdir()
                out = cap_run.run(step, dest, Path, None)
                with self.subTest(bits=bits):
                    self.assertEqual(transform.load(out).bits, expected)

    def test_exif_orientation_is_applied_unless_the_step_ignores_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            rotated = Image.new("RGB", (4, 8), (10, 200, 30))
            orientation = rotated.getexif()
            orientation[0x0112] = 6  # rotate a quarter turn on load, swapping width and height
            rotated.save(td / "rotated.png", exif=orientation.tobytes())
            for exif, expected in ((None, (8, 4)), ("ignore", (4, 8))):
                step = {"layers": [{"image": str(td / "rotated.png")}]}
                if exif is not None:
                    step["exif"] = exif
                dest = td / f"run{exif}"
                dest.mkdir()
                out = cap_run.run(step, dest, Path, None)
                with self.subTest(exif=exif):
                    self.assertEqual(transform.load(out).size, expected)

    def test_a_layout_json_input_is_recomposed_from_its_own_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            layout = td / "layout"
            layout.mkdir()
            _png(layout / "fg.png", 6, 6, (30, 30, 200, 255))
            (layout / "layout.json").write_text(json.dumps({"layers": [{"image": "fg.png"}], "size": [6, 6]}))
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"input": str(layout / "layout.json")}, dest, Path, None)
            comp = transform.load(out)
            self.assertEqual(comp.size, (6, 6))
            self.assertEqual(tuple(int(v) for v in comp.px[0, 0]), (30, 30, 200, 255))

    def test_a_null_input_falls_back_to_the_layer_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"input": None, "layers": [{"image": str(_png(td / "fg.png", 4, 4, (9, 9, 9, 255)))}]},
                              dest, Path, None)
            self.assertTrue(out.is_file())
            self.assertEqual(transform.load(out).size, (4, 4))

    def test_unpack_delivers_the_archive_without_recomposing(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ora = _archive(td)
            dest = td / "run"
            dest.mkdir()
            # `size` belongs to the re-compose path, so unpack hands back the archive's own canvas.
            out = cap_run.run({"input": str(ora), "unpack": True, "size": [4, 4]}, dest, Path, None)
            self.assertEqual(out, dest / "composite.png")
            self.assertTrue(out.is_file())
            self.assertEqual(transform.load(out).size, (10, 10))
            # The delivered archive is the source itself, byte for byte, and the layers were extracted beside it.
            self.assertEqual((dest / "layers.ora").read_bytes(), ora.read_bytes())
            self.assertTrue((dest / "roundtrip.json").is_file())

    def test_an_archive_input_is_recomposed_and_the_scratch_folder_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ora = _archive(td)
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"input": str(ora)}, dest, Path, None)
            comp = transform.load(out)
            self.assertEqual(comp.size, (10, 10))
            self.assertEqual(tuple(int(v) for v in comp.px[0, 0]), (200, 30, 30, 255))
            self.assertTrue((dest / "layers.ora").is_file())
            self.assertFalse((dest / "_ora_src").exists())
            self.assertFalse((dest / "roundtrip.json").exists())

    def test_unpack_with_explicit_layers_recomposes_them_into_the_output_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ora = _archive(td)
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"input": str(ora), "unpack": True,
                               "layers": [{"image": str(_png(td / "fg.png", 6, 6, (30, 30, 200, 255)))}]},
                              dest, Path, None)
            comp = transform.load(out)
            # The archive still sizes the canvas, but the step's layers are composited, not the archive's own.
            self.assertEqual(comp.size, (10, 10))
            self.assertEqual(tuple(int(v) for v in comp.px[0, 0]), (30, 30, 200, 255))
            self.assertEqual(int(comp.px[8, 8, 3]), 0)
            self.assertTrue((dest / "roundtrip.json").is_file())

    def test_resplit_with_unpack_still_recomposes(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ora = _archive(td, size=(8, 8))
            dest = td / "run"
            dest.mkdir()
            out = cap_run.run({"input": str(ora), "unpack": True, "resplit": True}, dest, Path, None)
            self.assertTrue(out.is_file())
            self.assertTrue((dest / "contributions").is_dir())

    def test_an_archive_input_creates_a_missing_output_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ora = _archive(td, size=(4, 4))
            out = cap_run.run({"input": str(ora)}, td / "not-created", Path, None)
            self.assertTrue(out.is_file())


class CompositingMathTests(unittest.TestCase):
    def test_all_blend_modes_match_w3c_reference_in_srgb_and_linear(self):
        rng = np.random.default_rng(17)
        bg = rng.integers(0, 256, (20, 24, 4), dtype=np.uint8)
        fg = rng.integers(0, 256, (14, 16, 4), dtype=np.uint8)
        bg[bg[..., 3] == 0, :3] = 0
        fg[fg[..., 3] == 0, :3] = 0
        for space in ("srgb", "linear"):
            for mode in compose.BLEND_MODES:
                comp_r, _, _ = compose.compose_layers(
                    [
                        {"image": bg, "x": 0, "y": 0, "blend": "normal", "opacity": 0.9},
                        {"image": fg, "x": 5, "y": 3, "blend": mode, "opacity": 0.72},
                    ],
                    size=[24, 20],
                    space=space,
                )
                ref_px = w3c_ref.reference_composite(
                    [
                        {"rgba": bg, "x": 0, "y": 0, "blend": "normal", "opacity": 0.9},
                        {"rgba": fg, "x": 5, "y": 3, "blend": mode, "opacity": 0.72},
                    ],
                    (24, 20),
                    space=space,
                )
                diff = int(np.max(np.abs(comp_r.px.astype(int) - ref_px.astype(int))))
                self.assertLessEqual(diff, 1, f"{space} {mode}")

    def test_straight_and_premultiplied_alpha_produce_no_halo(self):
        # Semi-transparent white over transparent canvas stays pure white (255,255,255,128), no dark halo.
        straight = _solid_rgba(8, 8, (255, 255, 255, 128))
        comp_s, _, _ = compose.compose_layers([{"image": straight}], size=[8, 8])
        self.assertEqual(tuple(int(v) for v in comp_s.px[0, 0]), (255, 255, 255, 128))

        # Premultiplied (128, 128, 128, 128) with alpha="premultiplied" unpremultiplies back to (255, 255, 255, 128).
        premult = _solid_rgba(8, 8, (128, 128, 128, 128))
        comp_p, _, _ = compose.compose_layers([{"image": premult, "alpha": "premultiplied"}], size=[8, 8])
        self.assertAlmostEqual(int(comp_p.px[0, 0, 0]), 255, delta=1)
        self.assertEqual(int(comp_p.px[0, 0, 3]), 128)

    def test_z_order_clipping_and_isolated_groups(self):
        red = _solid_rgba(10, 10, (240, 20, 20, 255))
        blue = _solid_rgba(10, 10, (20, 40, 240, 255))
        comp_r, doc, _ = compose.compose_layers(
            [
                {"image": blue, "x": 2, "y": 2, "z": 5},
                {"image": red, "x": -4, "y": -3, "z": 1},
                {"image": red, "x": 50, "y": 50, "z": 9},  # completely off-canvas
            ],
            size=[12, 12],
        )
        # At (3,3) both overlap; blue (z=5) is on top of red (z=1)
        self.assertEqual(tuple(int(v) for v in comp_r.px[3, 3]), (20, 40, 240, 255))
        # At (0,0) only clipped red (-4,-3 .. 6,7) covers it
        self.assertEqual(tuple(int(v) for v in comp_r.px[0, 0]), (240, 20, 20, 255))
        self.assertTrue(doc["layers"][0]["clipped"])
        self.assertTrue(doc["layers"][2]["off_canvas"])

        # Isolated group: a multiply layer as the first layer of an isolated group sees transparent group backdrop!
        bg = _solid_rgba(8, 8, (100, 150, 200, 255))
        top = _solid_rgba(8, 8, (200, 100, 50, 255))
        iso_r, _, _ = compose.compose_layers(
            [
                {"image": bg},
                {"image": top, "blend": "multiply", "groups": ["Isolated"]},
            ],
            size=[8, 8],
        )
        self.assertEqual(tuple(int(v) for v in iso_r.px[0, 0]), (200, 100, 50, 255))

    def test_protected_pixels_stay_byte_identical_across_spaces(self):
        rng = np.random.default_rng(9)
        base = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
        base[..., 3] = 255
        over = _solid_rgba(16, 16, (250, 10, 200, 200))
        prot = np.zeros((16, 16), dtype=np.uint8)
        prot[:8, :8] = 255
        for sp in ("srgb", "linear"):
            comp_r, doc, _ = compose.compose_layers(
                [{"image": over, "blend": "screen"}],
                size=[16, 16],
                base=base,
                protect=prot,
                space=sp,
            )
            self.assertEqual(doc["protected_changed"], 0)
            self.assertTrue(np.array_equal(comp_r.px[:8, :8], base[:8, :8]))


class OraResplitAndFormatsTests(unittest.TestCase):
    def test_ora_roundtrip_16bit_masks_and_groups(self):
        rng = np.random.default_rng(23)
        l0 = transform.Raster(rng.integers(0, 65536, (12, 14, 4), dtype=np.uint16), "RGBA")
        l0.px[..., 3] = 65535
        l1 = transform.Raster(rng.integers(0, 65536, (10, 10, 4), dtype=np.uint16), "RGBA")
        l1.px[l1.px[..., 3] == 0, :3] = 0
        mask = rng.integers(0, 256, (10, 10), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            comp_p, ora_p, doc = compose.write_composition(
                td,
                [
                    {"image": l0, "name": "bg16"},
                    {"image": l1, "mask": mask, "name": "fg16", "x": 2, "y": -1, "blend": "overlay", "opacity": 0.8,
                     "groups": ["Outer", "Inner"]},
                ],
                size=[14, 12],
                space="linear",
            )
            self.assertEqual(doc["bits"], 16)
            self.assertTrue(comp_p.is_file() and ora_p.is_file())
            split_dir = td / "unpacked"
            raster_layers.unpack(ora_p, split_dir)
            rt = json.loads((split_dir / "roundtrip.json").read_text(encoding="utf-8"))
            self.assertEqual(rt["max_error_rgba"], [0, 0, 0, 0])
            self.assertEqual((split_dir / "composite.png").read_bytes(), comp_p.read_bytes())
            reop0 = transform.load(split_dir / "layers/01.png")
            reop1 = transform.load(split_dir / "layers/02.png")
            reopm = transform.load(split_dir / "layers/02-mask.png")
            self.assertEqual(reop0.bits, 16)
            self.assertTrue(np.array_equal(reop0.px, l0.px))
            self.assertTrue(np.array_equal(reop1.px, l1.px))
            self.assertTrue(np.array_equal(reopm.px[..., 0], mask))

    def test_palette_mode_and_resplit_contributions(self):
        pal = [0, 0, 0, 220, 40, 50, 40, 190, 90, 50, 80, 230] + [0] * (768 - 12)
        p0 = np.ones((10, 10, 1), dtype=np.uint8)
        p1 = np.zeros((6, 6, 1), dtype=np.uint8)
        p1[1:5, 1:5, 0] = 2
        r0 = transform.Raster(p0, "P", palette=pal, transparency=0)
        r1 = transform.Raster(p1, "P", palette=pal, transparency=0)
        comp_r, _, _ = compose.compose_layers([{"image": r0}, {"image": r1, "x": 2, "y": 2}], keep_palette=True)
        self.assertEqual(comp_r.mode, "P")

        split = compose.re_split([{"image": r0}, {"image": r1, "x": 2, "y": 2}])
        self.assertEqual(split["reconstruction_max_diff"], 0)
        # Layer 1 covers 4x4 = 16 pixels; Layer 0 is 100 - 16 = 84 visible pixels (16 occluded)
        self.assertEqual(split["layers"][1]["visible_pixels"], 16)
        self.assertEqual(split["layers"][0]["visible_pixels"], 84)
        self.assertEqual(split["layers"][0]["occluded_pixels"], 16)

    def test_capability_and_migrated_finish_and_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            a_p, b_p, m_p = td / "a.png", td / "b.png", td / "m.png"
            transform.save(_solid_rgba(16, 16, (40, 60, 90, 255)), a_p)
            transform.save(_solid_rgba(10, 10, (240, 180, 50, 255)), b_p)
            Image.fromarray(np.full((10, 10), 200, dtype=np.uint8), "L").save(m_p)

            step = {
                "kind": "compose",
                "id": "demo",
                "layers": [
                    {"image": str(a_p)},
                    {"image": str(b_p), "mask": str(m_p), "x": 3, "y": 4, "z": 1, "blend": "screen",
                     "ops": [{"op": "scale", "size": [8, 8], "filter": "nearest"}]},
                ],
                "resplit": True,
            }
            cap_plan.validate(step)
            locs = list(cap_plan.inputs(step))
            self.assertEqual(len(locs), 3)
            out_dir = td / "run"
            out_dir.mkdir()
            out_file = cap_run.run(step, out_dir, Path, None)
            self.assertTrue(out_file.is_file())
            self.assertTrue((out_dir / "layers.ora").is_file())
            self.assertTrue((out_dir / "layout.json").is_file())
            self.assertTrue((out_dir / "contributions").is_dir())
            self.assertTrue(cap_run.measure(step, out_file)["protected_unchanged"])

            # Migrated pixel_edits.finish & compose.assemble_sheet
            fin_dir = td / "fin"
            fin_dir.mkdir()
            src_im = Image.new("RGBA", (12, 12), (20, 40, 60, 200))
            fresh_im = Image.new("RGBA", (12, 12), (200, 100, 50, 128))
            mask_im = Image.new("L", (12, 12), 0)
            mask_im.paste(255, (3, 3, 9, 9))
            edited = pixel_edits.finish(fin_dir, src_im, fresh_im, mask_im, "edited.png", ["patch"])
            with Image.open(edited) as eim:
                self.assertEqual(eim.getpixel((0, 0)), (20, 40, 60, 200))
                self.assertEqual(eim.getpixel((5, 5)), (200, 100, 50, 200))

            sheet_p = compose.assemble_sheet([("front", src_im), ("back", fresh_im)], td / "sheet.png", ground_y_px=10)
            self.assertTrue(sheet_p.is_file())


class SharedHarnessSubsetTests(unittest.TestCase):
    def test_five_case_bench_subset(self):
        vroot = harness.validation_root()
        # A runtime home may hold only another block's corpus (such as vectorise_corpus); that gives no compose cases.
        if not vroot.is_dir() or not harness.load_cases(vroot, block="compose"):
            self.skipTest("shared validation corpus has no compose cases here")
        with tempfile.TemporaryDirectory() as tmp:
            summary = harness.run("compose", root=vroot, out=Path(tmp), limit=5, jobs=1, fresh=True)
            self.assertEqual(summary["errors"], [])
            self.assertEqual(summary["overall"]["pass"], summary["overall"]["n"])
            self.assertGreater(summary["overall"]["n"], 0)


class RasterLayersInterfaceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_layers_default_canvas_fits_the_first_photos_display_orientation(self):
        source = self.root / "photo tournée.jpg"
        photo = Image.new("RGB", (24, 16), "blue")
        exif = photo.getexif()
        exif[274] = 6
        photo.save(source, exif=exif)
        dest = self.root / "packed"
        ora = compose.run_legacy_layers({"layers": [str(source)]}, dest, Path)
        with ZipFile(ora) as archive:
            stack = ElementTree.fromstring(archive.read("stack.xml"))
            self.assertEqual((stack.get("w"), stack.get("h")), ("16", "24"))
        with Image.open(dest / "composite.png") as image:
            self.assertEqual(image.size, (16, 24))
            self.assertEqual(image.getpixel((8, 23))[3], 255)

    def test_mask_multiplies_layer_alpha_with_rounding_and_keeps_rgb(self):
        pixels = Image.new("RGBA", (3, 1))
        pixels.putdata([(12, 239, 62, 255), (173, 17, 58, 128), (13, 34, 21, 231)])
        mask = Image.new("RGB", (3, 1))
        mask.putdata([(0, 0, 0), (0, 255, 0), (255, 255, 255)])
        result = raster_layers.masked(pixels, mask)
        self.assertEqual((result.mode, result.size), ("RGBA", (3, 1)))
        self.assertEqual([result.getpixel((x, 0)) for x in range(3)],
                         [(12, 239, 62, 0), (173, 17, 58, 75), (13, 34, 21, 231)])
        self.assertEqual(pixels.getpixel((1, 0)), (173, 17, 58, 128))
        with self.assertRaisesRegex(ValueError, "^Layer mask must match its raster$"):
            raster_layers.masked(pixels, mask.crop((0, 0, 2, 1)))
        bad_data = Image.fromarray(np.array([[-1, -1]], dtype=np.int32))
        with self.assertRaisesRegex(ValueError, "^Layer mask must match its raster$"):
            raster_layers.masked(bad_data, mask)
        grayscale = Image.fromarray(np.array([[65535, 257]], dtype=np.uint16))
        converted = raster_layers.masked(grayscale, Image.new("L", (2, 1), 128))
        self.assertEqual(converted.getpixel((0, 0)), (255, 255, 255, 128))
        self.assertEqual(converted.getpixel((1, 0)), (1, 1, 1, 128))

    def test_composite_updates_the_original_canvas_at_integer_coordinates(self):
        canvas = Image.new("RGBA", (4, 3), (100, 150, 200, 255))
        overlay = Image.new("RGBA", (2, 2), (128, 64, 255, 255))
        expected = (75, 94, 200, 255)
        result = raster_layers.compose(canvas, overlay, 1.8, 2.1, "multiply", .5)
        self.assertIs(result, canvas)
        for y in range(3):
            for x in range(4):
                self.assertEqual(canvas.getpixel((x, y)), expected if y == 2 and 1 <= x <= 2 else (100, 150, 200, 255))
        transparent = raster_layers.compose(canvas, overlay, 0, 0, "normal", 0.)
        self.assertEqual(transparent.getpixel((0, 0)), (100, 150, 200, 255))
        full = raster_layers.compose(canvas, overlay, -1, 0, "src-over", 1.)
        self.assertEqual(full.getpixel((0, 0)), (128, 64, 255, 255))
        self.assertEqual(full.getpixel((1, 0)), (100, 150, 200, 255))
        for opacity in (-.01, 1.01, float("nan")):
            with self.assertRaisesRegex(ValueError, r"^Layer opacity must be in 0\.\.1$"):
                raster_layers.compose(canvas, overlay, 0, 0, "normal", opacity)

    def test_pack_roundtrips_group_offsets_visibility_and_local_mask_artifacts(self):
        base = self.root / "paper.png"
        overlay = self.root / "mark.png"
        hidden = self.root / "notes.png"
        mask = self.root / "brush-mask.png"
        Image.new("RGBA", (4, 4), (40, 60, 80, 255)).save(base)
        Image.new("RGBA", (2, 2), (100, 20, 50, 128)).save(overlay)
        Image.new("RGBA", (1, 1), (255, 0, 0, 255)).save(hidden)
        coverage = Image.new("L", (2, 2), 255)
        coverage.putpixel((0, 0), 0)
        coverage.save(mask)
        layers = [
            {"protect": None, "mask": None, "alpha": None},
            {"name": "Emphasis", "at": [2, 1], "z": 5, "opacity": .5, "groups": ["Markup", "Pen"],
             "blend": "screen", "alpha": "straight", "mask": "brush-mask.png"},
            {"x": 1, "y": 3, "z": 7, "group": "Aux", "visible": False},
        ]
        dest = self.root / "ora"
        ora = raster_layers.pack({"id": "Markup example", "space": "linear", "alpha": "premultiplied",
                                  "background": "#010203"}, layers, [base, overlay, hidden],
                                 self.root.joinpath, (4, 4), dest)
        self.assertEqual(ora, dest / "layers.ora")
        layout = json.loads((dest / "layout.json").read_text())
        self.assertEqual((layout["size"], layout["space"], layout["alpha"], layout["background"]),
                         ([4, 4], "linear", "premultiplied", "#010203"))
        rows = layout["layers"]
        self.assertEqual([row["name"] for row in rows], ["paper", "Emphasis", "notes"])
        self.assertEqual([row["at"] for row in rows], [[0, 0], [2, 1], [1, 3]])
        self.assertEqual([row["z"] for row in rows], [0, 5, 7])
        self.assertEqual([row["groups"] for row in rows], [[], ["Markup", "Pen"], ["Aux"]])
        self.assertEqual([row["opacity"] for row in rows], [1., .5, 1.])
        self.assertEqual([row["visible"] for row in rows], [True, True, False])
        self.assertEqual([row["blend"] for row in rows], ["normal", "screen", "normal"])
        self.assertEqual(rows[1]["mask"], str(mask))
        self.assertNotIn("mask", rows[0])
        with ZipFile(ora) as archive:
            self.assertEqual(archive.read("mimetype"), b"image/openraster")
            root = ElementTree.fromstring(archive.read("stack.xml"))
            self.assertEqual((root.attrib["name"], root.attrib["w"], root.attrib["h"]), ("Markup example", "4", "4"))
            self.assertEqual(archive.read("mergedimage.png"), (dest / "composite.png").read_bytes())
        split = self.root / "split"
        self.assertEqual(raster_layers.unpack(ora, split), split / "layers")
        self.assertEqual(json.loads((split / "roundtrip.json").read_text()),
                         dict(max_error_rgba=[0, 0, 0, 0], offsets=[[0, 0], [2, 1], [1, 3]]))
        with Image.open(split / "composite.png") as rendered:
            self.assertEqual(rendered.getpixel((2, 1)), (40, 60, 80, 255))
            self.assertEqual(rendered.getpixel((3, 1)), (62, 53, 74, 255))
            self.assertEqual(rendered.getpixel((1, 3)), (40, 60, 80, 255))

    def test_pack_defaults_and_image_or_path_masks_keep_exact_delegated_values(self):
        mask = Image.new("L", (1, 1), 64)
        protect = Image.new("L", (1, 1), 255)
        paths = [self.root / f"source-{i}.png" for i in range(3)]
        layers = [
            {"mask": Path("shared-mask.png"), "protect": "grip.png"},
            {"mask": mask, "protect": protect, "x": -1, "y": 2},
            {"mask": None, "protect": None, "alpha": None},
        ]
        dest = self.root / "out"
        with patch.object(compose, "write_composition", return_value=(None, dest / "layers.ora", {})) as write:
            result = raster_layers.pack({}, layers, paths, self.root.joinpath, (8, 9), dest)
        self.assertEqual(result, dest / "layers.ora")
        write.assert_called_once_with(dest, [
            dict(image=paths[0], name="source-0", opacity=1., visible=True, blend="normal", x=0, y=0,
                 mask=self.root / "shared-mask.png", protect=self.root / "grip.png"),
            dict(image=paths[1], name="source-1", opacity=1., visible=True, blend="normal", x=-1, y=2,
                 mask=mask, protect=protect),
            dict(image=paths[2], name="source-2", opacity=1., visible=True, blend="normal", x=0, y=0),
        ], name="Artwork", size=[8, 9], space="srgb", alpha="straight", background="transparent", write_ora=True)

    def test_ora_restores_both_layer_local_and_canvas_sized_protection(self):
        bg, top = self.root / "background.png", self.root / "top.png"
        Image.new("RGBA", (4, 3), (20, 30, 40, 255)).save(bg)
        Image.new("RGBA", (2, 1), (200, 100, 50, 255)).save(top)
        local, canvas = self.root / "layer-protect.png", self.root / "canvas-protect.png"
        first = Image.new("L", (2, 1))
        first.putpixel((0, 0), 255)
        first.save(local)
        second = Image.fromarray(np.zeros((3, 4), dtype=np.uint16))
        second.putpixel((3, 2), 65535)
        second.save(canvas)
        entries = [{}, {"at": [1, 1], "protect": "layer-protect.png"},
                   {"at": [2, 2], "protect": Path("canvas-protect.png")}]
        dest, split = self.root / "ora", self.root / "split"
        ora = raster_layers.pack({}, entries, [bg, top, top], self.root.joinpath, (4, 3), dest)
        raster_layers.unpack(ora, split)
        self.assertEqual(json.loads((split / "roundtrip.json").read_text())["max_error_rgba"], [0, 0, 0, 0])
        self.assertEqual((split / "composite.png").read_bytes(), (dest / "composite.png").read_bytes())
        layout = json.loads((split / "layout.json").read_text())
        for index, source in [(1, local), (2, canvas)]:
            unpacked = split / layout["layers"][index]["protect"]
            with Image.open(source) as expected, Image.open(unpacked) as actual:
                np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        with Image.open(split / "composite.png") as image:
            self.assertEqual([image.getpixel(position) for position in [(1, 1), (2, 1), (2, 2), (3, 2)]],
                             [(20, 30, 40, 255), (200, 100, 50, 255), (200, 100, 50, 255), (20, 30, 40, 255)])


if __name__ == "__main__":
    unittest.main()
