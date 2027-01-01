"""Regression tests for finish qualification and preservation."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from test_fitviews import f, glb_maps, part_glb, sheet


class FitViewsReviewTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)

    def test_qualification_requires_a_score_from_each_reserved_view(self):
        proof = self.folder / "proof.json"
        rows = {"whole": {"before": {"mean_delta_e76": 2.}, "after": {"mean_delta_e76": 1.}},
                "detail (low side)": {"before": {"mean_delta_e76": None}, "after": {"mean_delta_e76": None}}}
        report = {"fit_scope": "reserved cameras", "fitting_settings": {}, "implementation_sha256": {},
                  "input_glb_sha256": "source", "output_glb_sha256": "candidate",
                  "sheet_calibration_sha256": "sheet", "sheet_reference_images_sha256": "images",
                  "held_out": rows, "mean_delta_e76": {"before": 2., "after": 1.}}

        def qualify():
            proof.write_text(json.dumps(report))
            return f.load_qualification(proof, {}, {}, "source", "sheet", "images")

        blocked = qualify()
        self.assertFalse(blocked["accepted"])
        self.assertIn("detail (low side)", blocked["reason"])
        rows["detail (low side)"] = rows["whole"]
        self.assertTrue(qualify()["accepted"])

    def test_16_bit_grayscale_keeps_distinct_fit_observations(self):
        path = self.folder / "gray.png"
        Image.fromarray(np.array([[4096, 32768], [65535, 0]], np.uint16)).save(path)
        rgb, alpha = f.picture(f.View("gray", path, None, False), 2)
        self.assertIsNone(alpha)
        np.testing.assert_allclose(f.mesh.to_srgb(rgb)[..., 0], np.array([[16, 128], [255, 0]]) / 255.,
                                   atol=1.e-6)

    def test_same_photo_cannot_supply_differently_registered_fit_and_holdout_views(self):
        doc = sheet(self.folder)
        doc["views"][0]["image"] = "diagonal_045.png"
        (self.folder / "sheet_views.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "diagonal_045.png.*front.*diagonal_045.*camera"):
            f.read_sheet(self.folder)

    def test_copied_photo_cannot_supply_a_fit_and_holdout_view(self):
        sheet(self.folder)
        (self.folder / "front.png").write_bytes((self.folder / "back.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "back.png.*front.*back.*camera"):
            f.read_sheet(self.folder, hold_out=("back",))

    def test_fit_views_refuses_mismatched_native_pair_sizes_before_renderer(self):
        doc = sheet(self.folder)
        doc["details"][0]["camera"].pop("size")
        (self.folder / "sheet_views.json").write_text(json.dumps(doc))
        Image.new("RGBA", (64, 64)).save(self.folder / "seam-side.png")
        with self.assertRaisesRegex(ValueError, "seam.*same.*dimensions"):
            f.read_sheet(self.folder, all_views=True)
        Image.new("RGBA", (96, 96)).save(self.folder / "seam-side.png")
        views, *_ = f.read_sheet(self.folder, all_views=True)
        self.assertEqual([v.camera.size for v in views if v.pair == "seam"], [(96, 96), (96, 96)])

    def test_fit_views_accepts_the_same_explicit_crop_for_both_detail_images(self):
        doc = sheet(self.folder)
        camera = doc["details"][0]["camera"]
        camera.update(size=[112, 112], crop=[8, 8, 104, 104])
        (self.folder / "sheet_views.json").write_text(json.dumps(doc))
        views, *_ = f.read_sheet(self.folder, all_views=True)
        pair = [v for v in views if v.pair == "seam"]
        self.assertEqual([v.camera.size for v in pair], [(96, 96), (96, 96)])
        np.testing.assert_array_equal(pair[0].camera.pixel, pair[1].camera.pixel)

    def test_replaced_reference_picture_invalidates_qualification(self):
        sheet(self.folder)
        model = self.folder / "input.glb"
        part_glb(model, "#b01520")
        args = argparse.Namespace(model=model, sheet=self.folder, out=self.folder / "out", all_views=True,
                                  fit_px=96, eval_px=96, map_px=32, detail_px=128, epochs=1, spp=1,
                                  eval_spp=1, threads=2, shape_mm=0)
        paths = (f.__file__, *(getattr(f, f"fitviews_{part}").__file__
                               for part in ("detail", "gloss", "paint", "surface", "unwrap")))
        implementation = {Path(name).name: f.file_digest(Path(name)) for name in paths}
        views, *_ = f.read_sheet(self.folder, all_views=True)
        images = sorted((v.name, f.file_digest(v.path)) for v in views)
        settings = f.fitting_settings(args)
        source_hash = f.file_digest(model)
        proof = self.folder / "proof.json"
        proof.write_text(json.dumps({
            "fit_scope": "reserved cameras", "fitting_settings": settings, "implementation_sha256": implementation,
            "input_glb_sha256": source_hash, "output_glb_sha256": source_hash,
            "sheet_calibration_sha256": f.file_digest(self.folder / "sheet_views.json"),
            "sheet_reference_images_sha256": hashlib.sha256(json.dumps(images).encode()).hexdigest(),
            "held_out": {"diagonal_045": {"before": {"mean_delta_e76": 2.}, "after": {"mean_delta_e76": 1.}}},
            "mean_delta_e76": {"before": 2., "after": 1.},
        }))
        args.qualification = proof
        with patch.object(f, "load_renderer", side_effect=RuntimeError("reached renderer")):
            with self.assertRaisesRegex(RuntimeError, "reached renderer"):
                f.run(args)
            for name in ("diagonal_045.png", "rim-side.png"):
                with self.subTest(name=name):
                    path = self.folder / name
                    original = path.read_bytes()
                    Image.new("RGBA", (96, 96), (0, 255, 0, 255)).save(path)
                    with self.assertRaisesRegex(ValueError, "same input, sheet"):
                        f.run(args)
                    path.write_bytes(original)

    def authored_model(self):
        base = self.folder / "base.glb"
        authored = self.folder / "authored.glb"
        part_glb(base, "#b01520")
        texture = Image.new("RGB", (64, 64), (168, 112, 247))
        glb_maps.replace(base, {0: {"normal": texture}}, authored)
        source = f.mesh.load(authored)
        source.doc["materials"][0]["normalTexture"]["scale"] = .58
        return source, f.get_regions(source), texture

    def test_unobserved_region_keeps_authored_normal_texture_and_scale(self):
        source, regions, texture = self.authored_model()
        pigment = [{"base_color": Image.new("RGB", (64, 64), (160, 25, 25)),
                    "orm": Image.new("RGB", (1, 1), (255, 80, 255))}]
        variants, diagnostics = f.fitviews_detail.transfer(source, regions, pigment, [], 64, f.uv_copies)
        self.assertEqual(diagnostics[0]["observed_texels"], 0)
        output = self.folder / "unchanged-normal.glb"
        f.save_model(source, regions, variants["full"], [{"metallic": 0.}], output)
        result = f.mesh.load(output)
        self.assertEqual(result.doc["materials"][0]["normalTexture"]["scale"], .58)
        np.testing.assert_array_equal(np.asarray(glb_maps.read(output)[0]["maps"]["normal"]), np.asarray(texture))

    def test_unfitted_region_retains_authored_colour_factor_and_maps(self):
        source, _, _ = self.authored_model()
        pbr = source.doc["materials"][0]["pbrMetallicRoughness"]
        pbr.update(baseColorFactor=[.18, .33, .47, .8], metallicFactor=.6, roughnessFactor=.4)
        regions = f.get_regions(source)
        output = self.folder / "unfitted.glb"
        f.save_model(source, regions, [{}], [{}], output)
        result = f.mesh.load(output).doc["materials"][0]
        self.assertEqual(result["pbrMetallicRoughness"], pbr)
        self.assertEqual(result["normalTexture"]["scale"], .58)

    def test_shape_selection_uses_only_training_and_validation_outline_views(self):
        args = argparse.Namespace(shape_mm=.1, out=self.folder, eval_spp=1, map_px=32, sheet=self.folder)
        train = [f.View("train", None, None, False), f.View("train close", None, None, False, "close")]
        validation = [f.View("validation", None, None, False)]
        fitted = Mock(path=self.folder / "model.glb")
        (fitted.path).touch()
        with (patch.object(f, "picture", return_value=(np.zeros((4, 4, 3)), np.ones((4, 4)))),
              patch.object(f, "validation_render", return_value=[]),
              patch.object(f, "validation_difference", side_effect=[5., 3., 3., 2.]),
              patch.object(f, "shape_candidate", return_value=([{}], {})) as choose,
              patch.object(f, "save_shape", side_effect=lambda m, c, p: (p.touch() or {"part": .1})),
              patch.object(f.mesh, "load"), patch.object(f, "Renderer"),
              patch.object(f.outline_check, "check", return_value={"status": "pass", "worst": None}) as outline,
              patch.object(f.glbcheck, "inspect_kept", return_value=(None, [], None))):
            original = Mock(path=self.folder / "source.glb")
            result = f.select_shape(args, original, fitted, Mock(size=4), Mock(size=4), [], None,
                                    train, validation, [*train[:1], *validation,
                                                        f.View("withheld", None, None, False)], True)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual([v.name for v in choose.call_args.args[4]], ["train"])
        self.assertEqual(outline.call_args.kwargs["view_names"], {"train", "validation"})

    def test_paired_directions_replace_only_supported_normal_texels(self):
        source, regions, _ = self.authored_model()
        pigment = [{"base_color": Image.new("RGB", (64, 64), (160, 25, 25)),
                    "orm": Image.new("RGB", (1, 1), (255, 80, 255))}]

        def supported_middle(directions, relief, candidates):
            support = np.zeros(relief.shape, bool)
            support[12:19, 15:21] = True
            directions[support, 0] = -.15
            return directions, support

        with patch.object(f.fitviews_detail, "merge_normals", side_effect=supported_middle):
            variants, diagnostics = f.fitviews_detail.transfer(source, regions, pigment, [], 64, f.uv_copies)
        self.assertGreater(diagnostics[0]["glint_texels"], 0)
        patch_image = variants["full"][0]["normal"]
        self.assertEqual(patch_image.mode, "RGBA")
        coverage = np.asarray(patch_image)[..., 3] > 0
        self.assertGreater(coverage.sum(), 0)
        self.assertLess(coverage.sum(), 64**2)
        output = self.folder / "mixed-normal.glb"
        f.save_model(source, regions, variants["full"], [{"metallic": 0.}], output)
        result = f.get_regions(f.mesh.load(output))
        before = f.original_map(regions[0], "normal", 64)
        after = f.original_map(result[0], "normal", 64)
        np.testing.assert_allclose(after[~coverage], before[~coverage], atol=.01)
        self.assertLess(float(after[coverage, 0].min()), -.10)

    def test_renderer_uses_serial_parser_with_one_thread(self):
        source, regions, _ = self.authored_model()
        regions[0].material["doubleSided"] = True
        front = np.array([0., 0., 1.])
        light = f.Light(front, front, 2.2, np.full(3, .6), .2, 1., 2)
        fake_mitsuba = Mock()
        fake_mitsuba.load_dict.return_value.shapes.return_value = []
        fake_mitsuba.load_dict.return_value.sensors.return_value = []
        fake_mitsuba.traverse.return_value = {}
        fake_drjit = Mock()
        with patch.object(f, "mi", fake_mitsuba, create=True), patch.object(f, "dr", fake_drjit, create=True):
            for threads in (1, 4):
                with self.subTest(threads=threads):
                    fake_drjit.thread_count.return_value = threads
                    fake_mitsuba.load_dict.reset_mock()
                    f.Renderer(source, regions, light, 32, 16, base_size=32)
                    self.assertEqual(fake_mitsuba.load_dict.call_count, 4)
                    self.assertTrue(all(call.kwargs.get("parallel", True) == (threads > 1)
                                        for call in fake_mitsuba.load_dict.call_args_list))
