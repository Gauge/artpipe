import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from capabilities.colordeliver import plan, run


class ColourPlanTests(unittest.TestCase):
    def test_print_schema_and_minimal_valid_options(self):
        self.assertEqual(plan.NESTED, {"print": {"trim_mm": "num[2]", "dpi": "int", "bleed_mm?": "num",
                                                 "safe_mm?": "num", "intent?": "str", "matte?": "str"}})
        self.assertIsNone(plan.validate({"display": "Other"}))
        base = {"display": "sRGB - Display", "print": {"trim_mm": [1, 1], "dpi": 1}}
        self.assertIsNone(plan.validate(base))
        self.assertIsNone(plan.validate({**base, "print": {"trim_mm": [2.5, 5], "dpi": 1, "safe_mm": 1}}))
        for intent in ("relative", "perceptual", "absolute", "saturation"):
            with self.subTest(intent=intent):
                self.assertIsNone(plan.validate({**base, "icc": "fixture.ICC", "print": {
                    **base["print"], "intent": intent, "matte": "#Aa0011", "bleed_mm": 0, "safe_mm": 0,
                }}))

    def test_print_rejects_invalid_companion_and_geometry(self):
        with self.assertRaisesRegex(ValueError, "icc requires print"):
            plan.validate({"icc": "fixture.icc", "display": "sRGB"})
        for field in ({"dpi": 0}, {"bleed_mm": -1}, {"safe_mm": -.1}, {"safe_mm": 1},
                      {"trim_mm": [2, 0]}, {"trim_mm": [2, 2], "safe_mm": 1}):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "positive trim and dpi, nonnegative bleed"):
                plan.validate({"display": "sRGB", "print": {"trim_mm": [2, 2], "dpi": 300, **field}})
        for field, error in (({"matte": "112233"}, "#rrggbb matte"), ({"intent": "invalid"}, "Invalid ICC intent")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                plan.validate({"display": "sRGB", "print": {"trim_mm": [2, 2], "dpi": 300, **field}})
        with self.assertRaisesRegex(ValueError, "sRGB display transform"):
            plan.validate({"display": "Rec.2020", "print": {"trim_mm": [2, 2], "dpi": 300}})

    def test_file_acceptance_distinguishes_profiles_from_exr_images(self):
        for suffix in (".ICC", ".icm"):
            self.assertIs(plan.accept_file("icc", Path(f"fixture{suffix}")), True)
        with self.assertRaisesRegex(ValueError, "Expected ICC profile"):
            plan.accept_file("icc", Path("fixture.png"))
        self.assertIs(plan.accept_file("input", Path("fixture.EXR")), True)
        self.assertIs(plan.accept_file("input", Path("fixture.png")), False)

    def test_dependency_selection_and_optional_output_channels(self):
        with TemporaryDirectory() as folder:
            vendor = Path(folder) / "PyOpenColorIO.so"
            with patch.object(plan, "runtime_path", return_value=vendor) as choose:
                for source, commands, optional in (
                    ("image.TIF", None, ["tifffile", "PyOpenColorIO"]),
                    ("image.tiff", None, ["tifffile", "PyOpenColorIO"]),
                    ("image.exr", ["ffmpeg", "ffprobe"], ["PyOpenColorIO"]),
                    ("image.png", None, ["PyOpenColorIO"]),
                ):
                    with self.subTest(source=source):
                        result = plan.needs({"input": source})
                        self.assertEqual(result, {"packages": ["PIL", "numpy", *optional]} |
                                         ({"commands": commands} if commands else {}))
                vendor.touch()
                self.assertEqual(plan.needs({"master": True}),
                                 {"packages": ["PIL", "numpy"], "commands": ["ffmpeg", "ffprobe"]})
                self.assertEqual(choose.call_args.args, ("packages/delivery/PyOpenColorIO/PyOpenColorIO.so",))
        self.assertEqual(plan.outputs({}), {})
        self.assertEqual(plan.outputs({"maps": []}), {"maps": {"type": "directory", "deliver": True}})
        self.assertEqual(plan.outputs({"master": True}), {
            "masters": {"type": "directory", "deliver": True},
            "masters/000000.exr": {"type": "exr", "deliver": False},
        })
        self.assertEqual(plan.outputs({"print": {}}), {
            "print.tif": {"type": "image", "deliver": True},
            "proof.png": {"type": "image", "deliver": True},
            "guides.png": {"type": "image", "deliver": True},
            "print.json": {"type": "metadata", "deliver": True},
        })


class ColourTests(unittest.TestCase):
    def test_color_processor_orders_space_conversion_capture_and_exposure(self):
        working = Mock()
        working.isData.return_value = False
        working.getEncoding.return_value = "scene-linear"
        config = Mock()
        config.getColorSpace.return_value = working

        def convert(rgb):
            rgb += .125

        def display(rgb):
            rgb *= .5

        into_working = SimpleNamespace(applyRGB=convert)
        into_display = SimpleNamespace(applyRGB=display)
        config.getProcessor.side_effect = [
            SimpleNamespace(getDefaultCPUProcessor=lambda: into_working),
            SimpleNamespace(getDefaultCPUProcessor=lambda: into_display),
        ]
        loader = Mock(return_value=config)
        ocio = SimpleNamespace(Config=SimpleNamespace(CreateFromBuiltinConfig=loader),
                              TRANSFORM_DIR_FORWARD="forward", __version__="fixture")
        step = {"config": "studio", "working": "scene", "source": "display encoded", "display": "screen",
                "view": "standard", "exposure": 1, "master": "half"}
        path_before = sys.path[:]
        with (patch.dict(sys.modules, {"PyOpenColorIO": ocio}),
              patch.object(run, "runtime_path", side_effect=Path) as resource):
            transform, version = run.processor(step)
            resource.assert_called_once_with("packages/delivery")
            self.assertEqual(sys.path, path_before)
            loader.assert_called_once_with("studio")
            self.assertEqual(version, "fixture")
            self.assertEqual([call.args for call in config.getProcessor.call_args_list],
                             [("display encoded", "scene"), ("scene", "screen", "standard", "forward")])
            captured = []
            result = transform(np.array([[[0, .125, .25]]]), lambda rgb: captured.append(rgb.copy()))
            np.testing.assert_array_equal(result, [[[.125, .25, .375]]])
            np.testing.assert_array_equal(captured, [[[[.125, .25, .375]]]])
            self.assertEqual(transform(np.zeros((1, 1, 3))).tolist(), [[[.125, .125, .125]]])
            with self.assertRaisesRegex(ValueError, "^Non-finite colour result$"):
                transform(np.full((1, 1, 3), np.nan))
            working.getEncoding.return_value = "display-linear"
            with self.assertRaisesRegex(ValueError, "^The EXR master needs a scene-linear working space$"):
                run.processor(step)
            for invalid in (None, Mock(isData=lambda: True)):
                config.getColorSpace.return_value = invalid
                with self.subTest(space=invalid), self.assertRaisesRegex(ValueError, "^Expected a working colour space$"):
                    run.processor(step)

    def test_delivery_preserves_linear_masters_and_prints_only_one_artwork(self):
        from capabilities.colordeliver import precision, press

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src.png"
            Image.new("RGBA", (2, 1), (64, 32, 0, 128)).save(source)
            data = root / "source-data.png"
            data.write_bytes(b"original data")
            step = {"input": source.name, "config": "fixture", "source": "web", "working": "linear",
                    "display": "monitor", "view": "standard", "exposure": 1, "cube_size": 2,
                    "alpha": "premultiplied", "master": "half", "print": {"dpi": 300},
                    "icc": "target.icc", "maps": [data.name]}

            def convert(rgb, capture=None):
                if capture:
                    capture(rgb + .125)
                return rgb + .25

            with (patch.object(run, "processor", return_value=(convert, "mocked")),
                  patch.object(precision, "save", return_value={"type": "linear-exr"}) as save,
                  patch.object(press, "deliver") as deliver):
                output = run.run(step, root, root.joinpath, None)
                self.assertEqual(output, root / "frames")
                args = save.call_args.args
                self.assertEqual((args[0], args[3]), (root / "masters/000000.exr", "half"))
                np.testing.assert_array_equal(args[1], [[[.625, .375, .125]] * 2])
                np.testing.assert_allclose(args[2], [[[128 / 255]] * 2], atol=2e-8)
                self.assertTrue(args[0].parent.is_dir())
                deliver.assert_called_once_with({"dpi": 300}, output / "000000.png", root, root / "target.icc")
            with Image.open(root / "comparison.png") as preview:
                self.assertEqual(preview.size, (4, 1))
                self.assertEqual([preview.getpixel((x, 0)) for x in (0, 3)],
                                 [(128, 64, 0, 128), (191, 128, 64, 128)])
            report = json.loads((root / "clipping.json").read_text())
            self.assertEqual((report["source_alpha"], report["frames"][0]["master"], report["frames"][0]["pixels"]),
                             ("premultiplied", {"type": "linear-exr"}, 2))
            self.assertEqual(run.measure(step, output), {"bypass": True})
            (root / "maps" / report["maps"][0]["file"]).write_bytes(b"changed")
            self.assertEqual(run.measure(step, output), {"bypass": False})
            self.assertEqual((root / "look.cube").read_text().splitlines()[-1], "1.25 1.25 1.25")

            multiple = root / "multiple"
            multiple.mkdir()
            for i in range(2):
                Image.new("RGB", (2, 1), "black").save(multiple / f"{i:06}.png")
            alternate = root / "other"
            alternate.mkdir()
            with (patch.object(run, "processor", return_value=(convert, "mocked")),
                  self.assertRaisesRegex(ValueError, "^Print needs a single artwork$")):
                run.run({**step, "input": "multiple"}, alternate, root.joinpath, None)

    def test_hdr_preview_clamps_and_nonfinite_metadata_isnt_written(self):
        from capabilities.colordeliver import precision

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = np.array([[[256 / 255, -1 / 255, .5]]])
            preview = root / "before-after.png"
            with patch.object(precision, "read", return_value=(rgb, None, "float32")):
                run.frame(root / "fixture.exr", root / "output.png", lambda x: x, preview)
            with Image.open(preview) as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 128))
            Image.new("RGB", (1, 1), "white").save(root / "image.png")
            step = dict(input="image.png", config="", source="", working="", display="", view="",
                        exposure=0, cube_size=2, master="half")

            def transform(rgb, capture=None):
                if capture:
                    capture(rgb)
                return rgb

            with (patch.object(run, "processor", return_value=(transform, "mocked")),
                  patch.object(precision, "save", return_value={"max_error": float("nan")}),
                  self.assertRaisesRegex(ValueError, "Out of range float values")):
                run.run(step, root, root.joinpath, None)
            self.assertFalse((root / "clipping.json").exists())
    def test_clipping_counts_only_clamped_output_codes(self):
        with TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "bars.png", Path(tmp) / "out.png"
            Image.new("RGB", (2, 1), (255, 0, 127)).save(src)
            for offset, count in ((0.49, 0), (0.51, 2)):
                def transform(rgb):
                    rgb[..., 0] += offset / 255
                    rgb[..., 1] -= offset / 255
                    return rgb
                row = run.frame(src, out, transform, None)
                self.assertEqual(row["above_one"], [count, 0, 0])
                self.assertEqual(row["below_zero"], [0, count, 0])
                self.assertEqual(row["clipped_pixels"], count)
                with Image.open(out) as delivered:
                    self.assertEqual(delivered.getpixel((0, 0)), (255, 0, 127))

    def test_clip_alpha_cube_and_map_bytes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i, shape in enumerate(((8, 9), (15, 4))):
                dest = folder / str(i)
                dest.mkdir()
                Image.new("RGBA", shape, (230, 0, 11, 51)).save(dest / "sprite.png")
                Image.new("I;16", shape, 1024).save(dest / "data.png")
                step = dict(input="sprite.png", maps=["data.png"], config="", source="", working="",
                            display="", view="", exposure=1, cube_size=3)
                with patch.object(run, "processor", return_value=(lambda rgb: rgb*2, "test")):
                    path = run.run(step, dest, dest.joinpath, None)
                self.assertTrue(run.measure(step, path)["bypass"])
                with Image.open(path / "000000.png") as out:
                    self.assertEqual(out.getpixel((0, 0)), (255, 0, 22, 51))
                report = json.loads((dest / "clipping.json").read_text())
                self.assertEqual(report["source_alpha"], "straight")
                self.assertEqual(report["frames"][0]["above_one"], [shape[0]*shape[1], 0, 0])
                lut = np.loadtxt(dest / "look.cube", skiprows=1)
                self.assertEqual(lut.shape, (27, 3))
                np.testing.assert_array_equal(lut[1], [1, 0, 0])


class ColourDeliveryExampleTests(unittest.TestCase):
    def test_example_writes_registered_linear_depth_and_color_swatches_with_relative_paths(self):
        source = Path(plan.__file__).with_name("example.py")
        settings = json.loads(source.with_name("manifest.json").read_text())["example"]
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            earlier = None
            for _ in range(2):
                output = subprocess.run([sys.executable, str(source)], cwd=root, text=True, capture_output=True, check=True)
                self.assertEqual(output.stderr, "")
                doc = json.loads(output.stdout)
                self.assertEqual(output.stdout, json.dumps(doc, separators=(",", ":")) + "\n")
                color = Path(doc["input"])
                depth = Path(doc["maps"][0])
                self.assertEqual((color.parent.parent, depth.parent.parent), (Path("data/artpipe/tmp"),)*2)
                self.assertEqual((color.parent, color.name, depth.name), (depth.parent, "colour.png", "depth.png"))
                self.assertNotEqual(earlier, color.parent)
                earlier = color.parent
                self.assertEqual(doc, dict(goal="colordeliver", seed=17,
                                           **(settings | {"input": str(color), "maps": [str(depth)], "exposure": 1})))
                self.assertIsNone(plan.validate(doc))
                with Image.open(root / color) as color_img, Image.open(root / depth) as depth_img:
                    self.assertEqual((color_img.mode, depth_img.mode, color_img.size, depth_img.size),
                                     ("RGB", "L", (256, 32), (256, 32)))
                    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8), (32, 256))
                    np.testing.assert_array_equal(depth_img, ramp)
                    np.testing.assert_array_equal(color_img, np.stack([ramp, ramp[:, ::-1], ramp], axis=-1))


class ColourPrecisionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exr_stream_metadata_and_planar_samples(self):
        from unittest.mock import call
        from capabilities.colordeliver import precision

        path = self.root / "linear.exr"
        for fmt, dtype, alpha in (("gbrpf32le", "<f4", False), ("gbrapf16le", "<f2", True)):
            with self.subTest(fmt=fmt):
                stream = {"pix_fmt": fmt, "height": 2, "width": 1}
                channels = [[-.0625, .25], [1.125, .375], [.125, 2.0]]
                if alpha:
                    channels.append([.5, .625])
                encoded = np.array([channels[i] for i in ([1, 2, 0, 3] if alpha else [1, 2, 0])], dtype=dtype)
                with patch.object(precision.subprocess, "check_output",
                                  side_effect=[json.dumps({"streams": [stream]}).encode(), encoded.tobytes()]) as commands:
                    result = precision.exr(path)
                self.assertEqual(result.dtype, np.dtype(dtype))
                np.testing.assert_array_equal(result, np.array(channels, dtype=dtype).T.reshape(2, 1, -1))
                self.assertEqual(commands.call_args_list, [
                    call(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]),
                    call(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
                          "-frames:v", "1", "-pix_fmt", fmt, "-f", "rawvideo", "-"]),
                ])
        doc = {"streams": [{"pix_fmt": "grayf32le", "height": 2, "width": 1}]}
        with patch.object(precision.subprocess, "check_output", return_value=json.dumps(doc).encode()) as commands:
            with self.assertRaisesRegex(ValueError, "Expected RGB or RGBA OpenEXR"):
                precision.exr(path)
            self.assertEqual(commands.call_count, 1)

    def test_read_preserves_tiff_and_png_channel_order_and_precision(self):
        import cv2
        import tifffile
        from capabilities.colordeliver import precision

        values = np.array([[[1024, 59999, 9, 32768], [4, 11, 509, 0]],
                           [[16, 21, 25, 65535], [65535, 55000, 1024, 6554]]], dtype=np.uint16)
        for basename in ("alpha.tiff", "alpha.png", "alpha.tif"):
            path = self.root / basename
            with self.subTest(basename=basename):
                if path.suffix == ".png":
                    self.assertTrue(cv2.imwrite(str(path), values[..., [2, 1, 0, 3]]))
                    self.assertTrue(precision.high_depth(path))
                else:
                    tifffile.imwrite(path, np.moveaxis(values, -1, 0), photometric="rgb",
                                     planarconfig="separate", extrasamples="unassalpha")
                rgb, alpha, label = precision.read(path, "straight")
                self.assertEqual(label, "uint16")
                self.assertEqual(rgb.dtype, np.float32)
                self.assertTrue(rgb.flags["C_CONTIGUOUS"])
                np.testing.assert_array_equal(rgb, values[..., :3].astype(np.float32) / 65535)
                np.testing.assert_array_equal(alpha, values[..., 3:].astype(np.float32) / 65535)
                unassociated, channel, _ = precision.read(path, "premultiplied")
                np.testing.assert_allclose(unassociated[0, 0], values[0, 0, :3] / 32768, rtol=1e-6)
                np.testing.assert_array_equal(unassociated[0, 1], [0, 0, 0])
                np.testing.assert_array_equal(channel, alpha)
        path = self.root / "rgb.png"
        self.assertTrue(cv2.imwrite(str(path), values[..., [2, 1, 0]]))
        rgb, alpha, info = precision.read(path, "straight")
        self.assertIsNone(alpha)
        self.assertEqual(info, "uint16")
        np.testing.assert_array_equal(rgb, values[..., :3].astype(np.float32) / 65535)

    def test_read_rejects_invalid_color_modes_and_sample_arrays(self):
        import cv2
        import tifffile
        from capabilities.colordeliver import precision

        grey = self.root / "gray.tif"
        tifffile.imwrite(grey, np.ones((2, 3), dtype=np.uint16), photometric="minisblack")
        with self.assertRaisesRegex(ValueError, "Expected RGB TIFF"):
            precision.read(grey, "straight")
        Image.new("L", (3, 2)).save(self.root / "luma.png")
        with self.assertRaisesRegex(ValueError, "Supply RGB or RGBA frames"):
            precision.read(self.root / "luma.png", "straight")
        path = self.root / "01.png"
        self.assertTrue(cv2.imwrite(str(path), np.full((2, 3), 1024, dtype=np.uint16)))
        for samples in (None, np.full((2, 3, 3), 3, dtype=np.uint8), np.ones((2, 3), dtype=np.uint16)):
            with self.subTest(samples=samples), patch.object(cv2, "imread", return_value=samples) as decode:
                with self.assertRaisesRegex(ValueError, "Expected 16-bit RGB"):
                    precision.read(path, "straight")
                decode.assert_called_once_with(str(path), cv2.IMREAD_UNCHANGED)

        exr = self.root / "values.exr"
        for pixels, message in (
            (np.zeros((2, 3, 3), dtype=np.int16), "Expected unsigned or float"),
            (np.zeros((2, 3, 2), dtype=np.float32), "Expected unsigned or float"),
            (np.zeros((2, 3), dtype=np.float32), "Expected unsigned or float"),
            (np.full((2, 3, 3), np.nan, dtype=np.float32), "Non-finite source colour"),
        ):
            with self.subTest(dtype=pixels.dtype, shape=pixels.shape), patch.object(precision, "exr", return_value=pixels):
                with self.assertRaisesRegex(ValueError, message):
                    precision.read(exr, "straight")
        with patch.object(precision, "exr", return_value=np.ones((1, 3, 3), dtype=np.float32)):
            with self.assertRaisesRegex(ValueError, "Premultiplied input needs alpha"):
                precision.read(exr, "premultiplied")

    def test_save_sends_gbr_planes_with_explicit_associated_alpha(self):
        from subprocess import CompletedProcess, PIPE
        from capabilities.colordeliver import precision

        rgb = np.array([[[1., .5, .25], [.25, 1., -.5]],
                        [[.125, .25, .5], [.5, .75, 2.]],
                        [[1., 2., 3.], [8., .5, 4.]]], dtype=np.float32)
        alpha = np.array([[[.5], [0]], [[.125], [1]], [[.625], [.5]]], dtype=np.float32)
        path = self.root / "deliver.exr"
        for mode, a, fmt, order in (("none", None, "gbrpf32le", [1, 2, 0]),
                                    ("premultiplied", alpha, "gbrapf32le", [1, 2, 0, 3])):
            with self.subTest(mode=mode):
                expected = rgb if a is None else np.concatenate([rgb * a, a], axis=2)
                flags = [] if a is None else ["-alpha_mode", "premultiplied"]
                calls = []
                def run_encoder(args, **opts):
                    calls.append((args, opts))
                    sent = np.frombuffer(opts["input"], dtype="<f4").reshape(len(order), 3, 2)
                    np.testing.assert_array_equal(sent, np.moveaxis(expected, -1, 0)[order])
                    return CompletedProcess(args, 0, stderr=b"")

                with (patch.object(precision.subprocess, "run", side_effect=run_encoder),
                      patch.object(precision, "exr", return_value=expected) as decode):
                    receipt = precision.save(path, rgb, a, "half")
                decode.assert_called_once_with(path)
                self.assertEqual(receipt, {"file": "deliver.exr", "precision": "half", "alpha": mode,
                                           "minimum": expected.min(axis=(0, 1)).tolist(),
                                           "maximum": expected.max(axis=(0, 1)).tolist(), "max_error": 0.})
                args, opts = calls[0]
                self.assertEqual(len(calls), 1)
                self.assertEqual(args, ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo",
                                        "-pix_fmt", fmt, "-s", "2x3", *flags, "-i", "-", "-frames:v", "1",
                                        "-c:v", "exr", "-format", "half", "-compression", "zip16", str(path)])
                self.assertEqual(opts["stderr"], PIPE)

    def test_save_retries_older_ffmpeg_and_rejects_invalid_roundtrips(self):
        from subprocess import CompletedProcess
        from capabilities.colordeliver import precision

        path = self.root / "file.exr"
        rgb = np.array([[[.25, .5, .75]]], dtype=np.float32)
        alpha = np.zeros_like(rgb[..., :1]) + .5
        expected = np.concatenate([rgb * alpha, alpha], axis=2)
        old = CompletedProcess([], 1, stderr=b"Unrecognized option 'alpha_mode'")
        success = CompletedProcess([], 0, stderr=b"")
        with (patch.object(precision.subprocess, "run", side_effect=[old, success]) as encode,
              patch.object(precision, "exr", return_value=expected)):
            self.assertEqual(precision.save(path, rgb, alpha, "float")["max_error"], 0.)
        initial, retry = encode.call_args_list
        self.assertIn("-alpha_mode", initial.args[0])
        self.assertNotIn("-alpha_mode", retry.args[0])
        self.assertEqual(retry.args[0], initial.args[0][:10] + initial.args[0][12:])
        self.assertEqual(retry.kwargs["check"], True)
        self.assertEqual(bytes(initial.kwargs["input"]), bytes(retry.kwargs["input"]))

        for a, tail in ((None, b"Unrecognized option 'alpha_mode'"), (alpha, b"unexpected error \xff")):
            error = CompletedProcess([], 1, stderr=b"marker" + b"Z" * 600 + tail)
            with patch.object(precision.subprocess, "run", return_value=error) as encode:
                with self.assertRaises(ValueError) as raised:
                    precision.save(path, rgb, a, "float")
                self.assertEqual(str(raised.exception), error.stderr.decode(errors="replace")[-600:])
                encode.assert_called_once()
        for decoded in (np.full_like(rgb, np.inf), rgb + .05):
            with (self.subTest(decoded=decoded), patch.object(precision.subprocess, "run", return_value=success),
                  patch.object(precision, "exr", return_value=decoded)):
                with self.assertRaisesRegex(ValueError, "Linear EXR round trip failed"):
                    precision.save(path, rgb, None, "half")
