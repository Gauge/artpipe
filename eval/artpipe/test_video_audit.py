from contextlib import redirect_stderr
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
import film_encode
import rife_worker
import vid2sheet
from capabilities.videocut import run as cut
from capabilities.videodepth import run as depth
from capabilities.videoexport import run as export
from capabilities.videofill import run as fill
from capabilities.videoupscale import run as upscale


class GreyVideoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.seq = self.root / "frames"
        self.seq.mkdir()
        self.path = self.seq / "0000.png"
        self.size = (16, 16)
        Image.new("I;16", self.size, 128 * 257).save(self.path)

    def test_sheet_coverage(self):
        image = vid2sheet._rgba(self.path, "max", {}, None)
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255, 128))

    def test_cut(self):
        self.assertEqual(cut._fit_rgba(self.path, self.size).getpixel((0, 0))[0], 128)

    def test_export(self):
        with patch.object(export, "fit", side_effect=StopIteration) as fit:
            with self.assertRaises(StopIteration):
                export.run({"input": str(self.seq)}, self.root, Path, None)
        self.assertEqual(fit.call_args.args[0].getpixel((0, 0))[0], 128)

    def test_fill_and_mask(self):
        frame, mask = fill.load_pair(self.path, self.path, self.size, self.size, [0] * 4, 0)
        self.assertEqual((frame.getpixel((0, 0))[0], mask.getpixel((0, 0))), (128, 128))

    def test_interpolation(self):
        rife_worker.generate([self.path] * 2, self.root, 3, False, Image.blend)
        with Image.open(self.root / "0001.png") as im:
            self.assertEqual(im.getpixel((0, 0))[0], 128)

    def test_upscale_source(self):
        (self.root / "out").mkdir()
        with patch.object(upscale, "enhance", side_effect=StopIteration) as enhance:
            with self.assertRaises(StopIteration):
                upscale.run({"input": str(self.seq), "scale": 2}, self.root / "out", Path, None)
        self.assertEqual(enhance.call_args.args[0][0].getpixel((0, 0))[0], 128)

    def test_depth_source(self):
        step = registry.normalize(dict(kind="videodepth", input=str(self.seq), engine="vda_small"))
        with patch.object(depth, "temporal", side_effect=StopIteration) as temporal:
            with self.assertRaises(StopIteration):
                depth.run(step, self.root, Path, None)
        self.assertTrue(np.all(temporal.call_args.args[1][0][..., 0] == 128))

    def test_mp4_encoder_uses_h264_when_available_and_warns_once_on_fallback(self):
        output = io.StringIO()
        film_encode._warn_mpeg4.cache_clear()
        self.addCleanup(film_encode._warn_mpeg4.cache_clear)
        with (patch.object(film_encode, "_encoders", return_value={"libx264", "libopenh264"}),
              patch.object(film_encode, "_works", return_value=True)):
            self.assertEqual(film_encode.mp4((36, 8))[0], "libx264")
        with (patch.object(film_encode, "_encoders", return_value={"libopenh264"}),
              patch.object(film_encode, "_works", return_value=True), redirect_stderr(output)):
            self.assertEqual(film_encode.mp4((36, 16))[0], "libopenh264")
            self.assertEqual(film_encode.mp4((36, 8))[0], "mpeg4")
            self.assertEqual(film_encode.mp4((8, 4))[0], "mpeg4")
        with patch.object(film_encode, "_encoders", return_value=set()):
            self.assertEqual(film_encode.mp4((1920, 1080)), ("mpeg4", ("-q:v", "2")))
        self.assertEqual(output.getvalue().count("Browsers may not play"), 1)

    def test_listed_encoders_have_to_encode_a_picture_before_selection(self):
        cases = (
            ({"libx264": "broken", "libopenh264": "works"}, "libopenh264"),
            ({"libx264": "broken", "libopenh264": "broken"}, "mpeg4"),
            ({}, "mpeg4"),
            ({"libx264": "hangs", "libopenh264": "works"}, "libopenh264"),
        )
        self.addCleanup(film_encode._works.cache_clear)
        self.addCleanup(film_encode._warn_mpeg4.cache_clear)
        for encoders, expected in cases:
            with self.subTest(encoders=encoders):
                film_encode._works.cache_clear()
                film_encode._warn_mpeg4.cache_clear()
                attempts = []

                def encode(args, *, input, stdout, stderr, timeout):
                    codec = args[args.index("-c:v") + 1]
                    attempts.append(codec)
                    self.assertIn("-nostdin", args)
                    self.assertEqual(timeout, film_encode.PROBE_TIMEOUT)
                    self.assertEqual(len(input), 384)
                    if encoders[codec] == "hangs":
                        raise subprocess.TimeoutExpired(args, timeout)
                    good = encoders[codec] == "works"
                    return subprocess.CompletedProcess(args, 0 if good else 1, b"packet" if good else b"")

                output = io.StringIO()
                with (patch.object(film_encode, "_encoders", return_value=set(encoders)),
                      patch.object(film_encode.subprocess, "run", side_effect=encode),
                      redirect_stderr(output)):
                    for _ in range(2):
                        self.assertEqual(film_encode.mp4((832, 480))[0], expected)
                self.assertEqual(attempts, list(encoders))
                self.assertEqual(output.getvalue().count("Browsers may not play"), int(expected == "mpeg4"))

    def test_encoder_listing_has_a_timeout_and_missing_ffmpeg_still_raises(self):
        self.addCleanup(film_encode._encoders.cache_clear)
        film_encode._encoders.cache_clear()
        with patch.object(film_encode.subprocess, "run", side_effect=FileNotFoundError("ffmpeg")):
            with self.assertRaises(FileNotFoundError):
                film_encode.mp4((832, 480))
        with patch.object(film_encode.subprocess, "run", side_effect=subprocess.TimeoutExpired("ffmpeg", 1)) as run:
            self.assertEqual(film_encode._encoders(), set())
            self.assertEqual(run.call_args.kwargs["timeout"], film_encode.PROBE_TIMEOUT)

    def test_interpolation_rejects_unusable_predictions(self):
        for bad in (None, Image.new("RGBA", (1, 1)), Image.new("RGBA", self.size, "black")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "RIFE"):
                rife_worker.generate([self.path] * 2, self.root, 3, False, lambda *_: bad)

    def test_upscale_checks_model_before_anchoring(self):
        result = self.root / "raw.png"
        frame = Image.new("RGBA", self.size, "grey")
        for size, colour in (((32, 32), "black"), ((1, 1), "grey")):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as scratch:
                Image.new("RGB", size, colour).save(result)
                with self.assertRaisesRegex(ValueError, "upscale"):
                    list(upscale.enhance([frame], Path(scratch), (32, 32), lambda _: result))

    def test_a_fade_that_rounds_to_black_is_kept(self):
        dark = Image.new("RGBA", self.size, (2, 1, 1, 255))
        black = self.root / "fade.png"
        Image.new("RGB", (32, 32), "black").save(black)
        with tempfile.TemporaryDirectory() as scratch:
            self.assertEqual(len(list(upscale.enhance([dark], Path(scratch), (32, 32), lambda _: black))), 1)
        frame = self.root / "dark.png"
        dark.save(frame)
        with tempfile.TemporaryDirectory() as folder:
            rife_worker.generate([frame] * 2, Path(folder), 3, False, lambda *_: Image.new("RGBA", self.size, "black"))
            self.assertEqual(len(list(Path(folder).glob("*.png"))), 3)

    def test_depth_rejects_blank_or_misregistered_prediction(self):
        step = registry.normalize(dict(kind="videodepth", input=str(self.seq), engine="vda_small"))
        for value in (np.zeros((1, 16, 16)), np.ones((1, 8, 8))):
            with (self.subTest(size=value.shape), patch.object(depth, "temporal", return_value=(value, {})),
                  self.assertRaisesRegex(ValueError, "depth")):
                depth.run(step, self.root, Path, None)

    def test_black_wan_animation_is_not_a_successful_take(self):
        import video

        path = self.root / "animation.png"
        frames = [Image.new("RGBA", self.size, (0, 0, 0, alpha)) for alpha in (255, 254)]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
        with self.assertRaisesRegex(ValueError, "black"):
            video._frames(path, self.root / "decoded", dict(width=16, height=16, frames=2, fps=10, prompt="move"))
