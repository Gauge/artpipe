import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.videoupscale import run
from video_fixtures import ClipFixture
import film_encode
import video_clip


class VideoUpscale(ClipFixture, unittest.TestCase):
    def test_cli_payload_with_fake_model(self):
        inputs = self.folder("inputs")
        for i, value in enumerate((120, 90)):
            Image.new("RGBA", (19, 13), (value, 22, 17, 150)).save(inputs / f"x{i}.png")
        (inputs / "playback.json").write_text('{"fps":12}')
        dest = self.folder("result")
        raw = self.root / "raw.png"
        Image.new("RGB", (76, 52), (130, 30, 18)).save(raw)

        def render(graph):
            self.assertIn("ImageUpscaleWithModel", {node["class_type"] for node in graph.values()})
            return raw

        result = run.run({"input": "inputs", "scale": 2, "stability": .45}, dest,
                         lambda _: inputs, render)
        self.assertGreater(result.stat().st_size, 0)
        report = json.loads((dest / "frames.json").read_text())
        self.assertEqual((report["size"], report["count"], report["fps"]), ([38, 26], 2, 12))
        with Image.open(dest / "frames/0000.png") as im:
            self.assertEqual(im.getpixel((15, 10))[3], 150)

    def test_mp4_rate_and_length_cap(self):
        frames, fps, loop = video_clip.read(self.clip(), self.folder("decoded"), None, 16)
        self.assertEqual((len(frames), fps, loop), (3, 8, False))
        with self.assertRaisesRegex(ValueError, "Trim longer input"):
            video_clip.read(self.clip(), self.folder("overflow"), None, 2)

    def test_batched_upscale_reuses_a_prompt_and_keeps_order_and_alpha(self):
        inputs = self.folder("batch-inputs")
        for i, alpha in enumerate((80, 160, 240)):
            Image.new("RGBA", (16, 16), (50 + 50 * i, 22, 17, alpha)).save(inputs / f"x{i}.png")
        raw_paths = [self.root / "batch.png", self.root / "last.png"]
        Image.new("RGB", (32, 32), (50, 22, 17)).save(
            raw_paths[0], save_all=True, append_images=[Image.new("RGB", (32, 32), (100, 22, 17))], duration=100)
        Image.new("RGB", (32, 32), (150, 22, 17)).save(raw_paths[1])
        calls = []

        def render(graph):
            calls.append({node["class_type"] for node in graph.values()})
            return raw_paths[len(calls) - 1]

        dest = self.folder("batch-result")
        run.run({"input": "inputs", "scale": 2, "stability": .45, "frame_batch": 2}, dest, lambda _: inputs, render)
        self.assertEqual(len(calls), 2)
        self.assertIn("SaveAnimatedPNG", calls[0])
        self.assertIn("SaveImage", calls[1])
        for i, alpha in enumerate((80, 160, 240)):
            with Image.open(dest / "frames" / f"{i:04}.png") as frame:
                self.assertEqual(frame.getpixel((15, 15)), (50 + 50 * i, 22, 17, alpha))

    def test_mp4_is_as_bright_as_its_frames(self):
        dest = self.folder("bright")
        (dest / "frames").mkdir()
        ramp = np.zeros((64, 256, 4), np.uint8)
        ramp[...] = np.arange(256)[None, :, None]
        ramp[..., 3] = 255
        for n in range(3):
            Image.fromarray(ramp).save(dest / f"frames/{n:04d}.png")
        result = video_clip.write(dest, 3, 8, [256, 64], False, self.root)
        paths, *_ = video_clip.read(result, self.folder("bright-read"), None, 16)
        for path in paths:
            with Image.open(path) as image:
                shift = np.asarray(image.convert("RGB"), np.float32) - ramp[..., :3]
            self.assertLess(abs(float(shift.mean())), .45)

    def test_mp4_copies_all_audio_streams(self):
        source = self.root / "with-audio.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-filter_threads", "2",
            "-i", str(self.clip()),
            "-f", "lavfi", "-i", "sine=frequency=420:duration=0.375",
            "-itsoffset", "0.125", "-f", "lavfi", "-i", "sine=frequency=720:duration=0.25",
            "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "copy",
            "-c:a", "aac", "-threads", "2", str(source),
        ], check=True)
        dest = self.folder("muxed")
        frames = dest / "frames"
        frames.mkdir()
        for n in range(3):
            Image.new("RGBA", (20, 16), "teal").save(frames / f"{n:04d}.png")
        result = video_clip.write(dest, 3, 8, [20, 16], False, source)

        def packets(path):
            probe = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "a", "-show_streams", "-show_packets",
                "-show_entries", "stream=index,codec_name,start_time:packet=stream_index,pts_time,data_hash",
                "-show_data_hash", "sha256", "-of", "json", str(path),
            ])
            return json.loads(probe)

        before, after = packets(source), packets(result)
        self.assertEqual(len(after["streams"]), 2)
        self.assertEqual(before["streams"], after["streams"])
        self.assertEqual(before["packets"], after["packets"])

    def test_mp4_preview_pads_odd_size_without_changing_rgba_frames(self):
        dest = self.folder("odd")
        frames = dest / "frames"
        frames.mkdir()
        path = frames / "0000.png"
        Image.new("RGBA", (19, 9), (100, 50, 60, 128)).save(path)
        before = path.read_bytes()
        result = video_clip.write(dest, 1, 8, (19, 9), False, self.root)
        stream, = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames", "-of", "json", str(result),
        ]))["streams"]
        codec, _ = film_encode.mp4((20, 10))
        self.assertEqual(stream, {"codec_name": "mpeg4" if codec == "mpeg4" else "h264", "pix_fmt": "yuv420p",
                                  "width": 20, "height": 10, "r_frame_rate": "8/1", "nb_frames": "1"})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(json.loads((dest / "frames.json").read_text())["size"], [19, 9])

    def test_motion_blend_vanishes_at_cut(self):
        old = np.full((32, 32, 3), 100, np.uint8)
        first = Image.new("RGBA", (64, 64), (110, 110, 110, 255))
        new = Image.new("RGBA", first.size, (100, 100, 100, 255))
        _, state = run.stabilise(first, old, None, .45)
        steady, _ = run.stabilise(new, old, state, .45)
        cut, _ = run.stabilise(new, np.zeros_like(old), state, .45)
        self.assertGreater(steady.getpixel((32, 32))[0], 100)
        self.assertEqual(cut.getpixel((32, 32))[0], 100)


if __name__ == "__main__":
    unittest.main()
