"""Tiny deterministic video fixtures shared by codec and pipeline tests."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/dev") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/dev"))


class ClipFixture:
    def setUp(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def folder(self, name):
        folder = self.root / name
        folder.mkdir()
        return folder

    def clip(self, background="black", suffix=".mp4"):
        # Cache immutable bytes only. Each test can still modify its private file.
        from testrun import cached_fixture

        path = self.root / ("clip" + suffix)
        data = cached_fixture(__file__, (background, suffix), lambda: self.encode(background, suffix))
        path.write_bytes(data)
        return path

    def encode(self, background, suffix):
        path = self.root / ("source" + suffix)
        # Keep the full timeline only for the WebM interval/resampling check.
        # The shortest loop still varies both position and dimensions.
        frames = []
        indices = (*range(8), 0) if suffix == ".webm" else (0, 7, 0)
        for i in indices:
            image = Image.new("RGB", (96, 80), background)
            x, y = 8 + i * 8, 8 + (i % 4) * 8
            image.paste("white", (x, y, x + 16 + i % 2 * 8, y + 16 + i // 2 * 8))
            frames.append(image.tobytes())
        codec = ["-c:v", "mpeg4", "-q:v", "1"] if suffix == ".mp4" else ["-c:v", "libvpx-vp9", "-lossless", "1"]
        subprocess.run([
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "96x80", "-r", "8", "-i", "pipe:0", *codec, "-g", "1", "-threads", "1",
            "-pix_fmt", "yuv420p", str(path),
        ], input=b"".join(frames), check=True)
        return path.read_bytes()

    def check_frames(self, path, count):
        self.assertEqual(path.name, "frames.json")
        meta = json.loads(path.read_text())
        self.assertEqual(meta["count"], count)
        self.assertEqual(meta["fps"], 8)
        self.assertEqual(meta["anchor_mode"], "bottom-center")
        frames = sorted((path.parent / "frames").iterdir())
        self.assertEqual(len(frames), count)
        anchors = []
        for i, file in enumerate(frames):
            self.assertEqual(file.name, f"{i:04d}.png")
            with Image.open(file) as image:
                self.assertEqual(image.mode, "RGBA")
                self.assertEqual(list(image.size), meta["size"])
                alpha = image.getchannel("A")
                for x in (0, image.width - 1):
                    for y in (0, image.height - 1):
                        self.assertEqual(alpha.getpixel((x, y)), 0)
                l, t, r, b = alpha.getbbox()
                self.assertGreaterEqual(min(l, t, image.width - r, image.height - b), 2)
                self.assertEqual(alpha.getpixel(((l + r) // 2, (t + b) // 2)), 255)
                anchors.append(((l + r) / 2, b))
        for values, expected in zip(zip(*anchors), meta["anchor"]):
            self.assertLessEqual(max(values) - min(values), 1)
            self.assertAlmostEqual(values[0], expected, delta=0.5)
        return meta
