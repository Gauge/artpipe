"""PSD writer and reader: PackBits, round trip, rig-import properties and two independent parsers."""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layerset  # noqa: E402
import psd  # noqa: E402


def _sample(w=40, h=30):
    rng = np.random.default_rng(3)
    ls = layerset.LayerSet(w, h, profile="rig")
    bg = np.zeros((h, w, 4), np.uint8)
    bg[..., :3] = rng.integers(0, 256, (h, w, 3))      # noise: literal PackBits runs
    bg[..., 3] = 255
    ls.add("background", bg, role="background")
    face = np.zeros((h, w, 4), np.uint8)
    face[5:20, 4:25] = (200, 150, 120, 255)            # flat: repeat runs
    face[5:20, 4] = (200, 150, 120, 90)                # soft edge column
    ls.add("face_base", face, group=("face",), role="part")
    iris = np.zeros((h, w, 4), np.uint8)
    iris[8:13, 9:14] = (20, 60, 200, 255)
    ls.add("iris_l", iris, group=("face", "eye_l"), role="part")
    shade = np.zeros((h, w, 4), np.uint8)
    shade[0:6, 0:w] = (90, 60, 110, 120)
    ls.add("shadow_face", shade, group=("shadows",), role="shadow", blend="multiply", opacity=0.5)
    bang = np.zeros((h, w, 4), np.uint8)
    bang[0:7, 3:w - 1] = (30, 20, 40, 255)             # odd width: exercises the even-length rule
    ls.add("hair_front", bang, group=("front_hair",), role="part", visible=False)
    return ls


class PackBitsTests(unittest.TestCase):
    def test_round_trip_edge_runs(self):
        rows = [b"", b"a", b"aa", b"aaa", b"a" * 128, b"a" * 129, b"a" * 130, b"a" * 131,
                bytes(range(129)), bytes(range(256)) + b"zzzz" + bytes(range(5)), b"ab" * 200]
        for row in rows:
            enc = psd.packbits_row(np.frombuffer(row, np.uint8))
            self.assertEqual(psd.unpackbits(enc, len(row)), row)
        self.assertEqual(len(psd.packbits_row(np.frombuffer(b"a" * 128, np.uint8))), 2)

    def test_truncated_stream_is_an_error(self):
        enc = psd.packbits_row(np.frombuffer(b"abcdef", np.uint8))
        with self.assertRaises(ValueError):
            psd.unpackbits(enc[:-2], 6)

    def test_every_channel_is_even(self):
        rng = np.random.default_rng(1)
        for w in (1, 2, 3, 7, 129, 300):
            for h in (1, 2, 5):
                plane = rng.integers(0, 3, (h, w)).astype(np.uint8)
                blob = psd._encode_channel(plane, "rle")
                self.assertEqual(len(blob) % 2, 0, (w, h))
                counts = struct.unpack(f">{h}H", blob[2:2 + 2 * h])
                pos, rows = 2 + 2 * h, []
                for c in counts:
                    rows.append(psd.unpackbits(blob[pos:pos + c], w))
                    pos += c
                self.assertEqual(b"".join(rows), plane.tobytes())


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.ls = _sample()

    def test_own_reader_round_trip_exact(self):
        for comp in ("rle", "raw"):
            path = self.ls.export_psd(self.tmp / f"{comp}.psd", compression=comp)
            doc = psd.read(path)
            self.assertEqual((doc["width"], doc["height"]), (40, 30))
            self.assertTrue(doc["icc"] and b"sRGB" in doc["icc"].replace(b"\0", b""))
            self.assertEqual([l["name"] for l in doc["layers"]], [l.name for l in self.ls.ordered()])
            for got, want in zip(doc["layers"], self.ls.ordered()):
                self.assertEqual(got["group"], want.group)
                self.assertEqual(got["blend"], want.blend)
                self.assertAlmostEqual(got["opacity"], want.opacity, delta=1 / 255)
                self.assertEqual(got["visible"], want.visible)
                self.assertEqual(got["clipping"], 0)
                np.testing.assert_array_equal(got["rgba"][..., 3], want.alpha)
                on = want.alpha > 0
                np.testing.assert_array_equal(got["rgba"][on], want.rgba[on])
            np.testing.assert_array_equal(doc["merged"], self.ls.composite())

    def test_rig_import_properties(self):
        data = self.ls.export_psd(self.tmp / "a.psd").read_bytes()
        sig, version, _, channels, h, w, depth, mode = struct.unpack(">4sH6sHIIHH", data[:26])
        self.assertEqual((sig, version, depth, mode), (b"8BPS", 1, 8, 3))   # RGB, 8 bit per channel
        names = [l["name"] for l in psd.read(self.tmp / "a.psd")["layers"]]
        self.assertEqual(len(names), len(set(names)))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            psd.write(self.tmp / "x.psd", 4, 4, [{"name": "a", "rgba": np.zeros((3, 4, 4), np.uint8)}],
                      np.zeros((4, 4, 4), np.uint8))
        with self.assertRaises(ValueError):
            psd.write(self.tmp / "x.psd", 4, 4, [{"name": "a", "rgba": np.zeros((4, 4, 4), np.uint8), "blend": "overlay"}],
                      np.zeros((4, 4, 4), np.uint8))
        bad = self.tmp / "bad.psd"
        bad.write_bytes(b"8BPS" + b"\0" * 30)
        with self.assertRaises(ValueError):
            psd.read(bad)


class IndependentParserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.ls = _sample()
        self.path = self.ls.export_psd(self.tmp / "a.psd")
        self.want = [l for l in self.ls.ordered()]

    def test_pillow_reads_every_layer(self):
        with Image.open(self.path) as im:
            np.testing.assert_array_equal(np.asarray(im.convert("RGBA")), self.ls.composite())
            rasters = [(i, row) for i, row in enumerate(im.layers) if row[2][2] > row[2][0]]
        self.assertEqual([row[0] for _, row in rasters], [l.name for l in self.want])
        for (index, (name, mode, bbox, _)), want in zip(rasters, self.want):
            x0, y0, x1, y1 = bbox
            self.assertEqual([x0, y0, x1, y1], want.bbox())
            with Image.open(self.path) as im:
                if index + 1 == im.tell():       # Pillow opens on frame 1 showing the merged image
                    im.seek(2)
                im.seek(index + 1)
                got = np.asarray(im.convert("RGBA"))[y0:y1, x0:x1]
            crop = want.rgba[y0:y1, x0:x1]
            np.testing.assert_array_equal(got[..., 3], crop[..., 3], err_msg=name)
            on = crop[..., 3] > 0
            np.testing.assert_array_equal(got[on], crop[on], err_msg=name)

    @unittest.skipUnless(shutil.which("magick"), "ImageMagick not on PATH")
    def test_imagemagick_reads_every_layer(self):
        out = subprocess.run(["magick", "identify", "-format", "%w %h %X %Y\n", str(self.path)],
                             check=True, capture_output=True, text=True).stdout.split("\n")
        rows = [r.split() for r in out if r.strip()][1:]   # frame 0 is the merged image
        self.assertEqual(len(rows), len(self.want))
        for k, (row, want) in enumerate(zip(rows, self.want)):
            x0, y0, x1, y1 = want.bbox()
            self.assertEqual([int(row[0]), int(row[1]), int(row[2]), int(row[3])], [x1 - x0, y1 - y0, x0, y0])
            png = self.tmp / f"l{k}.png"
            subprocess.run(["magick", f"{self.path}[{k + 1}]", f"PNG32:{png}"], check=True, capture_output=True)
            with Image.open(png) as im:
                got = np.asarray(im.convert("RGBA"))
            crop = want.rgba[y0:y1, x0:x1]
            # ImageMagick folds the layer opacity into the extracted alpha.
            op = round(want.opacity * 255) / 255.0
            np.testing.assert_allclose(got[..., 3], np.rint(crop[..., 3] * op), atol=1, err_msg=want.name)
            on = crop[..., 3] > 0
            np.testing.assert_array_equal(got[on][:, :3], crop[on][:, :3], err_msg=want.name)


if __name__ == "__main__":
    unittest.main()
