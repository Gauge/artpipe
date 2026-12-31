"""Read a neckline from registered drawings without changing the originals."""

import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import six_steps as six


class Neckline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "2-layers" / "vest"
        self.folder.mkdir(parents=True)
        im = Image.new("RGBA", (240, 300))
        ImageDraw.Draw(im).polygon(
            [(135, 10), (155, 10), (220, 100), (220, 280), (20, 280), (20, 110)],
            fill="blue",
        )
        im.save(self.folder / "object_090.png")

    def test_stamp(self):
        for color in ["#200e12", (0, 0, 0, 0)]:
            with self.subTest(color=color):
                im = Image.new("RGBA", (240, 300))
                draw = ImageDraw.Draw(im)
                draw.polygon(
                    [(75, 10), (165, 10), (220, 60), (220, 280), (20, 280), (20, 60)],
                    fill="#ca7468",
                )
                draw.polygon([(80, 10), (160, 10), (120, 110)], fill=color)
                im.save(self.folder / "object_000.png")
                row = dict(id="vest", neckline="auto", kind="cloth")
                six.stamp(self.root, "2-layers", layers=[row, {"id": "belt"}])
                layers = six.read(self.folder.parent / "step.json")["layers"]
                self.assertEqual(layers[1], {"id": "belt"})
                self.assertEqual(row["neckline"], "auto")
                guide = layers[0]["neckline"]
                self.assertEqual(len(guide["rows"]), 6)
                self.assertAlmostEqual(guide["rows"][0][1], 0.3, delta=0.035)
                self.assertAlmostEqual(guide["rows"][-1][0], 0.37, delta=0.04)
                self.assertAlmostEqual(guide["depth"], 0.61, delta=0.04)

    def test_missing_view(self):
        with self.assertRaises(six.Fault):
            six.stamp(self.root, "2-layers", layers=[dict(id="vest", neckline="auto")])
        self.assertFalse((self.folder.parent / "step.json").exists())
