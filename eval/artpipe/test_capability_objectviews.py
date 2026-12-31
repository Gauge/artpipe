"""One shared scale for the pictures of an object: crops, pairs, specks, the way back and every refusal."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.objectviews import plan, run


class ObjectViews(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def draw(self, name, *boxes):
        im = Image.new("RGBA", (1200, 1800))      # boxes are thirds: 300 high here means 900 pixels, the size of the frame
        for i, (a, b, c, d) in enumerate(boxes):
            ImageDraw.Draw(im).rectangle((3 * a, 3 * b, 3 * c + 2, 3 * d + 2), fill=(200, 40 * i, 0, 255))
        im.save(self.dir / f"{name}.png")
        return f"{name}.png"

    def make(self, **step):
        return run.run(step, self.dir, lambda p: self.dir / p, None)

    def test_shared_scale_and_the_way_back(self):
        a, b = self.draw("a", (100, 100, 199, 399), (10, 10, 11, 11)), self.draw("b", (50, 110, 249, 399))
        self.make(front=a, back=b)
        info = json.loads((self.dir / "views.json").read_text())
        self.assertEqual(info["scale"], 1)
        self.assertEqual(info["views"]["front"]["source_box"], [300, 300, 600, 1200])      # the speck is gone
        self.assertEqual(info["views"]["front"]["framed_box"], [362, 62, 662, 962])
        self.assertEqual(info["views"]["back"]["framed_box"], [212, 77, 812, 947])
        with Image.open(self.dir / "front.png") as im:
            self.assertEqual((im.size, im.getchannel("A").getbbox()), ((1024, 1024), (362, 62, 662, 962)))

    def test_a_pair_gives_the_figures_own_left(self):
        a, b = self.draw("a", (50, 100, 99, 299), (200, 100, 259, 299)), self.draw("b", (50, 100, 109, 299), (210, 100, 259, 299))
        self.make(front=a, back=b, left=self.draw("c", (90, 100, 159, 299)), right=self.draw("d", (90, 100, 159, 299)), pair=True)
        info = json.loads((self.dir / "views.json").read_text())
        self.assertEqual([info["views"][v]["source_box"][::2] for v in ("front", "back")], [[600, 780], [150, 330]])
        self.assertEqual(info["mirror_side"], "left")
        self.assertEqual(np.asarray(Image.open(self.dir / "front.png"))[512, 512, 1], 40)      # the second island

    def test_refusals_say_what_is_wrong(self):
        whole = self.draw("a", (100, 100, 199, 299))
        for words, step in (("differ by 10 percent", dict(back=self.draw("b", (100, 100, 199, 319)))), ("cut off", dict(back=self.draw("c", (0, 100, 99, 299)))),
                            ("shows 1 separate", dict(back=whole, pair=True)), ("is empty", dict(back=self.draw("d")))):
            with self.assertRaisesRegex(ValueError, words):
                self.make(front=whole, **step)
        small = Image.new("RGBA", (400, 600))
        ImageDraw.Draw(small).rectangle((100, 100, 199, 399), fill=(9, 9, 9, 255))
        small.save(self.dir / "small.png")
        with self.assertRaisesRegex(ValueError, "only 300 pixels large.*enlarged 3.0 times.*Draw this object larger: at least 600"):
            self.make(front="small.png", back="small.png")
        with self.assertRaisesRegex(ValueError, "Give back"):
            plan.validate({"front": "a.png", "right": "b.png"})

    def test_straight_views_mirror_each_other(self):
        """An L turned by 180 degrees is its mirror; the same L drawn again unturned is another position."""
        foot, turned = self.draw("a", (100, 100, 159, 399), (100, 340, 299, 399)), self.draw("b", (240, 100, 299, 399), (100, 340, 299, 399))
        self.make(front=foot, back=turned, straight=True)
        self.assertEqual(json.loads((self.dir / "views.json").read_text())["mirror_match"], {"front/back": 1})
        with self.assertRaisesRegex(ValueError, "do not show one position.*front/back 0"):
            self.make(front=foot, back=foot, straight=True)
        self.make(front=foot, back=foot)      # things that are not on a limb are not held to it

    def test_lifted_shadows_leave_the_plain_crops_alone(self):
        im = Image.new("RGBA", (1200, 1800))
        ImageDraw.Draw(im).rectangle((300, 300, 599, 1199), fill=(40, 20, 10, 255))
        im.save(self.dir / "dark.png")
        self.make(front="dark.png", back="dark.png", lift=True)
        plain, light = [np.asarray(Image.open(self.dir / f"{n}front.png")).astype(int) for n in ("", "light_")]
        self.assertEqual(plain[512, 512].tolist(), [40, 20, 10, 255])
        self.assertGreater(light[512, 512, 1], 50)
        self.assertEqual(light[512, 512, 0] - light[512, 512, 1], 20)      # same colour difference
        self.assertTrue((plain[..., 3] == light[..., 3]).all())
        self.assertIn("light_back.png", plan.outputs({"front": "a", "back": "b", "lift": True}))
        self.assertNotIn("light_back.png", plan.outputs({"front": "a", "back": "b"}))


if __name__ == "__main__":
    unittest.main()
