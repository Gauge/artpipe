import unittest

from PIL import Image

from eval.artpipe.acceptance.check_layers import measure


class LayerAlignmentTests(unittest.TestCase):
    def test_alignment_and_disocclusion(self):
        background = Image.new("RGBA", (32, 24), (40, 50, 60, 255))
        foreground = Image.new("RGBA", background.size)
        foreground.paste((0, 255, 0, 255), (8, 6, 16, 18))
        source = Image.alpha_composite(background, foreground)
        report = measure(source, [background, foreground], 3)
        self.assertEqual(report["alignment_mismatched_pixels"], 0)
        self.assertEqual(report["revealed_pixels"], 36)
        self.assertEqual(report["unfilled_revealed_pixels"], 0)
        background.paste((0, 0, 0, 0), (8, 6, 16, 18))
        self.assertEqual(measure(source, [background, foreground], -3)["unfilled_revealed_pixels"], 36)
        shifted = Image.new("RGBA", background.size)
        shifted.paste(foreground, (3, 0))
        self.assertGreater(measure(source, [background, shifted], 3)["alignment_mismatched_pixels"], 0)
