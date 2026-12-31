"""Keep close hair on the marked donor, including disconnected islands."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.objectfit.skin_shell import fit_close_hair
from capabilities.garmentextract.marks import project
from mannequin import _raster


class CloseHair(unittest.TestCase):
    def test_shell_is_local_and_tapered_with_shared_skin_anchors(self):
        base = trimesh.creation.icosphere(subdivisions=4, radius=.12)
        camera = {"image_size": (256,256), "distance_m": 2., "height_m": 0., "middle_row": 128.,
                  "views": {f"{a:03d}": {"axis_column":128., "focal_pixels":1750.,
                                          "turn":a, "tilt_down_degrees":0.} for a in (0,90,270)}}
        masks = {}
        for a, view in camera["views"].items():
            xy, z = project(base.vertices, camera, view)
            _, faces = _raster(xy, z, base.faces, 256, 256)
            image = Image.new("L", (256,256))
            draw = ImageDraw.Draw(image)
            # Two marked islands on the left front of the donor, visible 90 degrees apart.
            box = (178, 211) if a == "000" else (45, 78)
            if a != "270":
                for row in (92, 145):
                    draw.ellipse((box[0],row,box[1],row+19), fill=255)
            masks[a] = (np.array(image)>0) & (faces >= 0)
        before = base.vertices.copy()
        with tempfile.TemporaryDirectory() as folder:
            sample = Path(folder)/"sample.png"
            values = np.tile(np.arange(30, 150, dtype=np.uint8), (64,1))
            Image.fromarray(values).save(sample)
            hair, anchors, report = fit_close_hair(base, camera, {"masks":masks}, sample)
        self.assertTrue(hair.is_volume)
        self.assertEqual(len(hair.split()), 2)
        n = len(anchors)//2
        np.testing.assert_array_equal(anchors[:n], anchors[n:])
        np.testing.assert_array_equal(base.vertices, before)
        thickness = np.linalg.norm(hair.vertices[:n]-hair.vertices[n:], axis=1)
        self.assertAlmostEqual(thickness.min(), .000025, places=7)
        self.assertGreater(thickness.max(), .0005)
        self.assertEqual(report["thickness_source"], "fine stubble")
        self.assertGreater(anchors[:, 2].min(), 0.)

    def test_missing_profile_fails_before_a_shell_is_invented(self):
        mask = np.ones((32,32), bool)
        with self.assertRaisesRegex(ValueError, "marked profile"):
            fit_close_hair(None, None, {"masks":{"000":mask}}, None)
