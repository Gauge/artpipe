"""The retexture entry point must account for placements of a shared mesh."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

from capabilities.retexture import run
from spatial import GLBuffer


class RetextureInstances(unittest.TestCase):
    def test_retexture_says_that_a_shared_mesh_has_several_placements(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "panel.glb"
            buffer = GLBuffer()
            points = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype="<f4")
            uv = np.array([[.1, .1], [.9, .1], [.5, .9]], dtype="<f4")
            doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}, {"nodes": [1]}],
                   "nodes": [{"name": "near", "mesh": 0}, {"name": "far", "mesh": 0, "translation": [4, 0, 0]}],
                   "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}}]}],
                   "accessors": [{"bufferView": buffer.append(points.tobytes()), "componentType": 5126,
                                  "count": 3, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
                                 {"bufferView": buffer.append(uv.tobytes()), "componentType": 5126,
                                  "count": 3, "type": "VEC2"}]}
            step = {"input": str(source), "size": 128}
            (folder / "single").mkdir()
            (folder / "shared").mkdir()
            buffer.write(source, doc)
            self.assertTrue(run.run(step, folder / "single", Path, None).is_file())
            self.assertFalse(run.warnings(step, folder / "single"))
            for order in ([0, 1], [1, 0]):
                with self.subTest(order=order):
                    doc["scenes"] = [{"nodes": order}]
                    buffer.write(source, doc)
                    self.assertTrue(run.run(step, folder / "shared", Path, None).is_file())
                    note, = run.warnings(step, folder / "shared")
                    self.assertRegex(note, "placed 2 times.*same paint")
