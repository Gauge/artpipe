"""Texture compaction on GLB documents with optional material and texture arrays."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import glb_maps
from spatial import GLBuffer


class TextureCompaction(unittest.TestCase):
    def test_compact_preserves_geometry_without_material_or_image_arrays(self):
        buffer = GLBuffer()
        geometry = buffer.append(b"mesh")
        doc = {"accessors": [{"bufferView": geometry}]}
        glb_maps.compact(doc, buffer)
        self.assertEqual(doc, {"accessors": [{"bufferView": 0}]})
        self.assertEqual(buffer.data, b"mesh")

    def test_compact_removes_unused_images_from_unassigned_materials(self):
        buffer = GLBuffer()
        unused = buffer.append(b"image")
        geometry = buffer.append(b"mesh")
        doc = {"images": [{"bufferView": unused}], "textures": [{"source": 0}],
               "accessors": [{"bufferView": geometry}]}
        glb_maps.compact(doc, buffer)
        self.assertFalse({"images", "textures"} & doc.keys())
        self.assertEqual(doc["accessors"][0]["bufferView"], 0)
        self.assertEqual(buffer.data, b"mesh")
