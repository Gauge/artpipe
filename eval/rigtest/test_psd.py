"""Small RGB PSD fixture with raw and PackBits channels."""

from pathlib import Path
import struct
import tempfile
import unittest

from psd import load_psd
from rig import Renderer


def pack(fmt, *values):
    return struct.pack(">" + fmt, *values)


def channel(rows, rle):
    if not rle:
        return pack("H", 0) + b"".join(rows)
    encoded = [bytes((len(row) - 1,)) + row for row in rows]
    return pack("H", 1) + b"".join(pack("H", len(row)) for row in encoded) + b"".join(encoded)


def record(name, box, rgba, rle=False, visible=True):
    top, left, bottom, right = box
    dimensions = (right - left, bottom - top)
    blocks = [channel([bytes((value,)) * dimensions[0]] * dimensions[1], rle) for value in rgba]
    channels = b"".join(pack("hI", index, len(block)) for index, block in zip((0, 1, 2, -1), blocks))
    title = bytes((len(name),)) + name
    extra = pack("II", 0, 0) + title + b"\0" * (-len(title) % 4)
    flags = pack("4s4sBBBBI", b"8BIM", b"norm", 255, 0, 0 if visible else 2, 0, len(extra))
    return pack("iiiiH", *box, 4) + channels + flags + extra, b"".join(blocks)


class PsdTests(unittest.TestCase):
    def test_layers_preserve_alpha_offsets_order_and_authored_overlap(self):
        base = record(b"base", (0, 0, 2, 3), (150, 40, 70, 255))
        upper = record(b"top", (0, 1, 1, 3), (20, 180, 70, 255), rle=True)
        hidden = record(b"hidden", (0, 0, 1, 1), (255, 255, 255, 255), rle=True, visible=False)
        layers = (base, upper, hidden)
        layer_data = pack("h", -len(layers)) + b"".join(row[0] for row in layers) + b"".join(row[1] for row in layers)
        layer_block = pack("I", len(layer_data)) + layer_data
        header = pack("4sH6xHIIHH", b"8BPS", 1, 5, 2, 3, 8, 3)
        merged = pack("H", 0) + bytes((150, 20, 20, 150, 150, 150, 40, 180, 180, 40, 40, 40))
        merged += bytes((70,)) * 6 + bytes((255,)) * 6 + bytes(6)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.psd"
            path.write_bytes(header + pack("III", 0, 0, len(layer_block)) + layer_block + merged)
            hints = path.with_suffix(".json")
            hints.write_text('{"artist_key":true,"layers":{"top":{"parent":"base","pivot":[1,0],"motion":"head"}}}')
            path.with_name("NOTICE.md").write_text("Artist attribution.")
            stack = load_psd(path, 0, hints)
        self.assertEqual([layer.name for layer in stack.layers], ["base", "top"])
        self.assertEqual(stack.layers[1].origin, (1, 0))
        self.assertEqual(stack.layers[1].parent, "base")
        self.assertEqual(stack.credit, "Artist attribution.")
        self.assertEqual(stack.layers[0].completion_mask.getpixel((1, 0)), 255)
        self.assertEqual(stack.layers[0].completion_mask.getpixel((1, 1)), 0)
        self.assertEqual(Renderer(stack).render()[0].tobytes(), stack.source.tobytes())
