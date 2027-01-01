"""Original procedural marker for the local viewer, with no external assets."""

from array import array
from functools import lru_cache
import json
import math
import struct
import sys
import zlib


MARKER = [("Base", [0, -0.3, 0], [2, 0.25, 1.4], [0.08, 0.2, 0.23, 1]),
          ("Upright", [-0.32, 0.13, 0], [0.55, 0.65, 0.55], [0.24, 0.65, 0.62, 1]),
          ("Cap", [-0.11, 0.51, 0.06], [1, 0.18, 0.77], [0.9, 0.39, 0.12, 1])]
ASSEMBLY = [*MARKER[:2],
            ("Left block", [-0.70, -0.04, 0.36], [0.25, 0.27, 0.28], [0.8, 0.46, 0.16, 1]),
            ("Right block", [0.63, -0.04, 0.36], [0.26, 0.27, 0.28], [0.8, 0.46, 0.16, 1]),
            ("Rear brace", [0.34, -0.02, -0.47], [0.68, 0.31, 0.18], [0.32, 0.48, 0.52, 1]),
            ("Front plate", [0.18, -0.11, 0.66], [0.55, 0.21, 0.12], [0.67, 0.73, 0.75, 1]),
            MARKER[-1]]
BLOCK = [("Block", [0, 0, 0], [1.4, 0.8, 1], [0.28, 0.48, 0.5, 1])]
METAL = [("Foot", [0, -0.27, 0], [1.8, 0.2, 1.5], [0.32, 0.33, 0.35, 1]),
         ("Copper block", [0.14, 0.17, 0.12], [1.2, 0.75, 1], [0.92, 0.56, 0.36, 1])]


def glb(doc, data):
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    data += b"\0" * (-len(data) % 4)
    chunks = struct.pack("<I4s", len(encoded), b"JSON") + encoded
    chunks += struct.pack("<I4s", len(data), b"BIN\x00") + data
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def marker(parts=MARKER, *, metallic=0.1, animated=False):
    vertices = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
                (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]
    triangles = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 4, 7), (0, 7, 3),
                 (1, 2, 6), (1, 6, 5), (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2)]
    points = b"".join(struct.pack("<3f", *vertex) for vertex in vertices)
    indices = b"".join(struct.pack("<3H", *face) for face in triangles)
    doc = {
        "asset": {"version": "2.0", "generator": "Artpipe original synthetic sample"},
        "scene": 0, "scenes": [{"nodes": list(range(len(parts)))}],
        "nodes": [{"name": name, "mesh": i, "translation": position, "scale": scale}
                  for i, (name, position, scale, _) in enumerate(parts)],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": i}]}
                   for i in range(len(parts))],
        "materials": [{"name": name, "pbrMetallicRoughness": {
            "baseColorFactor": color, "metallicFactor": metallic, "roughnessFactor": 0.26 if metallic > 0.5 else 0.62}}
            for name, _, _, color in parts],
        "buffers": [{"byteLength": len(points) + len(indices)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(points), "target": 34962},
                        {"buffer": 0, "byteOffset": len(points), "byteLength": len(indices), "target": 34963}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(vertices), "type": "VEC3",
                       "min": [-0.5] * 3, "max": [0.5] * 3},
                      {"bufferView": 1, "componentType": 5123, "count": len(triangles) * 3, "type": "SCALAR"}],
    }
    data = points + indices
    if animated:
        target = len(parts) - 1
        x, y, z = parts[target][1]
        motion = struct.pack("<12f", 0, 1, 2, x, y, z, x, y + 0.25, z, x, y, z)
        doc["bufferViews"].extend([{"buffer": 0, "byteOffset": len(data), "byteLength": 12},
                                   {"buffer": 0, "byteOffset": len(data) + 12, "byteLength": 36}])
        doc["accessors"].extend([{"bufferView": 2, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0], "max": [2]},
                                 {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3"}])
        doc["animations"] = [{"name": "Lift cap", "samplers": [{"input": 2, "output": 3}],
                              "channels": [{"sampler": 0, "target": {"node": target, "path": "translation"}}]}]
        data += motion
        doc["buffers"][0]["byteLength"] = len(data)
    return glb(doc, data)


def png(width, height, rows):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    compressor = zlib.compressobj()
    compressed = b"".join(compressor.compress(b"\0" + row) for row in rows) + compressor.flush()
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", compressed) + chunk(b"IEND", b""))


def drawing():
    width, height = 320, 240
    rows = [bytearray(bytes((231, 236, 236)) * width) for _ in range(height)]
    for _, (x, y, _), (w, h, _), color in sorted(ASSEMBLY, key=lambda part: part[1][2]):
        left, right = (round(width / 2 + (x + f * w / 2) * 100) for f in (-1, 1))
        top, bottom = (round(height / 2 - (y + f * h / 2) * 100) for f in (1, -1))
        rgb = bytes(round(255 * channel ** 0.45) for channel in color[:3])
        for row in rows[top:bottom]:
            row[left * 3:right * 3] = rgb * (right - left)
    return png(width, height, rows)


def measuring_surface():
    """A wave surface with 1,002,528 triangles and an original 4096² checker."""
    cells = 708
    span = cells + 1
    positions, normals, uv, faces = array("f"), array("f"), array("f"), array("I")
    wave = [(math.sin(i / cells * math.tau * 4), math.cos(i / cells * math.tau * 4)) for i in range(span)]
    for j, (wave_z, slope_z) in enumerate(wave):
        v = j / cells
        for i, (wave_x, slope_x) in enumerate(wave):
            u = i / cells
            positions.extend((u * 2 - 1, wave_x * wave_z * 0.09, v * 2 - 1))
            dx, dz = -slope_x * wave_z * math.tau * 0.18, -wave_x * slope_z * math.tau * 0.18
            size = math.sqrt(1 + dx * dx + dz * dz)
            normals.extend((dx / size, 1 / size, dz / size))
            uv.extend((u, v))
            if i < cells and j < cells:
                a = i + j * span
                faces.extend((a, a + span, a + 1, a + 1, a + span, a + span + 1))
    if sys.byteorder != "little":
        for values in (positions, normals, uv, faces):
            values.byteswap()
    first, second = bytes((66, 99, 106)) * 64, bytes((154, 192, 189)) * 64
    checker = [(first + second) * 32, (second + first) * 32]
    texture = png(4096, 4096, (checker[(i // 64) % 2] for i in range(4096)))
    views = []
    offset = 0
    chunks = [values.tobytes() for values in (positions, normals, uv, faces)] + [texture]
    for chunk in chunks:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(chunk)})
        offset += len(chunk)
    doc = {
        "asset": {"version": "2.0", "generator": "Artpipe original synthetic sample"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "Wave surface", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                     "indices": 3, "material": 0}]}],
        "buffers": [{"byteLength": offset}], "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": span * span, "type": "VEC3",
             "min": [-1, -0.09, -1], "max": [1, 0.09, 1]},
            {"bufferView": 1, "componentType": 5126, "count": span * span, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": span * span, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(faces), "type": "SCALAR"},
        ],
        "materials": [{"doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                                  "metallicFactor": 0, "roughnessFactor": 0.85}}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}], "textures": [{"source": 0}],
    }
    return glb(doc, b"".join(chunks))


@lru_cache(maxsize=2)
def content(sample):
    if sample == "block":
        return marker(BLOCK)
    if sample == "metal":
        return marker(METAL, metallic=0.98)
    if sample == "assembly":
        return marker(ASSEMBLY, animated=True)
    if sample == "wave":
        return measuring_surface()
    if sample == "drawing":
        return drawing()
    if sample != "marker":
        raise ValueError("Unknown synthetic viewer sample.")
    return marker()


def selection(sample):
    example = {"name": "Stepped marker.glb", "format": "glb"}
    if sample == "marker":
        return [("marker", example)], []
    models = [("assembly", example), ("block", {**example, "name": "Single block.glb"}),
              ("metal", {**example, "name": "Copper block.glb"}), ("wave", {**example, "name": "Wave surface 4K.glb"})]
    camera = {"size": [320, 240], "pixel": [160, 120], "scale": 100, "at": [0, 0, 0],
              "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1]}
    return models, [("drawing", {"name": "Stepped marker front.png", "format": "png", "camera": camera})]
