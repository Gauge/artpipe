"""Fast invariant and round-trip tests for web-friendly delivery formats.

Covers TexturePacker JSON (hash & array, trimmed, rotated, multi-page, animations),
KTX2 (Basis Universal ETC1S & UASTC), gltfpack (quantization & meshopt + glbcheck),
and WebP (lossless/lossy) & AVIF over varied tiny generated inputs.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import acceptance  # noqa: E402
import animexport  # noqa: E402
import atlaspack  # noqa: E402
from capabilities.webimage import plan as webimage_plan
import contract  # noqa: E402
import dirsprite  # noqa: E402
import flipbook  # noqa: E402
import glbcheck  # noqa: E402
import held  # noqa: E402
import main  # noqa: E402
import normalmap  # noqa: E402
import paths  # noqa: E402
import registry  # noqa: E402
import sprites  # noqa: E402
import webformats  # noqa: E402


# ---------------------------------------------------------------------------
# Varied tiny synthetic asset generators (styles, sizes, alpha modes, meshes)
# ---------------------------------------------------------------------------


def make_image(style: str, width: int, height: int, alpha_mode: str = "straight") -> Image.Image:
    """Generate deterministic test images across styles, sizes, and alpha modes."""
    yy, xx = np.mgrid[0:height, 0:width]
    if style == "gradient":
        r = np.rint(xx * 255.0 / max(width - 1, 1))
        g = np.rint(yy * 255.0 / max(height - 1, 1))
        b = np.rint(((xx + yy) % max(width, 2)) * 255.0 / max(width - 1, 1))
    elif style == "pixelart":
        tile = ((xx // 4) + (yy // 4)) % 4
        palette = np.array([[28, 32, 54], [218, 65, 92], [244, 198, 92], [96, 186, 178]])
        rgb = palette[tile]
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    elif style == "noise_detail":
        rng = np.random.default_rng(17 + width * 31 + height)
        r = rng.integers(20, 240, size=(height, width))
        g = rng.integers(20, 240, size=(height, width))
        b = rng.integers(20, 240, size=(height, width))
    elif style == "normal_map":
        nx = np.sin(xx * 2.0 * math.pi / max(width, 1)) * 0.45
        ny = np.cos(yy * 2.0 * math.pi / max(height, 1)) * 0.45
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        r = np.rint((nx * 0.5 + 0.5) * 255.0)
        g = np.rint((ny * 0.5 + 0.5) * 255.0)
        b = np.rint((nz * 0.5 + 0.5) * 255.0)
    else:  # "ui_badge"
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        dist = np.hypot((xx - cx) / max(width / 2.0, 1.0), (yy - cy) / max(height / 2.0, 1.0))
        r = np.where(dist < 0.7, 235, 45)
        g = np.where(dist < 0.5, 190, 85)
        b = np.where(dist < 0.3, 250, 140)

    rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    if alpha_mode == "opaque":
        return Image.fromarray(rgb, "RGB")

    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    dist = np.hypot((xx - cx) / max(width / 2.0, 1.0), (yy - cy) / max(height / 2.0, 1.0))
    if alpha_mode == "binary":
        alpha = np.where(dist <= 0.78, 255, 0).astype(np.uint8)
    elif alpha_mode == "straight":
        alpha = np.rint(np.clip(1.25 - dist, 0.0, 1.0) * 255.0).astype(np.uint8)
        alpha[0:2, :] = 0
    elif alpha_mode == "premultiplied":
        alpha = np.rint(np.clip(1.2 - dist, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = np.rint(rgb.astype(np.float32) * (alpha[..., None] / 255.0)).astype(np.uint8)
    else:
        raise ValueError(alpha_mode)
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    return Image.fromarray(rgba, "RGBA")


def make_mesh_glb(kind: str, path: Path) -> Path:
    """Generate valid closed glTF 2.0 GLB meshes of different sizes with normals and UVs."""
    if kind == "cube":
        # 24 verts (hard-edged), 12 tris
        faces = [
            ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
            ((0, 0, -1), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
            ((1, 0, 0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
            ((-1, 0, 0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
            ((0, 1, 0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
            ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
        ]
        pos, nrm, uv, idx = [], [], [], []
        for n, quad in faces:
            base = len(pos)
            pos.extend(quad)
            nrm.extend([n] * 4)
            uv.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    else:
        rings, segs = (6, 12) if kind == "sphere_small" else (18, 32)
        scale = 0.75 if kind == "sphere_small" else 2.5
        pos, nrm, uv, idx = [], [], [], []
        for r in range(rings + 1):
            v = r / rings
            phi = v * math.pi
            for s in range(segs + 1):
                u = s / segs
                theta = u * math.tau
                nx = math.sin(phi) * math.cos(theta)
                ny = math.cos(phi)
                nz = math.sin(phi) * math.sin(theta)
                pos.append((nx * scale, ny * scale, nz * scale))
                nrm.append((nx, ny, nz))
                uv.append((u, v))
        stride = segs + 1
        for r in range(rings):
            for s in range(segs):
                a = r * stride + s
                b = a + 1
                c = a + stride
                d = c + 1
                if r != 0:
                    idx.extend([a, b, c])
                if r != rings - 1:
                    idx.extend([b, d, c])

    pos_arr = np.asarray(pos, dtype=np.float32)
    nrm_arr = np.asarray(nrm, dtype=np.float32)
    uv_arr = np.asarray(uv, dtype=np.float32)
    idx_arr = np.asarray(idx, dtype=np.uint16 if len(pos) < 65535 else np.uint32)
    idx_ctype = 5123 if idx_arr.dtype == np.uint16 else 5125

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    parts = [pos_arr.tobytes(), nrm_arr.tobytes(), uv_arr.tobytes(), idx_arr.tobytes()]
    offsets = []
    buf = bytearray()
    for part in parts:
        offsets.append((len(buf), len(part)))
        buf.extend(pad4(part))

    doc = {
        "asset": {"version": "2.0", "generator": "artpipe-test"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": kind}],
        "meshes": [
            {
                "name": kind,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0][0], "byteLength": offsets[0][1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1][0], "byteLength": offsets[1][1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2][0], "byteLength": offsets[2][1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3][0], "byteLength": offsets[3][1], "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(pos),
                "type": "VEC3",
                "min": pos_arr.min(axis=0).tolist(),
                "max": pos_arr.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": idx_ctype, "count": len(idx), "type": "SCALAR"},
        ],
    }
    jb = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    bin_bytes = bytes(buf)
    total = 12 + 8 + len(jb) + 8 + len(bin_bytes)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(jb), b"JSON")
        + jb
        + struct.pack("<I4s", len(bin_bytes), b"BIN\x00")
        + bin_bytes
    )
    path.write_bytes(glb)
    return path


class WebFormatsTests(unittest.TestCase):
    def test_gray16_midtones_in_webp_derivative_and_animation(self):
        from capabilities.webimage import variants

        inputs = self.tmp / "gris été"
        inputs.mkdir()
        src = inputs / "1.png"
        levels = np.array([[0, 32768, 65535]], dtype=np.uint16)
        Image.fromarray(levels).save(src)
        Image.fromarray(levels[:, ::-1]).save(inputs / "2.png")
        webformats.encode_web_image(src, self.tmp / "still.webp")
        variants.derivatives({"derivatives": [{"name": "small", "size": [3, 1]}]}, src, self.tmp)
        result = variants.animation({"animation": {"format": "apng", "durations_ms": [80],
                                                    "alpha": "straight", "color": "srgb"}}, inputs, self.tmp)
        for name in ("still.webp", "derivatives/small.png", result["files"]["apng"]):
            with self.subTest(name=name), Image.open(self.tmp / name) as image:
                self.assertEqual(image.convert("L").tobytes(), bytes([0, 128, 255]))

    def test_json_writer_preserves_unicode_and_rejects_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "asset.json"
            self.assertEqual(webformats.write_json(path, {"label": "Étoile", "duration": .5}), path)
            previous = path.read_text(encoding="utf-8")
            self.assertIn("Étoile", previous)
            with self.assertRaises(ValueError):
                webformats.write_json(path, {"duration": float("nan")})
            self.assertEqual(path.read_text(encoding="utf-8"), previous)

    def test_25d_atlas_preserves_untrimmed_origin_and_validates_boundaries(self):
        doc = {
            "schema": "artpipe.25d.v1",
            "pages": [{"image": "sheet.png", "size": [4, 5]}],
            "frames": [{"page": 0, "rect": [0, 0, 1, 2], "source_size": [1, 2], "offset": [0, 0]}],
        }
        page, = webformats.to_texturepacker_pages(doc, scale="0.5")
        self.assertEqual(page["meta"], {
            "app": "artpipe", "version": "1.0", "image": "sheet.png", "format": "RGBA8888",
            "size": {"w": 4, "h": 5}, "scale": "0.5",
        })
        frame = page["frames"]["frame_0000.png"]
        self.assertEqual(frame, {
            "frame": {"x": 0, "y": 0, "w": 1, "h": 2},
            "rotated": False, "trimmed": False, "spriteSourceSize": {"x": 0, "y": 0, "w": 1, "h": 2},
            "sourceSize": {"w": 1, "h": 2}, "pivot": {"x": .5, "y": .5},
        })
        for overrides, error in (({"frames": []}, "requires non-empty frames"), ({"pages": []}, "requires non-empty pages")):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, error):
                webformats.to_texturepacker_pages({**doc, **overrides})
        for value, error in (
            (None, "must be an object"),
            ({**frame, "rotated": 0}, "rotated/trimmed must be booleans"),
            ({**frame, "spriteSourceSize": []}, "geometry fields must be objects"),
            ({**frame, "pivot": {"x": -.1, "y": .5}}, r"pivot\.x must be >= 0\.0"),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, error):
                webformats.validate_texturepacker({**page, "frames": {"fixture": value}})
        with self.assertRaisesRegex(ValueError, "animations must be an object"):
            webformats.validate_texturepacker({**page, "animations": []})

    def test_ktx_header_validates_dimensions_and_chunk_ranges(self):
        header = [43, 1, 8, 4, 0, 2, 6, 2, 2, 128, 28, 0, 0, 0, 0]
        dfd = bytearray(28)
        struct.pack_into("<I", dfd, 0, len(dfd))
        dfd[12] = 166
        levels = struct.pack("<6Q", 156, 8, 32, 164, 4, 16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "atlas.ktx2"

            def write(fields, magic=webformats.KTX2_MAGIC):
                path.write_bytes(magic + struct.pack("<13I2Q", *fields) + levels + dfd + bytes(12))

            write(header)
            self.assertEqual(webformats.inspect_ktx2_header(path), {
                "vk_format": 43, "type_size": 1, "width": 8, "height": 4, "depth": 0, "layers": 2,
                "faces": 6, "levels": 2, "supercompression": "zstd", "color_model": 166, "file_bytes": 168,
                "level_index": [
                    {"level": 0, "offset": 156, "bytes": 8, "uncompressed_bytes": 32},
                    {"level": 1, "offset": 164, "bytes": 4, "uncompressed_bytes": 16},
                ],
            })
            for index, value, error in (
                (2, 0, "invalid dimensions"), (3, 0, "invalid dimensions"), (6, 7, "invalid faceCount"),
                (10, 27, "missing Data Format Descriptor"), (10, 29, "totalSize"),
                (13, 166, "SGD range"),
            ):
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, error):
                    fields = header.copy()
                    fields[index] = value
                    if index == 13:
                        fields[14] = 4
                    write(fields)
                    webformats.inspect_ktx2_header(path)
            write(header, magic=b"wrong-magic!")
            with self.assertRaisesRegex(ValueError, "identifier magic"):
                webformats.inspect_ktx2_header(path)

    def test_ktx_encoder_builds_feature_flags_and_premultiplies_staged_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, dest = root / "atlas.png", root / "atlas.ktx2"
            Image.new("RGBA", (7, 5), (200, 100, 50, 128)).save(src)
            commands = []

            def invoke(command, **kwargs):
                commands.append(command)
                if command[1] == "create":
                    with Image.open(command[-2]) as prepared:
                        self.assertEqual((prepared.mode, prepared.size, prepared.getpixel((0, 0))),
                                         ("RGBA", (7, 5), (100, 50, 25, 128)))
                    Path(command[-1]).write_bytes(b"x" * 31)
                return mock.Mock(returncode=0)

            with (mock.patch.object(webformats, "_ktx_binary", return_value="ktx-fixture"),
                  mock.patch.object(webformats.subprocess, "run", side_effect=invoke),
                  mock.patch.object(webformats, "inspect_ktx2_header", return_value={"width": 7}),
                  mock.patch.object(webformats, "compare_levels", return_value={"levels": 3}) as verify):
                summary = webformats.encode_ktx2(
                    src, dest, codec="uastc", color_space="srgb", mipmaps=True, premultiply_alpha=True,
                    uastc_quality=3, uastc_rdo=True, uastc_rdo_l=.8, zstd=5, verify_mips=True,
                )
                with self.assertRaisesRegex(ValueError, "normal_mode requires color_space='linear'"):
                    webformats.encode_ktx2(src, dest, normal_mode=True)
            prefix = ["ktx-fixture", "create", "--testrun", "--format", "R8G8B8A8_SRGB",
                      "--assign-tf", "srgb", "--assign-primaries", "srgb", "--generate-mipmap"]
            self.assertEqual(commands[0][:-2], prefix + [
                "--encode", "uastc", "--uastc-quality", "3", "--uastc-rdo",
                "--uastc-rdo-l", "0.8", "--uastc-rdo-m", "--zstd", "5",
            ])
            self.assertEqual(commands[1][:-2], prefix)
            self.assertEqual(commands[2][:4], ["ktx-fixture", "transcode", "--target", "rgba8"])
            self.assertEqual(commands[3], ["ktx-fixture", "validate", str(dest)])
            verify.assert_called_once_with(dest, Path(commands[1][-1]), Path(commands[2][-1]), False)
            self.assertEqual(summary["source_size"], [7, 5])
            self.assertEqual(summary["output_bytes"], 31)
            self.assertEqual(summary["size_ratio"], round(31 / src.stat().st_size, 4))
            self.assertEqual(summary["decoded_levels"], {"levels": 3})
            self.assertTrue(summary["validated"])

    def test_glbpack_emits_quantization_options_and_preserves_validation_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "figure.vrm"
            src.write_bytes(b"x" * 100)
            dest = root / "compressed.glb"
            calls = []

            def pack(command, **kwargs):
                calls.append(command)
                alias = Path(command[2])
                self.assertTrue(alias.is_symlink())
                self.assertEqual(alias.resolve(), src.resolve())
                self.assertEqual(alias.suffix, ".glb")
                dest.write_bytes(b"x" * 21)
                return mock.Mock(returncode=0)

            report = {"extensions": {"used": ["fixture"], "required": []},
                      "geometry": {"triangles": 2}, "bounds": {"width": 5}}
            with (mock.patch.object(webformats, "_gltfpack_binary", return_value="pack-fixture"),
                  mock.patch.object(webformats.subprocess, "run", side_effect=pack),
                  mock.patch.object(webformats, "restore_extensions", return_value=["fixture"]),
                  mock.patch.object(glbcheck, "_inspect", return_value=(report, [])) as inspect):
                summary, returned = webformats.encode_glbpack(
                    src, dest, level="normal", pos_bits=15, tex_bits=12, nrm_bits=9, col_bits=8,
                    simplify_ratio=.5, keep_nodes=True, keep_materials=True, keep_extras=True, max_triangles=8,
                )
                with self.assertRaisesRegex(ValueError, "requires quantization"):
                    webformats.encode_glbpack(src, dest, quantize=False)
            self.assertEqual(calls[0][3:], ["-o", str(dest), "-c", "-vp", "15", "-vt", "12", "-vn", "9", "-vc", "8",
                                           "-si", "0.5", "-se", "0.01", "-kn", "-km", "-ke"])
            inspect.assert_called_once_with(dest, max_triangles=8, allow_open=False)
            self.assertEqual(returned, report)
            self.assertEqual((summary["compression"], summary["level"], summary["size_ratio"]), ("meshopt", "normal", .21))
            self.assertEqual(summary["extensions_used"], ["fixture"])

    def test_glbpack_stages_vrm_without_symlink_permission(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "figure.vrm"
            src.write_bytes(b"source GLB fixture")
            dest = root / "packed.glb"

            def pack(command, **_):
                alias = Path(command[2])
                self.assertEqual(alias.suffix, ".glb")
                self.assertEqual(alias.read_bytes(), src.read_bytes())
                dest.write_bytes(alias.read_bytes())
                return mock.Mock(returncode=0)

            report = {"extensions": {"used": [], "required": []}, "geometry": {"triangles": 1}, "bounds": {}}
            with (mock.patch.object(Path, "symlink_to", side_effect=PermissionError("symlinks disabled")),
                  mock.patch.object(webformats, "_gltfpack_binary", return_value="pack-fixture"),
                  mock.patch.object(webformats.subprocess, "run", side_effect=pack),
                  mock.patch.object(webformats, "restore_extensions", return_value=[]),
                  mock.patch.object(glbcheck, "_inspect", return_value=(report, []))):
                webformats.encode_glbpack(src, dest)
                with mock.patch.object(Path, "hardlink_to", side_effect=OSError("different volume")):
                    webformats.encode_glbpack(src, dest)
            self.assertEqual(dest.read_bytes(), src.read_bytes())

    def test_glbpack_takes_a_model_that_was_open_before_and_refuses_new_tears(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dest = Path(folder) / "in.glb", Path(folder) / "out.glb"
            src.write_bytes(b"x" * 100)

            def pack(command, **_):
                dest.write_bytes(b"x" * 50)
                return mock.Mock(returncode=0)

            for before, after, taken in ((84, 84, True), (0, 84, False), (20, 84, False)):
                def inspect(path, max_triangles=None, *, allow_open=False, check_quality=True):
                    report = {"extensions": {"used": [], "required": []}, "bounds": {}, "codes": [] if allow_open else ["MESH_TORN"],
                              "geometry": {"triangles": 900, "topology": {"open_edges": before if path == src else after}}}
                    return report, ["MESH_TORN: open"] if check_quality and not allow_open else []
                with (self.subTest(before=before), mock.patch.object(webformats, "_gltfpack_binary", return_value="pack-fixture"),
                      mock.patch.object(webformats.subprocess, "run", side_effect=pack),
                      mock.patch.object(webformats, "restore_extensions", return_value=[]), mock.patch.object(glbcheck, "_inspect", inspect)):
                    if taken:
                        self.assertTrue(webformats.encode_glbpack(src, dest)[0]["flaws_from_source"])
                    else:
                        with self.assertRaisesRegex(ValueError, "MESH_TORN"):
                            webformats.encode_glbpack(src, dest)

    def test_glbpack_plan_documents_vrm_bones_and_default_quantization(self):
        from capabilities.glbpack import plan

        self.assertEqual(plan.NESTED["vrm"]["bones?"], {"*": "str"})
        plan.validate({"compression": "meshopt"})
        with self.assertRaisesRegex(ValueError, "^meshopt compression requires quantize=true$"):
            plan.validate({"compression": "meshopt", "quantize": False})

    def test_webimage_plans_exact_output_names_and_types(self):
        published = {"type": "image", "deliver": True}
        for step, paths in (
            ({}, ["image.webp"]),
            ({"formats": ["avif", "webp"]}, ["image.avif", "image.webp"]),
            ({"derivatives": [{"name": "thumb", "size": [1, 2], "rect": [0, 0, 1, 2]},
                              {"name": "tile", "size": [2, 2], "format": "webp", "fit": "pad"}]},
             ["derivatives/thumb.png", "derivatives/tile.webp"]),
        ):
            with self.subTest(step=step):
                webimage_plan.validate(step)
                self.assertEqual(webimage_plan.outputs(step), dict.fromkeys(paths, published))
        for fmt, suffix in (("apng", "png"), ("webp", "webp"), ("gif", "gif")):
            with self.subTest(fmt=fmt):
                animation = {"format": fmt, "durations_ms": [10], "alpha": "opaque",
                             "matte": "#abcdef", "color": "srgb"}
                webimage_plan.validate({"animation": animation})
                self.assertEqual(webimage_plan.outputs({"animation": animation}), {f"animation.{suffix}": published})
        self.assertEqual(webimage_plan.NESTED["animation"]["loop?"], "int")
        self.assertEqual(webimage_plan.NESTED["animation"]["matte?"], "str")

    def test_webimage_preflight_rejects_ambiguous_derivatives(self):
        row = {"name": "preview", "size": [2, 3]}
        animation = {"format": "apng", "durations_ms": [1, 65535], "alpha": "straight", "color": "srgb", "loop": 65535}
        webimage_plan.validate({"animation": animation})
        format_error = "Choose the format inside each derivative or animation"
        fit_error = "Use png, jpeg or webp and crop or pad"
        for step, expected in (
            ({"derivatives": [row], "formats": ["avif"]}, format_error),
            ({"animation": animation, "formats": ["avif"]}, format_error),
            ({"derivatives": [], "animation": animation}, "Supply derivatives or animation"),
            ({"derivatives": [row], "animation": animation}, "Supply derivatives or animation"),
            ({"derivatives": [row, {**row, "name": "PREVIEW"}]}, "Use unique derivative names with letters, digits, - or _"),
            ({"derivatives": [{**row, "format": "avif"}]}, fit_error),
            ({"derivatives": [{**row, "fit": "stretch"}]}, fit_error),
            ({"derivatives": [{**row, "format": "jpeg"}]}, "Supply matte #rrggbb"),
            ({"derivatives": [{**row, "matte": "white"}]}, "Supply matte #rrggbb"),
            ({"derivatives": [{**row, "size": [0, 2]}]}, "size and max_bytes must be positive"),
            ({"derivatives": [{**row, "max_bytes": 0}]}, "size and max_bytes must be positive"),
            ({"derivatives": [{**row, "rect": [-1, 0, 2, 3]}]}, "Invalid source box"),
            ({"derivatives": [{**row, "protect": [[0, 0, 0, 2]]}]}, "Invalid source box"),
            ({"formats": ("webp",)}, "formats must be a non-empty list of unique 'webp' or 'avif' entries"),
            ({"formats": []}, "formats must be a non-empty list of unique 'webp' or 'avif' entries"),
        ):
            with self.subTest(step=step):
                with self.assertRaises(ValueError) as error:
                    webimage_plan.validate(step)
                self.assertEqual(str(error.exception), expected)

    def test_webimage_preflight_checks_alpha_and_animation_timing(self):
        animation = {"format": "apng", "durations_ms": [1], "alpha": "straight", "color": "srgb", "loop": 0}
        webimage_plan.validate({"animation": animation})
        timing = "Invalid loop or frame durations"
        alpha = "Use straight alpha or opaque with matte"
        for change, expected in (
            ({"format": "avif"}, "Use apng, webp or gif with srgb"),
            ({"color": "linear"}, "Use apng, webp or gif with srgb"),
            ({"alpha": "premultiplied"}, alpha),
            ({"matte": "#000000"}, alpha),
            ({"alpha": "opaque"}, "Supply matte #rrggbb"),
            ({"alpha": "opaque", "matte": "black"}, "Supply matte #rrggbb"),
            ({"loop": 65536}, timing),
            ({"durations_ms": []}, timing),
            ({"durations_ms": [65536]}, timing),
            ({"format": "gif", "durations_ms": [1]}, timing),
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError) as error:
                    webimage_plan.validate({"animation": {**animation, **change}})
                self.assertEqual(str(error.exception), expected)

    def test_bundle_preview_for_optional_companions(self):
        for kind, opts, expected in (
            ("mesh", {"batch_size": 3, "glbpack": "meshopt"},
             {"pass-01.packed.glb", "batch/0002/pass-01.packed.glb", "batch/0003/pass-01.packed.glb"}),
            ("normalmap", {"ktx2": "uastc", "image_formats": ["webp"]}, {"normal.ktx2", "normal.webp"}),
            ("atlas", {"texturepacker": "both"}, {"atlas.tp.json", "atlas.tp-array.json"}),
            ("atlaspack", {"ktx2": "etc1s"}, {"atlas*.ktx2"}),
        ):
            step = {"id": "asset", "kind": kind, "input": "$source"}
            with self.subTest(kind=kind):
                before = set(main.bundle_files([step])["asset"])
                after = set(main.bundle_files([{**step, **opts}])["asset"])
                self.assertTrue(expected <= after - before)
                self.assertNotIn("preview.webp", after)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_standalone_tpjson_accepts_atlas_and_still_checks_packages(self):
        step = {"kind": "tpjson", "input": "sheet.json"}
        path = self.tmp / step["input"]
        frame = {"filename": "idle.png", "frame": {"x": 0, "y": 0, "w": 8, "h": 8}}
        meta = {"image": "atlas.png", "size": {"w": 8, "h": 8}}
        path.write_text(json.dumps({"frames": [frame], "meta": meta}))
        contract.check_inputs(step, {}, self.tmp.joinpath)
        from capabilities.tpjson import run
        exported = run.run(step, self.tmp, self.tmp.joinpath, None)
        self.assertIn("idle.png", json.loads(exported.read_text())["frames"])
        path.write_text(json.dumps({"schema": "artpipe.25d.v1", "frames": [], "clips": []}))
        with self.assertRaisesRegex(ValueError, "25d"):
            contract.check_inputs(step, {}, self.tmp.joinpath)

    def test_plugins_discovered_and_doctor_finds_packages(self):
        for kind in held.offered(["tpjson", "ktx2", "glbpack", "webimage"]):
            self.assertIn(kind, registry.PLUGINS)
            self.assertIn(kind, main.ROUTE)
            self.assertIn(kind, contract.FIELDS)
            route = main.steer.route(kind, main.KINDS, main.ROUTE)
            main.validate(route["job"], slots={})
        for tool in ("ktx", "gltfpack"):
            with self.subTest(tool=tool):
                executable = self.tmp / paths.PACKAGE_COMMANDS[tool][0]
                executable.parent.mkdir(parents=True)
                executable.touch(mode=0o700)
                self.assertEqual(paths.find_command(tool, home=self.tmp), str(executable.resolve()))

    def test_texturepacker_trimmed_rotated_multipage_roundtrip(self):
        # Build two trimmed source sprites: one unrotated, one rotated 90° CW on page 0, plus a 3rd on page 1.
        s0 = Image.new("RGBA", (24, 20), (0, 0, 0, 0))
        sub0 = make_image("pixelart", 12, 10, "binary")
        s0.paste(sub0, (5, 4))

        s1 = Image.new("RGBA", (28, 18), (0, 0, 0, 0))
        sub1 = make_image("gradient", 16, 8, "straight")
        s1.paste(sub1, (6, 5))

        s2 = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        sub2 = make_image("ui_badge", 10, 10, "straight")
        s2.paste(sub2, (3, 2))

        # Page 0 packs sub0 upright at (2, 2) and sub1 rotated 90° CW (ROTATE_270 -> 8x16) at (20, 2).
        page0 = Image.new("RGBA", (32, 24), (0, 0, 0, 0))
        page0.paste(sub0, (2, 2))
        page0.paste(sub1.transpose(Image.Transpose.ROTATE_270), (20, 2))
        p0_path = self.tmp / "atlas-0.png"
        page0.save(p0_path)

        page1 = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        page1.paste(sub2, (2, 2))
        p1_path = self.tmp / "atlas-1.png"
        page1.save(p1_path)

        # Atlaspack-style atlas.json (packed atlas rect in `frame`, multi-page `meta.pages`, `frameTags`).
        atlaspack_doc = {
            "frames": [
                {
                    "filename": "idle_00.png",
                    "page": 0,
                    "frame": {"x": 2, "y": 2, "w": 12, "h": 10},
                    "spriteSourceSize": {"x": 5, "y": 4, "w": 12, "h": 10},
                    "sourceSize": {"w": 24, "h": 20},
                    "pivot": {"x": 0.5, "y": 1.0},
                    "duration": 100,
                    "rotated": False,
                    "trimmed": True,
                },
                {
                    "filename": "idle_01.png",
                    "page": 0,
                    "frame": {"x": 20, "y": 2, "w": 8, "h": 16},
                    "spriteSourceSize": {"x": 6, "y": 5, "w": 16, "h": 8},
                    "sourceSize": {"w": 28, "h": 18},
                    "pivot": {"x": 0.5, "y": 1.0},
                    "duration": 100,
                    "rotated": True,
                    "trimmed": True,
                },
                {
                    "filename": "attack_00.png",
                    "page": 1,
                    "frame": {"x": 2, "y": 2, "w": 10, "h": 10},
                    "spriteSourceSize": {"x": 3, "y": 2, "w": 10, "h": 10},
                    "sourceSize": {"w": 16, "h": 16},
                    "pivot": {"x": 0.5, "y": 0.5},
                    "duration": 80,
                    "rotated": False,
                    "trimmed": True,
                },
            ],
            "meta": {
                "image": "atlas-0.png",
                "format": "RGBA8888",
                "size": {"w": 32, "h": 24},
                "pages": [
                    {"page": 0, "image": "atlas-0.png", "size": {"w": 32, "h": 24}},
                    {"page": 1, "image": "atlas-1.png", "size": {"w": 16, "h": 16}},
                ],
                "frameTags": [
                    {"name": "idle", "from": 0, "to": 1},
                    {"name": "attack", "from": 2, "to": 2},
                ],
            },
        }

        for layout in ("hash", "array"):
            tp_pages = webformats.to_texturepacker_pages(
                atlaspack_doc,
                layout=layout,
                page_json_names=["tp-0.json", "tp-1.json"],
            )
            self.assertEqual(len(tp_pages), 2)
            self.assertEqual(tp_pages[0]["meta"]["related_multi_packs"], ["tp-1.json"])
            self.assertEqual(tp_pages[1]["meta"]["related_multi_packs"], ["tp-0.json"])
            expected_all = {"idle": ["idle_00.png", "idle_01.png"], "attack": ["attack_00.png"]}
            self.assertEqual(tp_pages[0]["animations"], expected_all)
            self.assertEqual(tp_pages[1]["animations"], expected_all)

            # Verify rotated frame stores UNROTATED trimmed w/h per TexturePacker / PixiJS convention
            rot_entry = tp_pages[0]["frames"]["idle_01.png"] if layout == "hash" else tp_pages[0]["frames"][1]
            self.assertTrue(rot_entry["rotated"])
            self.assertTrue(rot_entry["trimmed"])
            self.assertEqual(rot_entry["frame"], {"x": 20, "y": 2, "w": 16, "h": 8})
            self.assertEqual(rot_entry["spriteSourceSize"], {"x": 6, "y": 5, "w": 16, "h": 8})

            # Bit-exact pixel reconstruction round-trip from TexturePacker JSON alone
            dec0 = webformats.reconstruct_texturepacker_frames(tp_pages[0], p0_path)
            dec1 = webformats.reconstruct_texturepacker_frames(tp_pages[1], p1_path)
            for name, expected_img, actual_img in [
                ("idle_00.png", s0, dec0["idle_00.png"]),
                ("idle_01.png", s1, dec0["idle_01.png"]),
                ("attack_00.png", s2, dec1["attack_00.png"]),
            ]:
                err = np.abs(np.asarray(actual_img, dtype=int) - np.asarray(expected_img, dtype=int)).max()
                self.assertEqual(int(err), 0, f"round-trip error for {name} ({layout})")

    def test_flipbook_paged_trimmed_rotated_texturepacker_roundtrip(self):
        boxes = [(10, 8, 58, 34), (4, 16, 56, 40), (12, 6, 36, 58), (8, 10, 56, 56)]
        src_dir = self.tmp / "flipbook-src"
        src_dir.mkdir()
        sources = []
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            image.paste(make_image("pixelart", x1 - x0, y1 - y0, "opaque"), (x0, y0))
            path = src_dir / f"{i:04d}.png"
            image.save(path)
            sources.append(image)

        packed_dir = self.tmp / "flipbook-packed"
        packed_dir.mkdir()
        atlas_path = atlaspack.atlaspack(
            {
                "frames": [str(src_dir / f"{i:04d}.png") for i in range(4)],
                "trim": True,
                "allow_rotation": True,
                "max_size": [64, 128],
                "power_of_two": True,
                "extrude": 1,
                "padding": 2,
                "preview": False,
            },
            packed_dir,
            Path,
            None,
        )
        atlas_doc = json.loads(atlas_path.read_text(encoding="utf-8"))
        self.assertEqual(len(atlas_doc["meta"]["pages"]), 2)
        self.assertTrue(any(frame["rotated"] for frame in atlas_doc["frames"]))
        self.assertTrue(all(frame["trimmed"] for frame in atlas_doc["frames"]))

        from capabilities.tpjson import plan as tpjson_plan
        from capabilities.tpjson import run as tpjson_run

        for origin in ("top-left", "bottom-left"):
            fb_dir = self.tmp / f"flipbook-{origin}"
            fb_dir.mkdir()
            fb_path = flipbook.flipbook(
                {"input": str(atlas_path), "origin": origin, "name": "walk"},
                fb_dir,
                Path,
                None,
            )
            fb_doc = json.loads(fb_path.read_text(encoding="utf-8"))
            for layout in ("hash", "array"):
                with self.subTest(origin=origin, layout=layout):
                    tp_pages = webformats.to_texturepacker_pages(
                        fb_doc, layout=layout,
                        page_json_names=["texturepacker.json", "texturepacker-1.json"],
                    )
                    self.assertEqual(len(tp_pages), 2)
                    decoded = {}
                    for page, page_meta in zip(tp_pages, atlas_doc["meta"]["pages"]):
                        self.assertEqual(page["meta"]["image"], page_meta["image"])
                        self.assertEqual(page["meta"]["size"], page_meta["size"])
                        decoded.update(webformats.reconstruct_texturepacker_frames(
                            page, packed_dir / page_meta["image"]
                        ))

                    for i, source_frame in enumerate(atlas_doc["frames"]):
                        name = source_frame["filename"]
                        page = tp_pages[source_frame["page"]]
                        if layout == "hash":
                            entry = page["frames"][name]
                        else:
                            entry = next(frame for frame in page["frames"] if frame["filename"] == name)
                        rect = source_frame["frame"]
                        trimmed = source_frame["spriteSourceSize"]
                        self.assertEqual(entry["frame"], {
                            "x": rect["x"], "y": rect["y"], "w": trimmed["w"], "h": trimmed["h"],
                        })
                        self.assertEqual(entry["rotated"], source_frame["rotated"])
                        self.assertEqual(entry["trimmed"], source_frame["trimmed"])
                        self.assertEqual(entry["spriteSourceSize"], trimmed)
                        self.assertEqual(entry["sourceSize"], source_frame["sourceSize"])
                        self.assertEqual(decoded[name].tobytes(), sources[i].tobytes())

                    self.assertTrue(tpjson_plan.accept_file("input", fb_path))
                    export_dir = self.tmp / f"tpjson-{origin}-{layout}"
                    export_dir.mkdir()
                    primary = tpjson_run.run(
                        {"input": str(fb_path), "layout": layout}, export_dir, Path, None
                    )
                    self.assertEqual(primary, export_dir / "texturepacker.json")
                    self.assertEqual(len(list(export_dir.glob("texturepacker*.json"))), 2)
                    self.assertEqual(tpjson_run.measure({"layout": layout}, primary), {"valid_spec": True})
                    exported_pages = [
                        json.loads((export_dir / name).read_text(encoding="utf-8"))
                        for name in ("texturepacker.json", "texturepacker-1.json")
                    ]
                    self.assertEqual(exported_pages, tp_pages)
                    exported_decoded = {}
                    for page, page_meta in zip(exported_pages, atlas_doc["meta"]["pages"]):
                        exported_decoded.update(webformats.reconstruct_texturepacker_frames(
                            page, packed_dir / page_meta["image"]
                        ))
                    for i, source in enumerate(sources):
                        self.assertEqual(exported_decoded[atlas_doc["frames"][i]["filename"]].tobytes(), source.tobytes())

    def test_m7_multipage_tpjson_preserves_order_frametags_outputs_and_validates_all_pages(self):
        # 6-frame multi-page atlaspack -> flipbook.json (with frameTags spanning both pages) -> tpjson
        names = [
            "hero walk 1.2.final.png",
            "sprung über öl.v2.png",
            "hero_02.png",
            "hero_03.png",
            "jump_00.png",
            "jump_01.png",
        ]
        src_dir = self.tmp / "m7-src"
        src_dir.mkdir()
        for idx, name in enumerate(names):
            im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            im.paste(make_image("pixelart", 40, 36, "opaque"), (8 + (idx % 3) * 2, 10))
            im.save(src_dir / name)

        packed_dir = self.tmp / "m7-packed"
        packed_dir.mkdir()
        atlas_path = atlaspack.atlaspack(
            {
                "frames": [str(src_dir / n) for n in names],
                "trim": True,
                "allow_rotation": True,
                "max_size": [64, 128],
                "power_of_two": True,
                "extrude": 1,
                "padding": 2,
                "preview": False,
            },
            packed_dir,
            Path,
            None,
        )
        atlas_doc = json.loads(atlas_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(atlas_doc["meta"]["pages"]), 2)
        atlas_doc["meta"]["frameTags"] = [
            {"name": "walk", "from": 0, "to": 3},
            {"name": "jump", "from": 4, "to": 5},
        ]
        atlas_path.write_text(json.dumps(atlas_doc, indent=2), encoding="utf-8")

        fb_dir = self.tmp / "m7-fb"
        fb_dir.mkdir()
        fb_path = flipbook.flipbook(
            {"input": str(atlas_path), "origin": "top-left", "name": "clip", "texturepacker": "hash"},
            fb_dir,
            Path,
            None,
        )

        from capabilities.tpjson import plan as tpjson_plan
        from capabilities.tpjson import run as tpjson_run

        expected_anims = {"walk": names[:4], "jump": names[4:]}
        page_count = len(atlas_doc["meta"]["pages"])

        for layout in ("hash", "array", "both"):
            with self.subTest(layout=layout):
                step = {"input": str(fb_path), "layout": layout}
                declared = tpjson_plan.outputs(step)
                for i in range(1, page_count):
                    self.assertIn(f"texturepacker-{i}.json", declared)
                    self.assertTrue(declared[f"texturepacker-{i}.json"]["deliver"])
                if layout == "both":
                    self.assertIn("texturepacker-array.json", declared)
                    for i in range(1, page_count):
                        self.assertIn(f"texturepacker-array-{i}.json", declared)

                out_dir = self.tmp / f"m7-out-{layout}"
                out_dir.mkdir()
                primary = tpjson_run.run(step, out_dir, Path, None)
                self.assertEqual(tpjson_run.measure(step, primary), {"valid_spec": True})

                # Every page carries full ordered animations and related_multi_packs
                prefixes = ["texturepacker", "texturepacker-array"] if layout == "both" else ["texturepacker"]
                for prefix in prefixes:
                    page_names = [f"{prefix}.json"] + [f"{prefix}-{i}.json" for i in range(1, page_count)]
                    for idx, pname in enumerate(page_names):
                        pdoc = json.loads((out_dir / pname).read_text(encoding="utf-8"))
                        self.assertEqual(pdoc.get("animations"), expected_anims, f"{pname} lost clip order or frameTags")
                        self.assertEqual(
                            pdoc["meta"].get("related_multi_packs"),
                            [n for j, n in enumerate(page_names) if j != idx],
                        )

                # Corrupting page 1 must fail measure
                page1 = out_dir / "texturepacker-1.json"
                saved = page1.read_text(encoding="utf-8")
                page1.write_text('{"broken": true}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    tpjson_run.measure(step, primary)

                # Deleting page 1 must fail measure
                page1.unlink()
                with self.assertRaises(ValueError):
                    tpjson_run.measure(step, primary)
                page1.write_text(saved, encoding="utf-8")

                # For layout=both, corrupting array page 1 must fail measure
                if layout == "both":
                    arr1 = out_dir / "texturepacker-array-1.json"
                    arr1.write_text('{"broken": true}', encoding="utf-8")
                    with self.assertRaises(ValueError):
                        tpjson_run.measure(step, primary)

        # Minor 4: flipbook(texturepacker=hash) matches flipbook -> tpjson frame names and animations
        inline_tp = json.loads((fb_dir / "flipbook.tp.json").read_text(encoding="utf-8"))
        tp_hash = json.loads((self.tmp / "m7-out-hash" / "texturepacker.json").read_text(encoding="utf-8"))
        self.assertEqual(inline_tp["animations"], tp_hash["animations"])
        self.assertEqual(set(inline_tp["frames"]), set(tp_hash["frames"]))

    def test_minor4_unique_name_whitespace_and_extensionless_dots(self):
        used: set[str] = set()
        self.assertEqual(webformats._unique_name("walk", used, 0), "walk")
        self.assertEqual(webformats._unique_name("walk ", used, 1), "walk ")
        self.assertEqual(webformats._unique_name("hero.v1.2", used, 2), "hero.v1.2")
        self.assertEqual(webformats._unique_name("hero.v1.2", used, 3), "hero.v1.2_0001")
        self.assertEqual(webformats._unique_name("hero.v1.png", used, 4), "hero.v1.png")
        self.assertEqual(webformats._unique_name("hero.v1.png", used, 5), "hero.v1_0001.png")

    def test_m7_multipage_tpjson_end_to_end_delivery_and_bundle(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        proj_tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(proj_tmp.cleanup)
        proj = Path(proj_tmp.name)
        home = self.tmp / "home-m7"
        home.mkdir()
        frames = []
        for idx in range(6):
            p = proj / f"f{idx:02d}.png"
            im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            im.paste(make_image("pixelart", 40, 36, "opaque"), (8, 10))
            im.save(p)
            frames.append(str(p.relative_to(ROOT)))
        job = {
            "steps": [
                {
                    "id": "pack",
                    "kind": "atlaspack",
                    "seed": 17,
                    "frames": frames,
                    "trim": True,
                    "allow_rotation": True,
                    "max_size": [64, 128],
                    "power_of_two": True,
                    "extrude": 1,
                    "padding": 2,
                    "preview": False,
                },
                {"id": "fb", "kind": "flipbook", "seed": 17, "input": "@pack", "name": "walk"},
                {"id": "tp", "kind": "tpjson", "seed": 17, "input": "@fb", "layout": "both"},
            ]
        }
        old_out = main.OUT
        try:
            main.OUT = home / "output/artpipe"
            res = main.run(job, cache=False)
            self.assertTrue(res["ok"], res)
            manifest_path = home / res["manifest"]
            state = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(state["state"], "ok")
            tp_report = next(s for s in state["steps"] if s["id"] == "tp")
            fb_report = next(s for s in state["steps"] if s["id"] == "fb")
            self.assertEqual(set(fb_report["delivery"]), {"flipbook.json", "atlas-00.png", "atlas-01.png"})
            expected_files = {
                "texturepacker.json",
                "texturepacker-1.json",
                "texturepacker-array.json",
                "texturepacker-array-1.json",
            }
            self.assertTrue(expected_files.issubset(set(tp_report["delivery"])), tp_report["delivery"])
            run_obj = main.Run(ROOT, manifest_path, home)
            bundle = run_obj.bundle(["tp"])
            self.assertTrue(bundle["ok"], bundle)
            review = json.loads((home / bundle["review"]).read_text(encoding="utf-8"))
            delivered = {a["id"]: set(a["files"]) for a in review["assets"]}
            self.assertEqual(delivered["tp"], expected_files)
        finally:
            main.OUT = old_out

    @unittest.skipUnless(paths.find_command("ktx"), "KTX-Software unavailable")
    def test_texturepacker_all_input_schemas_and_inline_options(self):
        # 1. atlas -> inline texturepacker="both", ktx2="etc1s", image_formats=["webp"]
        frames_dir = self.tmp / "frames"
        frames_dir.mkdir()
        sources = []
        for i, style in enumerate(("pixelart", "gradient", "ui_badge")):
            im = make_image(style, 16, 12, "straight")
            p = frames_dir / f"{i:04d}.png"
            im.save(p)
            sources.append((p.name, im))

        out_atlas = self.tmp / "atlas_step"
        out_atlas.mkdir()
        sprites.sprites(
            {
                "kind": "atlas",
                "id": "walk",
                "input": str(frames_dir),
                "fps": 12,
                "padding": 1,
                "preview": False,
                "texturepacker": "both",
                "ktx2": "etc1s",
                "image_formats": ["webp"],
            },
            out_atlas,
            lambda x: Path(x),
            None,
        )
        for leaf in ("atlas.png", "atlas.json", "atlas.tp.json", "atlas.tp-array.json", "atlas.ktx2", "atlas.webp"):
            self.assertTrue((out_atlas / leaf).is_file(), leaf)
        tp_hash = json.loads((out_atlas / "atlas.tp.json").read_text())
        tp_arr = json.loads((out_atlas / "atlas.tp-array.json").read_text())
        webformats.validate_texturepacker(tp_hash, layout="hash")
        webformats.validate_texturepacker(tp_arr, layout="array")
        dec = webformats.reconstruct_texturepacker_frames(tp_hash, out_atlas / "atlas.png")
        for fname, src_im in sources:
            self.assertEqual(int(np.abs(np.asarray(dec[fname], dtype=int) - np.asarray(src_im, dtype=int)).max()), 0)

        # 2. flipbook -> inline texturepacker="hash", plus bottom-left flipbook -> tpjson conversion
        out_fb = self.tmp / "fb_step"
        out_fb.mkdir()
        flipbook.flipbook(
            {"input": str(out_atlas / "atlas.json"), "origin": "bottom-left", "name": "walk", "texturepacker": "hash"},
            out_fb,
            lambda x: Path(x),
            None,
        )
        self.assertTrue((out_fb / "flipbook.tp.json").is_file())
        fb_doc = json.loads((out_fb / "flipbook.json").read_text())
        tp_from_fb = webformats.to_texturepacker(fb_doc, layout="hash")
        webformats.validate_texturepacker(tp_from_fb, layout="hash")
        self.assertEqual(len(tp_from_fb["frames"]), 3)

        # 3. dirsprite.json, animexport.json, and 25d.json conversion
        ds_path = out_atlas / "dirsprite.json"
        ds_path.write_text(json.dumps({"atlas": "atlas.json"}))
        tp_from_ds = webformats.to_texturepacker(
            json.loads(ds_path.read_text()), layout="array", source_dir=out_atlas
        )
        webformats.validate_texturepacker(tp_from_ds, layout="array")

        anim_doc = {
            "name": "hero",
            "image": "atlas.png",
            "size": [tp_hash["meta"]["size"]["w"], tp_hash["meta"]["size"]["h"]],
            "frames": [{"rect": [1, 1, 16, 12], "pivot": [0.5, 1.0]}],
            "clips": [{"name": "idle", "direction": "south", "frames": [0]}],
        }
        tp_from_anim = webformats.to_texturepacker(anim_doc, layout="hash")
        self.assertIn("idle_south", tp_from_anim["animations"])

        rec_25d = {
            "schema": "artpipe.25d.v1",
            "pages": [{"image": "atlas.png", "size": [32, 32], "alpha": "straight", "maps": {}}],
            "frames": [{"page": 0, "rect": [0, 0, 8, 16], "rotated": True, "offset": [2, 1], "source_size": [20, 12]}],
            "directions": [],
            "clips": [{"name": "spin", "direction": None, "loop": True, "keys": [{"frame": 0, "duration_ms": 50}]}],
            "pivot": [0.5, 0.5],
            "pixels_per_unit": 32,
            "provenance": {"kind": "demo", "seed": 1, "code_sha256": "a" * 64, "inputs": [], "models": []},
        }
        tp_from_25d = webformats.to_texturepacker(rec_25d, layout="hash")
        entry = next(iter(tp_from_25d["frames"].values()))
        self.assertTrue(entry["rotated"])
        self.assertEqual(entry["frame"], {"x": 0, "y": 0, "w": 16, "h": 8})

        # 4. Real atlaspack (trimmed + rotated + inline texturepacker/ktx2/webp) and real animexport (inline texturepacker)
        ap_frames = self.tmp / "ap_frames"
        ap_frames.mkdir()
        ap_src = []
        for i, (w, h, ox, oy) in enumerate([(24, 16, 4, 3), (16, 28, 2, 5), (20, 14, 3, 2)]):
            canvas = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
            patch = make_image("pixelart" if i % 2 == 0 else "gradient", w, h, "binary")
            canvas.paste(patch, (ox, oy))
            fp = ap_frames / f"sp_{i:02d}.png"
            canvas.save(fp)
            ap_src.append((fp.name, canvas))
        out_ap = self.tmp / "ap_step"
        out_ap.mkdir()
        atlaspack.atlaspack(
            {
                "input": str(ap_frames),
                "trim": True,
                "allow_rotation": True,
                "preview": False,
                "texturepacker": "both",
                "ktx2": "etc1s",
                "image_formats": ["webp"],
            },
            out_ap,
            lambda x: Path(x),
            None,
        )
        for leaf in ("atlas.json", "atlas.tp.json", "atlas.tp-array.json", "atlas.ktx2", "atlas.webp"):
            self.assertTrue((out_ap / leaf).is_file(), leaf)
        ap_tp = json.loads((out_ap / "atlas.tp.json").read_text())
        ap_dec = webformats.reconstruct_texturepacker_frames(ap_tp, out_ap / ap_tp["meta"]["image"])
        for fname, expected in ap_src:
            dec_arr = np.asarray(ap_dec[fname], dtype=int)
            exp_arr = np.asarray(expected, dtype=int)
            self.assertEqual(int(np.abs(dec_arr[..., 3] - exp_arr[..., 3]).max()), 0)
            vis = exp_arr[..., 3] > 0
            self.assertEqual(int(np.abs(dec_arr[vis, :3] - exp_arr[vis, :3]).max()), 0)

        out_ae = self.tmp / "ae_step"
        out_ae.mkdir()
        animexport.animexport(
            {"input": str(out_atlas / "atlas.json"), "name": "Walk", "texturepacker": "both"},
            out_ae,
            lambda x: Path(x),
            None,
        )
        self.assertTrue((out_ae / "animexport.tp.json").is_file())
        self.assertTrue((out_ae / "animexport.tp-array.json").is_file())
        ae_tp = json.loads((out_ae / "animexport.tp.json").read_text())
        webformats.validate_texturepacker(ae_tp, layout="hash")
        dirsprite.validate({"input": "x.glb", "texturepacker": "both", "ktx2": "uastc", "image_formats": ["webp"]})
        self.assertIn("atlas.tp.json", dirsprite.outputs({"texturepacker": "both"}))

    @unittest.skipUnless(paths.find_command("ktx"), "KTX-Software unavailable")
    def test_ktx2_varied_inputs_and_roundtrip(self):
        cases = [
            ("gradient", 37, 29, "straight", "etc1s", "srgb", False, False, False),
            ("pixelart", 32, 32, "binary", "uastc", "srgb", True, False, False),
            ("ui_badge", 48, 32, "premultiplied", "uastc", "srgb", False, False, True),
            ("normal_map", 32, 32, "opaque", "uastc", "linear", False, True, False),
        ]
        for idx, (style, w, h, alpha_mode, codec, cs, mips, nrm, premul) in enumerate(cases):
            with self.subTest(case=idx, style=style, codec=codec):
                src = self.tmp / f"ktx_src_{idx}.png"
                src_im = make_image(style, w, h, alpha_mode)
                src_im.save(src)
                out = self.tmp / f"ktx_out_{idx}.ktx2"
                info = webformats.encode_ktx2(
                    src, out, codec=codec, color_space=cs, mipmaps=mips, normal_mode=nrm, premultiply_alpha=premul,
                    verify_mips=mips or nrm,
                )
                if mips:
                    levels = info["decoded_levels"]
                    self.assertEqual(levels[-1]["size"], [1, 1])
                    self.assertEqual(len(levels), info["header"]["levels"])
                    self.assertIn("reference_coverage", levels[0])
                if nrm:
                    self.assertLess(info["decoded_levels"][0]["mean_degrees"], 15)
                self.assertTrue(info["validated"])
                hdr = webformats.inspect_ktx2_header(out)
                self.assertEqual((hdr["width"], hdr["height"]), (w, h))
                if mips:
                    self.assertGreater(hdr["levels"], 1)
                else:
                    self.assertEqual(hdr["levels"], 1)
                # Acceptance gate inspects KTX2 cleanly
                acceptance.Gates({}, {}).inspect(out)
                # Round-trip decode and check error is bounded
                if not nrm:
                    dec_png = self.tmp / f"ktx_dec_{idx}.png"
                    webformats.decode_ktx2(out, dec_png)
                    dec_arr = np.asarray(Image.open(dec_png).convert("RGBA"), dtype=float)
                    ref_rgba = src_im.convert("RGBA")
                    ref_arr = np.asarray(ref_rgba, dtype=float)
                    if premul:
                        ref_arr[..., :3] = np.rint(ref_arr[..., :3] * (ref_arr[..., 3:4] / 255.0))
                    self.assertEqual(dec_arr.shape, ref_arr.shape)
                    mae = float(np.abs(dec_arr - ref_arr).mean())
                    self.assertLess(mae, 12.0 if codec == "etc1s" else 4.0)

        # Normalmap inline ktx2 option
        hmap = self.tmp / "height.png"
        make_image("gradient", 24, 24, "opaque").convert("L").save(hmap)
        nout = self.tmp / "nrm_step"
        normalmap.normalmap({"input": str(hmap), "ktx2": "uastc", "image_formats": ["webp"]}, nout, lambda x: Path(x), None)
        self.assertTrue((nout / "normal.ktx2").is_file())
        self.assertTrue((nout / "normal.webp").is_file())

    @unittest.skipUnless(paths.find_command("gltfpack"), "gltfpack unavailable")
    def test_glbpack_varied_meshes_glbcheck_and_vertex_roundtrip(self):
        for kind in ("cube", "sphere_small", "sphere_medium"):
            src = make_mesh_glb(kind, self.tmp / f"{kind}.glb")
            src_rep, src_errs = glbcheck._inspect(src)
            self.assertEqual(src_errs, [])
            src_pts = webformats.decode_glb_vertices(src)
            src_diag = float(np.linalg.norm(src_pts.max(axis=0) - src_pts.min(axis=0)))
            for comp in ("none", "meshopt"):
                with self.subTest(mesh=kind, compression=comp):
                    out = self.tmp / f"{kind}_{comp}.glb"
                    summary, report = webformats.encode_glbpack(src, out, compression=comp)
                    self.assertIn("KHR_mesh_quantization", summary["extensions_used"])
                    if comp == "meshopt":
                        self.assertIn("EXT_meshopt_compression", summary["extensions_used"])
                    rep2, errs = glbcheck._inspect(out)
                    self.assertEqual(errs, [])
                    self.assertEqual(rep2["geometry"]["triangles"], src_rep["geometry"]["triangles"])
                    dec_pts = webformats.decode_glb_vertices(out)
                    self.assertGreater(len(dec_pts), 0)
                    # Symmetric nearest-vertex Hausdorff error (gltfpack welds/reorders vertices)
                    diff = np.linalg.norm(dec_pts[:, None, :] - src_pts[None, :, :], axis=-1)
                    hausdorff = float(max(diff.min(axis=1).max(), diff.min(axis=0).max()))
                    self.assertLess(hausdorff / src_diag, 1e-3)
                    # Bounding box closely preserved
                    bbox_err = float(np.abs(dec_pts.min(axis=0) - src_pts.min(axis=0)).max())
                    self.assertLess(bbox_err / src_diag, 1e-3)

    def test_webimage_follows_the_source_display_orientation(self):
        from capabilities.webimage import run

        src = self.tmp / "photo été.jpg"
        image = Image.new("RGB", (8, 4), "red")
        image.paste("blue", (4, 0, 8, 4))
        exif = image.getexif()
        exif[274] = 6
        image.save(src, quality=100, subsampling=0, exif=exif)
        with Image.open(src) as image:
            displayed = ImageOps.exif_transpose(image).tobytes()
        steps = {
            "still": ({}, "image.webp"),
            "derivative": ({"lossless": True, "method": 4, "quality": 80,
                            "derivatives": [{"name": "portrait", "size": [4, 8]}]}, "derivatives/portrait.png"),
        }
        for name, (options, relative) in steps.items():
            with self.subTest(name=name):
                dest = self.tmp / name
                dest.mkdir()
                run.run({"input": str(src), **options}, dest, Path, None)
                with Image.open(dest / relative) as delivered:
                    self.assertEqual(delivered.size, (4, 8))
                    self.assertEqual(delivered.convert("RGB").tobytes(), displayed)

    def test_avif_q100_does_not_claim_lossless_rgb(self):
        from PIL import features
        from capabilities.webimage import run

        if not features.check("avif"):
            self.skipTest("Pillow built without AVIF")
        src = self.tmp / "swatches.png"
        image = Image.new("RGB", (8, 8))
        image.putdata([(n * 11 % 256, n * 23 % 256, n * 47 % 256) for n in range(64)])
        image.save(src)
        row = run.run({"input": str(src), "formats": ["avif"], "avif_lossless": True}, self.tmp, Path, None)
        info = json.loads(row.read_text())["encoded"]["avif"]
        self.assertEqual(info["quality"], 100)
        with Image.open(self.tmp / "image.avif") as decoded:
            self.assertNotEqual(decoded.convert("RGB").tobytes(), image.tobytes())
        self.assertFalse(info["lossless"])

    def test_webimage_refuses_a_file_that_lost_its_alpha(self):
        from capabilities.webimage import run, variants

        src = self.tmp / "soft.png"
        Image.new("RGBA", (8, 8), (200, 40, 40, 128)).save(src)
        opaque = self.tmp / "opaque.png"
        Image.new("RGBA", (8, 8), (200, 40, 40, 255)).save(opaque)
        save = Image.Image.save
        with mock.patch.object(Image.Image, "save", lambda im, *a, **k: save(im.convert("RGB"), *a, **k)):
            for fmt in ("webp", "avif"):
                with self.subTest(fmt=fmt), self.assertRaisesRegex(ValueError, "alpha"):
                    webformats.encode_web_image(src, self.tmp / f"lost.{fmt}", fmt=fmt)
        for source, alpha in ((src, True), (opaque, False)):
            row = webformats.encode_web_image(source, self.tmp / "image.webp")
            self.assertIs(row["alpha"], alpha)
        report = self.tmp / "webimage.json"
        webformats.encode_web_image(src, self.tmp / "image.webp")
        webformats.write_json(report, {"files": {"webp": "image.webp"}, "encoded": {"webp": {"alpha": True}}})
        self.assertEqual(run.measure({}, report), {"decoded_ok": True})
        Image.new("RGB", (8, 8)).save(self.tmp / "image.webp")
        self.assertEqual(run.measure({}, report), {"decoded_ok": False})
        step = {"lossless": True, "method": 4, "quality": 80, "derivatives": [
            {"name": "a", "size": [4, 4]}, {"name": "b", "size": [4, 4], "format": "jpeg", "matte": "#ffffff"}]}
        out = self.tmp / "out"
        out.mkdir()
        doc = variants.derivatives(step, src, out)
        self.assertEqual({name: row["alpha"] for name, row in doc["encoded"].items()}, {"a": True, "b": False})
        path = webformats.write_json(out / "webimage.json", doc)
        self.assertEqual(run.measure(step, path), {"decoded_ok": True})
        Image.new("RGB", (4, 4)).save(out / "derivatives/a.png")
        self.assertEqual(run.measure(step, path), {"decoded_ok": False})

    def test_webimage_webp_and_avif_varied_inputs_roundtrip(self):
        cases = [
            ("pixelart", 32, 24, "binary"),
            ("gradient", 45, 31, "straight"),
            ("ui_badge", 32, 32, "opaque"),
            ("noise_detail", 40, 28, "premultiplied"),
        ]
        for idx, (style, w, h, alpha_mode) in enumerate(cases):
            src = self.tmp / f"img_{idx}.png"
            src_im = make_image(style, w, h, alpha_mode)
            src_im.save(src)
            # Lossless WebP: exact 0 pixel error (including RGB under alpha=0)
            wp = self.tmp / f"img_{idx}.webp"
            info_w = webformats.encode_web_image(src, wp, fmt="webp", lossless=True)
            self.assertEqual(info_w["size"], [w, h])
            acceptance.Gates({}, {}).inspect(wp)
            dec_w = np.asarray(Image.open(wp).convert(src_im.mode), dtype=int)
            ref = np.asarray(src_im, dtype=int)
            self.assertEqual(int(np.abs(dec_w - ref).max()), 0)

            # AVIF lossy (4:2:0 q=85) and near-lossless (4:4:4 q=100)
            av = self.tmp / f"img_{idx}.avif"
            info_a = webformats.encode_web_image(src, av, fmt="avif", lossless=False, quality=85)
            self.assertEqual(info_a["size"], [w, h])
            acceptance.Gates({}, {}).inspect(av)
            dec_a = np.asarray(Image.open(av).convert(src_im.mode), dtype=float)
            mae = float(np.abs(dec_a - ref.astype(float)).mean())
            self.assertLess(mae, 18.0 if style == "noise_detail" else 12.0)

            av_hq = self.tmp / f"img_{idx}_hq.avif"
            webformats.encode_web_image(src, av_hq, fmt="avif", lossless=True)
            dec_hq = np.asarray(Image.open(av_hq).convert(src_im.mode), dtype=float)
            self.assertLess(float(np.abs(dec_hq - ref.astype(float)).mean()), 3.0)

    def test_end_to_end_pipeline_run_cache_and_bundle(self):
        commands = {name: paths.find_command(name) for name in ("ktx", "gltfpack")}
        missing = [name for name, command in commands.items() if not command]
        if missing:
            self.skipTest("Combined delivery requires optional tools: " + ", ".join(missing))
        # The isolated runtime has no packages directory. Expose the real tools to its preflight.
        tool_dirs = [str(Path(command).absolute().parent) for command in commands.values()]
        self.enterContext(mock.patch.dict(os.environ, PATH=os.pathsep.join([*tool_dirs, os.environ.get("PATH", os.defpath)])))
        # Run a multi-step job using all 4 manifest plugins + cache hit + bundle in an isolated runtime.
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        proj_tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(proj_tmp.cleanup)
        proj = Path(proj_tmp.name)
        home = self.tmp / "home"
        home.mkdir()
        frames_dir = proj / "seq"
        frames_dir.mkdir()
        for i in range(2):
            make_image("pixelart" if i == 0 else "gradient", 16, 16, "straight").save(frames_dir / f"{i:04d}.png")
        mesh_src = make_mesh_glb("cube", proj / "mesh.glb")

        job = {
            "steps": [
                {"id": "sheet", "kind": "atlas", "seed": 17, "input": str(frames_dir.relative_to(ROOT)), "preview": False},
                {"id": "tp", "kind": "tpjson", "seed": 17, "input": "@sheet/atlas.json", "layout": "both"},
                {"id": "gpu", "kind": "ktx2", "seed": 17, "input": "@sheet/atlas.png", "codec": "uastc", "zstd": 6},
                {"id": "web", "kind": "webimage", "seed": 17, "input": "@sheet/atlas.png", "formats": ["webp", "avif"]},
                {"id": "geo", "kind": "glbpack", "seed": 17, "input": str(mesh_src.relative_to(ROOT)), "compression": "meshopt"},
            ]
        }
        job["steps"] = [step for step in job["steps"] if step["kind"] not in held.names()]
        old_out = main.OUT
        try:
            main.OUT = home / "output/artpipe"
            res = main.run(job, cache=True)
            self.assertTrue(res["ok"])
            manifest_path = home / res["manifest"]
            state = json.loads(manifest_path.read_text())
            self.assertEqual(state["state"], "ok")
            run_obj = main.Run(ROOT, manifest_path, home)
            bundle = run_obj.bundle([step["id"] for step in job["steps"][1:]])
            self.assertTrue(bundle["ok"])
            review = json.loads((home / bundle["review"]).read_text())
            delivered = {a["id"]: set(a["files"]) for a in review["assets"]}
            self.assertEqual(delivered["tp"], {"texturepacker.json", "texturepacker-array.json"})
            self.assertEqual(delivered["gpu"], {"texture.ktx2"})
            self.assertEqual(delivered["web"], {"image.webp", "image.avif"})
            self.assertEqual(delivered.get("geo"), {"packed.glb"} if held.on() else None)

            # A second run reuses the picture steps. The atlas document and the GLB can point to other files.
            res2 = main.run(job, cache=True)
            state2 = json.loads((home / res2["manifest"]).read_text())
            self.assertEqual({row["id"]: row["cache"]["state"] for row in state2["steps"][1:]},
                             {"tp": "bypass", "gpu": "hit", "web": "hit", **({"geo": "bypass"} if held.on() else {})})
        finally:
            main.OUT = old_out

    def test_invalid_inputs_and_options_rejected(self):
        with self.assertRaises(ValueError):
            main.validate({"steps": [{"id": "k", "kind": "ktx2", "seed": 1, "input": "$x", "normal_mode": True, "color_space": "srgb"}]}, slots={})
        with self.assertRaises(ValueError):
            main.validate({"steps": [{"id": "g", "kind": "glbpack", "seed": 1, "input": "$x", "compression": "meshopt", "quantize": False}]}, slots={})
        with self.assertRaises(ValueError):
            main.validate({"steps": [{"id": "w", "kind": "webimage", "seed": 1, "input": "$x", "formats": ["png"]}]}, slots={})
        bad_ktx = self.tmp / "bad.ktx2"
        bad_ktx.write_bytes(b"NOT_A_KTX2_FILE_AT_ALL")
        with self.assertRaises(acceptance.Rejected):
            acceptance.Gates({}, {}).inspect(bad_ktx)


if __name__ == "__main__":
    unittest.main()


class Ktx2CapabilityTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = self.root / "source.png"
        self.dest = self.root / "compressed"
        self.dest.mkdir()
        self.package = self.dest / "texture.ktx2"
        Image.new("RGBA", (2, 3), (40, 17, 211, 128)).save(self.source)

    def write_texture(self, width=1, height=1, levels=1):
        header = webformats.KTX2_MAGIC + struct.pack("<13I2Q", 37, 1, width, height, 0, 0, 1, levels, 0,
                                                     104, 28, 0, 0, 0, 0)
        index = struct.pack("<3Q", 132, 4, 4)
        self.package.write_bytes(header + index + struct.pack("<I", 28) + bytes(24) + b"\x00\x01\x02\xff")

    def test_default_options_and_exact_report_for_single_level_texture(self):
        from capabilities.ktx2 import run

        expected = {"codec": "etc1s", "color_space": "srgb", "mipmaps": False, "zstd": 9, "clevel": 1, "qlevel": 128,
                    "uastc_quality": 1, "uastc_rdo": False, "uastc_rdo_l": 1.0, "normal_mode": False,
                    "premultiply_alpha": False, "validate": True, "verify_mips": False}
        self.write_texture()
        report = {"levels": 1, "bytes": 136}
        with patch.object(webformats, "encode_ktx2", return_value=report) as encode:
            result = run.run({"input": "source.png"}, self.dest, self.root.joinpath, None)
        self.assertEqual(result, self.package)
        encode.assert_called_once_with(self.source, self.package, **expected)
        self.assertEqual(json.loads((self.dest / "ktx2.json").read_text()), report)
        self.assertNotIn("pack", report)
        self.assertFalse((self.dest / "packed.png").exists())
        self.assertEqual(run.measure({}, self.package), {"ktx_valid": True})
        self.write_texture(width=0)
        with self.assertRaisesRegex(ValueError, "^KTX2 invalid dimensions 0x1$"):
            run.measure({}, self.package)

    def test_pack_uses_registered_sources_and_every_explicit_encoding_setting(self):
        from capabilities.ktx2 import run

        extra = self.root / "extra.png"
        Image.new("RGBA", (2, 3), (53, 63, 84, 13)).save(extra)
        pack = ["src1.g", "!src0.b", .25, "src1.a"]
        options = {"codec": "uastc", "color_space": "linear", "mipmaps": True, "zstd": 15, "clevel": 3, "qlevel": 217,
                   "uastc_quality": 3, "uastc_rdo": True, "uastc_rdo_l": 1.75, "normal_mode": True,
                   "premultiply_alpha": True, "verify_mips": True}
        step = {"input": self.source.name, "sources": [extra.name], "pack": pack, **options}

        def encode(path, target, **settings):
            self.assertEqual((path, target), (self.dest / "packed.png", self.package))
            self.assertEqual(settings, options | {"validate": True})
            with Image.open(path) as packed:
                self.assertEqual((packed.mode, packed.size, packed.getpixel((0, 2))), ("RGBA", (2, 3), (63, 44, 64, 13)))
            self.write_texture(width=2, height=3)
            return {"codec": settings["codec"], "levels": 1}

        with patch.object(webformats, "encode_ktx2", side_effect=encode) as delegate:
            result = run.run(step, str(self.dest), self.root.joinpath, None)
        self.assertEqual(result, self.package)
        delegate.assert_called_once()
        self.assertEqual(json.loads((self.dest / "ktx2.json").read_text(encoding="utf-8")),
                         {"codec": "uastc", "levels": 1, "pack": pack})


class GlbpackCapabilityTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = make_mesh_glb("cube", self.root / "cube.glb")
        self.dest = self.root / "delivery"
        self.dest.mkdir()
        self.target = self.dest / "packed.glb"

    def test_default_pack_routes_source_and_writes_both_reports(self):
        from capabilities.glbpack import run

        summary = {"compression": "meshopt", "triangles": 12}
        report = {"geometry": {"triangles": 12}}
        with patch.object(webformats, "encode_glbpack", return_value=(summary, report)) as encode:
            self.assertEqual(run.run({"input": self.source.name}, str(self.dest), self.root.joinpath, None), self.target)
        encode.assert_called_once_with(self.source, self.target, compression="meshopt", level="high", quantize=True,
                                       pos_bits=14, tex_bits=12, nrm_bits=8, col_bits=8, simplify_ratio=None,
                                       simplify_error=.01, keep_nodes=False, keep_materials=False, keep_extras=False,
                                       allow_open=False, max_triangles=None)
        self.assertEqual(json.loads((self.dest / "glbcheck.json").read_text()), report)
        self.assertEqual(json.loads((self.dest / "glbpack.json").read_text()), summary)

    def test_exchange_receives_original_source_before_compressing_with_all_explicit_options(self):
        from capabilities.glbpack import run
        import model_exchange

        options = dict(compression="none", level="medium", quantize=False, pos_bits=17, tex_bits=15, nrm_bits=11,
                       col_bits=6, simplify_ratio=.4, simplify_error=.018, keep_nodes=True, keep_materials=True,
                       keep_extras=True, allow_open=True, max_triangles=900)
        step = {"input": self.source.name, "exchange": ["obj"], **options}
        marker = self.dest / "convert.txt"

        def convert(selected, folder, source):
            self.assertEqual((selected, folder, source), (step, self.dest, self.source))
            marker.write_text("prepared")

        def encode(src, target, **kwargs):
            self.assertEqual(marker.read_text(), "prepared")
            self.assertEqual((src, target, kwargs), (self.source, self.target, options))
            target.write_bytes(self.source.read_bytes())
            return {"compression": "none"}, {"geometry": {"triangles": 12}}

        with patch.object(model_exchange, "exchange", side_effect=convert), patch.object(webformats, "encode_glbpack", side_effect=encode):
            target = run.run(step, self.dest, self.root.joinpath, None)
        self.assertEqual(run.measure(step, target), {"glbcheck_ok": True})
        self.assertEqual(target.read_bytes(), self.source.read_bytes())

    def test_measure_preserves_open_surface_policy_and_rejects_inspection_errors(self):
        from capabilities.glbpack import run

        with patch.object(glbcheck, "_inspect", return_value=({"geometry": {"triangles": 1}}, [])) as inspect:
            self.assertEqual(run.measure({"max_triangles": 20, "allow_open": True}, str(self.source)), {"glbcheck_ok": True})
            inspect.assert_called_once_with(self.source, max_triangles=20, allow_open=True, check_quality=True)
            inspect.return_value = ({"geometry": {"triangles": 12}}, ["over budget"])
            self.assertEqual(run.measure({}, self.source), {"glbcheck_ok": False})
            self.assertEqual(inspect.call_args.kwargs, {"max_triangles": None, "allow_open": False, "check_quality": True})


class TexturePackerCapabilityTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dest = self.root / "out"
        self.dest.mkdir()
        self.atlas = {"schema": "artpipe.25d.v1", "pages": [{"image": "base.png", "size": [32, 24]}],
                      "frames": [{"page": 0, "rect": [2, 3, 8, 6]}, {"page": 0, "rect": [11, 4, 6, 8]}],
                      "pivot": [.25, .75]}

    def test_relative_atlas_references_keep_nested_source_paths_and_write_both_layouts(self):
        from capabilities.tpjson import run

        assets = self.root / "assets"
        assets.mkdir()
        (assets / "atlas.json").write_text(json.dumps(self.atlas), encoding="utf-8")
        src = self.root / "views.json"
        src.write_text('{"atlas":"assets/atlas.json"}', encoding="utf-8")
        calls = []

        def resolve(path):
            calls.append(path)
            return self.root / path

        step = {"input": "views.json", "layout": "both", "name": "idle", "image": "overridden.png"}
        result = run.run(step, self.dest, resolve, None)
        self.assertEqual(calls, ["views.json", assets / "atlas.json"])
        self.assertEqual(result, self.dest / "texturepacker.json")
        doc = json.loads(result.read_text())
        array = self.dest / "texturepacker-array.json"
        arr = json.loads(array.read_text())
        self.assertEqual(list(doc["frames"]), ["frame_0000.png", "frame_0001.png"])
        self.assertEqual([entry["filename"] for entry in arr["frames"]], list(doc["frames"]))
        self.assertEqual(doc["meta"]["image"], "overridden.png")
        self.assertEqual(doc["meta"]["size"], {"w": 32, "h": 24})
        self.assertEqual(doc["animations"], {"idle": ["frame_0000.png", "frame_0001.png"]})
        self.assertEqual(doc["frames"]["frame_0000.png"]["frame"], dict(x=2, y=3, w=8, h=6))
        self.assertEqual(run.measure(step, result), {"valid_spec": True})
        array.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            run.measure(step, result)
        result.write_text("NaN")
        with self.assertRaises(ValueError):
            run.measure(step, result)

    def test_direct_json_and_flipbooks_do_not_resolve_inactive_atlas_fields(self):
        from capabilities.tpjson import run

        flipbook = self.root / "flipbook.json"
        flipbook.write_text(json.dumps({"schema": "artpipe.flipbook.v1", "atlas_size": [32, 24], "image": "base.png",
                                        "uvs": [[0., 0., .5, .5]], "atlas": {"metadata": True}}))
        direct = self.root / "25d.json"
        direct.write_text(json.dumps(self.atlas | {"atlas": "irrelevant.json"}))
        for file, layout in [(flipbook, "array"), (direct, "hash")]:
            with self.subTest(file=file.name, layout=layout):
                step = {"input": file.name, **({"layout": "array"} if layout == "array" else {})}
                paths = []
                def resolve(path):
                    paths.append(path)
                    return self.root / path
                result = run.run(step, self.dest, resolve, None)
                self.assertEqual(paths, [file.name])
                self.assertIsInstance(json.loads(result.read_text())["frames"], list if layout == "array" else dict)
                self.assertEqual(run.measure(step, result), {"valid_spec": True})
                with self.assertRaises(ValueError):
                    run.measure({"layout": "hash" if layout == "array" else "array"}, result)
