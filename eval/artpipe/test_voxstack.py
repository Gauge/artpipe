"""Offline contract, .vox codec, palette-lock, preview, and headless Blender tests for voxstack."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from blender_session import BlenderSession
import spatial
import contract  # noqa: E402
import main  # noqa: E402
import runs  # noqa: E402
import steer  # noqa: E402
import voxstack  # noqa: E402


def _no_render(*_args):
    raise AssertionError("voxstack must never call ComfyUI render")


def _make_asymmetric_volume():
    """Create a deterministic (12, 16, 16, 4) L-shaped multi-color voxel volume."""
    vol = np.zeros((12, 16, 16, 4), dtype=np.uint8)
    # Wide rectangular base along X (slices 0..5)
    vol[0:6, 6:10, 2:14, :3] = (40, 120, 210)
    vol[0:6, 6:10, 2:14, 3] = 255
    # Offset vertical fin on +X side (slices 6..11)
    vol[6:12, 5:11, 10:14, :3] = (230, 160, 45)
    vol[6:12, 5:11, 10:14, 3] = 255
    # Accent stripe
    vol[3:5, 6:10, 4:12, :3] = (210, 55, 70)
    vol[3:5, 6:10, 4:12, 3] = 255
    return vol


class VoxstackContractTests(unittest.TestCase):
    def test_explicit_boundaries_and_native_defaults(self):
        self.assertEqual(voxstack.DEFAULTS["pivot"], [0.5, 0.5])
        self.assertEqual(voxstack.DEFAULTS["margin"], 1)
        self.assertIs(voxstack.DEFAULTS["fill_interior"], True)
        self.assertEqual(voxstack.DEFAULTS["shading"], "auto")
        self.assertEqual(voxstack.DEFAULTS["preview_scale"], 4)
        defaults = voxstack._parse({"size": None, "slices": None})
        self.assertEqual((defaults["size_set"], defaults["slices_set"]), (False, False))
        explicit = voxstack._parse({"size": [7, 9], "slices": 4, "preview_squash": 0.1,
                                    "palette": ["#000000"] * 256})
        self.assertEqual([explicit[k] for k in ("slice_w", "slice_h", "slices", "slices_set")],
                         [7, 9, 4, True])
        self.assertEqual(explicit["palette_list"], ["#000000"])
        for job, message in (([], "must be a mapping"), ({"preview_angles": "0"}, "preview_angles"),
                             ({"preview_squash": 1.01}, "preview_squash")):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, message):
                voxstack.validate(job)

    def test_describe_route_and_check(self):
        spec = contract.describe()["voxstack"]
        self.assertEqual(spec["required"], ["input"])
        self.assertEqual(set(spec["fields"]), set(voxstack.FIELDS.split()))
        self.assertEqual(spec["defaults"], voxstack.DEFAULTS)

        route = steer.route("voxstack", main.KINDS, main.ROUTE)
        self.assertEqual(route["steps"], ["voxstack"])
        self.assertEqual(route["guides"], ["docs/artpipe/kinds/voxstack.md"])
        self.assertIn("pitch", route["optional"])

        chk = main.check()
        self.assertTrue(chk["ok"], chk)
        self.assertEqual(chk["errors"], {})

    def test_workflow_plan_and_backends(self):
        plan = main.plan(main.read_job("workflows/artpipe/voxstack.json"))
        self.assertTrue(plan["ok"])
        self.assertEqual([s["kind"] for s in plan["steps"]], ["lathe", "voxstack"])
        self.assertEqual(plan["needs"], ["blender"])

        # GLB input requires blender; .vox input runs pure CPU.
        glb_job = main.validate({"goal": "voxstack", "input": "$mesh"}, slots={})
        self.assertEqual(steer.resources(glb_job["steps"]), ["blender"])
        self.assertEqual(steer.runtime_packages(glb_job["steps"]), ["PIL", "numpy"])
        self.assertEqual(steer.backend({"kind": "voxstack", "input": "input/model.vox"}), "cpu")
        self.assertEqual(steer.backend({"kind": "voxstack", "input": "@prev/model.vox"}), "cpu")

    def test_validation_rejects_bad_settings(self):
        base = {"id": "stack", "kind": "voxstack", "input": "@prop"}
        bad_cases = [
            ("size", 2),
            ("size", 512),
            ("size", [32, 3]),
            ("slices", 0),
            ("slices", 300),
            ("pitch", 0),
            ("pitch", 20),
            ("pivot", [0.5, 1.5]),
            ("fit", "stretch"),
            ("margin", -1),
            ("margin", 16),  # with default size=32 -> 32 - 32 = 0 < 2
            ("fill_interior", "yes"),
            ("shading", "flat"),
            ("colors", 0),
            ("colors", 257),
            ("palette", []),
            ("palette", ["not-a-hex"]),
            ("outline", "141013"),
            ("export_vox", 1),
            ("preview", "true"),
            ("preview_angles", []),
            ("preview_scale", 0),
            ("preview_squash", 0.05),
            ("unknown_key", 123),
        ]
        prop = {"id": "prop", "kind": "lathe", "profile": [[0, 0.2], [1, 0.2]]}
        for key, value in bad_cases:
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    main.validate({"steps": [prop, {**base, key: value}]})

        with self.assertRaisesRegex(ValueError, "not both"):
            main.validate({
                "steps": [
                    prop,
                    {**base, "palette": ["#112233"], "colors": 8},
                ]
            })

    def test_palette_reference_and_outputs(self):
        doc = {
            "steps": [
                {"id": "prop", "kind": "lathe", "profile": [[0, 0.2], [1, 0.2]]},
                {"id": "src", "kind": "particles"},
                {"id": "pal", "kind": "pixelize", "input": "@src/atlas.png", "colors": 8},
                {"id": "st", "kind": "voxstack", "input": "@prop", "palette": "@pal/pixelize.json", "export_vox": True},
                {"id": "st2", "kind": "voxstack", "input": "@st/model.vox", "preview": False},
            ]
        }
        validated = main.validate(doc)
        self.assertEqual(len(validated["steps"]), 5)


class VoxCodecAndCpuTests(unittest.TestCase):
    def setUp(self):
        tmp_base = ROOT / "data/artpipe/tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        td = tempfile.TemporaryDirectory(dir=tmp_base)
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)

    def test_header_validation_and_packed_dictionary(self):
        path = self.tmp / "bad.vox"
        path.write_bytes(b"BAD!" + struct.pack("<I4sII", 150, b"MAIN", 0, 0))
        with self.assertRaisesRegex(ValueError, "invalid MagicaVoxel"):
            voxstack.check_vox_header(path)
        with self.assertRaisesRegex(ValueError, "truncated .vox string length"):
            voxstack._read_vox_string(b"abc", 0)
        packed = struct.pack("<ii3si2s", 1, 3, b"key", 2, b"42")
        self.assertEqual(voxstack._read_vox_dict(packed, 0), ({"key": "42"}, len(packed)))
        self.assertEqual(voxstack._read_vox_dict(bytes(4), 0), ({}, 4))
        self.assertEqual(voxstack._decode_vox_rotation(0xA1), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)))
        self.assertEqual(voxstack._decode_vox_rotation(0x00), ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        self.assertEqual(voxstack._decode_vox_rotation(0x06), ((0, 0, 1), (0, 1, 0), (1, 0, 0)))

    def test_default_palette_indices_decode_to_rgba(self):
        colors = {
            21: (153, 102, 255), 47: (51, 204, 204), 68: (204, 0, 204),
            78: (0, 255, 153), 90: (0, 153, 153), 160: (102, 153, 51),
            174: (0, 51, 51), 184: (102, 255, 0), 191: (51, 204, 0),
            215: (51, 0, 0), 217: (0, 0, 221), 255: (17, 17, 17),
        }
        voxels = b"".join(bytes((x, 0, 0, index)) for x, index in enumerate(colors))
        children = voxstack._vox_chunk(b"SIZE", struct.pack("<III", len(colors), 1, 1))
        children += voxstack._vox_chunk(b"XYZI", struct.pack("<I", len(colors)) + voxels)
        path = self.tmp / "palette.vox"
        path.write_bytes(b"VOX " + struct.pack("<I", 150) + voxstack._vox_chunk(b"MAIN", children=children))
        loaded, meta = voxstack.read_vox(path)
        self.assertEqual(meta, {"version": 150, "models": 1, "native_size": [len(colors), 1, 1]})
        np.testing.assert_array_equal(loaded[0, 0], [(*rgb, 255) for rgb in colors.values()])

    def test_write_vox_dimension_limit_includes_256(self):
        path = self.tmp / "wide.vox"
        for axis in range(3):
            shape = [1, 1, 1, 4]
            shape[axis] = 256
            voxels = np.zeros(shape, np.uint8)
            voxels[(0, 0, 0)] = (10, 20, 30, 255)
            voxels[tuple(n - 1 for n in shape[:3])] = (40, 50, 60, 255)
            voxstack.write_vox(path, voxels)
            np.testing.assert_array_equal(voxstack.read_vox(path)[0], voxels)
            with self.assertRaisesRegex(ValueError, "supports dimensions up to 256"):
                voxstack.write_vox(path, np.pad(voxels, [(0, 1 if i == axis else 0) for i in range(4)]))

    def test_cubic_resample_preserves_scale_in_three_axes(self):
        voxels = np.zeros((2, 1, 2, 4), np.uint8)
        voxels[..., 3] = 255
        voxels[:, 0, :, 0] = [[10, 20], [30, 40]]
        expected = np.zeros((5, 4, 6, 4), np.uint8)
        expected[:4, 1:3, 1:5] = voxels.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
        np.testing.assert_array_equal(voxstack._resample_volume(voxels, 5, 4, 6, margin=1, fit="cubic"), expected)

    def test_shrinking_keeps_a_thin_wall_closed(self):
        voxels = np.zeros((30, 30, 30, 4), np.uint8)
        voxels[13, :, :] = (200, 90, 10, 255)
        small = voxstack._resample_volume(voxels, 9, 11, 11)
        np.testing.assert_array_equal(small[..., 3].any(axis=0), np.ones((11, 11), bool))
        self.assertEqual(int((small[..., 3] > 0).sum()), 121)
        self.assertEqual(set(map(tuple, small[small[..., 3] > 0])), {(200, 90, 10, 255)})

    def test_one_coloured_models_are_shaded(self):
        voxels = np.zeros((6, 6, 6, 4), np.uint8)
        voxels[1:5, 1:5, 1:5] = (200, 90, 10, 255)
        self.assertTrue(voxstack._one_coloured(voxels))
        voxels[1:5, 1:3, 1:5] = (20, 90, 210, 255)
        self.assertFalse(voxstack._one_coloured(voxels))

    def test_shading_preserves_occupancy_and_accounts_for_neighbor_height(self):
        voxels = np.zeros((3, 2, 4, 4), np.uint8)
        occupied = ([0, 1, 2], [0, 0, 1], [0, 0, 3])
        voxels[occupied] = (180, 100, 10, 255)
        expected = np.zeros_like(voxels)
        expected[occupied] = [(166, 92, 8, 255), (177, 98, 10, 255), (185, 103, 11, 255)]
        np.testing.assert_array_equal(voxstack._shade_vox_volume(voxels), expected)

    def test_preview_panels_preserve_color_order_pitch_and_gutter(self):
        voxels = np.zeros((3, 2, 4, 4), np.uint8)
        voxels[0, 0, 0] = (255, 0, 0, 255)
        voxels[1, 0, 0] = (0, 255, 0, 255)
        voxels[2, 1, 3] = (0, 0, 255, 255)
        report = voxstack._render_previews(voxels, self.tmp, angles=[0, 90],
                                           pitch=2, pivot=(0.25, 0.5), squash=1, scale=1)
        self.assertEqual(report["panel_size"], {"w": 16, "h": 20})
        self.assertEqual(report["squash"], 1)
        expected = np.zeros((20, 16, 4), np.uint8)
        expected[8:10, 7] = (0, 255, 0, 255)
        expected[10:12, 7] = (255, 0, 0, 255)
        expected[8, 10] = (0, 0, 255, 255)
        with Image.open(self.tmp / report["angles"][0]["file"]) as first:
            np.testing.assert_array_equal(np.asarray(first), expected)
        with Image.open(self.tmp / report["angles"][1]["file"]) as second:
            with Image.open(self.tmp / report["sheet"]) as sheet:
                np.testing.assert_array_equal(np.asarray(sheet),
                                              np.concatenate([expected, np.zeros((20, 2, 4), np.uint8), second], axis=1))

    def test_vox_round_trip_exact(self):
        vol = _make_asymmetric_volume()
        vox_path = self.tmp / "model.vox"
        info = voxstack.write_vox(vox_path, vol)
        self.assertEqual(info["size"], [16, 16, 12])
        self.assertEqual(info["palette_colors"], 3)
        self.assertEqual(voxstack.check_vox_header(vox_path), 150)

        loaded, meta = voxstack.read_vox(vox_path)
        self.assertEqual(meta["native_size"], [16, 16, 12])
        np.testing.assert_array_equal(loaded, vol)

    def test_vox_shape_and_occupancy_across_volumes(self):
        for i, shape in enumerate(((1, 1, 1), (2, 2, 8), (3, 7, 1), (5, 2, 4),
                                   (6, 5, 6), (7, 6, 2), (8, 5, 8), (9, 7, 8))):
            with self.subTest(shape=shape):
                z, y, x = np.indices(shape)
                mask = (x + 2 * y + 3 * z) % (i % 4 + 1) == 0
                volume = np.zeros((*shape, 4), dtype=np.uint8)
                volume[mask] = [35, 180, 220, 255]
                path = self.tmp / f"shape-{i}.vox"
                voxstack.write_vox(path, volume, seed=i)
                loaded, _ = voxstack.read_vox(path)
                np.testing.assert_array_equal(loaded, volume)

    def test_vox_quantizes_over_255_colors(self):
        # 16*16*2 = 512 distinct RGB colors
        vol = np.zeros((2, 16, 16, 4), dtype=np.uint8)
        idx = np.arange(512).reshape(2, 16, 16)
        vol[:, :, :, 0] = (idx * 7) % 256
        vol[:, :, :, 1] = (idx * 19) % 256
        vol[:, :, :, 2] = (idx * 37) % 256
        vol[:, :, :, 3] = 255
        vox_path = self.tmp / "many.vox"
        info = voxstack.write_vox(vox_path, vol, seed=17)
        self.assertLessEqual(info["palette_colors"], 255)
        loaded, _ = voxstack.read_vox(vox_path)
        self.assertEqual(loaded.shape, vol.shape)
        self.assertEqual(int((loaded[:, :, :, 3] == 255).sum()), 512)

    def test_vox_default_palette_and_scene_graph(self):
        # Build a minimal 2-model .vox with nTRN/nGRP/nSHP and NO RGBA chunk (uses default palette).
        def chunk(cid, content=b"", children=b""):
            return cid + struct.pack("<II", len(content), len(children)) + content + children

        def vstr(s):
            b = s.encode("utf-8")
            return struct.pack("<i", len(b)) + b

        def vdict(d):
            out = struct.pack("<i", len(d))
            for k, v in d.items():
                out += vstr(k) + vstr(v)
            return out

        m0 = chunk(b"SIZE", struct.pack("<III", 2, 2, 2)) + chunk(b"XYZI", struct.pack("<IBBBB", 1, 0, 0, 0, 1))
        m1 = chunk(b"SIZE", struct.pack("<III", 2, 2, 2)) + chunk(b"XYZI", struct.pack("<IBBBB", 1, 0, 0, 0, 2))
        ntrn0 = chunk(b"nTRN", struct.pack("<i", 0) + vdict({}) + struct.pack("<iiii", 1, -1, -1, 1) + vdict({}))
        ngrp1 = chunk(b"nGRP", struct.pack("<i", 1) + vdict({}) + struct.pack("<iii", 2, 2, 4))
        ntrn2 = chunk(b"nTRN", struct.pack("<i", 2) + vdict({}) + struct.pack("<iiii", 3, -1, -1, 1) + vdict({"_t": "0 0"}))
        nshp3 = chunk(b"nSHP", struct.pack("<i", 3) + vdict({}) + struct.pack("<ii", 1, 0) + vdict({}))
        ntrn4 = chunk(b"nTRN", struct.pack("<i", 4) + vdict({}) + struct.pack("<iiii", 5, -1, -1, 1) + vdict({"_t": "4 0 2"}))
        nshp5 = chunk(b"nSHP", struct.pack("<i", 5) + vdict({}) + struct.pack("<ii", 1, 1) + vdict({}))
        raw = b"VOX " + struct.pack("<I", 150) + chunk(b"MAIN", b"", m0 + m1 + ntrn0 + ngrp1 + ntrn2 + nshp3 + ntrn4 + nshp5)
        vox_path = self.tmp / "scene.vox"
        vox_path.write_bytes(raw)

        loaded, meta = voxstack.read_vox(vox_path)
        self.assertEqual(meta["models"], 2)
        self.assertEqual(int((loaded[:, :, :, 3] == 255).sum()), 2)
        self.assertEqual(loaded.shape[2], 5)  # x spans 0..4 -> width 5
        self.assertEqual(loaded.shape[0], 3)  # z spans 0..2 -> height 3
        self.assertEqual(meta["native_size"], [5, 1, 3])
        self.assertEqual(loaded[0, 0, 0].tolist(), [255, 255, 255, 255])
        self.assertEqual(loaded[2, 0, 4].tolist(), [204, 255, 255, 255])

        for offset in (511, 512):
            wide_node = chunk(b"nTRN", struct.pack("<i", 4) + vdict({}) +
                              struct.pack("<iiii", 5, -1, -1, 1) + vdict({"_t": f"{offset} 0 2"}))
            vox_path.write_bytes(b"VOX " + struct.pack("<I", 150) +
                                 chunk(b"MAIN", b"", m0 + m1 + ntrn0 + ngrp1 + ntrn2 + nshp3 + wide_node + nshp5))
            if offset == 511:
                self.assertEqual(voxstack.read_vox(vox_path)[1]["native_size"], [512, 1, 3])
            else:
                with self.assertRaisesRegex(ValueError, "exceed supported 512"):
                    voxstack.read_vox(vox_path)

    def test_glb_accepts_data_uris_and_rejects_external_resources(self):
        source = self.tmp / "source.glb"
        dest = self.tmp / "glb"

        def voxelize(target, script):
            self.assertEqual(script, "voxstack_scene.py")
            self.assertEqual(json.loads((target / "voxstack_job.json").read_text())["shading"], "lit")
            np.save(target / "voxels.npy", np.array([[[[1, 2, 3, 255]]]], dtype=np.uint8))
            (target / "geometry.json").write_text("{}")

        with mock.patch.object(spatial, "run_blender", side_effect=voxelize) as blender:
            with mock.patch.object(spatial, "glb_info", return_value={"images": [{"uri": "data:image/png;base64,AA=="}]}):
                result = voxstack.voxstack({"input": "source.glb", "preview": False}, dest, lambda _: source, _no_render)
                with Image.open(result) as strip:
                    self.assertEqual(strip.getpixel((0, 0)), (1, 2, 3, 255))
            with mock.patch.object(spatial, "glb_info", return_value={"images": [{"uri": "texture.png"}]}):
                with self.assertRaisesRegex(ValueError, "self-contained GLB"):
                    voxstack.voxstack({"input": "source.glb"}, dest, lambda _: source, _no_render)
            blender.assert_called_once_with(dest, "voxstack_scene.py")

    def test_vox_input_palette_lock_outline_and_previews(self):
        vol = _make_asymmetric_volume()
        src = self.tmp / "input.vox"
        voxstack.write_vox(src, vol)
        dest = self.tmp / "out"
        pal = ["#1b1b2f", "#e43f5a", "#f5d76e"]
        strip_path = voxstack.voxstack(
            {
                "kind": "voxstack",
                "input": str(src),
                "size": 16,
                "slices": 12,
                "pitch": 1.5,
                "pivot": [0.5, 0.5],
                "shading": "lit",
                "palette": pal,
                "outline": "#141013",
                "export_vox": True,
                "preview": True,
                "preview_angles": [0, 45, 90],
                "preview_scale": 2,
                "preview_squash": 0.75,
                "seed": 17,
            },
            dest,
            lambda p: Path(p),
            _no_render,
        )
        self.assertEqual(strip_path, dest / "strip.png")
        with Image.open(strip_path) as im:
            self.assertEqual(im.size, (16 * 12, 16))
            arr = np.asarray(im, dtype=np.uint8)
        self.assertTrue(set(np.unique(arr[:, :, 3]).tolist()) <= {0, 255})
        self.assertTrue(np.all(arr[arr[:, :, 3] == 0] == 0))

        allowed = {tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in (*pal, "#141013")}
        used_rgb = {tuple(c) for c in arr[arr[:, :, 3] == 255][:, :3].tolist()}
        self.assertTrue(used_rgb.issubset(allowed), f"unexpected colors {used_rgb - allowed}")

        meta = json.loads((dest / "stack.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["slice_count"], 12)
        self.assertEqual(meta["pitch"], 1.5)
        self.assertEqual(meta["pivot"], [0.5, 0.5])
        self.assertEqual(meta["voxels"]["occupied"], int(np.count_nonzero(arr[..., 3])))
        self.assertTrue(meta["palette_lock"]["enabled"])
        self.assertTrue((dest / "model.vox").is_file())
        self.assertTrue((dest / "preview.png").is_file())

        masks = {}
        for ang, slug in ((0, "000"), (45, "045"), (90, "090")):
            p = dest / "previews" / f"angle_{slug}.png"
            self.assertTrue(p.is_file())
            with Image.open(p) as im:
                alpha = np.asarray(im.getchannel("A"), dtype=np.uint8) > 0
            self.assertGreater(int(alpha.sum()), 0)
            masks[ang] = alpha
        self.assertFalse(np.array_equal(masks[0], masks[45]))
        self.assertFalse(np.array_equal(masks[45], masks[90]))
        self.assertFalse(np.array_equal(masks[0], masks[90]))


class VoxstackBlenderTests(unittest.TestCase):
    def test_real_lathe_to_16x32x32_strip_json_and_previews(self):
        lantern = json.loads((ROOT / "workflows/artpipe/lathe-lantern.json").read_text(encoding="utf-8"))["steps"][0]
        job = {
            "name": "voxstack-eval",
            "seed": 42,
            "steps": [
                {**lantern, "id": "prop", "height": 0.5, "sides": 32},
                {
                    "id": "stack",
                    "kind": "voxstack",
                    "input": "@prop",
                    "size": 32,
                    "slices": 16,
                    "pitch": 1.0,
                    "pivot": [0.5, 0.5],
                    "colors": 16,
                    "export_vox": True,
                    "preview": True,
                    "preview_angles": [0, 45, 90],
                    "preview_scale": 4,
                },
            ],
        }
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        workspace = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        session = BlenderSession(root)
        self.addCleanup(session.close)
        with (mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe", api=_no_render),
              mock.patch.object(spatial, "run_blender", session.run)):
            result = main.run(job)
        self.assertTrue(result["ok"], result)

        strip_path = root / result["results"]["stack"]
        step_dir = strip_path.parent
        run_dir = step_dir.parent
        self.assertEqual(run_dir.parent, root / "output/artpipe")

        # Verify 512x32 horizontal strip
        with Image.open(strip_path) as im:
            self.assertEqual(im.mode, "RGBA")
            self.assertEqual(im.size, (512, 32))
            strip_arr = np.asarray(im, dtype=np.uint8)
        self.assertTrue(set(np.unique(strip_arr[:, :, 3]).tolist()) <= {0, 255})

        # Verify stack.json schema and non-empty interior slices
        stack_json = json.loads((step_dir / "stack.json").read_text(encoding="utf-8"))
        self.assertEqual(stack_json["format"], "artpipe.voxstack.v1")
        self.assertEqual(stack_json["strip"], "strip.png")
        self.assertEqual(stack_json["strip_size"], {"w": 512, "h": 32})
        self.assertEqual(stack_json["slice_size"], {"w": 32, "h": 32})
        self.assertEqual(stack_json["slice_count"], 16)
        self.assertEqual(stack_json["pitch"], 1.0)
        self.assertEqual(stack_json["pivot"], [0.5, 0.5])
        self.assertEqual(len(stack_json["slices"]), 16)

        for idx in range(1, 15):
            entry = stack_json["slices"][idx]
            self.assertGreater(entry["opaque_pixels"], 0, f"interior slice {idx} was empty")
            sl_arr = strip_arr[:, idx * 32 : (idx + 1) * 32]
            self.assertEqual(int((sl_arr[:, :, 3] == 255).sum()), entry["opaque_pixels"])
            self.assertTrue((step_dir / entry["file"]).is_file())
        # Solid interior check: central slice (index 5, inside lantern body/chamber) has center pixel filled.
        mid_slice = strip_arr[:, 5 * 32 : 6 * 32]
        self.assertEqual(int(mid_slice[16, 16, 3]), 255, "expected solid interior fill at center of lantern body")

        # Verify palette lock via pixelize
        self.assertTrue(stack_json["palette_lock"]["enabled"])
        self.assertLessEqual(stack_json["palette_lock"]["colors_used"], 16)

        # Verify non-blank previews at 0, 45, 90 degrees whose silhouettes differ
        self.assertTrue((step_dir / "preview.png").is_file())
        silhouettes = {}
        for angle, slug in ((0, "000"), (45, "045"), (90, "090")):
            p = step_dir / "previews" / f"angle_{slug}.png"
            self.assertTrue(p.is_file(), f"missing preview {p}")
            with Image.open(p) as im:
                self.assertEqual(im.mode, "RGBA")
                mask = np.asarray(im.getchannel("A"), dtype=np.uint8) > 0
            self.assertGreater(int(mask.sum()), 100, f"preview at {angle} deg is blank")
            silhouettes[angle] = mask

        for a, b in ((0, 45), (45, 90), (0, 90)):
            diff = int(np.logical_xor(silhouettes[a], silhouettes[b]).sum())
            union = int(np.logical_or(silhouettes[a], silhouettes[b]).sum())
            self.assertGreater(diff / max(union, 1), 0.05, f"silhouettes at {a} and {b} deg did not differ enough")

        # Verify .vox export round-trips cleanly
        vox_path = step_dir / "model.vox"
        self.assertTrue(vox_path.is_file())
        loaded, _ = voxstack.read_vox(vox_path)
        self.assertEqual(loaded.shape, (16, 32, 32, 4))
        rebuilt_strip = np.concatenate([loaded[i] for i in range(16)], axis=1)
        np.testing.assert_array_equal(rebuilt_strip, strip_arr)

        # Verify runs.Run.bundle stages strip.png, stack.json, and model.vox
        record = runs.Run(root, result["manifest"], home=root)
        bundled = record.bundle(["stack"])
        staged = set(json.loads((root / bundled["review"]).read_text(encoding="utf-8"))["assets"][0]["files"])
        self.assertEqual(staged, {"strip.png", "stack.json", "model.vox"})


if __name__ == "__main__":
    unittest.main()
