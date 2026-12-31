import math
import sys
import struct
from pathlib import Path
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.splat import plan
from capabilities.splat.run import collider
from capabilities.splat.preview import frame, read_scan
from glbcheck import inspect_glb

# The attributes a Gaussian PLY has to carry, in the order a writer emits them.
GAUSSIAN = (("x", "float"), ("y", "float"), ("z", "float"),
            ("f_dc_0", "float"), ("f_dc_1", "float"), ("f_dc_2", "float"), ("opacity", "float"),
            ("scale_0", "float"), ("scale_1", "float"), ("scale_2", "float"),
            ("rot_0", "float"), ("rot_1", "float"), ("rot_2", "float"), ("rot_3", "float"))
WIDTH = {"float": "f", "float32": "f", "half": "e", "uchar": "B", "uint16": "H"}


def write_ply(path, rows, schema=GAUSSIAN, comment=None, count=None):
    """Write a binary little-endian Gaussian PLY holding one row per vertex."""
    header = ["ply", "format binary_little_endian 1.0"]
    header += [comment] if comment else []
    header += [f"element vertex {len(rows) if count is None else count}"]
    header += [f"property {kind} {name}" for name, kind in schema]
    header.append("end_header")
    payload = b"".join(struct.pack("<" + "".join(WIDTH[kind] for _, kind in schema), *row) for row in rows)
    Path(path).write_bytes(("\n".join(header) + "\n").encode("ascii") + payload)


def footprint(image):
    """The bounding box of the painted pixels, as (left, right, top, bottom)."""
    rows, cols = np.nonzero(np.asarray(image).sum(2) > 0)
    return int(cols.min()), int(cols.max() + 1), int(rows.min()), int(rows.max() + 1)


class SplatTests(unittest.TestCase):
    def test_splat_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.splat"
            path.write_bytes(struct.pack("<6f8B", 1, 2, 3, .25, .5, 1, 0, 255, 0, 255, 255, 128, 128, 128))
            xyz, size, rotation, rgb, opacity = read_scan(path)
            self.assertEqual(xyz.tolist(), [[1,2,3]])
            self.assertEqual(size.tolist(), [[.25,.5,1]])
            self.assertEqual(rgb.tolist(), [[0,1,0]])
            self.assertEqual(opacity.tolist(), [1])
            self.assertEqual(rotation.tolist(), [[127,0,0,0]])

    def test_splat_colour_and_alpha_are_byte_fractions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.splat"
            path.write_bytes(struct.pack("<6f8B", 1, 2, 3, .25, .5, 1, 128, 64, 32, 192, 128, 128, 128, 128))
            _, _, _, rgb, alpha = read_scan(path)
            self.assertEqual(rgb.tolist(), [[128/255, 64/255, 32/255]])
            self.assertEqual(alpha.tolist(), [192/255])

    def test_ply_scan_decodes_gaussian_attributes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.ply"
            write_ply(path, [(1, 2, 3, .7, -.7, 0., 3., 0., math.log(2), math.log(4), 1., 0., 0., 0.)])
            xyz, scale, rotation, rgb, alpha = read_scan(path)
            self.assertEqual(xyz.tolist(), [[1., 2., 3.]])
            self.assertEqual(np.round(scale, 6).tolist(), [[1., 2., 4.]])
            self.assertEqual(rotation.tolist(), [[1., 0., 0., 0.]])
            self.assertEqual(np.round(rgb, 6).tolist(), [[.697466, .302534, .5]])
            self.assertEqual(np.round(alpha, 6).tolist(), [.952574])

    def test_ply_decodes_every_supported_property_type(self):
        schema = (("x", "float32"), ("y", "float32"), ("z", "float32"),
                  ("f_dc_0", "half"), ("f_dc_1", "half"), ("f_dc_2", "half"), ("opacity", "uchar"),
                  ("scale_0", "float"), ("scale_1", "float"), ("scale_2", "float"),
                  ("rot_0", "float"), ("rot_1", "float"), ("rot_2", "float"), ("rot_3", "float"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.ply"
            write_ply(path, [(1, 2, 3, .5, -.5, .25, 255, 0., 0., 0., 1., 0., 0., 0.)], schema=schema)
            xyz, _, _, rgb, alpha = read_scan(path)
            self.assertEqual(xyz.tolist(), [[1., 2., 3.]])
            self.assertEqual(np.round(rgb, 6).tolist(), [[.641047, .358953, .570524]])
            self.assertEqual(alpha.tolist(), [1.])

    def test_ply_accepts_uint16_from_adobe_neuralcg(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.ply"
            write_ply(path, [(1, 2, 3, .7, -.7, 0., 3., 0., 0., 0., 1., 0., 0., 0., 7)],
                      schema=GAUSSIAN + (("depth", "uint16"),), comment="c Adobe NeuralCG export")
            xyz, _, _, _, _ = read_scan(path)
            self.assertEqual(xyz.tolist(), [[1., 2., 3.]])

    def test_ply_without_end_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.ply"
            path.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\n")
            with self.assertRaisesRegex(ValueError, "^Missing PLY header$"):
                read_scan(path)

    def test_ply_rejects_a_negative_vertex_count(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.ply"
            write_ply(path, [], count=-1)
            with self.assertRaisesRegex(ValueError, "^Invalid PLY size$"):
                read_scan(path)

    def test_frame_footprint_covers_the_projected_three_sigma_box(self):
        # A splat at (2, 1, 6) seen with focal 8 lands at pixel (18.67, 17.33) and paints its 3-sigma box.
        image = frame(np.array([[2., 1., 6.]]), np.stack([np.eye(3)]), np.ones((1, 3)), np.ones(1),
                      32, np.eye(3), 8.)
        self.assertEqual(footprint(image), (14, 24, 13, 22))

    def test_frame_stretches_the_footprint_along_the_splat_axes(self):
        # A splat stretched three times along its own x axis paints a footprint wider than it is tall.
        image = frame(np.array([[2., 1., 4.]]), np.stack([np.diag([3., 1., 1.])]), np.ones((1, 3)), np.ones(1),
                      32, np.eye(3), 4.)
        left, right, top, bottom = footprint(image)
        self.assertGreater(right - left, bottom - top)

    def test_frame_shears_the_footprint_away_from_the_optical_axis(self):
        # The splat sits right of and below the centre pixel, so the diagonal away from the centre is the
        # bright one: perspective pulls a splat back towards the centre as it moves away.
        image = frame(np.array([[2., 2., 4.]]), np.stack([np.eye(3)]), np.ones((1, 3)), np.ones(1),
                      32, np.eye(3), 5.)
        pixels = np.asarray(image)
        self.assertGreater(pixels[19, 19, 0], pixels[19, 17, 0])

    def test_closed_collision_and_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            points = np.array([[0,0,0], [2,0,0], [0,3,0], [0,0,4], [.1,.1,.1]])
            path = Path(folder) / "collision.glb"
            for mode in ("box", "oriented"):
                collider(points, mode, path)
                stats = inspect_glb(path)["geometry"]["topology"]
                self.assertEqual(stats["open_edges"], 0)
                self.assertEqual(stats["nonmanifold_edges"], 0)
        pixels = frame(np.array([[0,0,2], [0,0,1]]), np.stack([np.eye(3)]*2),
                       np.array([[1,0,0],[0,1,0]]), np.ones(2), 9, np.eye(3), 2)
        self.assertEqual(pixels.getpixel((4,4)), (0,255,0))

    def test_background_shows_only_through_remaining_transmission(self):
        # Red at half opacity over green at half opacity leaves a quarter for blue.
        pixels = frame(np.array([[0,0,1], [0,0,2]]), np.stack([np.eye(3)]*2),
                       np.array([[1,0,0], [0,1,0]]), np.full(2, .5), 9, np.eye(3), 1,
                       background=(0, 0, 1))
        self.assertEqual(pixels.getpixel((4,4)), (128, 64, 64))
        self.assertEqual(pixels.getpixel((0,0)), (0, 0, 255))


class SplatPlanTests(unittest.TestCase):
    def test_background_requires_auto_or_a_hex_colour(self):
        for value in ("auto", "#357aBC"):
            plan.validate({"background": value})
        for value in ("", "grey", "123456", "#abc", "#12ge00", "#ffffff80", 12, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "background"):
                plan.validate({"background": value})

    def test_file_probe_accepts_binary_gaussian_ply_and_aligned_splat_records(self):
        header = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float scale_0\nproperty float opacity\nend_header\n"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "one.PLY"
            path.write_bytes(header)
            self.assertIs(plan.accept_file("input", path), True)
            for invalid in [header.replace(b"ply", b"log", 1), header.replace(b"binary_little_endian", b"ascii"),
                            header.replace(b"scale_0", b"width"), header.replace(b"opacity", b"visible")]:
                path.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, "^Expected binary little-endian Gaussian PLY$"):
                    plan.accept_file("input", path)
            prefix = header.split(b"opacity", 1)[0]
            path.write_bytes(prefix + b" "*(8193 - len(prefix) - len(b"opacity")) + b"opacity")
            with self.assertRaisesRegex(ValueError, "^Expected binary little-endian Gaussian PLY$"):
                plan.accept_file("input", path)
            path = root / "one.SPLAT"
            path.write_bytes(struct.pack("<6f8B", 1, 2, 3, .25, .5, 1, 12, 24, 48, 255, 255, 128, 128, 128))
            self.assertIs(plan.accept_file("input", path), True)
            for size in (0, 31, 33):
                path.write_bytes(bytes(size))
                with self.assertRaisesRegex(ValueError, "^Empty or truncated splat$"):
                    plan.accept_file("input", path)
            wrong = root / "one.txt"
            wrong.write_bytes(header)
            with self.assertRaisesRegex(ValueError, "^Expected Gaussian PLY or SPLAT$"):
                plan.accept_file("input", wrong)

    def test_numeric_camera_target_and_distance_contract(self):
        self.assertIsNone(plan.validate({}))
        self.assertIsNone(plan.validate({"target": [0, -.25, 3], "distance": 1}))
        self.assertIsNone(plan.validate({"distance": .25}))
        for target in ([0, 1], [0, 1, 2, 3], [0, True, 3], [0, 1, "2"], [0, 1, float("inf")], [float("nan"), 0, 1]):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "^target requires three finite coordinates$"):
                plan.validate({"target": target})
        with self.assertRaisesRegex(ValueError, "^distance must be positive$"):
            plan.validate({"target": [0, 0, 0], "distance": 0})
