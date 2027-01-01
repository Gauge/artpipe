"""Unit tests for workbench/relief.py: vector text outlines, engraver single-copy tracing & repetition,
burnt-out glare exclusion, untraceable clarity gate, analytic threads/knurling, shape-only master-to-light
normal baking, RNM identity (no dark boxes), crease-aware flat normals, feature-adaptive triangle budgets,
colour-vs-shape discrimination and de-shading."""
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "tools/artpipe"),
    str(ROOT / "tools/artpipe/workbench"),
    str(ROOT / "tools/artpipe/workbench/inside"),
]

from capabilities.retexture import mesh as retex_mesh
import glb_maps
import glbcheck
import quads as q
from spatial import GLBuffer
from workbench import relief
from workbench.sight import Sight, from_glb


def _unwrapped_box(size, at=(0, 0, 0)):
    """Closed 6-face box with non-overlapping UV tiles (12 triangles, 0 open edges)."""
    hx, hy, hz = (v / 2.0 for v in size)
    cx, cy, cz = at
    face_verts = [
        [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
        [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)],
        [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
        [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)],
        [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
        [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)],
    ]
    tw, th = 1.0 / 3.0, 0.5
    pad_u, pad_v = tw * 0.06, th * 0.06
    points, faces, uv = [], [], []
    for i, quad in enumerate(face_verts):
        base = len(points)
        points.extend([(cx + x, cy + y, cz + z) for x, y, z in quad])
        faces.append((base, base + 1, base + 2, base + 3))
        col, row = i % 3, i // 3
        u0, u1 = col * tw + pad_u, (col + 1) * tw - pad_u
        v0, v1 = row * th + pad_v, (row + 1) * th - pad_v
        uv.append(((u0, v1), (u1, v1), (u1, v0), (u0, v0)))
    return q.mesh(points, faces, uv)


def _make_box_glb(folder, color_img=None, name="plate"):
    maps_dir = folder / f"{name}_maps"
    maps_dir.mkdir(exist_ok=True)
    if color_img is None:
        color_img = Image.new("RGB", (512, 512), (140, 140, 140))
    color_img.save(maps_dir / "color.png")
    Image.new("RGB", (512, 512), (255, 110, 40)).save(maps_dir / "orm.png")
    Image.new("RGB", (512, 512), (128, 128, 255)).save(maps_dir / "normal.png")
    glb = folder / f"{name}.glb"
    q.write(
        glb,
        {name: _unwrapped_box((40.0, 12.0, 40.0), at=(0.0, 0.0, 20.0))},
        {name: {"maps": str(maps_dir), "metal": 1.0, "rough": 1.0}},
    )
    return glb


def _make_cylinder_glb(folder, color_img=None, name="shaft"):
    maps_dir = folder / f"{name}_maps"
    maps_dir.mkdir(exist_ok=True)
    if color_img is None:
        color_img = Image.new("RGB", (512, 512), (160, 155, 150))
    color_img.save(maps_dir / "color.png")
    Image.new("RGB", (512, 512), (255, 100, 220)).save(maps_dir / "orm.png")
    Image.new("RGB", (512, 512), (128, 128, 255)).save(maps_dir / "normal.png")
    cyl = q.turned([(0, 0), (14, 0), (14, 50), (0, 50)], 40)
    glb = folder / f"{name}.glb"
    q.write(glb, {name: cyl}, {name: {"maps": str(maps_dir), "metal": 1.0, "rough": 1.0}})
    return glb


def _draw_printed_flower_patch(size=256):
    img = np.full((size, size, 3), (235, 230, 220), np.uint8)
    cx, cy = size // 2, size // 2
    for ang in (35, 145, 225, 325):
        rad = math.radians(ang)
        cv2.ellipse(img, (int(cx + 52 * math.cos(rad)), int(cy + 52 * math.sin(rad))), (24, 10), ang, 0, 360, (55, 130, 62), -1)
    for k in range(6):
        rad = math.radians(k * 60)
        cv2.circle(img, (int(cx + 28 * math.cos(rad)), int(cy + 28 * math.sin(rad))), 18, (215, 72, 118), -1)
    cv2.circle(img, (cx, cy), 12, (235, 195, 55), -1)
    return img.astype(np.float32)


def _draw_engraved_flower_patch(size=256):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5
    h = np.zeros((size, size), np.float32)
    for k in range(6):
        rad = math.radians(k * 60)
        px, py = cx + 34.0 * math.cos(rad), cy + 34.0 * math.sin(rad)
        h = np.maximum(h, np.clip(1.0 - np.hypot(xx - px, yy - py) / 18.0, 0.0, 1.0) ** 0.7)
    h = np.maximum(h, np.clip(1.0 - np.hypot(xx - cx, yy - cy) / 14.0, 0.0, 1.0) ** 0.7)
    h = cv2.GaussianBlur(h, (0, 0), 1.5)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
    shade = np.clip(0.94 + 0.22 * h - 1.3 * gx - 1.3 * gy, 0.58, 1.25)
    base = np.array([182.0, 148.0, 102.0], np.float32)
    return np.clip(base[None, None, :] * shade[..., None], 0, 255).astype(np.float32)


def _draw_ambiguous_mono_patch(size=256):
    img = np.full((size, size, 3), 155, np.uint8)
    cv2.circle(img, (size // 2, size // 2), 34, (118, 118, 118), -1)
    cv2.circle(img, (size // 2, size // 2), 18, (155, 155, 155), -1)
    return img.astype(np.float32)


class ReliefTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_16_bit_grayscale_keeps_relief_reference_contrast(self):
        path = self.dir / "gray.png"
        Image.fromarray(np.array([[4096, 32768]], np.uint16)).save(path)
        camera = Sight(0, 0, 0, 1., [0, 0, 0], [1, .5])
        loaded, = relief._load_views_list([{"image": path.name, **camera.told()}], self.dir)
        np.testing.assert_array_equal(loaded["arr"][0], [[16, 16, 16, 255], [128, 128, 128, 255]])

    def test_preview_images_cannot_supply_relief_evidence(self):
        for name in ("front", "made up", "close", "close preview"):
            Image.new("RGBA", (4, 4), (12, 64, 255, 255)).save(self.dir / f"{name}.png")
        camera = {"yaw": 0, "pitch": 0, "scale": 2000, "centre": [0, 0]}
        sheet = {"views": [{"name": "front", "image": "front.png", **camera},
                           {"name": "made up", "image": "made up.png", "reference": False, **camera}],
                 "details": [{"name": "close", "standard": "close.png", "camera": camera},
                             {"name": "close preview", "standard": "close preview.png", "camera": camera,
                              "reference": False}]}
        entries = relief._normalize_view_entries(sheet, self.dir)
        self.assertEqual([v["name"] for v in relief._load_views_list(entries, self.dir)], ["front", "close"])

    def test_image_box_uses_the_selected_view_dimensions(self):
        points = np.array([[-4., 0., -3.], [4., 0., -3.], [4., 0., 3.], [-4., 0., 3.]])
        normals = np.tile([0., -1., 0.], (4, 1))
        camera = {"name": "close", "yaw": 0, "pitch": 0, "scale": 2000,
                  "centre": [0, 0], "size": [64, 32]}
        frame = relief.build_frame({"type": "image", "view": "close", "box": [23, 9, 41, 23]},
                                   points, normals, views={"size": [1024, 1024], "views": [camera]})
        np.testing.assert_allclose(frame.origin, [0, 0, 0])
        self.assertEqual((frame.width_mm, frame.height_mm), (9., 7.))

    def test_long_inline_svg_path_is_parsed_without_a_filesystem_lookup(self):
        path_data = "M 0 0 " + " ".join(f"L {i} {i % 3}" for i in range(1, 100))
        (points, closed), = relief._svg_spec_to_mm(path_data, 12, 4, base_dir=self.dir)
        self.assertEqual(len(points), 100)
        self.assertFalse(closed)
        self.assertAlmostEqual(np.ptp(points[:, 0]), 12.)

    def test_group_transform_cannot_be_silently_ignored_for_a_relief_svg(self):
        source = self.dir / "ornament shape.svg"
        source.write_text('<svg viewBox="0 0 20 10"><g transform="translate(10 0)">'
                          '<path d="M 0 0 L 5 0 L 5 5 Z"/></g></svg>')
        with self.assertRaisesRegex(ValueError, "flatten.*transform"):
            relief._svg_spec_to_mm(source.name, 20, 10, base_dir=self.dir)
        source.write_text('<svg viewBox="0 0 20 10"><path d="M 10 0 L 15 0 L 15 5 Z"/></svg>')
        (points, closed), = relief._svg_spec_to_mm(source.name, 20, 10, base_dir=self.dir)
        self.assertTrue(closed)
        np.testing.assert_allclose(points[:, 0], [0., 5., 5., 0.])

    def test_threads_refuse_partial_starts_and_close_at_the_cylindrical_seam(self):
        frame = relief.build_frame({"type": "cylindrical", "axis": "Z", "r": [9, 11],
                                    "z": [-2, 2], "radius_ref": 10},
                                   np.array([[10, 0, 0], [-10, 0, 0]]), None)
        theta = np.array([-math.pi + 1.e-8, math.pi - 1.e-8])
        points = np.column_stack((10*np.cos(theta), 10*np.sin(theta), [.75, .75]))
        with self.assertRaisesRegex(ValueError, r"starts=1.*starts=2"):
            relief._eval_thread_height(frame, points, pitch_mm=3, angle_deg=5, depth_mm=1)
        with self.assertRaisesRegex(ValueError, r"starts=2.*starts=3"):
            relief._eval_thread_height(frame, points, pitch_mm=3, starts=2.25, depth_mm=1)
        with self.assertRaisesRegex(ValueError, r"starts=1.*starts=2"):
            relief._eval_thread_height(frame, points, pitch_mm=3, starts=1.00000001, depth_mm=1)
        closed = relief._eval_thread_height(frame, points, pitch_mm=3, starts=2, depth_mm=1)
        np.testing.assert_allclose(closed[0], closed[1], atol=1.e-7)
        angle = math.degrees(math.atan2(6, 20*math.pi))
        np.testing.assert_allclose(
            relief._eval_thread_height(frame, points, pitch_mm=3, angle_deg=angle, depth_mm=1), closed)

    def test_relief_detail_uses_whole_model_visibility(self):
        path = self.dir / "top.png"
        Image.new("RGBA", (24, 24), (65, 110, 160, 255)).save(path)
        y, x = np.mgrid[-4:4, -4:4] + .25
        patch_points = np.dstack((x, y, np.zeros_like(x)))
        normals = np.broadcast_to([0, 0, 1.], patch_points.shape)
        plane = np.array([[-6., -6., 0.], [6., -6., 0.], [6., 6., 0.], [-6., 6., 0.]])
        target = plane[[[0, 1, 2], [0, 2, 3]]]
        # The thin cover is closer than one native pixel expressed in millimetres.
        cover = target + [0, 0, .04]
        for distance in (None, 60.):
            with self.subTest(distance=distance):
                camera = Sight(0, 90, 0, 1., [0, 0, 0], [12, 12], distance, (24, 24))
                entry = {"image": path.name, **camera.told()}
                visible = relief._load_views_list([entry], self.dir, scene_triangles=target)
                covered = relief._load_views_list([entry], self.dir, scene_triangles=np.concatenate((target, cover)))
                self.assertEqual(relief._sample_cell_from_views(patch_points, normals, visible)[1].sum(), 64)
                self.assertIsNone(relief._sample_cell_from_views(patch_points, normals, covered))

    def test_covered_traced_relief_keeps_the_input_and_reports_unchecked(self):
        source = self.dir / "covered.glb"
        target = _unwrapped_box((12, 12, 2))
        q.write(source, {"panel": target, "cover": q.placed(target, (0, 0, 4))})
        picture = self.dir / "top.png"
        Image.new("RGBA", (24, 24), (65, 110, 160, 255)).save(picture)
        camera = Sight(0, 90, 0, 1., [0, 0, 0], [12, 12], size=(24, 24))
        sheet = self.dir / "sheet.json"
        sheet.write_text(json.dumps({"views": [{"image": picture.name, **camera.told()}]}))
        feature = {"part": "panel", "kind": "ornament", "depth_mm": .3, "force": True,
                   "area": {"center": [0, 0, 1], "size": [6, 6], "normal": "Z"}}
        report = relief.run(source, feature, self.dir / "unchecked", views_path=sheet)
        row, = report["features"]
        self.assertEqual(row["status"], "not checked")
        self.assertGreater(row["photo_coverage"]["unverified_samples_by_view"]["top"], 0)
        self.assertEqual(Path(report["master"]).read_bytes(), source.read_bytes())
        self.assertEqual(Path(report["light"]).read_bytes(), source.read_bytes())

    def test_oversized_svg_is_refused_before_allocating_a_stroke_raster(self):
        frame = relief.build_frame({"center": [0, 0, 0], "size": [300, 300], "normal": "Z"},
                                   np.zeros((3, 3)), None)
        feature = {"trace_mode": "stroke", "svg_path": "M 0 0 L 10 10", "stroke_width_mm": 5.}
        with patch.object(relief, "_polylines_to_stroke_profile", side_effect=AssertionError("allocated raster")):
            with self.assertRaisesRegex(ValueError, "estimated.*triangles.*raster.*limit"):
                relief._build_engraver_ornament(np.zeros((8, 8, 3)), np.ones((8, 8), bool),
                                               frame, feature, .2, "sunk", 0.)

    def test_svg_triangle_estimate_can_simplify_with_a_given_mm_tolerance(self):
        x = np.linspace(-1., 1., 1200)
        paths = [(np.column_stack((x, .005*np.sin(10*x))), False)]
        with self.assertRaisesRegex(ValueError, "estimated.*triangles.*500"):
            relief._prepare_svg_tile(paths, 2., 1., .2, False, {"max_tris": 500}, 12, 1)
        simplified, _, budget = relief._prepare_svg_tile(paths, 2., 1., .2, False,
                                                        {"max_tris": 500, "simplify_mm": .02}, 12, 1)
        self.assertEqual(len(simplified[0][0]), 2)
        self.assertLessEqual(budget["estimated_triangles"], 500)
        self.assertLess(np.max(np.abs(paths[0][0][:, 1] - simplified[0][0][0, 1])), .02)

    def test_relief_previews_use_the_last_applied_parts_atlas(self):
        source = self.dir / "panels.glb"
        box = _unwrapped_box((8, 6, 4))
        q.write(source, {"left": box, "right": q.placed(box, (10, 0, 0))},
                {"left": {"color": "#ff0000"}, "right": {"color": "#0000ff"}})

        def feature_result(feature, state):
            part = feature["part"]
            if part == "right":
                state["height_preview"] = Image.new("L", (2, 2), 143)
                return {"part": part, "status": "applied"}
            return {"part": part, "status": "not checked"}

        with patch.object(relief, "_apply_one_feature", side_effect=feature_result):
            report = relief.run(source, {"features": [{"part": "right"}, {"part": "left"}]}, self.dir / "out")
        with Image.open(report["color"]) as colour:
            self.assertEqual(colour.getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(report["preview"], {"part": "right", "atlas": 1})

    def test_relief_outside_the_part_does_not_report_applied(self):
        path = self.dir / "block.glb"
        q.write(path, {"block": _unwrapped_box((12, 10, 6))})
        feature = {"part": "block", "kind": "knurling", "pitch_mm": 3., "depth_mm": .3,
                   "area": {"center": [0, -100, 0], "size": [6, 6], "normal": "-Y"}}
        report = relief.run(path, feature, self.dir / "out")
        row, = report["features"]
        self.assertEqual(row["status"], "not checked")
        self.assertIn("area", row["reason"])
        self.assertEqual(row["displaced_vertices"], 0)
        self.assertEqual(report["parts"], {})
        for artifact in ("master", "light"):
            self.assertEqual(Path(report[artifact]).read_bytes(), path.read_bytes())

    def test_relief_protects_an_existing_take_before_export(self):
        source = self.dir / "master.glb"
        q.write(source, {"block": _unwrapped_box((12, 10, 6))})
        accepted = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "empty output folder"):
            relief.run(source, {"features": []}, self.dir)
        self.assertEqual(source.read_bytes(), accepted)

    def test_relief_rejects_unprepared_target_before_rewriting_mesh(self):
        source = self.dir / "prepared.glb"
        q.write(source, {"block": _unwrapped_box((12, 10, 6))})
        feature = {"part": "block", "kind": "knurling", "pitch_mm": 3., "depth_mm": .3,
                   "max_tris": 12, "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0],
                                           "z": [-5, 5], "r": [1, 20]}}
        for missing in ("material", "TEXCOORD_0"):
            with self.subTest(missing=missing):
                doc, blob, _ = glbcheck._parse_glb_container(source)
                primitive = doc["meshes"][0]["primitives"][0]
                (primitive if missing == "material" else primitive["attributes"]).pop(missing)
                buffer = GLBuffer()
                buffer.data, buffer.views = bytearray(blob), doc["bufferViews"]
                bare = self.dir / f"without {missing}.glb"
                buffer.write(bare, doc)
                output = self.dir / f"output {missing}"
                with patch.object(relief, "_apply_one_feature", side_effect=RuntimeError("passed preflight")):
                    with self.assertRaisesRegex(ValueError, "block.*unwrap.*material"):
                        relief.run(bare, feature, output)
                self.assertFalse(output.exists())

    def test_relief_rejects_vertex_data_that_would_be_left_at_the_old_count(self):
        source = self.dir / "prepared.glb"
        q.write(source, {"block": _unwrapped_box((12, 10, 6))})
        doc, blob, _ = glbcheck._parse_glb_container(source)
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]
        attrs["TEXCOORD_1"] = attrs["TEXCOORD_0"]
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(blob), doc["bufferViews"]
        two_uv_sets = self.dir / "two UV sets.glb"
        buffer.write(two_uv_sets, doc)
        with patch.object(relief, "_apply_one_feature", side_effect=RuntimeError("passed preflight")):
            with self.assertRaisesRegex(ValueError, "block.*TEXCOORD_1"):
                relief.run(two_uv_sets, {"part": "block"}, self.dir / "result")

    def test_rnm_identity_crease_normals_and_no_depth_from_shading(self):
        """RNM preserves flat normals identically (no dark boxes), flat box faces keep pure normals, and auto depth is rejected."""
        flat = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        blended = relief._blend_rnm(flat, flat)
        np.testing.assert_allclose(blended, flat, atol=1e-6)
        tilted = relief._unit(np.array([[0.3, -0.2, 0.9]]))
        np.testing.assert_allclose(relief._blend_rnm(flat[:1], tilted), tilted, atol=1e-6)

        # Depth from shading ("auto" / None) must be rejected
        glb = _make_box_glb(self.dir, name="plate")
        with self.assertRaises(ValueError):
            relief.run(glb, {
                "part": "plate", "kind": "text", "text": "300", "mode": "sunk", "depth_mm": "auto",
                "area": {"type": "planar", "center": [0, -6, 20], "size": [20, 12], "normal": "-Y", "u_axis": [1, 0, 0]},
            }, self.dir / "bad_auto")

    def test_text_vector_outlines_shape_only_normal_bake_and_unchanged_outside(self):
        """Vector text creates closed real 3D letters with flat surroundings, exact shape-only normal map, and zero dark box."""
        glb = _make_box_glb(self.dir, name="plate")
        orig_n = np.asarray(glb_maps.read(glb)[0]["maps"]["normal"], np.int16)
        out_dir = self.dir / "out_text"
        spec = {
            "part": "plate", "kind": "text", "text": "300", "mode": "sunk",
            "depth_mm": 0.6, "step_mm": 0.55, "align_to_image": False,
            "area": {"type": "planar", "center": [0.0, -6.0, 20.0], "size": [26.0, 14.0],
                     "normal": "-Y", "u_axis": [1, 0, 0], "depth_tol_mm": 2.0, "feather_mm": 0.5},
        }
        rep = relief.run(glb, spec, out_dir)
        self.assertTrue(rep["ok"])
        f0 = rep["features"][0]
        self.assertEqual(f0["status"], "applied")
        self.assertEqual(f0["open_edges"], 0)
        self.assertEqual(f0["triangles_before"], 12)
        self.assertGreater(f0["triangles_after"], 400)
        self.assertAlmostEqual(f0["max_displacement_mm"], 0.6, delta=0.06)

        m_master = retex_mesh.load(rep["master"])
        m_light = retex_mesh.load(rep["light"])
        self.assertEqual(len(m_light.parts[0].tris), 12)

        pts_m = from_glb(m_master.parts[0].pos)
        nrm_m = relief._unit(from_glb(m_master.parts[0].normal))
        front_verts = pts_m[pts_m[:, 1] < -4.0]
        # Sunk along -Y pushes surface inward to +Y (~-5.4) while plain surface stays at exact -6.0 (0 bow!)
        self.assertGreater(float(front_verts[:, 1].max()), -5.55)
        self.assertAlmostEqual(float(front_verts[:, 1].min()), -6.0, delta=0.02)
        # Crease-aware normals: flat undisplaced front face vertices away from letter bevels must all have pure (0, -1, 0)
        flat_outer = (np.abs(pts_m[:, 1] + 6.0) < 1e-3) & (nrm_m[:, 1] < -0.5) & ((np.abs(pts_m[:, 0]) > 14.0) | (np.abs(pts_m[:, 2] - 20.0) > 8.0))
        self.assertTrue(flat_outer.any())
        self.assertGreater(float((-nrm_m[flat_outer, 1]).min()), 0.999)

        # Normal map in light.glb: zero dark box (flat pixels stay Z=255), zero change outside front tile!
        new_n = np.asarray(glb_maps.read(Path(rep["light"]))[0]["maps"]["normal"], np.int16)
        # Right half of atlas belongs to other box faces -> must be 100% bit-for-bit unchanged!
        np.testing.assert_array_equal(new_n[:, 256:], orig_n[:, 256:])
        # Inside front tile, flat pixels around the letters must stay near Z=255 (no dark box!)
        changed = np.abs(new_n - orig_n).max(-1) > 2
        self.assertTrue(changed.any())
        self.assertGreater(float(np.median(new_n[changed, 2])), 200.0)
        # And raking-light render of master and light must both clearly show the relief
        cam = Sight(0, 0, 0, 10.0, np.array([0.0, 0.0, 20.0]), (128, 128))
        img_before = np.asarray(relief.render_lit(glb, cam, (256, 256), use_normal_map=True), np.float32)
        img_master = np.asarray(relief.render_lit(rep["master"], cam, (256, 256), use_normal_map=False), np.float32)
        img_light = np.asarray(relief.render_lit(rep["light"], cam, (256, 256), use_normal_map=True), np.float32)
        self.assertGreater(float(np.abs(img_master - img_before).max()), 20.0)
        self.assertGreater(float(np.abs(img_light - img_before).max()), 20.0)

    def test_thread_and_knurling_analytic_rules(self):
        """Threads and knurling are generated by rule from pitch, angle and depth with closed watertight output."""
        glb = _make_cylinder_glb(self.dir, name="shaft")
        rep_t = relief.run(glb, {
            "part": "shaft", "kind": "thread", "mode": "both",
            "pitch_mm": 4.0, "starts": 2, "depth_mm": 0.8, "step_mm": 0.85,
            "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0], "z": [10.0, 40.0], "r": [11.0, 17.0], "feather_mm": 2.0},
        }, self.dir / "out_thread")
        self.assertTrue(rep_t["ok"])
        self.assertEqual(rep_t["features"][0]["open_edges"], 0)
        self.assertAlmostEqual(rep_t["features"][0]["max_displacement_mm"], 0.4, delta=0.06)

        pts = from_glb(retex_mesh.load(rep_t["master"]).parts[0].pos)
        r = np.hypot(pts[:, 0], pts[:, 1])
        ends = (pts[:, 2] > 2.0) & (pts[:, 2] < 8.0) & (r > 10.0)
        mid = (pts[:, 2] > 15.0) & (pts[:, 2] < 35.0) & (r > 10.0)
        self.assertLess(float(np.ptp(r[ends])), 0.05)
        self.assertGreater(float(np.ptp(r[mid])), 0.65)

        rep_k = relief.run(glb, {
            "part": "shaft", "kind": "knurling", "mode": "raised",
            "pitch_mm": 3.5, "angle_deg": 30.0, "depth_mm": 0.5, "step_mm": 0.85,
            "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0], "z": [14.0, 36.0], "r": [11.0, 17.0], "feather_mm": 1.5},
        }, self.dir / "out_knurl")
        self.assertTrue(rep_k["ok"])
        self.assertEqual(rep_k["features"][0]["open_edges"], 0)
        self.assertGreater(rep_k["features"][0]["max_displacement_mm"], 0.35)

    def test_relief_rejects_ambiguous_material_primitives_before_export(self):
        shaft = q.turned([(0, 0), (14, 0), (14, 50), (0, 50)], 32)
        separate = self.dir / "separate.glb"
        q.write(separate, {"left": q.placed(shaft, (-45, 0, 0)), "right": shaft},
                {"left": {"color": "#ff0000"}, "right": {"color": "#00ff00"}})
        doc, blob, _ = glbcheck._parse_glb_container(separate)
        doc["meshes"][0]["primitives"].extend(doc["meshes"].pop()["primitives"])
        doc["nodes"] = [{"name": "shaft", "mesh": 0}]
        doc["scenes"][0]["nodes"] = [0]
        buffer = GLBuffer()
        buffer.data = bytearray(blob)
        buffer.views = doc["bufferViews"]
        combined = self.dir / "two-primitives.glb"
        buffer.write(combined, doc)
        feature = {"part": "shaft", "kind": "thread", "mode": "both", "pitch_mm": 4.,
                   "starts": 2, "depth_mm": .8, "step_mm": .85,
                   "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0],
                            "z": [10, 40], "r": [11, 17], "feather_mm": 2}}
        output = self.dir / "ambiguous"
        with self.assertRaisesRegex(ValueError, "shaft.*multiple primitives"):
            relief.run(combined, feature, output)
        self.assertFalse(output.exists())

    def test_shared_colour_atlas_keeps_independent_authored_normals(self):
        source = self.dir / "panels.glb"
        box = _unwrapped_box((12, 10, 6))
        q.write(source, {"panel": box, "lid": q.placed(box, (15, 0, 0))},
                {"panel": {"color": "#ff0000"}, "lid": {"color": "#00ff00"}})
        both = self.dir / "maps.glb"
        lid_normal = (96, 112, 248)
        glb_maps.replace(source, {
            0: {"base_color": Image.new("RGB", (4, 4), (130, 130, 130)),
                "normal": Image.new("RGB", (4, 4), (160, 128, 250))},
            1: {"normal": Image.new("RGB", (4, 4), lid_normal)},
        }, both)
        doc, blob, _ = glbcheck._parse_glb_container(both)
        doc["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"] = (
            doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]
        )
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(blob), doc["bufferViews"]
        shared = self.dir / "shared.glb"
        buffer.write(shared, doc)
        groups = relief._atlas_groups(retex_mesh.load(shared))
        output = self.dir / "light.glb"
        panel_edit = (188, 128, 240)
        relief._write_glb_updated(shared, normal_by_group={groups[0]: Image.new("RGB", (4, 4), panel_edit)},
                                  out_path=output)
        maps = glb_maps.read(output)
        self.assertEqual(maps[0]["maps"]["normal"].getpixel((1, 1)), panel_edit)
        self.assertEqual(maps[1]["maps"]["normal"].getpixel((1, 1)), lid_normal)

    def test_relief_keeps_the_multiplier_of_an_authored_colour_map(self):
        untinted = _make_cylinder_glb(self.dir)
        doc, blob, _ = glbcheck._parse_glb_container(untinted)
        factor = [1.0, .18, .07, .82]
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = factor
        buffer = GLBuffer()
        buffer.data = bytearray(blob)
        buffer.views = doc["bufferViews"]
        tinted = self.dir / "tinted.glb"
        buffer.write(tinted, doc)
        feature = {"part": "shaft", "kind": "thread", "mode": "both", "pitch_mm": 4.,
                   "depth_mm": .65, "deshade": False, "step_mm": 1.2,
                   "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0],
                            "z": [18, 31], "r": [11, 17], "feather_mm": 2}}
        output = relief.run(tinted, feature, self.dir / "tinted-result")
        for name in ("master", "light"):
            with self.subTest(name=name):
                model = retex_mesh.load(output[name])
                self.assertEqual(model.doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"], factor)
                previous = glb_maps.read(tinted)[0]["maps"]["base_color"]
                actual = glb_maps.read(Path(output[name]))[0]["maps"]["base_color"]
                np.testing.assert_array_equal(np.asarray(actual), np.asarray(previous))

    def test_engraver_stroke_centerline_gap_close_likeness_and_detail_gate(self):
        """Engraver traces centerlines with gap closing, requires detail pictures below minimum pixel size, checks likeness, and rejects fragments."""
        # 1. Paint 12 crisp dark curved S-strokes on a brass cylinder UV map, with intentional small break & 2 glare copies!
        tex = np.full((1024, 1024, 3), (185, 148, 102), np.uint8)
        for k in range(12):
            cx = (k + 0.5) * 1024.0 / 12.0
            ts = np.linspace(0.0, 1.0, 60)
            xs = cx + 18.0 * np.sin(2.0 * math.pi * ts)
            ys = 380.0 + 264.0 * ts
            pts = np.rint(np.column_stack([xs, ys])).astype(np.int32)
            cv2.polylines(tex, [pts[:27]], False, (105, 80, 50), 6, cv2.LINE_AA)
            cv2.polylines(tex, [pts[31:]], False, (105, 80, 50), 6, cv2.LINE_AA)
        cv2.circle(tex, (230, 512), 85, (255, 255, 255), -1)

        glb = _make_cylinder_glb(self.dir, color_img=Image.fromarray(tex, "RGB"), name="band_cyl")
        # High-res detail-like grid: centerline stroke mode closes the intentional small gap and passes likeness!
        rep = relief.run(glb, {
            "part": "band_cyl", "kind": "ornament", "mode": "sunk", "trace_mode": "stroke",
            "depth_mm": 0.4, "profile": "v", "polarity": "dark", "step_mm": 0.65, "decision": "shape",
            "grid_px_per_mm": 12.0,
            "repeat": {"type": "band", "count": 12, "mirror": False, "phase_deg": "auto"},
            "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0], "z": [18.0, 32.0], "r": [11.0, 17.0], "feather_mm": 1.0},
        }, self.dir / "out_band")
        f0 = rep["features"][0]
        self.assertEqual(f0["status"], "applied")
        self.assertEqual(f0["open_edges"], 0)
        eng = f0["engraver"]
        self.assertEqual(eng["trace_mode"], "stroke")
        self.assertGreaterEqual(len(eng["copies_skipped_glare"]), 1)
        self.assertGreaterEqual(eng["copies_compared"], 8)
        lik = eng["likeness"]
        self.assertTrue(lik["passed"])
        self.assertGreaterEqual(lik["line_coverage"], 0.70)
        self.assertLessEqual(lik["line_added"], 0.30)

        # 2. Low-resolution view (motif < 64x48 px) WITHOUT a detail picture MUST return needs_detail_picture and touch 0 tris!
        low_cam = Sight(0, 0, 0, 2.0, np.array([0.0, 0.0, 25.0]), (128, 128))
        low_img = relief.render_lit(glb, low_cam, (256, 256), use_normal_map=False)
        low_rgba = low_img.convert("RGBA")
        low_rgba.save(self.dir / "low_front.png")
        views_low = self.dir / "views_low.json"
        views_low.write_text(json.dumps({
            "views": [{"name": "front", "image": "low_front.png", "yaw": 0, "pitch": 0, "size": 256, "scale": 2000.0, "centre": [0.0, 0.025]}]
        }))
        rep_low = relief.run(glb, {
            "part": "band_cyl", "kind": "ornament", "mode": "sunk", "trace_mode": "stroke",
            "depth_mm": 0.4, "polarity": "dark", "decision": "shape",
            "repeat": {"type": "band", "count": 12},
            "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0], "z": [18.0, 32.0], "r": [11.0, 17.0]},
        }, self.dir / "out_low", views_path=views_low)
        self.assertTrue(rep_low["needs_detail_picture"])
        self.assertEqual(rep_low["features"][0]["status"], "needs_detail_picture")
        self.assertIn("needs a detail picture", rep_low["features"][0]["reason"])
        self.assertEqual(rep_low["features"][0]["triangles_after"], rep_low["features"][0]["triangles_before"])

        # 3. Supplying a high-res detail picture (in x11-3d-judge `details` schema) unblocks tracing on the exact same model!
        det_cam = Sight(0, 0, 0, 14.0, np.array([0.0, 0.0, 25.0]), (256, 256))
        det_img = relief.render_lit(glb, det_cam, (512, 512), use_normal_map=False).convert("RGBA")
        det_img.save(self.dir / "detail_front.png")
        det_json = self.dir / "detail.json"
        det_json.write_text(json.dumps({
            "details": [{
                "name": "detail_front",
                "standard": "detail_front.png",
                "camera": {"yaw": 0, "pitch": 0, "size": 512, "scale": 14000.0, "centre": [0.0, 0.025]},
            }]
        }))
        rep_det = relief.run(glb, {
            "part": "band_cyl", "kind": "ornament", "mode": "sunk", "trace_mode": "stroke",
            "depth_mm": 0.4, "polarity": "dark", "step_mm": 0.65, "decision": "shape",
            "repeat": {"type": "band", "count": 12, "phase_deg": "auto"},
            "area": {"type": "cylindrical", "axis": "Z", "center": [0, 0, 0], "z": [18.0, 32.0], "r": [11.0, 17.0]},
        }, self.dir / "out_det", views_path=views_low, detail_path=det_json)
        self.assertEqual(rep_det["features"][0]["status"], "applied")
        self.assertEqual(rep_det["features"][0]["engraver"]["source_view"], "detail_front")
        self.assertTrue(rep_det["features"][0]["engraver"]["likeness"]["passed"])

    def test_svg_path_input_and_fragment_rejection_by_likeness_check(self):
        """Caller SVG paths carve cleanly and pass likeness; a mismatched/fragmented motif fails likeness and leaves colour."""
        # Paint a crisp diamond ring onto the exact front-face UV tile [0.02..0.313] x [0.03..0.47] of the 512x512 box atlas
        atlas = Image.new("RGB", (512, 512), (182, 148, 102))
        patch = np.full((256, 256, 3), (182, 148, 102), np.uint8)
        diamond = np.array([[128, 40], [216, 128], [128, 216], [40, 128]], np.int32)
        cv2.polylines(patch, [diamond], True, (92, 68, 42), 10, cv2.LINE_AA)
        atlas.paste(Image.fromarray(patch, "RGB").resize((150, 226), Image.BILINEAR), (10, 15))
        glb = _make_box_glb(self.dir, color_img=atlas, name="svg_plate")

        # 1. Accurate caller SVG stroke path matches the painted diamond -> passes likeness and carves cleanly!
        good_svg = "M 50,15.6 L 84.4,50 L 50,84.4 L 15.6,50 Z"
        rep_ok = relief.run(glb, {
            "part": "svg_plate", "kind": "ornament", "mode": "sunk", "trace_mode": "stroke",
            "depth_mm": 0.4, "stroke_width_mm": 1.2, "profile": "v", "step_mm": 0.85,
            "polarity": "dark", "decision": "shape",
            "svg_path": good_svg, "svg_viewbox": [0, 0, 100, 100], "simplify_mm": 0.25,
            "repeat": {"type": "single"},
            "area": {"type": "planar", "center": [0.0, -6.0, 20.0], "size": [40.0, 40.0], "normal": "-Y", "u_axis": [1, 0, 0], "depth_tol_mm": 2.0},
        }, self.dir / "out_svg_ok")
        f_ok = rep_ok["features"][0]
        self.assertEqual(f_ok["status"], "applied")
        self.assertEqual(f_ok["open_edges"], 0)
        self.assertTrue(f_ok["engraver"]["likeness"]["passed"])
        self.assertGreaterEqual(f_ok["engraver"]["likeness"]["line_coverage"], 0.75)
        self.assertGreater(f_ok["deshade"]["baked_texels"], 200)

        # 2. Tiny fragmented SVG speck in a corner MUST fail the likeness check and leave the mesh untouched!
        frag_svg = "M 48,48 L 52,52"
        rep_bad = relief.run(glb, {
            "part": "svg_plate", "kind": "ornament", "mode": "sunk", "trace_mode": "stroke",
            "depth_mm": 0.4, "stroke_width_mm": 1.0, "profile": "v", "polarity": "dark", "decision": "shape",
            "svg_path": frag_svg, "svg_viewbox": [0, 0, 100, 100], "simplify_mm": 0.25,
            "repeat": {"type": "single"},
            "area": {"type": "planar", "center": [0.0, -6.0, 20.0], "size": [40.0, 40.0], "normal": "-Y", "u_axis": [1, 0, 0], "depth_tol_mm": 2.0},
        }, self.dir / "out_svg_bad")
        f_bad = rep_bad["features"][0]
        self.assertEqual(f_bad["status"], "likeness_failed_kept_as_colour")
        self.assertTrue(f_bad["missing_shape"])
        self.assertFalse(f_bad["engraver"]["likeness"]["passed"])
        self.assertLess(f_bad["engraver"]["likeness"]["line_coverage"], 0.25)
        self.assertEqual(f_bad["triangles_after"], f_bad["triangles_before"])

        # Area fill does not match an outline. Neither a bypass nor weaker cutoffs can accept it.
        svg_file = self.dir / "petal.svg"
        svg_file.write_text('<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg"><polygon points="50,15 85,50 50,85 15,50"/></svg>')
        rep_file = relief.run(glb, {
            "part": "svg_plate", "kind": "ornament", "mode": "sunk", "trace_mode": "area",
            "depth_mm": 0.4, "bevel_mm": 0.25, "step_mm": 0.9, "polarity": "dark", "decision": "shape",
            "svg_file": str(svg_file), "skip_likeness_gate": True, "simplify_mm": 0.25,
            "min_line_coverage": 0, "max_line_added": 1, "min_likeness_f1": 0,
            "repeat": {"type": "single"},
            "area": {"type": "planar", "center": [0.0, -6.0, 20.0], "size": [32.0, 32.0], "normal": "-Y", "u_axis": [1, 0, 0], "depth_tol_mm": 2.0},
        }, self.dir / "out_svg_file")
        f_file = rep_file["features"][0]
        self.assertEqual(f_file["status"], "likeness_failed_kept_as_colour")
        self.assertTrue(f_file["missing_shape"])
        self.assertEqual(f_file["triangles_after"], f_file["triangles_before"])
        with Image.open(self.dir / "out_svg_file" / "color.png") as actual:
            np.testing.assert_array_equal(np.asarray(actual.convert("RGB")), np.asarray(atlas))

        # This wrong repeat drops most of two sides and adds a short interior stem.
        rep_partial = relief.run(glb, {
            "part": "svg_plate", "kind": "ornament", "mode": "sunk", "trace_mode": "stroke",
            "depth_mm": 0.4, "stroke_width_mm": 1.2, "profile": "v",
            "polarity": "dark", "decision": "shape",
            "svg_path": "M 50,15.6 L 84.4,50 L 50,84.4 L 44,78.4 M 84.4,50 L 65,50",
            "svg_viewbox": [0, 0, 100, 100], "simplify_mm": 0.25,
            "repeat": {"type": "single"},
            "area": {"type": "planar", "center": [0.0, -6.0, 20.0], "size": [40.0, 40.0], "normal": "-Y", "u_axis": [1, 0, 0], "depth_tol_mm": 2.0},
        }, self.dir / "out_svg_partial")
        partial = rep_partial["features"][0]
        self.assertTrue(partial["missing_shape"])
        likeness = partial["engraver"]["likeness"]
        self.assertGreaterEqual(likeness["line_coverage"], 0.55)
        self.assertLessEqual(likeness["line_added"], 0.45)
        self.assertGreaterEqual(likeness["f1"], 0.58)
        self.assertFalse(likeness["passed"])

    def test_curved_stroke_refines_at_bends_within_a_closed_mesh_budget(self):
        glb = _make_box_glb(self.dir)
        part = retex_mesh.load(glb).parts[0]
        points, faces, uv = relief._weld_spatial(from_glb(part.pos), part.tris, part.uv)
        base_front = np.all(np.isclose(points[faces, 1], -6), axis=1)
        base_xz = points[faces[base_front]][:, :, [0, 2]].reshape(-1, 2)
        uv_from_xz = np.linalg.lstsq(
            np.column_stack((base_xz, np.ones(len(base_xz)))), uv[base_front].reshape(-1, 2), rcond=None,
        )[0]

        def height(p):
            centre = 2.0 * np.sin(p[:, 2] / 4.0)
            across = np.abs(p[:, 0] - centre)
            return -0.4 * np.maximum(0, 1 - across / 0.55)

        cases = []
        weights = np.array([0.23, 0.31, 0.46])
        limit = 2800
        for tolerance in (None, 0.02):
            p, f, texture = relief._subdivide_conforming(
                points, faces, uv, [-4, -6.1, 3], [4, -5.9, 37], 0.5,
                max_tris=limit, normal_hint=np.array([0, -1, 0]),
                height_fn=height, depth_mm=0.4, height_error_mm=tolerance,
            )
            self.assertLessEqual(len(f), limit)
            self.assertEqual(relief._count_open_edges(f), 0)
            on_front = np.all(np.isclose(p[f, 1], -6), axis=1)
            front = f[on_front]
            xz = p[front][:, :, [0, 2]].reshape(-1, 2)
            mapped = np.column_stack((xz, np.ones(len(xz)))) @ uv_from_xz
            np.testing.assert_allclose(texture[on_front].reshape(-1, 2), mapped, atol=1e-7)
            probe = weights @ p[front]
            expected = height(probe)
            linear = height(p)[front] @ weights
            on_stroke = np.maximum(abs(expected), abs(linear)) > 0.03
            cases.append(np.percentile(abs(expected[on_stroke] - linear[on_stroke]), 95))
        self.assertLess(cases[1], cases[0] * 0.8, cases)

    def test_colour_vs_shape_glare_rejection_and_cli(self):
        """Recognise engraving without accepting an inaccurate trace of it."""
        valid = np.ones((256, 256), dtype=bool)
        self.assertEqual(relief.classify_colour_vs_shape(_draw_printed_flower_patch(), valid)["verdict"], "colour")
        self.assertEqual(relief.classify_colour_vs_shape(_draw_engraved_flower_patch(), valid)["verdict"], "shape")
        amb = relief.classify_colour_vs_shape(_draw_ambiguous_mono_patch(), valid)
        self.assertEqual(amb["verdict"], "ask")
        self.assertIsNotNone(amb["question"])

        # Pure burnt-out white highlight on flat brass must NEVER trigger "shape"!
        glare_only = np.full((256, 256, 3), (180, 145, 100), np.float32)
        cv2.circle(glare_only, (128, 128), 45, (255, 255, 255), -1)
        g_verdict = relief.classify_colour_vs_shape(glare_only, valid)
        self.assertNotEqual(g_verdict["verdict"], "shape")

        # The automatic trace takes one side of each round petal and cuts notches in the other.
        # Classification alone does not allow that trace to alter the exported shape.
        patch = _draw_engraved_flower_patch(256)
        atlas = Image.new("RGB", (512, 512), (182, 148, 102))
        atlas.paste(Image.fromarray(patch.astype(np.uint8), "RGB").resize((170, 256), Image.BILINEAR), (0, 0))
        glb = _make_box_glb(self.dir, color_img=atlas, name="orn")
        spec_path = self.dir / "spec.json"
        spec_path.write_text(json.dumps({
            "part": "orn", "kind": "ornament", "mode": "raised", "depth_mm": 0.45, "step_mm": 0.9,
            "repeat": {"type": "single", "mirror": True},
            "area": {"type": "planar", "center": [0.0, -6.0, 20.0], "size": [32.0, 32.0], "normal": "-Y", "u_axis": [1, 0, 0], "depth_tol_mm": 2.0},
        }))
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            rc = relief.main([str(glb), str(spec_path), "--out", str(self.dir / "cli_out")])
        finally:
            sys.stdout = old
        self.assertEqual(rc, 0)
        rep = json.loads(buf.getvalue())
        self.assertTrue(rep["ok"])
        f0 = rep["features"][0]
        self.assertEqual(f0["status"], "likeness_failed_kept_as_colour")
        self.assertTrue(f0["missing_shape"])
        self.assertIsNone(rep["height"])

        # Missing part returns exit code 1
        buf2 = io.StringIO()
        sys.stdout = buf2
        try:
            rc2 = relief.main([str(glb), "--part", "no_such_part", "--depth", "0.4", "--area", "{}", "--out", str(self.dir / "bad")])
        finally:
            sys.stdout = old
        self.assertEqual(rc2, 1)
        self.assertFalse(json.loads(buf2.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
