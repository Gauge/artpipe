"""Unit tests for workbench/fromviews.py: projection, occlusion, misfit alignment, delighting, unseen fill and GLB integrity."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "tools/artpipe"),
    str(ROOT / "tools/artpipe/workbench/inside"),
]

from capabilities.retexture import mesh as retex_mesh
from capabilities.retexture import raster
import glb_maps
import glbcheck
import quads as q
from spatial import GLBuffer
from workbench import fromviews, photograph, sides
from workbench.posed import Model
from workbench.sight import Sight, from_glb


def _unwrapped_box(size, at=(0, 0, 0), strip=(0.0, 0.0, 1.0, 1.0)):
    """A 6-face box whose faces lie on 6 non-overlapping UV tiles inside `strip` (3x2 grid)."""
    hx, hy, hz = (v / 2.0 for v in size)
    cx, cy, cz = at
    # 6 outward-facing quads: front (-Y), back (+Y), left (+X), right (-X), top (+Z), bottom (-Z)
    face_verts = [
        [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
        [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)],
        [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
        [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)],
        [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
        [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)],
    ]
    x0, y0, x1, y1 = strip
    tw, th = (x1 - x0) / 3.0, (y1 - y0) / 2.0
    pad_u, pad_v = tw * 0.08, th * 0.08
    points, faces, uv = [], [], []
    for i, quad in enumerate(face_verts):
        base = len(points)
        points.extend([(cx + x, cy + y, cz + z) for x, y, z in quad])
        faces.append((base, base + 1, base + 2, base + 3))
        col, row = i % 3, i // 3
        u0, u1 = x0 + col * tw + pad_u, x0 + (col + 1) * tw - pad_u
        v0, v1 = y0 + row * th + pad_v, y0 + (row + 1) * th - pad_v
        uv.append(((u0, v1), (u1, v1), (u1, v0), (u0, v0)))
    return q.mesh(points, faces, uv)


def _make_unwrapped_box_pair(folder, *, shared_pbr=True):
    """Write an unwrapped 2-part GLB with a shared base-colour texture and ORM/normal maps."""
    maps_dir = folder / "maps"
    maps_dir.mkdir(exist_ok=True)
    tex = np.zeros((256, 256, 3), np.uint8)
    tex[:, :128] = [110, 120, 130]   # left half: back_panel base material
    tex[:, 128:] = [180, 60, 60]     # right half: blocker base material
    Image.fromarray(tex, "RGB").save(maps_dir / "color.png")
    Image.new("RGB", (256, 256), (255, 110, 220)).save(maps_dir / "orm.png")
    Image.new("RGB", (256, 256), (128, 128, 255)).save(maps_dir / "normal.png")

    parts = {
        "back_panel": _unwrapped_box((80, 20, 80), at=(0, 0, 40), strip=(0.02, 0.02, 0.48, 0.98)),
        "blocker": _unwrapped_box((30, 12, 30), at=(0, -24, 40), strip=(0.52, 0.02, 0.98, 0.98)),
    }
    if shared_pbr:
        looks = {
            "back_panel": {"maps": str(maps_dir), "metal": 1.0, "rough": 1.0, "name": "mat_panel"},
            "blocker": {"maps": str(maps_dir), "metal": 1.0, "rough": 1.0, "name": "mat_blocker"},
        }
    else:
        looks = {
            "back_panel": {"maps": str(maps_dir), "metal": 0.8, "rough": 0.45, "name": "mat_panel"},
            "blocker": {"maps": str(maps_dir), "metal": 0.2, "rough": 0.65, "name": "mat_blocker"},
        }
    path = folder / ("model_shared.glb" if shared_pbr else "model_distinct.glb")
    q.write(path, parts, looks)
    return path


def _render_synthetic_views(model_path, folder, directions, face_painter, *, size=256, shift_by=None):
    """Render RGBA synthetic orthographic views of `model_path` using `face_painter(part_name, pos_mm, normal_mm, view_name)`."""
    folder.mkdir(exist_ok=True)
    m = Model(model_path)
    pts_glb = np.concatenate([v for v, _ in m.parts.values()])
    vjson = photograph.plan(pts_glb, directions, size=size, margin=0.08)

    names = list(m.parts)
    pos_mm_all = [from_glb(m.parts[n][0]) for n in names]
    faces_all = [m.parts[n][1] for n in names]
    pos_tri = np.concatenate([p[f] for p, f in zip(pos_mm_all, faces_all)])
    part_of_face = np.concatenate([np.full(len(f), i) for i, f in enumerate(faces_all)])
    e1 = pos_tri[:, 1] - pos_tri[:, 0]
    e2 = pos_tri[:, 2] - pos_tri[:, 0]
    n_face = retex_mesh.unit(np.cross(e1, e2))

    for entry in vjson["views"]:
        cam = Sight.read(entry, (size, size))
        xy, depth = cam.project(pos_tri.reshape(-1, 3))
        face, bary, _, _ = raster.fill(xy.reshape(-1, 3, 2), (size, size), depth.reshape(-1, 3))
        seen = face >= 0
        rgba = np.zeros((size, size, 4), np.uint8)
        if seen.any():
            ys, xs = np.nonzero(seen)
            f_idx = face[ys, xs]
            b = bary[ys, xs][..., None]
            p_hit = (pos_tri[f_idx] * b).sum(1)
            n_hit = n_face[f_idx]
            p_ids = part_of_face[f_idx]
            rgb = np.zeros((len(ys), 3), np.float32)
            for pid, pname in enumerate(names):
                sel = p_ids == pid
                if sel.any():
                    rgb[sel] = face_painter(pname, p_hit[sel], n_hit[sel], entry["name"])
            rgba[ys, xs, :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
            rgba[ys, xs, 3] = 255
        if shift_by and entry["name"] in shift_by:
            dx, dy = shift_by[entry["name"]]
            rgba = np.roll(np.roll(rgba, dy, axis=0), dx, axis=1)
        Image.fromarray(rgba, "RGBA").save(folder / entry["image"])

    vpath = folder / "views.json"
    vpath.write_text(json.dumps(vjson, indent=2))
    return vpath


class FromViewsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_transparent_picture_cannot_supply_hidden_rgb(self):
        path = self.dir / "empty view.png"
        mask = np.zeros((8, 8), bool)
        mask[2:6, 2:6] = True
        # PNG can preserve nonzero RGB under zero alpha, for example after a mask export.
        rgba = np.zeros((8, 8, 4), np.uint8)
        rgba[mask, :3] = (255, 0, 0)
        Image.fromarray(rgba).save(path)
        with self.assertRaisesRegex(ValueError, "empty view.png.*no visible foreground"):
            fromviews._load_picture(path, mask)

        rgba[..., 3] = 255 * mask
        Image.fromarray(rgba).save(path)
        rgb, foreground = fromviews._load_picture(path, mask)
        np.testing.assert_array_equal(foreground, mask)
        np.testing.assert_array_equal(rgb[mask], rgba[mask, :3])

    def test_16_bit_grayscale_keeps_distinct_reference_tones(self):
        path = self.dir / "grayscale.png"
        values = np.array([[0, 4096, 32768, 65535]], np.uint16)
        Image.fromarray(values).save(path)
        rgb, _ = fromviews._load_picture(path, np.ones(values.shape, bool))
        np.testing.assert_array_equal(rgb[0], np.repeat([[0], [16], [128], [255]], 3, axis=1))

    def test_projection_leaves_an_existing_output_folder_intact(self):
        source = self.dir / "model.glb"
        q.write(source, {"panel": _unwrapped_box((8, 6, 4))})
        accepted = source.read_bytes()
        sheet = self.dir / "views.json"
        sheet.write_text(json.dumps({"views": []}))
        with self.assertRaisesRegex(ValueError, "empty output folder"):
            fromviews.run(source, sheet, self.dir, size=16)
        self.assertEqual(source.read_bytes(), accepted)

    def test_projection_rejects_more_views_than_its_source_map_can_record(self):
        sheet = self.dir / "views.json"
        entries = [{"image": f"view {i}.png"} for i in range(256)]
        sheet.write_text(json.dumps({"views": entries}))
        with patch.object(retex_mesh, "load", side_effect=RuntimeError("reached model loader")):
            with self.assertRaisesRegex(ValueError, "255.*views"):
                fromviews.run(self.dir / "model.glb", sheet, self.dir / "out")
            entries[-1]["reference"] = False
            sheet.write_text(json.dumps({"views": entries}))
            with self.assertRaisesRegex(RuntimeError, "reached model loader"):
                fromviews.run(self.dir / "model.glb", sheet, self.dir / "out")

    def test_projection_splits_atlases_under_a_memory_budget_without_losing_parts(self):
        panel = _unwrapped_box((8, 6, 4))
        source = self.dir / "panels.glb"
        q.write(source, {"front plate": panel, "front_plate": q.placed(panel, (24, 0, 0))},
                {"front plate": {"color": "#ff0000"}, "front_plate": {"color": "#0000ff"}})
        picture = self.dir / "front.png"
        image = np.full((16, 16, 4), 240, np.uint8)
        image[[0, -1], :, 3] = 0
        Image.fromarray(image).save(picture)
        sight = Sight(0, 0, 0, 1., [0, 0, 0], [8, 8], size=(16, 16))
        sheet = self.dir / "views.json"
        sheet.write_text(json.dumps({"views": [{"image": picture.name, **sight.told()}]}))
        mask = image[..., 3] > 127

        def projected(points, *_):
            colors = np.where((points[:, 0] > 12)[:, None], [.05, .1, .8], [.8, .1, .05]).astype(np.float32)
            return colors, np.ones(len(points), np.float32), np.ones(len(points), np.float32)

        with (patch.object(fromviews, "_render_view", return_value=(np.where(mask, 0, -1), None, None, None, None)),
              patch.object(fromviews, "_align_view", side_effect=lambda rgb, fg, *args, **kwargs: (rgb, fg, {})),
              patch.object(fromviews, "_project_one_view", side_effect=projected),
              patch.object(fromviews, "_projection_budget", return_value=80 * 2**20, create=True) as available):
            folder = self.dir / "dense"
            folder.mkdir()
            before = folder.stat()
            dense = fromviews.run(source, sheet, folder, size=256)
            self.assertTrue(os.path.samestat(before, folder.stat()), "replaced the caller's directory")
            available.return_value = 60 * 2**20
            bounded = fromviews.run(source, sheet, self.dir / "bounded", size=256)
            available.return_value = 30 * 2**20
            with self.assertRaisesRegex(ValueError, "atlas 1.*MiB.*--size"):
                fromviews.run(source, sheet, self.dir / "over budget", size=256)
            self.assertFalse((self.dir / "over budget").exists())
        self.assertEqual(dense["memory"]["atlas_batches"], [[0, 1]])
        self.assertEqual(bounded["memory"]["atlas_batches"], [[0], [1]])
        self.assertEqual(bounded["seen_share"], dense["seen_share"])
        self.assertEqual(set(bounded["parts"]), {"front plate", "front_plate"})
        self.assertEqual(len({p["color"].casefold() for p in bounded["parts"].values()}), 2)
        for slot in ("color", "source"):
            self.assertEqual([Path(p).read_bytes() for p in dense[slot]],
                             [Path(p).read_bytes() for p in bounded[slot]])

    def test_painted_primitive_gets_a_material_when_the_source_has_none(self):
        shape = q.mesh([(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)],
                       [(0, 1, 2, 3)], [((0, 0), (1, 0), (1, 1), (0, 1))])
        source = self.dir / "panel.glb"
        q.write(source, {"panel": shape})
        bare = self.dir / "bare.glb"
        model = Model(source)
        doc = model.doc
        doc["meshes"][0]["primitives"][0].pop("material")
        for key in ("materials", "images", "textures"):
            doc.pop(key, None)
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), doc["bufferViews"]
        buffer.write(bare, doc)
        sheet = _render_synthetic_views(source, self.dir / "views", [("front", 0, 0)],
                                        lambda *_: [200, 20, 10], size=96)
        for path in (source, bare):
            with self.subTest(path=path.name):
                report = fromviews.run(path, sheet, self.dir / path.stem, size=32, max_shift=0, max_local=0)
                self.assertGreater(report["seen_share"], .9)
                painted = Path(report["model"])
                material = retex_mesh.load(painted).parts[0].material
                self.assertIsNotNone(material)
                base = glb_maps.read(painted)[material]["maps"]["base_color"]
                self.assertEqual(base.getpixel((16, 16)), (200, 20, 10))

    def test_two_flat_materials_can_use_independent_full_uv_squares(self):
        panel = q.mesh([(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)],
                       [(0, 1, 2, 3)], [((0, 0), (1, 0), (1, 1), (0, 1))])
        source = self.dir / "panels.glb"
        q.write(source, {"first": panel, "second": q.placed(panel, (24, 0, 0))},
                {"first": {"color": "#ff0000"}, "second": {"color": "#0000ff"}})
        model = retex_mesh.load(source)
        groups, _ = fromviews._atlas_groups(model)
        self.assertEqual(len(groups), 2)
        atlas = [None] * len(groups)
        colors = {"first": (230, 10, 25), "second": (10, 20, 220)}
        for part in model.parts:
            atlas[part.atlas] = Image.new("RGB", (8, 8), colors[part.name])
        output = self.dir / "painted.glb"
        fromviews._write_glb_shared_base_color(model, atlas, output)
        rows = glb_maps.read(output)
        for part in retex_mesh.load(output).parts:
            self.assertEqual(rows[part.material]["maps"]["base_color"].getpixel((4, 4)), colors[part.name])

    def test_projected_rgb_retains_an_authored_cutout_alpha(self):
        source = self.dir / "cutout.glb"
        q.write(source, {"panel": _unwrapped_box((8, 6, 4))})
        texture = Image.new("RGBA", (4, 4), (100, 120, 140, 255))
        texture.putpixel((1, 2), (100, 120, 140, 0))
        mapped = self.dir / "mapped.glb"
        glb_maps.replace(source, {0: {"base_color": texture}}, mapped)
        doc, blob, _ = glbcheck._parse_glb_container(mapped)
        doc["materials"][0]["alphaMode"] = "MASK"
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(blob), doc["bufferViews"]
        clip = self.dir / "clip.glb"
        buffer.write(clip, doc)
        model = retex_mesh.load(clip)
        fromviews._atlas_groups(model)
        output = self.dir / "projected.glb"
        fromviews._write_glb_shared_base_color(model, [Image.new("RGB", (4, 4), (180, 20, 30))], output)
        result = glb_maps.read(output)[0]["maps"]["base_color"]
        self.assertEqual(result.getpixel((1, 2)), (180, 20, 30, 0))
        self.assertEqual(result.getpixel((0, 0)), (180, 20, 30, 255))

    def test_shared_colour_replacements_preserve_each_materials_sampler(self):
        from workbench import relief

        source = _make_unwrapped_box_pair(self.dir)
        doc, blob, _ = glbcheck._parse_glb_container(source)
        first, second = [m["pbrMetallicRoughness"]["baseColorTexture"] for m in doc["materials"]]
        doc["samplers"] = [{"wrapS": 10497, "wrapT": 10497}, {"wrapS": 33071, "wrapT": 33071}]
        doc["textures"].append({**doc["textures"][first["index"]], "sampler": 1})
        doc["textures"][first["index"]]["sampler"] = 0
        second["index"] = len(doc["textures"]) - 1
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(blob), doc["bufferViews"]
        input_model = self.dir / "different samplers.glb"
        buffer.write(input_model, doc)
        model = retex_mesh.load(input_model)
        fromviews._atlas_groups(model)
        image = Image.new("RGB", (8, 8), (120, 45, 20))
        for caller in ("projection", "relief"):
            with self.subTest(caller=caller):
                output = self.dir / f"{caller}.glb"
                if caller == "projection":
                    fromviews._write_glb_shared_base_color(model, [image], output)
                else:
                    groups = relief._atlas_groups(model)
                    relief._write_glb_updated(input_model, color_by_group={g: image for g in set(groups.values())},
                                              out_path=output)
                got, _, _ = glbcheck._parse_glb_container(output)
                infos = [m["pbrMetallicRoughness"]["baseColorTexture"] for m in got["materials"]]
                wraps = [got["samplers"][got["textures"][info["index"]]["sampler"]]["wrapS"] for info in infos]
                self.assertEqual(wraps, [10497, 33071])

    def test_similar_part_names_write_distinct_color_and_source_files(self):
        points = [(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)]
        names = ["front plate", "front_plate", "Front Plate"]
        colors = dict(zip(names, [(200, 0, 0), (0, 200, 0), (0, 0, 200)]))
        parts = {}
        for index, name in enumerate(names):
            left, right = (index + .05) / 3, (index + .95) / 3
            panel = q.mesh(points, [(0, 1, 2, 3)], [((left, 0), (right, 0), (right, 1), (left, 1))])
            parts[name] = q.placed(panel, (26 * (index - 1), 0, 0))
        source = self.dir / "panels.glb"
        q.write(source, parts)
        sheet = _render_synthetic_views(source, self.dir / "views", [("front", 0, 0)],
                                        lambda name, *_: colors[name], size=128)
        out = self.dir / "out"
        result = fromviews.run(source, sheet, out, size=64, max_shift=0, max_local=0)
        self.assertEqual(set(result["parts"]), set(names))
        for key in ("color", "source"):
            paths = {item[key].lower() for item in result["parts"].values()}
            self.assertEqual(len(paths), len(names))
        for name, item in result["parts"].items():
            with Image.open(out / item["color"]) as image:
                self.assertEqual(image.getpixel((image.width // 2, image.height // 2)), (*colors[name], 255))

    def test_projection_refuses_visible_and_off_camera_instances_in_either_order(self):
        panel = q.mesh([(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)],
                       [(0, 1, 2, 3)], [((0, 0), (1, 0), (1, 1), (0, 1))])
        source = self.dir / "panel.glb"
        q.write(source, {"visible": panel})
        sheet = _render_synthetic_views(source, self.dir / "views", [("front", 0, 0)],
                                        lambda *_: [200, 20, 10], size=96)
        control = fromviews.run(source, sheet, self.dir / "single", size=32, max_shift=0, max_local=0)
        self.assertGreater(control["seen_share"], .9)
        model = Model(source)
        doc = model.doc
        doc["nodes"].append({"mesh": 0, "name": "off camera", "translation": [1, 0, 0]})
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), doc["bufferViews"]
        shared = self.dir / "shared.glb"
        for order in ([0, 1], [1, 0]):
            with self.subTest(order=order):
                doc["scenes"][0]["nodes"] = order
                buffer.write(shared, doc)
                with self.assertRaisesRegex(ValueError, "instances.*same mesh"):
                    fromviews.run(shared, sheet, self.dir / "out", size=32, max_shift=0, max_local=0)

    def test_squarest_view_occlusion_and_unseen_fill(self):
        """Hidden area behind blocker must take nothing from front view, stay marked unseen, and fill from own material."""
        glb = _make_unwrapped_box_pair(self.dir)
        views_dir = self.dir / "views"

        def painter(part_name, pos_mm, n_mm, view_name):
            out = np.zeros((len(pos_mm), 3), np.float32)
            if part_name == "blocker":
                out[:] = [235, 30, 30]  # bright red blocker
            else:
                out[:] = [40, 150, 220]  # blue back_panel when seen from front
            return out

        vpath = _render_synthetic_views(glb, views_dir, [("front", 0, 0)], painter, size=256)
        out_dir = self.dir / "out"
        rep = fromviews.run(glb, vpath, out_dir, size=256, max_shift=0, max_local=0.0)
        self.assertTrue(rep["ok"])
        self.assertGreater(rep["unseen_share"], 0.3)

        self.assertTrue((out_dir / "parts/back_panel_color.png").is_file())
        self.assertTrue((out_dir / "parts/back_panel_source.png").is_file())
        self.assertTrue((out_dir / "parts/blocker_color.png").is_file())

        src = np.asarray(Image.open(out_dir / "source.png"))
        col = np.asarray(Image.open(out_dir / "color.png"))
        panel_src = np.asarray(Image.open(out_dir / "parts/back_panel_source.png"))
        panel_col = np.asarray(Image.open(out_dir / "parts/back_panel_color.png"))
        in_panel = panel_src[..., 3] > 127
        seen_panel = in_panel & (panel_src[..., 2] == 0)
        unseen_panel = in_panel & (panel_src[..., 2] == 255)
        self.assertTrue(seen_panel.any())
        self.assertTrue(unseen_panel.any())
        # Winning view index is 1 on seen panel texels, 0 on unseen
        self.assertTrue((panel_src[seen_panel, 0] == 1).all())
        self.assertTrue((panel_src[unseen_panel, 0] == 0).all())
        self.assertGreater(float(panel_src[seen_panel, 1].mean()), 230.0)
        # Hidden area behind blocker must not inherit blocker's red colour (R >> B)
        unseen_rgb = panel_col[unseen_panel, :3].astype(float)
        self.assertLess(float(unseen_rgb[:, 0].mean()), float(unseen_rgb[:, 2].mean()))
        # Seen texels on back_panel should match the blue front view (~[40, 150, 220])
        seen_rgb = panel_col[seen_panel, :3].astype(float)
        self.assertGreater(float(seen_rgb[:, 2].mean()), 190.0)
        self.assertLess(float(seen_rgb[:, 0].mean()), 70.0)
        self.assertEqual(src.shape[:2], (256, 256))
        self.assertEqual(col.shape[:2], (256, 256))

    def test_small_misfit_alignment(self):
        """A 4 px shift in a reference picture must be detected, corrected and reported."""
        glb = _make_unwrapped_box_pair(self.dir)
        views_dir = self.dir / "views_shift"

        def painter(part_name, pos_mm, n_mm, view_name):
            return np.full((len(pos_mm), 3), [220, 60, 60] if part_name == "blocker" else [60, 180, 90], np.float32)

        vpath = _render_synthetic_views(
            glb, views_dir, [("front", 0, 0)], painter, size=256, shift_by={"front": (4, -3)}
        )
        rep = fromviews.run(glb, vpath, self.dir / "out_shift", size=256, max_shift=10, max_local=3.0)
        v = rep["views"][0]
        self.assertAlmostEqual(v["shift_px"][0], -4.0, delta=1.2)
        self.assertAlmostEqual(v["shift_px"][1], 3.0, delta=1.2)
        self.assertGreater(v["outline_after"], v["outline_before"])
        self.assertGreater(v["misfit_max_px"], 3.5)

    def test_cross_view_shine_suppression(self):
        """A bright specular glare blob present in only one of two overlapping views must be suppressed."""
        maps_dir = self.dir / "cyl_maps"
        maps_dir.mkdir()
        Image.new("RGB", (256, 256), (110, 110, 110)).save(maps_dir / "color.png")
        Image.new("RGB", (256, 256), (255, 100, 220)).save(maps_dir / "orm.png")
        Image.new("RGB", (256, 256), (128, 128, 255)).save(maps_dir / "normal.png")
        cyl = q.turned([(0, 0), (35, 0), (35, 90), (0, 90)], 48)
        glb = self.dir / "cyl.glb"
        q.write(glb, {"drum": cyl}, {"drum": {"maps": str(maps_dir), "metal": 1.0, "rough": 1.0}})

        def painter(part_name, pos_mm, n_mm, view_name):
            rgb = np.full((len(pos_mm), 3), 115.0, np.float32)
            if view_name == "v1":
                d2 = ((pos_mm[:, 0] + 8.0) / 10.0) ** 2 + ((pos_mm[:, 2] - 45.0) / 18.0) ** 2
                glare = 135.0 * np.exp(-0.5 * d2)
                rgb += glare[:, None]
            return rgb

        vpath = _render_synthetic_views(
            glb, self.dir / "cyl_views", [("v1", -25, 0), ("v2", 25, 0)], painter, size=256
        )
        rep_raw = fromviews.run(glb, vpath, self.dir / "cyl_raw", size=256, max_shift=0, max_local=0.0, delight=False)
        rep_del = fromviews.run(glb, vpath, self.dir / "cyl_del", size=256, max_shift=0, max_local=0.0, delight=True)
        self.assertGreater(rep_del["delight"]["shine_suppressed_share"], 0.05)
        self.assertLess(rep_del["delight"]["diff_after"], rep_del["delight"]["diff_before"])

        c_raw = np.asarray(Image.open(rep_raw["color"])).mean(-1)
        c_del = np.asarray(Image.open(rep_del["color"])).mean(-1)
        self.assertLess(float(np.percentile(c_del, 99)), float(np.percentile(c_raw, 99)) - 20.0)

    def test_shape_pbr_and_cli_preserved(self):
        """Output GLB keeps exact vertices, normals, ORM/normal maps, PBR factors and loads in sides --dressed."""
        glb_shared = _make_unwrapped_box_pair(self.dir, shared_pbr=True)
        glb_distinct = _make_unwrapped_box_pair(self.dir, shared_pbr=False)
        vpath = _render_synthetic_views(
            glb_shared,
            self.dir / "views_all",
            [("front", 0, 0), ("back", 180, 0), ("left", 90, 0), ("right", 270, 0), ("top", 0, 90), ("below", 0, -90)],
            lambda part_name, pos_mm, n_mm, view_name: np.full((len(pos_mm), 3), [130, 140, 150], np.float32),
            size=200,
        )
        out_dir = self.dir / "cli_out"
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            rc = fromviews.main([str(glb_shared), str(vpath), "--out", str(out_dir), "--size", "128", "--max-shift", "0", "--max-local", "0"])
        finally:
            sys.stdout = old_stdout
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])

        out_glb = out_dir / "model.glb"
        _, errors, _ = glbcheck.inspect_kept(out_glb, [glb_shared], allow_open=True)
        self.assertEqual(errors, [])

        m_in = retex_mesh.load(glb_shared)
        m_out = retex_mesh.load(out_glb)
        self.assertEqual(len(m_in.parts), len(m_out.parts))
        for p_in, p_out in zip(m_in.parts, m_out.parts):
            np.testing.assert_allclose(p_in.pos, p_out.pos, atol=1e-6)
            np.testing.assert_allclose(p_in.normal, p_out.normal, atol=1e-6)
            np.testing.assert_array_equal(p_in.tris, p_out.tris)

        rows = glb_maps.read(out_glb)
        self.assertTrue(all("orm" in r["maps"] and "normal" in r["maps"] and "base_color" in r["maps"] for r in rows))
        sc = sides.Scene(out_glb)
        sc.dress(out_glb)
        self.assertIsNotNone(sc.maps)

        # Also verify distinct metallic/roughness scalar factors are preserved untouched
        out_dist = self.dir / "dist_out"
        fromviews.run(glb_distinct, vpath, out_dist, size=128, max_shift=0, max_local=0.0)
        md_in = retex_mesh.load(glb_distinct)
        md_out = retex_mesh.load(out_dist / "model.glb")
        for mat_in, mat_out in zip(md_in.doc["materials"], md_out.doc["materials"]):
            self.assertEqual(
                mat_in["pbrMetallicRoughness"]["metallicFactor"],
                mat_out["pbrMetallicRoughness"]["metallicFactor"],
            )
            self.assertEqual(
                mat_in["pbrMetallicRoughness"]["roughnessFactor"],
                mat_out["pbrMetallicRoughness"]["roughnessFactor"],
            )

        # Missing views file returns non-zero exit code with JSON error
        buf2 = io.StringIO()
        sys.stdout = buf2
        try:
            rc2 = fromviews.main([str(glb_shared), str(self.dir / "missing.json"), "--out", str(self.dir / "bad_out")])
        finally:
            sys.stdout = old_stdout
        self.assertEqual(rc2, 1)
        self.assertFalse(json.loads(buf2.getvalue())["ok"])

    def test_flat_opposite_views_keep_exposure(self):
        """Tiny bevel-sliver overlaps on a flat two-sided object must not skew front/back global exposure."""
        from types import SimpleNamespace

        m = 20000
        xs = np.linspace(-50.0, 50.0, m, dtype=np.float32)
        pts = np.stack([xs, np.zeros(m, np.float32), np.zeros(m, np.float32)], axis=1)
        surface = SimpleNamespace(p=pts, f=np.arange(m, dtype=np.int32), part=np.zeros(m, dtype=np.int32))

        lins = [np.full((m, 3), 0.40, np.float32) for _ in range(3)]
        weights = [np.zeros(m, np.float32) for _ in range(3)]
        facings = [np.zeros(m, np.float32) for _ in range(3)]

        # Front (0) covers first 10,000 texels, back (1) covers last 10,000 texels
        weights[0][:10000] = 1.0
        facings[0][:10000] = 1.0
        weights[1][10000:] = 1.0
        facings[1][10000:] = 1.0

        # Top (2) shares only 1,100 bevel texels (< 15% of 10,000) with each side,
        # carrying asymmetric glare on the front bevel and shadow on the back bevel.
        weights[2][8900:11100] = 0.6
        facings[2][8900:11100] = 0.5
        lins[2][8900:10000] = 0.80
        lins[2][10000:11100] = 0.20

        gains, _ = fromviews._delight_cross_view(surface, lins, weights, facings, enabled=True)
        np.testing.assert_allclose(gains[0], 1.0, atol=1e-3)
        np.testing.assert_allclose(gains[1], 1.0, atol=1e-3)

        # Broad overlap (>= 15% of the larger view) still equalizes a genuine exposure offset.
        w_broad = [np.ones(m, np.float32), np.ones(m, np.float32)]
        f_broad = [np.full(m, 0.8, np.float32), np.full(m, 0.8, np.float32)]
        l_broad = [np.full((m, 3), 0.30, np.float32), np.full((m, 3), 0.36, np.float32)]
        gains_broad, _ = fromviews._delight_cross_view(surface, l_broad, w_broad, f_broad, enabled=True)
        self.assertGreater(float(gains_broad[0].mean()), float(gains_broad[1].mean()) * 1.08)


class ProjectionSupportTests(unittest.TestCase):
    def test_perspective_keeps_hidden_surfaces_unpainted(self):
        front = np.array([[[-8, 0, -8], [8, 0, -8], [8, 0, 8]],
                          [[-8, 0, -8], [8, 0, 8], [-8, 0, 8]]])
        triangles = np.concatenate([front, front + (0, 20, 0)])
        normals = np.tile([0., -1., 0.], (len(triangles), 1))
        points = np.array([[0, 0, 0], [0, 20, 0]])
        rgb = np.full((128, 128, 3), 120, np.uint8)
        for distance in (None, 500):
            with self.subTest(distance=distance):
                camera = Sight(0, 0, 0, 5, (0, 0, 0), (64, 64), distance)
                face, near, owner, _, jumps = fromviews._render_view(
                    triangles, normals, np.zeros(len(triangles), int), camera, (128, 128))
                _, weights, _ = fromviews._project_one_view(
                    points, normals[:2], normals[:2], np.zeros(2, int), camera,
                    rgb, face >= 0, face, near, owner, jumps)
                self.assertGreater(weights[0], 0)
                self.assertEqual(weights[1], 0)

    def test_bilinear_taps_cannot_cross_self_occlusion_inside_one_part(self):
        rgb = np.array([[[180.,30.,20.],[20.,20.,180.]]],np.float32)
        depth = np.array([[2.,45.]])
        owner = np.zeros((1,2),int)
        sample,support = fromviews._surface_samples(rgb,np.array([1.]),np.array([.5]),np.array([2.]),
                                                  np.array([0]),depth,owner,np.ones((1,2),bool),np.array([3.]))
        np.testing.assert_allclose(sample[0],rgb[0,0])
        np.testing.assert_allclose(support,[.5])

    def test_calibrated_diffuse_recovers_colour_in_bright_and_dark_views(self):
        base = np.array([.22,.13,.08])
        for transport in (.37,1.45):
            photograph = np.broadcast_to(fromviews.retex_mesh.to_srgb(base*transport)*255,(32,32,3))
            probe = np.broadcast_to(np.r_[fromviews.retex_mesh.to_srgb(
                np.repeat(transport*fromviews.DIFFUSE_PROBE,3))*255,255],(32,32,4))
            recovered,reliable = fromviews._recover_diffuse(photograph,probe)
            np.testing.assert_allclose(reliable,1)
            np.testing.assert_allclose(recovered[16,16],fromviews.retex_mesh.to_srgb(base)*255,atol=.02)


if __name__ == "__main__":
    unittest.main()
