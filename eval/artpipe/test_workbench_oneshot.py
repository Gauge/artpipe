"""Unit tests for the one-shot 3D workbench helper (score, choose, correct, guide)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.retexture import raster
from workbench import oneshot_correct, oneshot_fuse, oneshot_guide, oneshot_score
from workbench.sight import Sight, from_glb


def _render_cutout(mesh: trimesh.Trimesh, path: Path, size: int = 256, yaw: float = 20.0, pitch: float = 15.0):
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    cam = raster.Camera(yaw, pitch, v, size, margin=0.14)
    x, y, z = cam.project(v)
    fid, _, _, _ = raster.fill(np.stack([x[f], y[f]], axis=-1), (size, size), z[f])
    mask = fid >= 0
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[mask, :3] = 175
    rgba[mask, 3] = 255
    Image.fromarray(rgba, mode="RGBA").save(path)


def _render_sheet(mesh: trimesh.Trimesh, folder: Path, size: int = 256):
    folder.mkdir(parents=True, exist_ok=True)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    mid = 0.5 * (lo + hi)
    directions = [("front", 0, 0), ("left", 90, 0), ("back", 180, 0), ("right", 270, 0), ("top", 0, 90)]
    views = []
    reaches = []
    for name, yw, pt in directions:
        cam = raster.Camera(yw, pt, v, size)
        reach = float(max(np.abs((v - mid) @ cam.right).max(), np.abs((v - mid) @ cam.up).max()))
        reaches.append(reach)
        views.append({
            "name": name, "image": f"{name}.png", "yaw": yw, "pitch": pt, "size": size,
            "centre": [float(mid @ cam.right), float(mid @ cam.up)],
        })
    scale = size * 0.86 / 2.0 / max(reaches)
    for entry in views:
        entry["scale"] = scale
        sight = Sight.read(entry, (size, size))
        xy, z = sight.project(from_glb(v))
        fid, _, _, _ = raster.fill(xy[f], (size, size), z[f])
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        rgba[fid >= 0, :3] = [180, 120, 90]
        rgba[fid >= 0, 3] = 255
        Image.fromarray(rgba, mode="RGBA").save(folder / entry["image"])
    doc = {
        "schema": "artpipe.views/1",
        "height": float(hi[1] - lo[1]),
        "low": lo.tolist(),
        "high": hi.tolist(),
        "views": views,
    }
    views_json = folder / "views.json"
    views_json.write_text(json.dumps(doc, indent=1))
    return views_json


def _make_cylinder(radius: float = 0.15, height: float = 0.5, sections: int = 48) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    # Stand upright on Y=0 (trimesh cylinder axis is Z by default)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    m.vertices[:, 1] -= m.vertices[:, 1].min()
    return m


class OneshotWorkbenchTests(unittest.TestCase):
    def test_image_inputs_require_matching_prior_and_foreground(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rgb = root / "rgb.png"
            Image.new("RGB", (96, 64)).save(rgb)
            with self.assertRaisesRegex(ValueError, "alpha"):
                oneshot_score.prepare_target(rgb)
            cutout = root / "cutout.png"
            _render_cutout(_make_cylinder(), cutout)
            with self.assertRaises(OSError):
                oneshot_score.prepare_target(cutout, root / "missing.npz")
            prior = root / "prior.npz"
            np.savez(prior, depth=np.ones((9, 9)))
            with self.assertRaisesRegex(ValueError, "dimensions"):
                oneshot_score.prepare_target(cutout, prior)

    def test_depth_ties_are_not_correct_order_and_missing_overlap_costs(self):
        size = 64
        y, x = np.indices((size, size))
        mask = (x >= 8) & (x < 56) & (y >= 8) & (y < 56)
        normals = np.zeros((size, size, 3))
        normals[..., 2] = 1
        tgt = {"size": size, "mask": mask, "rgb": np.zeros_like(normals), "gray": np.zeros_like(x),
               "da3_depth": x.astype(float), "da3_normals": normals}
        flat = oneshot_score._view_metrics(tgt, mask, np.zeros_like(x), normals, None)
        missing = oneshot_score._view_metrics(tgt, np.zeros_like(mask), x, normals, None)
        self.assertEqual(flat["depth_order_err_pct"], 50.0)
        self.assertEqual(missing["depth_order_err_pct"], 50.0)
        self.assertEqual(missing["normal_da3_err_deg"], 90.0)

    def test_surface_silhouette_does_not_disappear_when_winding_reverses(self):
        mesh = trimesh.Trimesh(
            vertices=[[-1, -1, 0], [0, -1, 0], [-1, 1, 0], [0, -1, 0], [1, -1, 0], [1, 1, 0]],
            faces=[[0, 1, 2], [3, 5, 4]], process=False)
        v, f, _, _ = oneshot_score.normalize_mesh(mesh)
        params = (0.0, 40.0, 0.0, 36.0, 32.0, 32.0, 0.0)
        normals = oneshot_score.smooth_vertex_normals(v, f)
        a = oneshot_score._render_exact(v, f, normals, None, params, 64)[0]
        b = oneshot_score._render_exact(v, f[:, ::-1], -normals, None, params, 64)[0]
        np.testing.assert_array_equal(a, b)

    def test_agreement_identical_geometry_has_no_sampling_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "box.stl"
            trimesh.creation.box().export(path)
            cam = {"yaw": 0, "pitch": 0, "roll": 0}
            agreement = oneshot_score.agreement_map(path, cam, [(path, cam)])
            self.assertEqual(agreement["disagree_p90_pct"], 0.0)

    def test_correction_preserves_source_materials_including_alpha(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene = trimesh.Scene()
            for name, shift, rgba, alpha in [
                ("body", 0, [180, 50, 40, 255], "OPAQUE"),
                ("window", 0.35, [30, 130, 220, 110], "BLEND"),
            ]:
                part = trimesh.creation.box(extents=[0.4, 0.5, 0.3])
                part.visual = trimesh.visual.TextureVisuals(
                    uv=np.zeros((len(part.vertices), 2)),
                    material=trimesh.visual.material.PBRMaterial(
                        name=name, baseColorFactor=rgba, alphaMode=alpha),
                )
                scene.add_geometry(part, node_name=name, transform=trimesh.transformations.translation_matrix([shift, 0.2, 0]))
            source = root / "input.glb"
            scene.export(source)
            sheet = _render_sheet(scene.to_geometry(), root / "sheet", size=128)
            with patch.object(oneshot_correct, "export_uv_glb", side_effect=AssertionError("transparency must survive")):
                report = oneshot_correct.correct_mesh(source, sheet, root / "out")
            out = trimesh.load(report["final_glb"], force="scene")
            self.assertEqual({m.visual.material.name: m.visual.material.alphaMode for m in out.geometry.values()},
                             {"body": "OPAQUE", "window": "BLEND"})
            self.assertEqual(report["appearance"]["status"], "preserved")
            self.assertIn("transparency", " ".join(report["warnings"]))

    def test_correction_rejects_empty_opaque_or_underconstrained_sheet(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesh = trimesh.creation.box()
            sheet = _render_sheet(mesh, root, size=64)
            entry = json.loads(sheet.read_text())
            entry["views"] = entry["views"][:1]
            sheet.write_text(json.dumps(entry))
            with self.assertRaisesRegex(ValueError, "non-parallel"):
                oneshot_correct._load_views(sheet)
            Image.new("RGBA", (64, 64), (40, 40, 40, 255)).save(root / "front.png")
            with self.assertRaisesRegex(ValueError, "foreground"):
                oneshot_correct._load_views(sheet)

    def test_correction_does_not_accept_losing_an_opening(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[5:59, 5:59] = True
        mask[28:36, 28:36] = False
        filled = mask.copy()
        filled[28:36, 28:36] = True
        # Better total IoU after filling a real hole and cleaning the outside.
        before = mask.copy()
        before[2:5, 5:59] = True
        self.assertFalse(oneshot_correct._accept_masks([mask], [before], [filled]))

    def test_rounding_evidence_requires_a_face_on_axis_view(self):
        y, x = np.indices((100, 100))
        mask = (x - 50)**2 + (y - 50)**2 < 36**2
        sight = Sight(0, 72, 0, 1, [0, 0, 0], [50, 50])
        self.assertFalse(oneshot_correct.detect_circular_evidence(
            [{"name": "inclined", "sight": sight, "mask": mask}])["is_round"])

    def test_correction_preserves_handle_and_aligns_very_different_source_units(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handle = trimesh.creation.annulus(0.07, 0.14, 0.018, sections=32)
            handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            sheet = _render_sheet(handle, root / "sheet", size=128)
            for scale, fmt in [(1e-9, "obj"), (1e10, "ply")]:
                with self.subTest(scale=scale):
                    candidate = handle.copy()
                    candidate.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
                    candidate.apply_scale(scale)
                    path = root / f"handle.{fmt}"
                    if fmt == "obj":
                        path.write_text(trimesh.exchange.obj.export_obj(candidate, digits=18))
                    else:
                        candidate.export(path)
                    result = oneshot_correct.correct_mesh(path, sheet, root / fmt,
                                                          force_round=True, project_colour=False)
                    self.assertFalse(result["rounding"]["applied"])
                    self.assertLess(result["bending"]["final_worst_iou_err_pct"], 2.5)
                    self.assertTrue(result["ok"])
                    recovered = trimesh.load(result["final_glb"], force="mesh")
                    self.assertEqual(recovered.euler_number, 0)
                    self.assertTrue(recovered.is_watertight)

    def test_correction_rejects_incompatible_sheet(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cube = trimesh.creation.box(extents=[0.35] * 3)
            sheet = _render_sheet(cube, root / "sheet", size=128)
            path = root / "plate.stl"
            trimesh.creation.box(extents=[0.3, 0.002, 0.3]).export(path)
            result = oneshot_correct.correct_mesh(path, sheet, root / "out", project_colour=False)
            self.assertFalse((root / "out" / "corrected_geo.glb").exists())
            self.assertFalse(result["ok"])
            self.assertIsNone(result["final_glb"])

    def test_correction_uses_measured_axis_extents_when_the_views_agree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = trimesh.creation.box(extents=[0.5, 0.34, 0.27])
            sheet = _render_sheet(target, root / "sheet", size=128)
            squat = target.copy()
            squat.vertices[:, 1] *= 0.55
            source = root / "squat.glb"
            squat.export(source)
            report = oneshot_correct.correct_mesh(source, sheet, root / "out", project_colour=False)
            self.assertTrue(report["accepted"])
            self.assertLess(report["bending"]["final_worst_iou_err_pct"], 2.5)
            result = trimesh.load(report["final_glb"], force="mesh")
            np.testing.assert_allclose(result.extents, target.extents, atol=0.009)

    def test_correction_pins_one_strained_region_and_keeps_an_improving_region(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            body = trimesh.creation.box(extents=[0.45, 0.35, 0.28])
            tab = trimesh.creation.box(extents=[0.035, 0.03, 0.035])
            tab.apply_translation([0.33, 0.02, 0.05])
            source = trimesh.util.concatenate((body, tab))
            body.vertices[:, 1] *= 0.86
            target = trimesh.util.concatenate((body, tab))
            path = _render_sheet(target, root / "sheet", size=128)
            _, views = oneshot_correct._load_views(path)
            parts = np.asarray(source.vertices).copy()
            displacement = target.vertices - parts
            displacement[len(body.vertices)] = [0.1, 0., 0.]
            before = oneshot_correct.render_masks(parts, source.faces, views, 128)
            result, _ = oneshot_correct._try_displacement(
                parts, displacement, parts, source.faces, views, [view["mask"] for view in views],
                before, 128, before)
            np.testing.assert_allclose(result[:len(body.vertices)], target.vertices[:len(body.vertices)])
            np.testing.assert_array_equal(result[len(body.vertices):], parts[len(body.vertices):])

    def test_scale_tradeoff_requires_a_better_worst_view_and_checks_openings(self):
        want = np.zeros((64, 64), dtype=bool)
        want[7:57, 7:57] = True
        want[27:37, 27:37] = False
        nearly = want.copy()
        poorly = want.copy()
        poorly[7:19] = False
        tradeoff = want.copy()
        tradeoff[7:10] = False
        targets = [want, want]
        before = [poorly, nearly]
        after = [nearly, tradeoff]
        self.assertFalse(oneshot_correct._accept_masks(targets, before, after, registration=True))
        self.assertTrue(oneshot_correct._accept_masks(
            targets, before, after, registration=True, allow_tradeoff=True))
        tradeoff[27:37, 27:37] = True
        self.assertFalse(oneshot_correct._accept_masks(
            targets, before, after, registration=True, allow_tradeoff=True))

    def test_failed_projection_cannot_report_an_older_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesh = trimesh.creation.box(extents=[0.35] * 3)
            source = root / "box.glb"
            mesh.export(source)
            sheet = _render_sheet(mesh, root / "sheet", size=128)
            old = root / "out" / "surfaced" / "model.glb"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"old")
            with (patch.object(oneshot_correct, "export_uv_glb", return_value=True),
                  patch.object(oneshot_correct, "_run_tool", return_value=(0, '{"ok": true}'))):
                report = oneshot_correct.correct_mesh(source, sheet, root / "out")
            self.assertEqual(Path(report["final_glb"]).name, "corrected_geo.glb")
            self.assertFalse(report["fromviews"]["projected"])
            self.assertFalse(report["accepted"])
            self.assertEqual(report["status"], "review")
            self.assertEqual(old.read_bytes(), b"old")

    def test_forced_rounding_cannot_hide_a_worse_result_in_its_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "input.glb"
            mesh = _make_cylinder()
            mesh.export(source)
            sheet = _render_sheet(mesh, root / "sheet", size=128)

            def shrink(vertices, *_args, **_kwargs):
                return vertices * [0.6, 1.0, 0.6], {"applied": True}

            with patch.object(oneshot_correct, "round_around_y", side_effect=shrink):
                report = oneshot_correct.correct_mesh(source, sheet, root / "out",
                                                      force_round=True, project_colour=False)
            self.assertFalse(report["rounding"]["applied"])
            self.assertLess(report["bending"]["init_worst_iou_err_pct"], 2.5)
            self.assertLess(report["bending"]["final_worst_iou_err_pct"], 2.5)

    def test_guide_measures_bounds_of_unsampled_part(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = trimesh.creation.box()
            tip = trimesh.creation.box(extents=[1e-6] * 3)
            tip.apply_translation([2, 0, 0])
            path = root / "object.glb"
            trimesh.util.concatenate((base, tip)).export(path)
            report = oneshot_guide.build_guide(path, root / "guide.json")
            self.assertAlmostEqual(report["outer_size_mm"]["x_width"], 2500.0, delta=0.1)

    def test_thin_subvoxel_mesh_has_no_invented_interior(self):
        thin = trimesh.creation.box(extents=[0.1, 0.1, 0.0001])
        thin.apply_translation([0.08, 0.08, 0.075])
        field, missing = oneshot_fuse._mesh_sdf_grid(thin, (17, 17, 17), np.zeros(3), 0.01)
        self.assertTrue(np.all(field >= 0))
        self.assertGreater(missing, 0.9)

    def test_invalid_cli_input_returns_json(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools/artpipe/workbench/oneshot.py"), "score", "missing.glb", "missing.png"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(json.loads(proc.stdout)["ok"])
        self.assertEqual(proc.stderr, "")

    def test_fusion_cannot_overwrite_a_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mesh = trimesh.creation.box(extents=[0.3, 0.4, 0.24])
            sheet = _render_sheet(mesh, root / "sheet", size=64)
            source = root / "fused_median.glb"
            mesh.export(source)
            previous = source.read_bytes()
            with self.assertRaisesRegex(ValueError, "source meshes intact"):
                oneshot_fuse.fuse_meshes(sheet, [("front", source), ("back", source)], root, mode="median", grid_res=32)
            self.assertEqual(source.read_bytes(), previous)

    def test_fused_extraction_preserves_cavity_and_other_shell(self):
        with tempfile.TemporaryDirectory() as td:
            x, y, z = np.indices((60, 48, 48), dtype=float)
            radius = np.sqrt((x - 18)**2 + (y - 24)**2 + (z - 24)**2)
            outer = np.maximum(radius - 14, 8 - radius)
            other = np.sqrt((x - 46)**2 + (y - 24)**2 + (z - 24)**2) - 7
            path = Path(td) / "hollow.glb"
            result = oneshot_fuse._extract_shell(np.minimum(outer, other), np.zeros(3), np.ones(3), path)
            self.assertEqual(result["pieces"], 3)
            self.assertTrue(result["watertight"])
            mesh = trimesh.load(path, force="mesh")
            self.assertEqual(sum(part.volume < 0 for part in mesh.split(only_watertight=False)), 1)

    def test_fusion_rejects_open_input_and_caps_grid_size(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            box = trimesh.creation.box()
            sheet = _render_sheet(box, root / "sheet", size=96)
            box.submesh([range(len(box.faces) - 1)], append=True).export(root / "open.stl")
            specs = [("front", root / "open.stl"), ("back", root / "open.stl")]
            with self.assertRaisesRegex(ValueError, "grid-res"):
                oneshot_fuse.fuse_meshes(sheet, specs, root / "out", grid_res=10000)
            with self.assertRaisesRegex(ValueError, "closed"):
                oneshot_fuse.fuse_meshes(sheet, specs, root / "out", grid_res=48)

    def test_fusion_median_does_not_do_view_weight_work(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            box = trimesh.creation.box(extents=[0.3, 0.4, 0.24])
            sheet = _render_sheet(box, root / "sheet", size=128)
            path = root / "box.ply"
            box.export(path)
            with patch.object(oneshot_fuse.raster, "fill", side_effect=AssertionError("unused view weights")):
                report = oneshot_fuse.fuse_meshes(
                    sheet, [("front", path), ("back", path)], root / "out", mode="median", grid_res=40)
            self.assertTrue(report["outputs"]["median"]["watertight"])

    def test_score_and_choose_reject_floating_and_open_meshes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean = _make_cylinder()
            cutout = root / "cutout.png"
            _render_cutout(clean, cutout)

            # Good try: clean watertight cylinder
            good_p = root / "good.glb"
            clean.export(str(good_p))

            # Bad try 1: extra floating debris piece
            debris = trimesh.creation.icosphere(subdivisions=1, radius=0.05)
            debris.apply_translation([0.28, 0.25, 0.0])
            bad_float_p = root / "bad_float.glb"
            trimesh.util.concatenate([clean.copy(), debris]).export(str(bad_float_p))

            # Bad try 2: open mesh with missing faces
            open_m = clean.copy()
            open_m.update_faces(np.arange(len(open_m.faces)) >= 40)
            bad_open_p = root / "bad_open.glb"
            open_m.export(str(bad_open_p))

            choice = oneshot_score.choose_best(cutout, [bad_float_p, bad_open_p, good_p], out_dir=root / "chosen")
            self.assertEqual(Path(choice["chosen"]).name, "good.glb")
            self.assertTrue((root / "chosen" / "choice.json").exists())
            self.assertTrue((root / "chosen" / "agreement.npz").exists())
            # Verify topology checks caught floating pieces and open edges
            by_name = {Path(d["glb"]).name: d for d in choice["details"]}
            self.assertEqual(by_name["good.glb"]["topology"]["pieces"], 1)
            self.assertTrue(by_name["good.glb"]["topology"]["watertight"])
            self.assertGreater(by_name["bad_float.glb"]["topology"]["pieces"], 1)
            self.assertFalse(by_name["bad_open.glb"]["topology"]["watertight"])

    def test_correct_rounds_squared_cylinder_and_improves_outlines(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            truth_cyl = _make_cylinder(radius=0.18, height=0.50, sections=48)
            views_json = _render_sheet(truth_cyl, root / "sheet", size=256)

            # Create a squared-off, slightly mis-scaled version of the cylinder
            squared = truth_cyl.copy()
            v = squared.vertices.copy()
            ang = np.arctan2(v[:, 2], v[:, 0])
            rad = np.hypot(v[:, 0], v[:, 2])
            # Square distortion: inflate diagonals by ~18%
            sq_factor = 1.0 + 0.16 * np.cos(4.0 * (ang - np.pi / 4.0))
            mid = rad > 0.10
            v[mid, 0] *= sq_factor[mid]
            v[mid, 2] *= sq_factor[mid]
            squared.vertices = v * 0.92
            sq_glb = root / "squared.glb"
            squared.export(str(sq_glb))

            rep = oneshot_correct.correct_mesh(sq_glb, views_json, root / "corrected", project_colour=False)
            self.assertTrue(rep["rounding"]["applied"])
            self.assertLess(rep["bending"]["final_mean_iou_err_pct"], 5.0)
            self.assertTrue(Path(rep["final_glb"]).exists())

    def test_guide_and_cli_short_json_with_next(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cyl = _make_cylinder(radius=0.10, height=0.40, sections=36)
            glb = root / "cyl.glb"
            cyl.export(str(glb))
            guide_p = root / "guide.json"

            p = subprocess.run(
                [sys.executable, str(ROOT / "tools/artpipe/workbench/oneshot.py"),
                 "guide", str(glb), "--out", str(guide_p), "--sizes-mm", "200,400,200"],
                capture_output=True, text=True, check=True,
            )
            ans = json.loads(p.stdout)
            self.assertTrue(ans["ok"])
            self.assertIn("next", ans)
            self.assertAlmostEqual(ans["outer_size_mm"]["y_height"], 400.0, delta=2.0)

            guide = json.loads(guide_p.read_text())
            self.assertEqual(guide["schema"], "artpipe.oneshot_guide/1")
            self.assertGreaterEqual(len(guide["sections_along_height_y"]), 5)
            self.assertTrue(any(row["round_hint"] for row in guide["sections_along_height_y"]))
            self.assertEqual(guide["warnings"], [])

            # Supplying a much larger depth than a straight mesh must NOT stretch thickness,
            # and must emit a clear warning about unseen bend/offset.
            guide_warn_p = root / "guide_warn.json"
            g_warn = oneshot_guide.build_guide(glb, guide_warn_p, sizes_mm=[200.0, 400.0, 350.0])
            self.assertAlmostEqual(g_warn["outer_size_mm"]["z_depth"], 200.0, delta=3.0)
            self.assertTrue(any("z_depth" in w for w in g_warn["warnings"]))

    def test_fuse_joins_two_angle_meshes_into_one_closed_shell(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Asymmetric T-shape box + protrusion so front and back see different halves
            body = trimesh.creation.box(extents=[0.30, 0.40, 0.24])
            body.apply_translation([0.0, 0.20, 0.0])
            views_json = _render_sheet(body, root / "sheet", size=192)
            # Two single-view meshes: front view mesh (slightly distorted back) and back view mesh (slightly distorted front)
            m_front = body.copy()
            v1 = m_front.vertices.copy()
            v1[v1[:, 2] < 0, 2] *= 1.15
            m_front.vertices = v1
            p_front = root / "m_front.glb"
            m_front.export(str(p_front))

            m_back = body.copy()
            # Rotate into back camera's +Z canonical frame (yaw 180)
            m_back.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]))
            p_back = root / "m_back.glb"
            m_back.export(str(p_back))

            p = subprocess.run(
                [sys.executable, str(ROOT / "tools/artpipe/workbench/oneshot.py"),
                 "fuse", str(views_json), f"front={p_front}", f"back={p_back}",
                 "--out", str(root / "fused"), "--mode", "all", "--grid-res", "48"],
                capture_output=True, text=True, check=True,
            )
            ans = json.loads(p.stdout)
            self.assertTrue(ans["ok"])
            self.assertTrue(ans["watertight"])
            self.assertEqual(ans["pieces"], 1)
            self.assertTrue((root / "fused" / "fused_carved.glb").exists())
            self.assertTrue((root / "fused" / "median_disagreement.npz").exists())


if __name__ == "__main__":
    unittest.main()
