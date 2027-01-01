"""Registered stereo evidence, held-out gating and unchanged surface."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.retexture import raster
from workbench import carved_evidence, carved_mesh as mesh, carved_refine_outline
from workbench import carved_relief, carved_relief_match
from workbench.carved_refine_geometry import read_quad_obj
from workbench.carved_refine_views import camera


def slab():
    grid = np.linspace(-20, 20, 26)
    x, y = np.meshgrid(grid, grid)
    top = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 6.0)))
    bottom = top.copy()
    bottom[:, 2] = 0
    ids = np.arange(x.size).reshape(x.shape)
    cells = np.column_stack(
        [a.ravel() for a in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1])]
    )
    border = np.concatenate((ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]))
    nxt = np.roll(border, -1)
    side = np.column_stack((nxt, border, border + x.size, nxt + x.size))
    return (
        np.concatenate((top, bottom)),
        np.concatenate((cells, cells[:, ::-1] + x.size, side)),
        x.size,
    )


def photograph(points, faces, view, path, textured):
    xy, z = view.project(points)
    index, bary, _hits, _depth = raster.fill(xy[faces], view.size, z[faces])
    hit = index >= 0
    sample = (points[faces[index[hit]]] * bary[hit, :, None]).sum(1)
    x, y, _ = sample.T
    if textured:
        stain = np.sin(0.64 * x + 0.35 * y) + np.cos(0.23 * x - 0.91 * y)
        rgb = np.stack(
            (
                115 + 23 * stain + 14 * np.cos(y * 0.7),
                110 + 19 * stain + 19 * np.sin(x * 0.64),
                110 + 20 * stain + 20 * np.cos((x + y) * 0.53),
            ),
            axis=1,
        )
    else:
        rgb = np.full((len(sample), 3), 110)
    image = np.zeros((*index.shape, 4), "u1")
    image[hit, :3] = rgb.round().astype("u1")
    image[hit, 3] = 255
    Image.fromarray(image).save(path)


class ReliefTests(unittest.TestCase):
    def test_obj_names_round_trip_independently_of_the_windows_locale(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                           [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
        quads = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
                          [2, 3, 7, 6], [3, 0, 4, 7]])
        triangles = mesh.triangulate(points, quads)
        normals = np.tile([0., 0., 1.], (8, 1))
        original_open = Path.open

        def local_open(path, mode="r", **kwargs):
            if path.suffix == ".obj" and "b" not in mode:
                kwargs.setdefault("encoding", "cp1252")
            return original_open(path, mode, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch.object(Path, "open", local_open):
            folder = Path(directory) / "sample part"
            folder.mkdir()
            name = "\u9752\u9285 plate"
            mesh.write_mesh(folder, name, points, quads, triangles, normals, triangles)
            restored, _, parts, _, _ = carved_relief.read_model(folder / "mesh.obj")
            self.assertEqual(parts[0][0], name)
            np.testing.assert_array_equal(restored, points)

    def run_case(self, textured, extension="obj"):
        points, quads, n = slab()
        truth = points.copy()
        truth[:n, 2] += 1.9 * np.exp(
            -((truth[:n, 0] - 1.0) ** 2 + truth[:n, 1] ** 2) / 67
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            src = root / "input"
            src.mkdir()
            tri = mesh.triangulate(points, quads)
            edge, adj = mesh.edge_topology(quads, len(points))
            normals, ids, _ = mesh.corner_normals(
                points, quads, tri, edge, adj, np.zeros(len(quads), bool)
            )
            mesh.write_mesh(src, "sample", points, quads, tri, normals, ids)
            views = []
            for name, yaw, pitch in (("top", 0, 90), ("oblique", 28, 51)):
                cam = camera(yaw, pitch, points, 144)
                photograph(truth, tri, cam, root / f"{name}.png", textured)
                views.append(
                    {"name": name, "image": name + ".png", "size": 144, **cam.told()}
                )
            (root / "sheet.json").write_text(json.dumps({"views": views}))
            patch = {
                "name": "central relief",
                "views": ["top", "oblique"],
                "box_px": [36, 36, 109, 109],
                "stride_px": 4,
                "search_mm": [-3, 3],
                "step_mm": 0.20,
                "support_mm": 5,
            }
            (root / "patches.json").write_text(json.dumps({"patches": [patch]}))
            model = src / f"mesh.{extension}"
            report = carved_relief.run(
                root / "sheet.json",
                model,
                root / "patches.json",
                root / "result",
            )
            if extension == "glb":
                before = carved_relief.read_model(model)[0]
                after = carved_relief.read_model(root / "result" / model.name)[0]
                bottom = before[:, 2] == 0
                np.testing.assert_array_equal(before[bottom], after[bottom])
                return report, before, after, int(bottom.sum())
            after, _ = read_quad_obj(root / "result" / model.name)
        return report, points, after, n

    def test_checked_relief_improves_withheld_depth_and_keeps_opposite_side(self):
        report, before, after, n = self.run_case(True)
        patch = report["patches"][0]
        self.assertEqual(patch["status"], "applied")
        self.assertGreaterEqual(patch["withheld_before"]["count"], 4)
        self.assertLess(
            patch["withheld_after"]["mae_mm"], 0.7 * patch["withheld_before"]["mae_mm"]
        )
        np.testing.assert_allclose(after[n:], before[n:], atol=1e-7)

    def test_without_texture_surface_is_not_checked_or_moved(self):
        report, before, after, _ = self.run_case(False)
        self.assertEqual(report["patches"][0]["status"], "not checked")
        self.assertEqual(
            report["unmeasured_surface"]["vertices_unchanged"], len(before)
        )
        np.testing.assert_allclose(after, before, atol=1e-7)

    def test_static_glb_exports_an_accepted_patch(self):
        report, before, after, _ = self.run_case(True, "glb")
        self.assertEqual(report["patches"][0]["status"], "applied")
        self.assertGreater(float(np.max(after[:, 2] - before[:, 2])), 0.3)

    def test_pixel_lookup_preserves_fractional_match_scores(self):
        field = np.array([[0.71, 0.44]], "f4")
        score = carved_relief_match.look(
            field, [0, 0, 2, 1], np.array([[0.5, 0.5], [2.5, 0.5]]), 0
        )
        np.testing.assert_allclose(score, [0.71, 0])

    def test_withheld_depth_checks_the_same_witnesses_in_both_meshes(self):
        before = np.array([4., 1., np.nan, .2])
        swapped = np.array([np.nan, 1., .1, .2])
        improved = np.array([3., 1., np.nan, .2])
        self.assertFalse(carved_relief.improved_depth(before, swapped))
        self.assertTrue(carved_relief.improved_depth(before, improved))

    def test_opposed_contours_can_extend_support_without_moving_in_depth(self):
        points, quads, _ = slab()
        faces = mesh.triangulate(points, quads)
        wider = points.copy()
        wider[:, 0] *= 1.04
        views = []
        for name, pitch in (("top", 90), ("bottom", -90)):
            cam = camera(0, pitch, points, 160)
            xy, _ = cam.project(wider)
            alpha = raster.silhouette(xy[faces], cam.size).astype("u1") * 255
            sky = alpha == 0
            distance = ndimage.distance_transform_edt(
                sky
            ) - ndimage.distance_transform_edt(~sky)
            views.append(
                carved_evidence.View(
                    name, cam, Path(name + ".png"), "views", alpha, distance
                )
            )
        after, report = carved_refine_outline.restore(
            points, faces, views, 1.2, np.zeros(len(points), bool)
        )
        self.assertEqual(report["status"], "applied")
        self.assertGreater(float(np.ptp(after[:, 0])), float(np.ptp(points[:, 0])))
        np.testing.assert_array_equal(after[:, 2], points[:, 2])


if __name__ == "__main__":
    unittest.main()
