"""Covered spans continue from measured neighbours, including the closing seam."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from band_station import interpolate, transfer  # noqa: E402


class StationTests(unittest.TestCase):
    def test_fringe_clusters_do_not_weld_when_seated(self):
        from band_marks import separate_fringe

        pixels = np.array([[0,1],[0,2],[0,5],[0,6],[1,1],[1,2]])
        labels = np.array([1,1,2,2,1,1])
        travel = np.array([-2.,-2.,2.,2.,-2.,-2.])
        seated = pixels[:,1]-separate_fringe(pixels,labels,travel)
        np.testing.assert_allclose(np.diff(seated[:4]),[1.,.5,1.])
        np.testing.assert_allclose(seated[:2],seated[4:])

    def test_cover_and_join(self):
        a = np.zeros((2, 6, 3))
        a[0, 1] = 10
        a[0, 4] = 40
        valid = a[:, :, 0] > 0
        for closed, want in [
            (False, [10, 10, 20, 30, 40, 40]),
            (True, [20, 10, 20, 30, 40, 30]),
        ]:
            out = interpolate(a, valid, closed)
            np.testing.assert_allclose(out[:, :, 0], [want, want])

    def test_visible_gradient_and_hidden_crossing(self):
        camera = dict(
            distance_m=2,
            height_m=0,
            middle_row=50,
            views={"0": dict(turn=0, focal_pixels=180, axis_column=50)},
        )
        paths = np.zeros((10, 2, 3))
        paths[:, :, 0] = np.linspace(-0.36, 0.36, 10)[:, None]
        paths[:, :, 1] = [-0.09, 0.09]
        paths[:, :, 2] = 0.2
        rgb = np.repeat(np.arange(100, dtype=np.uint8)[None, :, None], 100, 0).repeat(
            3, 2
        )
        cover = np.zeros((100, 100), bool)
        cover[:, 45:55] = True
        rgb[cover] = 255
        p = transfer(
            paths,
            camera,
            {"000": rgb},
            {"000": np.ones_like(cover)},
            False,
            {"000": cover},
            None,
        )
        line = p[len(p) // 2, :, 0]
        self.assertGreater(int(line[-1]) - int(line[0]), 50)
        self.assertLess(abs(int(line[len(line) // 2]) - 52), 4)


class EndTests(unittest.TestCase):
    def test_waist_seats_at_both_ends(self):
        from types import SimpleNamespace
        from band_back import settle_tie

        rows = np.zeros((25, 28, 3))
        rows[:, :, 0] = np.linspace(-0.18, 0.18, 25)[:, None]
        apron = SimpleNamespace(vertices=np.array([[-0.20, 0, 0.01], [0.20, 0, 0.01]]))
        settle_tie(SimpleNamespace(vertices=rows.reshape(-1, 3)), apron, 0.03)
        np.testing.assert_allclose(rows[[0, -1], 0], apron.vertices)
        np.testing.assert_allclose(rows[12], 0)

    def test_already_joined_needs_no_extra_return(self):
        from types import SimpleNamespace
        from band_back import shoulder_return

        path = np.array([[0.2, 1.0, 0.02], [0.1, 0.5, 0.0]])
        bib = SimpleNamespace(vertices=path)
        joined, target = shoulder_return(path, bib, None, 0.03)
        self.assertIs(joined, path)
        np.testing.assert_allclose(target, path[0])
