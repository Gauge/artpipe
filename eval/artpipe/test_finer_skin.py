"""Finer skin: closed at the border, round, and moved by the same bones and shapes."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import finer_skin as fine  # noqa: E402


def ball(rings=8, around=12):
    """A closed ball with a seam: its first and last column lie on each other."""
    u, v = np.meshgrid(np.linspace(0, 1, around + 1), np.linspace(0, 1, rings + 1))
    a, b = u.ravel() * 2 * np.pi, v.ravel() * np.pi
    x = np.c_[np.sin(b) * np.sin(a), np.cos(b), np.sin(b) * np.cos(a)]
    x[np.isclose(u.ravel(), 1)] = x[np.isclose(u.ravel(), 0)]
    x[v.ravel() == 0], x[v.ravel() == 1] = (0, 1, 0), (0, -1, 0)
    tris = []
    for r in range(rings):
        for c in range(around):
            i = r * (around + 1) + c
            j = i + around + 1
            tris += [(i, j, i + 1)] * (r > 0) + [(i + 1, j, j + 1)] * (r < rings - 1)
    return (
        x.astype(np.float32),
        np.c_[u.ravel(), v.ravel()].astype(np.float32),
        np.array(tris),
    )


def open_edges(x, tris):
    same = fine.places(np.round(x, 6))[0]
    e = np.sort(same[tris[:, [[0, 1], [1, 2], [2, 0]]]].reshape(-1, 2), 1)
    return int((np.unique(e, axis=0, return_counts=True)[1] != 2).sum())


def figure(path):
    """The ball on two bones: the upper half on the head, the lower on the chest."""
    x, uv, tris = ball()
    f = fine.File.__new__(fine.File)
    f.parts, f.doc = (
        [],
        {"asset": {"version": "2.0"}, "bufferViews": [], "accessors": []},
    )
    high = (x[:, 1] > 0).astype(np.float32)
    j = np.tile(np.array([[0, 1, 0, 0]], np.uint8), (len(x), 1))
    w = np.c_[high, 1 - high, 0 * high, 0 * high].astype(np.float32)
    lift = np.zeros_like(x)
    lift[x[:, 1] > 0.5, 1] = 0.2
    at = {
        "POSITION": f.add(x, bounds=True),
        "NORMAL": f.add(x),
        "TEXCOORD_0": f.add(uv),
        "JOINTS_0": f.add(j),
        "WEIGHTS_0": f.add(w),
    }
    prim = {
        "attributes": at,
        "indices": f.add(tris.reshape(-1, 1).astype(np.uint32), 34963),
        "targets": [{"POSITION": f.add(lift, sparse=True)}],
    }
    cloth = {
        "attributes": {"POSITION": f.add(x * 2, bounds=True)},
        "indices": prim["indices"],
    }
    f.doc |= {
        "meshes": [
            {"name": "skin", "primitives": [prim], "extras": {"targetNames": ["up"]}},
            {"name": "coat", "primitives": [cloth]},
        ],
        "skins": [{"joints": [0, 1]}],
        "nodes": [
            {"name": "head"},
            {"name": "chest"},
            {"mesh": 0, "skin": 0},
            {"mesh": 1},
        ],
    }
    f.save(path)
    return x, tris


class FinerSkin(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.x, self.tris = figure(self.folder / "plain.glb")

    def read(self, name):
        f = fine.File(self.folder / name)
        prim = f.doc["meshes"][0]["primitives"][0]
        return (
            f,
            {k: f.read(v) for k, v in prim["attributes"].items()},
            f.read(prim["indices"]).reshape(-1, 3).astype(int),
            f.read(prim["targets"][0]["POSITION"]),
        )

    def test_border_to_plain_skin_stays_closed(self):
        self.assertEqual(open_edges(self.x, self.tris), 0)
        fine.finer(self.folder / "plain.glb", self.folder / "fine.glb")
        f, at, tris, _ = self.read("fine.glb")
        self.assertEqual(open_edges(at["POSITION"], tris), 0)
        whole = len(self.tris)
        self.assertTrue(
            1.5 * whole < len(tris) < 3.5 * whole
        )  # the lower half stays plain
        low = at["POSITION"][tris].max(1)[:, 1] < -0.4
        self.assertEqual(low.sum(), (self.x[self.tris].max(1)[:, 1] < -0.4).sum())
        self.assertEqual(f.doc["meshes"][1]["name"], "coat")
        np.testing.assert_array_equal(
            f.read(f.doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"]),
            self.x * 2,
        )

    def test_new_points_are_round_and_follow_bones_and_shapes(self):
        fine.finer(self.folder / "plain.glb", self.folder / "fine.glb", parts=None)
        _, at, tris, up = self.read("fine.glb")
        self.assertEqual(len(tris), 4 * len(self.tris))
        n = len(self.x)
        np.testing.assert_array_equal(at["POSITION"][:n], self.x)
        far = np.linalg.norm(at["POSITION"][n:], axis=1)
        self.assertLess(
            np.abs(far - 1).max(), 0.02
        )  # the plain middle lies up to .04 inside
        np.testing.assert_allclose(at["WEIGHTS_0"].sum(1), 1, atol=1e-6)
        self.assertTrue(
            ((up[n:, 1] > 0.05) & (up[n:, 1] < 0.15)).any()
        )  # half of the shape between moved and still
        self.assertAlmostEqual(float(up.max()), 0.2, 5)

    def test_a_corner_is_divided_until_it_is_gone_and_no_gap_opens(self):
        fine.finer(
            self.folder / "plain.glb", self.folder / "fine.glb", parts=None, corner=6
        )
        _, at, tris, _ = self.read("fine.glb")
        x = at["POSITION"].astype(float)
        self.assertEqual(open_edges(x, tris), 0)
        self.assertGreater(len(tris), 6 * len(self.tris))
        n = fine.directions(x, tris, fine.places(x)[0])
        ends = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        turn = np.degrees(
            np.arccos(np.clip((n[ends[:, 0]] * n[ends[:, 1]]).sum(1), -1, 1))
        )
        self.assertLess(np.quantile(turn, 0.99), 10)
        self.assertLess(np.abs(np.linalg.norm(x, axis=1) - 1).max(), 0.03)

    def test_lids_and_lips_keep_straight_edges(self):
        region = np.where(self.x[:, 1] > 0.5, "lip_up", "skin")
        np.savez(self.folder / "model.npz", points=self.x, region=region)
        low = []
        for model in (None, self.folder / "model.npz"):
            fine.finer(
                self.folder / "plain.glb", self.folder / "fine.glb", model, parts=None
            )
            new = self.read("fine.glb")[1]["POSITION"][len(self.x) :]
            low.append(np.linalg.norm(new[new[:, 1] > 0.6], axis=1).min())
        self.assertGreater(low[0], 0.99)
        self.assertLess(low[1], 0.98)


if __name__ == "__main__":
    unittest.main()
