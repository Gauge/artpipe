"""Short hair gets the drawn volume on any head, also on one that was built elsewhere than drawn."""
from pathlib import Path
import sys
import unittest

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tools/artpipe"))
from capabilities.garmentextract.projection import project  # noqa: E402
from capabilities.objectfit.hair_volume import (Placed, drawn_edge, moved_picture, one_temple, onto_ears, onto_head,  # noqa: E402
                                                outline_match, raised_cap, soft_rim, without_tongues)
from capabilities.objectfit import hair_texture  # noqa: E402
from capabilities.retexture.raster import fill  # noqa: E402

SIZE = (300, 340)
CAMERA = {"image_size": SIZE, "height_m": .25, "distance_m": 4., "middle_row": 170.,
          "views": {a: {"turn": float(a), "tilt_down_degrees": 0., "focal_pixels": 4000., "axis_column": 150.}
                    for a in ("000", "090", "180", "270")}}
LIFT = .014


def head(shift=0.):
    """A head with two ears; the points of the ears are returned apart."""
    ball = trimesh.creation.icosphere(subdivisions=4, radius=1.)
    ball.apply_scale([.075, .105, .095])
    ears = []
    for side in (-1, 1):
        ear = trimesh.creation.icosphere(subdivisions=3, radius=1.)
        ear.apply_scale([.008, .026, .014])
        ear.apply_translation([side*.078, -.005, -.01])
        ears.append(ear)
    whole = trimesh.util.concatenate([ball, *ears])
    whole.apply_translation([shift, .25, 0])
    whole = trimesh.Trimesh(whole.vertices, whole.faces, process=False)
    return whole, whole.vertices[len(ball.vertices):].copy(), len(ball.vertices), len(ball.faces)


def drawings(body, points, faces):
    """What a draughtsman would show of hair that stands LIFT off the skull behind a line over the forehead."""
    ball = body.vertices[:points]
    middle = ball.mean(0)
    hair = middle+(ball-middle)*(1+LIFT/np.linalg.norm(ball-middle, axis=1))[:, None]
    F = body.faces[:faces]
    at = (ball-middle)[F].mean(1)
    F = F[at[:, 1] > .035+.5*np.minimum(at[:, 2], .09)-.02]
    P, T = np.vstack((body.vertices, hair)), np.vstack((body.faces, F+len(body.vertices)))
    labels, bald = {}, {}
    for a, view in CAMERA["views"].items():
        uv, near = project(P, CAMERA, view)
        labels[a] = fill(uv[T], SIZE, -near[T])[0] >= len(body.faces)
        bald[a] = fill(uv[body.faces], SIZE, -near[body.faces])[0] >= 0
    return labels, bald


class Volume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body, cls.ears, points, faces = head()
        cls.labels, cls.bald = drawings(cls.body, points, faces)

    def cap(self, body, ears, labels):
        return raised_cap(body, CAMERA, labels, ears, {}, np.array([90., 80., 70.]))

    def check(self, report, mesh, body, labels):
        for angle, row in outline_match(mesh.vertices, mesh.faces, body, CAMERA, labels).items():
            self.assertGreater(row["covered"], .9, angle)
            self.assertLess(row["beyond"], .1, angle)
        self.assertGreater(report["cap_thickness_mm"], 1000*LIFT*.7)
        self.assertLess(report["cap_thickness_mm"], 1000*LIFT*1.3)
        # Between two views no outline limits the hair, so it may stand off a little more there.
        self.assertLess(report["thickest_mm"], 1000*LIFT*1.7)
        self.assertTrue(mesh.is_volume)

    def test_drawn_outline_becomes_thickness_that_ends_at_the_line(self):
        mesh, skin, rim, report = self.cap(self.body, self.ears, self.labels)
        self.check(report, mesh, self.body, self.labels)
        height = np.linalg.norm(mesh.vertices[:len(skin)]-skin, axis=1)
        self.assertLess(height[np.unique(rim)].max(), .003)

    def test_drawings_are_laid_over_a_head_that_stands_elsewhere(self):
        body, ears, *_ = head(.006)
        moves = onto_head(body, CAMERA, self.bald, ears)
        self.assertGreater(moves["000"].matrix[0, 2]+150*(moves["000"].matrix[0, 0]-1), 4)
        labels = {a: moved_picture(m, moves[a], SIZE) for a, m in self.labels.items()}
        mesh, _, _, report = self.cap(body, ears, labels)
        self.check(report, mesh, body, labels)

    def test_the_line_goes_where_the_drawing_changes_colour(self):
        y, x = np.mgrid[:120, :160]
        hair = y < 50+14*np.exp(-((x-80)/14.)**2)
        noise = np.random.default_rng(3).normal(0, 6, (120, 160, 3))
        picture = np.clip(np.where(hair[..., None], [150, 150, 150], [205, 150, 120])+noise, 0, 255)
        rough, everywhere = y < 54, np.ones(hair.shape, bool)
        fine = drawn_edge(rough, picture, everywhere)
        self.assertGreater((fine == hair).mean(), .985)
        self.assertGreater(np.where(fine[:, 80])[0].max(), 58)
        same = np.full_like(picture, 150)+noise
        np.testing.assert_array_equal(drawn_edge(rough, same, everywhere), rough)

    def test_the_drawing_goes_along_to_an_ear_that_was_built_elsewhere(self):
        view = CAMERA["views"]["090"]
        uv = project(self.ears[self.ears[:, 0] > 0], CAMERA, view)[0]
        middle, half = (uv.max(0)+uv.min(0))/2, np.ptp(uv, axis=0)/2
        drawn = middle+[8, 10]
        y, x = np.mgrid[:SIZE[1], :SIZE[0]]
        mark = (((x+.5-drawn[0])/half[0])**2+((y+.5-drawn[1])/half[1])**2) < 1
        mark[5:12, 5:12] = True
        place = Placed(np.eye(2, 3))
        onto_ears({"090": place}, CAMERA, self.ears, {"090": mark})
        np.testing.assert_allclose(place.source(middle[None])[0], drawn, atol=1.5)
        far = np.array([[5., 5.], [290., 330.]])
        np.testing.assert_allclose(place.source(far), far, atol=.5)
        step = place.source(np.c_[np.arange(20., 280.), np.full(260, middle[1])])[:, 0]
        self.assertTrue((np.diff(step) > 0).all())

    def test_the_side_line_of_the_temple_comes_to_the_front_line(self):
        moves = {a: Placed(np.eye(2, 3)) for a in ("000", "090")}
        front = self.labels["000"]
        off = np.roll(self.labels["090"], 12, axis=1)
        one_temple(moves, CAMERA, {"000": front, "090": off}, self.body, self.ears)
        self.assertIsNotNone(moves["090"].line)
        rows, where, *_ = moves["090"].line
        laid = moved_picture(off, moves["090"], SIZE)
        top = project(np.array([[0, self.ears[:, 1].max()+.016, 0]]), CAMERA, CAMERA["views"]["090"])[0][0, 1]
        def miss(label):
            return np.median([abs(np.where(np.r_[False, ~label[int(y), :150]])[0].max()-x)
                              for y, x in zip(rows[1:-1], where[1:-1]) if y < top])
        self.assertGreater(miss(off), 8)
        self.assertLess(miss(laid), 4)
        step = [moves["090"].source(np.c_[np.arange(20., 280.), np.full(260, y)])[:, 0] for y in rows]
        self.assertTrue((np.diff(step, axis=1) >= -1e-6).all())

    def test_a_thin_moustache_is_no_tongue(self):
        plate = trimesh.creation.box([.08, .04, .002]).subdivide_to_size(.002)
        x, y = plate.vertices[:, 0], plate.vertices[:, 1]
        joined = np.where((np.abs(x) > .022) | (np.abs(y) < .0025), .001, -.001)
        self.assertGreater(without_tongues(plate, joined, np.zeros(len(x), bool))[(np.abs(x) < .01) & (np.abs(y) < .001)].min(), 0)
        tongue = np.where((x > .022) | ((x > -.01) & (np.abs(y) < .0025)), .001, -.001)
        self.assertLess(without_tongues(plate, tongue, np.zeros(len(x), bool))[(x < 0) & (x > -.008)].max(), 0)

    def test_light_of_one_view_goes_and_strands_stay(self):
        ball = trimesh.creation.icosphere(subdivisions=4, radius=.08)
        ball.apply_translation([0, .25, 0])
        art = []
        rows = np.arange(SIZE[1])[:, None]*np.ones(SIZE[0])
        strands = 120+12*np.sin(rows*2.)
        for a, view in CAMERA["views"].items():
            uv, near = project(ball.vertices, CAMERA, view)
            mask = fill(uv[ball.faces], SIZE, -near[ball.faces])[0] >= 0
            x = (np.arange(SIZE[0])-150)/80.
            lamp = 1-.45*np.clip(x, 0, 1) if a == "000" else np.ones(SIZE[0])
            art.append((a, view, mask[..., None].astype("f4"), (strands*lamp)[..., None].repeat(3, 2).astype("f4")))
        even = hair_texture.even_light(art, ball, CAMERA)
        band = slice(140, 200)
        def tilt(p):
            return p[band, 110:125].mean()/p[band, 190:205].mean()
        self.assertGreater(tilt(art[0][3]), 1.2)
        self.assertLess(tilt(even[0][3]), 1.1)
        self.assertGreater(even[0][3][band, 150, 0].std(), 6)

    def test_marks_beside_the_head_say_what_to_do(self):
        empty = {a: np.zeros_like(m) for a, m in self.labels.items()}
        for m in empty.values():
            m[:12, :12] = True
        with self.assertRaisesRegex(ValueError, "hair outlines of step 2"):
            self.cap(self.body, self.ears, empty)

    def test_only_a_thin_rim_fades(self):
        edge = soft_rim(np.zeros(2), np.array([.0005, .010]))
        self.assertLessEqual(edge[0], 0)
        self.assertGreater(edge[1], .0018)


if __name__ == "__main__":
    unittest.main()
