"""Outlines read from a picture, thick plates and prisms, ropes, and how wood, cast iron and painted ornament go on where no picture shows them."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")        # before numpy loads: other work runs on the same machine

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside"), str(Path(__file__).parent)]
import quads as q
from test_workbench_frompicture import CAM, LAMP, Temp, ready, scene
from workbench import closed, frompicture, patches, sight


def polygon(size, corners, times=4):
    """A dark shape on a light ground with soft edges, as a photograph has."""
    page = Image.new("RGB", (size[0] * times, size[1] * times), (226, 226, 226))
    ImageDraw.Draw(page).polygon([(x * times, y * times) for x, y in corners], fill=(70, 50, 40))
    return page.resize(size, Image.Resampling.BOX)


def off_line(points, corners):
    """How far each point lies from a closed line."""
    a, b = np.asarray(corners, float), np.roll(np.asarray(corners, float), -1, 0)
    t = np.clip(((points[:, None] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * (b - a)), axis=-1).min(1)


class Outline(Temp):
    SHAPE = [(60, 50), (240, 62), (250, 120), (160, 128), (150, 220), (70, 210)]

    def test_rough_clicks_come_to_lie_on_the_edge(self):
        rough = np.array(self.SHAPE) + [(1.5, 1), (-1, 1.6), (-1.7, -.5), (1, -1.5), (-1.2, -1), (1.4, -1.4)]
        line = sight.trace(polygon((320, 280), self.SHAPE), rough, closed=True)
        self.assertLess(off_line(line, self.SHAPE).max(), .9)
        self.assertLess(off_line(np.array(self.SHAPE, float), line).max(), 2.2)          # the corners are there, a little rounded
        self.assertLess(len(line), 40)

    def test_a_given_place_stays_where_the_edge_is_covered(self):
        line = sight.trace(polygon((320, 280), self.SHAPE), [(150, 56), (200, 100), (160, 128)], given=(1,))
        self.assertLess(np.abs(line - (200, 100)).sum(1).min(), 1e-6)

    def test_the_command_writes_outlines_and_refuses_a_loose_camera(self):
        cam = sight.Sight(0, 0, 0, 2., (0, 0, 0), (160, 140), 900, (320, 280))
        polygon((320, 280), self.SHAPE).save(self.dir / "p.png")
        view = {"name": "p", "image": "p.png", "size": [320, 280], **cam.told()}
        (self.dir / "lines.json").write_text(json.dumps({"rim": {"plane": [[0, 0, 0], [0, -1, 0]], "past": [f"{x},{y}" for x, y in self.SHAPE], "closed": True}}))
        for loose, code in ((["x"], 1), ([], 0)):
            (self.dir / "views.json").write_text(json.dumps({"views": [{**view, "unanchored_axes": loose}]}))
            with mock.patch("sys.stdout", io.StringIO()) as out:
                self.assertEqual(sight.main(["trace", str(self.dir / "views.json"), str(self.dir / "lines.json"), "--out", str(self.dir / "o.json")]), code)
            self.assertEqual("known span" in out.getvalue(), bool(loose))
        line = np.array(json.loads((self.dir / "o.json").read_text())["rim"])
        want = cam.on_plane(np.array(self.SHAPE, float), [0, 0, 0], [0, -1, 0])
        self.assertLess(off_line(line[:, [0, 2]], want[:, [0, 2]]).max(), .6)
        self.assertTrue((self.dir / "o.png").is_file())

    def test_the_rim_of_a_thick_plate_is_read_from_the_side_that_shows(self):
        """A plate of 20 mm seen from the left above: its picture is wider than its front, its outline is not."""
        corners = np.array([(-60, 0, -40), (60, 0, -40), (60, 0, 40), (-60, 0, 40)], float)
        cam = sight.Sight(30, 20, 0, 2., (0, 0, 0), (300, 250), 900, (600, 500))
        from scipy.spatial import ConvexHull
        px = cam.project(np.concatenate([corners + (0, y, 0) for y in (-10, 10)]))[0]
        line = px[ConvexHull(px).vertices]
        dense = np.concatenate([line[k] + (np.roll(line, -1, 0)[k] - line[k]) * np.linspace(0, 1, 30, endpoint=False)[:, None] for k in range(len(line))])
        out = sight.rim_outline(cam, dense, [[0, 0, 0], [0, -1, 0]], 10., 0.)
        flat = cam.on_plane(dense, [0, 0, 0], [0, -1, 0])
        wide = lambda p, i: float(np.ptp(p[:, i]))
        self.assertGreater(max(wide(flat, 0) - 120, wide(flat, 2) - 80), 4)
        self.assertLess(np.median(off_line(out[:, [0, 2]], corners[:, [0, 2]])), .6)

    def test_a_size_of_nothing_says_level_and_gives_no_length(self):
        cam = sight.Sight(36, 20, 0, 1.6, (0, 0, 200), (500, 500), 1500, (1000, 1000))
        see = lambda *p: cam.project(np.array(p, float)[None])[0][0].tolist()
        t = np.linspace(.3, 5.8, 12)
        row = {"lens": "free", "hint": {"yaw": 30, "pitch": 15},
               "rings": {"seat": {"axis": "z", "at": [0, 0, None], "radius": None, "seen": cam.project(np.stack([150 * np.cos(t), 150 * np.sin(t), np.full(12, 400.)], -1))[0].tolist()}},
               "copies": {"foot": {"at": [None, None, 0], "seen": {"++": see(170, 140, 0), "-+": see(-170, 140, 0), "+-": see(170, -140, 0), "--": see(-170, -140, 0)}},
                          "knee": {"at": [None, None, None], "seen": {"++": see(120, 100, 250), "+-": see(120, -100, 250)}}},
               "sizes": {"level": {"between": ["knee++", "knee+-"], "along": "z", "mm": 0}, "spread": {"between": ["foot++", "foot-+"], "along": "x", "mm": 340},
                         "high": {"between": ["foot+-", "knee+-"], "along": "z", "mm": 250}}}
        got, found, _ = sight.solve(row, (1000, 1000))
        self.assertTrue(found["sure"], found["said"])
        self.assertLess(abs(got.yaw - 36) + abs(got.pitch - 20), 1)

    def test_a_globe_on_a_thin_post_is_read_too(self):
        cam = sight.Sight(36, 10, 0, 1.6, (0, 0, 200), (500, 500), 1500, (1000, 1000))
        half = lambda z: np.sqrt(np.maximum(60 ** 2 - (z - 200) ** 2, 8 ** 2))
        page = Image.new("RGB", (1000, 1000), (230, 230, 230))
        turn = np.linspace(0, 2 * np.pi, 200)
        for z in np.arange(0, 400, .5):
            ring = np.stack([half(z) * np.cos(turn), half(z) * np.sin(turn), np.full(200, z)], -1)
            ImageDraw.Draw(page).polygon([tuple(p) for p in cam.project(ring)[0]], fill=(90, 60, 40))
        rows = sight.profile(cam, np.asarray(page), (0, 0, 20), (0, 0, 380), 20)
        middle = next(r for r in rows if r["along"] == 180)
        self.assertIsNotNone(middle["half"])
        self.assertLess(abs(middle["half"] - 60), 2)


class Rope(unittest.TestCase):
    def test_strands_wind_around_and_the_body_stays_closed(self):
        wave = lambda a, s: .9 + .1 * np.abs(np.cos(1.5 * (a - 2 * np.pi * s / 34)))
        path = [(x, 0, 0) for x in range(0, 120, 2)]
        rope, bar = q.swept(path, 6, 24, wave=wave), q.swept(path, 6, 24)
        r = lambda m: np.linalg.norm(np.asarray(m["points"])[:, 1:], axis=1)
        self.assertAlmostEqual(float(r(bar).max()), 6, delta=.01)
        ring = r(rope)[r(rope) > 1]
        self.assertGreater(float(np.ptp(ring)), .4)
        self.assertLessEqual(float(ring.max()), 6.01)
        edges = {}
        for a, b, c in q.triangles(rope):
            for e in ((a, b), (b, c), (c, a)):
                edges[e] = edges.get(e, 0) + 1
        self.assertTrue(all(edges.get((b, a)) == 1 for a, b in edges))


@unittest.skipUnless(ready(closed.cad_python), "requires bubblewrap and the CAD Python")
class Solids(Temp):
    def test_outlines_become_bodies(self):
        script = self.dir / "in.py"
        script.write_text("""import json, numpy as np
from partkit import prism, taken, worn_plate
line = [(0, 0), (40, 0), (40, 0), (40, 20), (0, 20)]
box = {a: [round(float(v), 3) for v in prism(line, 2, 7, a).bounding_box()] for a in "xyz"}
back = prism(line[::-1], 2, 7)
plate = worn_plate([(0, 0), (80, 0), (80, 40), (0, 40)], holes=[[(30, 12), (50, 12), (50, 28), (30, 28)]], half=6, radius=3)
low, high = np.array(plate.bounding_box()).reshape(2, 3)
bored = plate - prism([(60, -5), (62, -5), (62, 45), (60, 45)], -20, 20)
part = taken(bored)
try:
    prism([(0, 0), (1, 0), (1, 0)], 0, 1); said = "taken"
except ValueError as error:
    said = str(error)
json.dump({"box": box, "volume": [prism(line, 2, 7).volume(), back.volume()], "size": (high - low).tolist(), "plate": plate.volume(), "open": plate.genus(), "pieces": len(bored.decompose()),
           "widest": float(np.ptp(np.asarray(part["points"])[:, 0])), "said": said}, open("/work/said.json", "w"))
""")
        done = closed.run("cad", script, self.dir / "job", threads=1)
        self.assertTrue(done["ok"], done)
        said = json.loads((self.dir / "job/said.json").read_text())
        self.assertEqual(said["box"], {"x": [2, 0, 0, 7, 40, 20], "y": [0, 2, 0, 40, 7, 20], "z": [0, 0, 2, 40, 20, 7]})
        np.testing.assert_allclose(said["volume"], 4000, rtol=1e-4)
        np.testing.assert_allclose(said["size"], (80, 12, 40), atol=1.2)
        self.assertEqual(said["open"], 1)
        self.assertTrue(.85 < said["plate"] / (12 * (80 * 40 - 20 * 16)) < 1, said)
        self.assertEqual(said["pieces"], 2)
        self.assertLess(abs(said["widest"] - 60), 1.2)          # the larger piece alone
        self.assertIn("three corners", said["said"])


class Broad(unittest.TestCase):
    """Small pieces carry what is fine; the change of tone wider than they are goes on by itself."""

    def sheet(self, piece, many):
        y, x = np.mgrid[:120, :200] * .5
        p = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        rng = np.random.default_rng(6)
        value = (.1 * ndimage.gaussian_filter(rng.normal(size=x.shape), 1, mode="wrap") * 3 + 1.6 * ndimage.gaussian_filter(rng.normal(size=x.shape), 12, mode="wrap") * 12 / 3).ravel()
        known = p[:, 0] < 55
        row = {"points": p, "normals": np.tile((0., 0, 1), (len(p), 1)), "grain": np.array([1., 0, 0]), "second": np.array([0, 1., 0]), "detail": np.repeat((value * known)[:, None], 3, 1),
               "known": known, "source": known, "place": np.zeros((len(p), 2))}
        (made,), told = patches.continue_detail([row], piece, .5, most=many)
        return value.reshape(x.shape), known.reshape(x.shape), made[:, 0].reshape(x.shape), told

    def test_an_average_never_goes_through_a_thin_wall(self):
        y, x = np.mgrid[:40, :40] * .5
        p = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        two = np.concatenate((p, p - (0, 0, .4)))
        n = np.concatenate((np.tile((0., 0, 1), (len(p), 1)), np.tile((0., 0, -1), (len(p), 1))))
        blur = patches.Blur(two, n, 1.)
        value = np.bincount(blur.index, np.repeat((0., 1.), len(p)), blur.count) / blur.held
        soft = blur(value[:, None].astype(np.float32), 4.)[:, 0][blur.index]
        self.assertLess(soft[:len(p)].max(), .02)
        self.assertGreater(soft[len(p):].min(), .98)

    def test_the_seen_stays_and_the_unseen_has_no_more_contrast_than_it(self):
        value, known, made, told = self.sheet(24., 300)
        self.assertTrue(np.allclose(made[known], value[known], atol=1e-5))
        away = made[:, 120:]
        fine = lambda v: float((v - ndimage.gaussian_filter(v, 3)).std())
        self.assertTrue(.5 < fine(away) / fine(value[:, :100]) < 1.6)
        self.assertLess(np.abs(away - np.median(value[known])).max(), 2.5 * np.abs(value[known] - np.median(value[known])).max())


class Ends(unittest.TestCase):
    """Wood whose grain runs up the post: its top and bottom are cut across."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.dir = Path(temp.name)
        scene(cls.dir)

    def work(self, parts, **rest):
        look = {"parts": parts, "lamp": {"towards": LAMP.tolist()}, **rest}
        work = frompicture.Work(self.dir / "m.glb", self.dir / "views.json", look, threads=1)
        work.open_sky()
        work.fit_lamp()
        work.found = work.spots()
        work.paint(last=True)
        return work, {p.name: p for p in work.parts}

    def test_a_face_across_the_grain_is_cut_wood_without_being_told(self):
        work, parts = self.work({"post": {"rough": .9, "directed": "wood", "grain": [0, 0, 1]}, "foot": {"rough": .9}})
        post = parts["post"]
        under = post.n[:, 2] < -.9
        self.assertGreater(post.cut[under].mean(), .95)
        self.assertFalse(post.cut[np.abs(post.n[:, 2]) < .5].any())
        self.assertFalse(post.cut[(post.n[:, 2] > .9) & (post.share[:, 0] > .99)].any())       # what the picture shows stays
        self.assertFalse(parts["foot"].cut.any())
        self.assertGreater((post.colour[under] @ frompicture.LUMA).std(), .04)                  # not flat

    def test_declared_ornament_goes_all_round(self):
        _, parts = self.work({"post": {"rough": .9, "pattern": True}, "foot": {"rough": .9}})
        post = parts["post"]
        self.assertTrue(np.array_equal(post.common, post.spot))
        self.assertTrue(np.isfinite(post.colour).all())

    def test_a_hidden_part_of_a_group_with_a_direction_takes_its_surface(self):
        q.write(self.dir / "three.glb", {"foot": q.block((60, 50, 12), (0, 0, 6), bevel=1), "post": q.turned([(0, 12), (12, 12), (12, 70), (0, 70)], 48),
                                         "pin": q.turned([(0, 20), (4, 20), (4, 60), (0, 60)], 24)})
        look = {"parts": {"*": {"rough": .9}, "p*": {"rough": .9, "directed": "wood", "grain": [0, 0, 1], "like": "wood"}}, "lamp": {"towards": LAMP.tolist()}}
        work = frompicture.Work(self.dir / "three.glb", self.dir / "views.json", look, threads=1)
        work.open_sky()
        work.fit_lamp()
        work.found = work.spots()
        work.paint(last=True)
        pin = next(p for p in work.parts if p.name == "pin")
        self.assertTrue(pin.hidden)
        self.assertTrue(np.isfinite(pin.colour).all())


class Seams(unittest.TestCase):
    def test_nothing_in_a_cast_shadow_comes_out_paler_than_the_light(self):
        rng = np.random.default_rng(1)
        lit = np.r_[np.ones(3000), np.full(1000, .3)]
        value = np.repeat(rng.normal(-1, .05, 4000)[:, None], 3, 1)
        value[3000:3200] += .6                                     # the seam
        out = frompicture.Work.not_paler(value, lit, np.ones(4000, bool))
        self.assertTrue(np.array_equal(out[:3000], value[:3000]))
        self.assertLess((out[3000:] @ frompicture.LUMA).max(), -.9)
        few = value[:100]
        self.assertIs(frompicture.Work.not_paler(few, lit[:100], np.ones(100, bool)), few)

    def test_shade_over_nearly_all_of_a_part_is_left_alone(self):
        value, lit = np.random.default_rng(1).normal(size=(1000, 3)), np.r_[np.ones(900) * .3, np.ones(100)]
        lit[:600] = np.linspace(.2, 3, 600)
        out = frompicture.Work.not_paler(value, lit, np.ones(1000, bool))
        self.assertLessEqual((out @ frompicture.LUMA - value @ frompicture.LUMA).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()
