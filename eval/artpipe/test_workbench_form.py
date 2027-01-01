"""Models built from a form, corrected against their pictures and proposed from them, on a small made-up stand."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe")]
from workbench import fit_check, form, form_build, form_evidence, form_fit, form_propose, form_shapes, form_views
from workbench import finish, fromviews
from workbench.inside import assemble
from workbench.sight import Sight

try:
    form_shapes.manifold()
except (ImportError, OSError) as missing:               # `./art setup` brings it
    raise unittest.SkipTest(f"Manifold is not installed: {missing}") from missing

SIZE, SCALE, HIGH = 320, 3600., .07
VIEWS = {"front": (0, 0), "left": (90, 0), "back": (180, 0), "right": (270, 0), "top": (0, 90), "below": (0, -90), "diagonal_045": (45, 0), "raised_225": (225, 40)}
TONES = {"plate": (.50, .36, .22), "post": (.25, .33, .48), "peg": (.75, .68, .30)}


def stand():
    """A plate with a turned post in it and a peg through the post."""
    return {"schema": "artpipe.form/1", "name": "stand", "sheet": "sheet_views.json",
            "materials": {"oak": {"kind": "wood", "color": "#80603a"}, "steel": {"kind": "metal", "color": "#40547a"}, "brass": {"kind": "metal", "color": "#c0ae4c"}},
            "parts": [
                {"name": "plate", "kind": "box", "material": "oak", "size": [60, 36, 10], "at": [0, 0, 5], "from": {"size": "front", "at": "front"},
                 "seen": {"front": [[160, 268]], "top": [[75, 160]]}, "cut": [{"part": "post"}]},
                {"name": "post", "kind": "turned", "material": "steel", "at": [8, 0, 0], "from": {"at": "front", "profile": "front"},
                 "profile": [[6, 4], [6, 10], [12, 10.01], [12, 16], [8, 24], [8, 58], [11, 64], [11, 70]], "seen": {"front": [[189, 180]], "top": [[189, 160]]},
                 "joint": {"with": "plate", "how": "fits in", "remove": [0, 0, 30]}, "cut": [{"part": "peg"}]},
                {"name": "peg", "kind": "turned", "material": "brass", "axis": "x", "at": [0, 0, 44], "from": {"at": "front", "profile": "front"},
                 "profile": [[2.5, -14], [2.5, 30]], "seen": {"front": [[130, 126]]}, "joint": {"with": "post", "how": "fits in", "remove": [30, 0, 0]}}]}


def sheet(folder, model):
    """Pictures of the solids of a form with a sheet file, as a picture sheet lies on disk."""
    regions = type("None", (), {"shots": {}, "memo": {}})()
    bodies = form_build.make(model, folder, regions).made
    drawn = form_fit.Drawn(bodies)
    tri = drawn.points[drawn.faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    tone, rows = np.array([TONES[n] for n in drawn.names]), []
    for name, (yaw, pitch) in VIEWS.items():
        row = {"name": name, "image": f"{name}.png", "yaw": yaw, "pitch": pitch, "size": SIZE, "centre": [0., HIGH / 2 if abs(pitch) < 80 else 0.], "scale": SCALE}
        cam = Sight.read(row, (SIZE, SIZE))
        fine = Sight.read({**row, "size": 3 * SIZE, "scale": 3 * SCALE}, (3 * SIZE, 3 * SIZE))
        own, _, face = fit_check.drawn(fine, tri, drawn.owner, (3 * SIZE, 3 * SIZE))
        light = .6 + .4 * (normal @ (cam.back + .3 * cam.up)).clip(0, 1)
        image = np.where((own >= 0)[..., None], tone[np.maximum(own, 0)] * light[np.maximum(face, 0)][..., None], 0)
        alpha = (own >= 0).astype(float)
        small = lambda a: a.reshape(SIZE, 3, SIZE, 3, -1).mean((1, 3))
        a = small(alpha)
        rgb = np.where(a > 0, small(image) / np.maximum(a, 1e-6), 0)
        Image.fromarray(np.rint(255 * np.dstack((rgb, a))).astype("u1")).save(folder / f"{name}.png")
        rows.append(row)
    low, high = drawn.points.min(0) / 1000, drawn.points.max(0) / 1000
    glb = lambda p: [float(p[0]), float(p[2]), float(-p[1])]
    a, b = glb(low), glb(high)
    (folder / "sheet_views.json").write_text(json.dumps({"schema": "artpipe.sheet_views/1", "unit": "metres, Y up, the front looks towards +Z", "height": float(high[2] - low[2]),
                                                        "low": np.minimum(a, b).tolist(), "high": np.maximum(a, b).tolist(), "views": rows}))


class Stand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.dir = Path(temp.name)
        sheet(cls.dir, stand())

    def put(self, model, called="form.json"):
        (self.dir / called).write_text(form.written(model))
        return self.dir / called


class Form(Stand):
    def fault(self, change):
        model = stand()
        change(model["parts"])
        with self.assertRaises(form.FormError) as caught:
            form.read(self.put(model, "wrong.json"))
        return caught.exception.row

    def test_a_fault_names_part_field_and_what_is_allowed(self):
        row = self.fault(lambda p: p[1].update(kind="turnd"))
        self.assertEqual(("post", "kind"), (row["part"], row["field"]))
        self.assertIn("turned", json.dumps(row))
        row = self.fault(lambda p: p[0].update(size=[60, 36]))
        self.assertEqual(("plate", "size"), (row["part"], row["field"]))
        self.assertIn("width, depth, height", row["allowed"])

    def test_every_size_says_where_it_comes_from(self):
        row = self.fault(lambda p: p[0]["from"].pop("size"))
        self.assertEqual("plate", row["part"])
        self.assertIn("from", row["field"])

    def test_written_and_read_again_it_is_the_same(self):
        self.assertEqual(stand(), json.loads(form.written(stand())))


    def test_a_form_in_another_folder_takes_the_sheet_it_is_given(self):
        away = self.dir / "away"
        away.mkdir()
        (away / "form.json").write_text(form.written({**stand(), "sheet": "gone.json"}))
        with self.assertRaises(form.FormError) as caught:
            form.read(away / "form.json")
        self.assertEqual("sheet", caught.exception.row["field"])
        read, _, found = form.read(away / "form.json", self.dir / "sheet_views.json")
        self.assertEqual((self.dir / "sheet_views.json", "../sheet_views.json"), (found, read["sheet"]))


class Build(Stand):
    def test_finish_reports_how_much_of_the_atlas_has_photo_evidence(self):
        folder = self.dir / "with-finish"

        def surface(_, sheet, out, **options):
            out.mkdir(parents=True)
            (out / "model.glb").write_bytes(b"mesh")
            return {"seen_share": .625}

        with patch.object(finish, "finish", return_value={"model": "baked.glb", "seconds": 1, "texture_used": .7}), \
             patch.object(fromviews, "run", side_effect=surface):
            got = form_build.dressed(stand(), folder, self.dir / "sheet_views.json")
        self.assertEqual(62.5, got["seen_pct"])
        self.assertEqual(.7, got["texture_used"])

    def test_shape_failure_is_visible_in_the_build_summary(self):
        model = stand()
        model["parts"] = model["parts"][:1]
        model["parts"][0].pop("cut")
        with patch.object(form_build, "write", wraps=form_build.write) as write:
            got = form_build.build(self.put(model, "missing-parts.json"), self.dir / "missing-parts")
        self.assertEqual(1, write.call_count)
        self.assertTrue(got["ok"])
        self.assertEqual("fail", got.get("shape_status"))

    def test_the_right_form_meets_its_pictures_holds_and_comes_apart(self):
        out = form_build.build(self.put(stand()), self.dir / "right")
        self.assertTrue(out["ok"])
        self.assertLess(out["outline_worst_pct"], 1.5)
        self.assertGreater(out["borders_on_a_line_pct"], 90)
        self.assertTrue(out["parts_held"])
        self.assertEqual("pass", out["taken_apart"])
        self.assertTrue((self.dir / "right/look.jpg").is_file() or not out["next"])

    def test_a_wrong_part_comes_first_in_the_answer(self):
        model = stand()
        model["parts"][2]["profile"] = [[2.5, -14], [2.5, 20]]
        out = form_build.build(self.put(model, "short.json"), self.dir / "short")
        first = out["next"][0]
        self.assertEqual("peg", first["part"])
        self.assertIn("missing", first["what"])

    def test_a_carved_part_that_only_slanted_views_show_is_still_bounded(self):
        model = stand()
        keep = {k: v for k, v in model["parts"][0].items() if k in ("name", "material", "seen")}
        model["parts"][0] = {**keep, "kind": "carved", "views": ["diagonal_045", "raised_225"]}
        read = form.read(self.put(model, "slanted.json"))
        read = read[0] if isinstance(read, tuple) else read
        shop = form_shapes.Shop(read, self.dir, form_views.Regions(read, self.dir / "sheet_views.json"))
        box = np.reshape(shop.part("plate").bounding_box(), (2, 3))
        self.assertTrue((np.abs(box) < (40, 40, 75)).all(), box)
        self.assertIn("slanted views alone", " ".join(note for _, note in shop.notes))

    def test_what_stands_on_a_part_goes_first(self):
        model = stand()
        plan = form_build.removal(model)
        self.assertEqual(["peg", "post"], [s["part"] for s in plan["remove"]])
        for part in model["parts"][1:]:
            part["joint"]["how"] = "fixed"
        self.assertEqual(["peg", "post"], [s["part"] for s in form_build.removal(model)["remove"]])

    def test_a_part_from_its_own_script(self):
        (self.dir / "own.py").write_text("import argparse, json, sys\n"
                                         f"sys.path[:0] = [{str(ROOT / 'tools/artpipe')!r}, {str(ROOT / 'tools/artpipe/workbench/inside')!r}]\n"
                                         "import quads as q\n"
                                         "p = argparse.ArgumentParser(); p.add_argument('--out'); p.add_argument('--sizes'); a = p.parse_args()\n"
                                         "r = json.loads(a.sizes)['r']\n"
                                         "q.write(a.out, {'peg': q.turned([(0, 0), (r, 0), (r, 20), (0, 20)], 48)})\n")
        model = {"parts": [{"name": "own", "kind": "script", "file": "own.py", "sizes": {"r": 5}, "material": "brass", "from": {"sizes": "given"}}]}
        body = form_build.make(model, self.dir, type("None", (), {"shots": {}, "memo": {}})()).made["own"]
        self.assertAlmostEqual(np.pi * 25 * 20, body.volume(), delta=15)

    def test_command_answers_a_fault_in_one_line(self):
        model = stand()
        model["parts"][0]["kind"] = "bxo"
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = form_build.main([str(self.put(model, "bad.json")), "--out", str(self.dir / "bad")])
        self.assertEqual(1, code)
        self.assertFalse(json.loads(said.getvalue())["ok"])


class Shapes(unittest.TestCase):
    def setUp(self):
        self.regions = type("None", (), {"shots": {}, "memo": {}})()

    def body(self, **row):
        model = {"parts": [{"name": "it", "material": "x", **row}]}
        return form_build.make(model, Path("."), self.regions).made["it"]

    def test_many_pieces_are_joined_in_pairs(self):
        balls = [form_shapes.manifold().Manifold.cube((1, 1, 1)).translate((.7 * i, 0, 0)) for i in range(41)]
        self.assertAlmostEqual(29, form_shapes.union(balls).volume(), places=3)

    def test_a_tube_that_crosses_itself_or_bends_tightly_has_one_clean_skin(self):
        turn = np.linspace(0, 2 * np.pi, 120)
        eight = np.stack([8 * np.sin(turn), 5 * np.sin(2 * turn), 0 * turn], 1)[:-2]
        hook = np.array([[0, 0, 0], [6, 0, 0], [6.5, .4, 0], [6, .8, 0], [0, .8, 0.]])
        plate = form_shapes.manifold().Manifold.cube((30, 20, 4), True).translate((0, 0, -2))
        for path in (eight, form_shapes.smooth_path(hook)[0]):
            tube = form_shapes.pipe(path, np.full(len(path), .7))
            way = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            self.assertLess(tube.volume(), 1.02 * np.pi * .49 * way)
            self.assertEqual(1, len(tube.decompose()))
            points, faces, _ = form_shapes.mesh_of(plate + tube)
            self.assertEqual([], form_shapes.folds(points, faces))
        straight = form_shapes.pipe(np.array([[0, 0, 0], [5, 0, 0], [10, 0, 0.]]), np.full(3, 1.))
        self.assertAlmostEqual(np.pi * 10, straight.volume(), delta=.5)

    def test_small_relief_leaves_the_face_around_it_flat(self):
        turn = np.linspace(0, 2 * np.pi, 40)
        ring = [[round(float(2.2 * np.cos(a)), 3), round(float(1.7 * np.sin(a)), 3), 4.] for a in turn[:-1]]
        plate = {"name": "plate", "kind": "plate", "material": "x", "outline": {"rect": [200, 30]}, "span": [0, 4], "round": 1,
                 "add": [{"kind": "tube", "path": [*ring, ring[0]], "radius": .33}]}
        body = form_shapes.Shop({"parts": [plate]}, Path("."), self.regions).part("plate")
        points, faces, normals = form_shapes.mesh_of(body, form_shapes.FINE)
        inside = (np.linalg.norm(points[faces][..., :2].mean(1), axis=1) < 1.2)
        self.assertLess(np.abs(points[faces[inside]][..., 2] - 4).max(), .004)
        self.assertGreater(normals[inside][..., 2].min(), .999)

    def test_a_thread_has_the_flats_it_is_given(self):
        row = dict(kind="thread", radius=10, pitch=4, depth=1, span=[0, 40], crest=1, root=2)
        points = form_shapes.mesh_of(self.body(**row))[0]
        points = points[(points[:, 2] > 8) & (points[:, 2] < 32)]
        reach = np.hypot(*points[:, :2].T)
        self.assertEqual((9, 10), (round(float(reach.min()), 2), round(float(reach.max()), 2)))
        area = np.pi * 81 * 40 + 2 * np.pi * 9.5 * (1 + .5) / 4 * 40               # the core and a ridge 1 mm wide on top, 2 mm below
        self.assertAlmostEqual(area, self.body(**row).volume(), delta=.03 * area)
        with self.assertRaises(form.FormError):
            self.body(**{**row, "root": 3.5})

    def test_a_part_in_pieces_is_named_with_its_gap(self):
        cube = form_shapes.manifold().Manifold.cube((10, 10, 10), True)
        self.assertIsNone(form_build.pieces(cube + cube.translate((0, 0, 9))))
        self.assertIsNone(form_build.pieces(cube - cube.scale((.5, .5, .5))))         # hollow, yet one piece
        self.assertIn("closed hollow of 5 x 5 x 5 mm", form_build.hollow(cube - cube.scale((.5, .5, .5))))
        self.assertIsNone(form_build.hollow(cube - cube.translate((0, 0, 8))))
        self.assertRegex(form_build.pieces(cube + cube.scale((.5, .5, .5)).translate((0, 0, 8))), r"2 pieces; one of 5 x 5 x 5 mm around \[0.0, 0.0, 8.0\] is 0.5 mm")

    def test_subtracting_an_enclosed_shape_keeps_the_cavity(self):
        body = self.body(kind="box", size=[10, 10, 10], at=[0, 0, 0],
                         cut=[{"kind": "box", "size": [5, 5, 5], "at": [0, 0, 0]}])
        self.assertAlmostEqual(875, body.volume(), places=3)
        self.assertIn("closed hollow", form_build.hollow(body))

    def test_subtracting_from_a_multipart_shape_keeps_its_small_piece(self):
        body = self.body(kind="box", size=[20, 20, 20], at=[0, 0, 0],
                         add=[{"kind": "box", "size": [2, 2, 2], "at": [12, 0, 0]}],
                         cut=[{"kind": "box", "size": [5, 5, 5], "at": [10, 0, 0]}])
        self.assertIsNotNone(form_build.pieces(body))

    def test_sections_report_an_unmeasured_cross_section_direction(self):
        shop = form_shapes.Shop({"parts": []}, Path("."), self.regions)
        cam = type("Camera", (), {"scale": 6.})()
        view = type("Shot", (), {"cam": cam, "whole": False})()
        heights = np.linspace(0., 20., 31)
        edges = heights, np.full_like(heights, -7), np.full_like(heights, 7), np.array([1., 0., 0.])
        with patch.object(shop, "shot", return_value=view), patch.object(shop, "sides_seen", return_value=edges), \
             patch.object(shop, "span_seen", return_value=(0, 20)):
            shop.stations_seen("shaft", {"stations": {"views": ["side"], "count": 8}}, np.eye(3)[2], np.eye(3))
        self.assertTrue(any(name == "shaft" and "unmeasured width" in note for name, note in shop.notes))

    def test_an_empty_nested_shape_reports_its_field(self):
        row = {"kind": "box", "size": [4, 4, 4], "at": [0, 0, 2],
               "add": [{"kind": "box", "size": [2, 2, 2], "at": [0, 0, 5],
                        "keep": [{"kind": "box", "size": [2, 2, 2], "at": [0, 0, 12]}]}]}
        with self.assertRaisesRegex(form.FormError, r"it\.add\[0\]\.kind"):
            self.body(**row)

    def test_supplied_valid_normals_avoid_recomputing_smoothing(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        faces = np.array([[0, 1, 2], [0, 1, 1]])
        given = np.array([[[0, 0, 2]] * 3, [[0, 0, 0]] * 3])
        with patch.object(np, "argsort", wraps=np.argsort) as sort:
            result, normals = assemble.corners(points, faces, given)
        self.assertFalse(sort.called)
        np.testing.assert_array_equal(result, points)
        np.testing.assert_array_equal(normals, [[0, 0, 1]] * 3)

    def test_repeated_around_and_mirrored(self):
        ring = self.body(kind="box", size=[2, 2, 2], at=[10, 0, 1], repeat={"count": 6, "around": "z"})
        self.assertAlmostEqual(48, ring.volume(), places=3)
        pair = self.body(kind="box", size=[2, 2, 2], at=[10, 0, 1], mirror={"across": "x"})
        self.assertAlmostEqual(16, pair.volume(), places=3)

    def test_the_edges_of_the_two_ends_are_rounded_each_in_its_own_way(self):
        for row in (dict(kind="box", size=[40, 30, 20], at=[0, 0, 10]), dict(kind="plate", outline={"rect": [40, 30]}, span=[0, 20])):
            lid = self.body(**row, round=[2, 12])
            self.assertIsNone(form_build.pieces(lid))
            self.assertEqual([40, 30, 20], [round(b - a, 2) for a, b in zip(lid.bounding_box()[:3], lid.bounding_box()[3:])])
            wide = lambda z: (lambda b: b[2] - b[0])(lid.slice(z).bounds())
            self.assertAlmostEqual(40 - 2 * (2 - 3 ** .5), wide(1), delta=.15)        # 1 mm up a rounding of 2 mm
            self.assertAlmostEqual(40 - 2 * (12 - (144 - 64) ** .5), wide(16), delta=.3)
            same, both = self.body(**row, round=3), self.body(**row, round=[3, 3])
            self.assertAlmostEqual(same.volume(), both.volume(), places=3)
            sharp = self.body(**row, round=[0, 5])
            self.assertAlmostEqual(40, (lambda b: b[2] - b[0])(sharp.slice(.01).bounds()), delta=.05)
        labels = [label for label, _, _ in form_fit.shape_sizes({**row, "round": [0, 5]}, ())]
        self.assertIn("round high", labels)
        self.assertNotIn("round low", labels)

    def test_normals_keep_flat_faces_flat_and_walls_of_cuts_the_right_way_out(self):
        mf = form_shapes.manifold().Manifold
        plate = self.body(kind="plate", outline={"rect": [40, 30]}, span=[0, 8], round=1) - mf.cylinder(40, 4, 4, 120, True)
        m = form_shapes.shaded(plate).to_mesh64(0)
        corners = np.asarray(m.vert_properties)[np.asarray(m.tri_verts, int)]
        way = np.cross(corners[:, 1, :3] - corners[:, 0, :3], corners[:, 2, :3] - corners[:, 0, :3])
        way /= np.linalg.norm(way, axis=1)[:, None]
        tilt = np.degrees(np.arccos(np.clip((corners[..., 3:6] * way[:, None]).sum(2), -1, 1)))
        self.assertLess(tilt.max(), 35)
        self.assertLess(tilt[np.abs(way[:, 2]) > 1 - 1e-9].max(), .5)
        self.assertAlmostEqual(plate.volume(), form_shapes.shaded(plate).volume(), places=6)

    def test_a_pipe_is_hollow_and_a_ring_is_open(self):
        pipe = self.body(kind="tube", path=[[0, 0, 0], [0, 0, 20]], radius=5, wall=1)
        self.assertAlmostEqual(np.pi * (25 - 16) * 20, pipe.volume(), delta=6)
        ring = self.body(kind="turned", ring=True, profile=[[8, 0], [10, 0], [10, 3], [8, 3]])
        self.assertAlmostEqual(np.pi * 36 * 3, ring.volume(), delta=3)

    def test_the_same_shape_is_made_once(self):
        row = dict(kind="box", size=[2, 2, 2], at=[0, 0, 0])
        shop = form_shapes.Shop({"parts": [{"name": "it", "material": "x", **row}]}, Path("."), self.regions)
        self.assertIs(shop.shape(row, "it", ""), shop.shape(dict(row), "it", ""))


class Fitting(Stand):
    def test_two_independent_photos_determine_an_unseeded_axis(self):
        from types import SimpleNamespace

        axis = np.array([.27, .29, .918])
        axis /= np.linalg.norm(axis)
        corners = np.stack(np.meshgrid(np.arange(128) + .5, np.arange(128) + .5), -1)
        shots, masks = {}, {}
        for name, yaw in (("front", 0), ("side", 90), ("repeat", 180)):
            cam = Sight(yaw, 0, 0, 3, [0, 0, 0], [64, 64], size=(128, 128))
            heading = np.array([cam.right @ axis, -cam.up @ axis])
            heading /= np.linalg.norm(heading)
            width = np.array([-heading[1], heading[0]])
            relative = corners - cam.project([2., 3., 0.])[0]
            shots[name] = SimpleNamespace(cam=cam, whole=True)
            masks[name] = (abs(relative @ heading) < 45) & (abs(relative @ width) < 7)
        fitted, _, proof = form_evidence.axis_from_views(shots, masks, [0, 0, 1])
        self.assertGreater(float(fitted @ axis), .9999)
        self.assertEqual(3, len(proof["views"]))
        self.assertIsNone(form_evidence.axis_from_views(shots, {n: masks[n] for n in ("front", "repeat")}, [0, 0, 1]))

    def test_thin_width_uses_coverage_and_a_repeat_bound(self):
        from types import SimpleNamespace

        shots, masks = {}, {}
        x, y = np.meshgrid(np.arange(120), np.arange(100))
        for name, yaw, scale, shift in (("front", 0, 5.2, .2), ("back", 180, 6.1, -.31)):
            cam = Sight(yaw, 0, 0, scale, [0, 0, 0], [60 + shift, 50], size=(120, 100))
            lo, hi = cam.pixel[0] + np.array([-1, 1]) * .85 * scale / 2
            coverage = np.clip(np.minimum(x + 1, hi) - np.maximum(x, lo), 0, 1) * ((y >= 20) & (y < 80))
            shots[name] = SimpleNamespace(cam=cam, whole=True, alpha=coverage)
            masks[name] = (abs(x + .5 - cam.pixel[0]) < 1.05 * scale / 2) & (y >= 20) & (y < 80)
        width, proof = form_evidence.width_from_views(shots, masks, [1, 0, 0], [0, 0, 0], 1.05)
        self.assertAlmostEqual(.85, width, delta=.01)
        self.assertLess(proof["uncertainty_mm"], .10)
        shots["front"].measured = np.zeros_like(x, bool)
        self.assertIsNone(form_evidence.width_from_views(shots, masks, [1, 0, 0], [0, 0, 0], 1.05))

    def test_a_held_view_and_its_opposite_are_both_excluded_from_training(self):
        shots = form_views.shots_of(self.dir / "sheet_views.json")[1]
        used, held = form_fit.split_views(shots, ["back"])
        self.assertEqual(["back"], held)
        self.assertNotIn("front", used)

    def test_rejected_trials_do_not_accumulate_raster_layers(self):
        layers = form_fit.Layers({})
        a, b = object(), object()
        depth = np.zeros((4, 5), dtype=np.float32)
        layers.kept = {(id(a), "front"): (a, (0, 0, depth)), (id(b), "front"): (b, (0, 0, depth))}
        layers.size = 2 * depth.nbytes
        layers.retain({"part": a})
        self.assertEqual(list(layers.kept), [(id(a), "front")])
        self.assertEqual(layers.size, depth.nbytes)

    def test_a_small_blocked_opening_remains_visible_to_the_fit(self):
        alpha = np.zeros((100, 100), np.float32)
        alpha[10:90, 10:90] = 1
        alpha[48:52, 48:52] = 0
        actual = np.full(alpha.shape, -1)
        actual[10:90, 10:90] = 0
        shot = type("Shot", (), {"alpha": alpha, "whole": True})()
        regions = type("Regions", (), {"names": ["plate"], "shots": {"top": shot}})()
        got, = form_fit.opening_differences(regions, {"top": actual})
        self.assertEqual(("top", "blocked_light", "plate"), (got["view"], got["kind"], got["nearest_part"]))

    def test_zero_coordinates_and_centred_spans_are_independent(self):
        model = {"parts": [{"name": "blade", "kind": "plate", "at": [0, 0, 0],
                            "axis": [0, 0, 1], "span": [-5, 5], "outline": {"rect": [42, 24]}}]}
        rows = {row["field"]: row for row in form_fit.sizes(model)}
        got = form_fit.changed(model, [rows["at y"], rows["span from"], rows["axis x"]], [2., 1., 10.])
        self.assertEqual(got["parts"][0]["at"], [0, 2, 0])
        self.assertEqual(got["parts"][0]["span"], [-4, 5])
        self.assertEqual(got["parts"][0]["axis"], [.05, 0, 1])

    def test_a_copy_in_a_nested_keep_is_rebuilt_after_its_source_moves(self):
        model = {"parts": [{"name": "source", "kind": "box"},
                           {"name": "body", "kind": "box", "add": [
                               {"kind": "box", "keep": [{"kind": "copy", "of": "source"}]}]}]}
        self.assertEqual(form_fit.leaning(model)["source"], {"source", "body"})

    def test_wrong_sizes_come_back_and_given_ones_stay(self):
        model = stand()
        plate, post, peg = model["parts"]
        plate["size"] = [57.5, 36, 10]
        post["profile"] = [[r + 1.2 if r == 8 else r, h] for r, h in post["profile"]]
        peg["at"] = [0, 0, 45.2]
        peg["from"]["profile"] = "given"
        peg["profile"] = [[2.5, -14], [2.5, 29]]
        got, answer = form_fit.fitted(*form.read(self.put(model, "spoiled.json")), rounds=5)
        plate, post, peg = got["parts"]
        self.assertAlmostEqual(60, plate["size"][0], delta=.5)
        self.assertAlmostEqual(8, post["profile"][4][0], delta=.3)
        self.assertEqual(post["profile"][4][0], post["profile"][5][0])       # a straight wall stays straight
        self.assertAlmostEqual(44, peg["at"][2], delta=.4)
        self.assertEqual([[2.5, -14], [2.5, 29]], peg["profile"])
        before, after = answer["outline_pct"]["views_held_back"]
        self.assertLess(after, before)

    def test_a_missing_part_is_named_and_the_others_keep_their_sizes(self):
        model = stand()
        del model["parts"][2], model["parts"][1]["cut"]
        got, answer = form_fit.fitted(*form.read(self.put(model, "less.json")), rounds=3)
        self.assertTrue(any("missing" in row["what"] + row["why"] for row in answer["cannot_reach"]), answer)
        self.assertEqual("needs review", answer.get("fit_status"))
        self.assertTrue(answer.get("stop_reason"))
        self.assertAlmostEqual(8, got["parts"][1]["profile"][4][0], delta=.5)


class Proposing(Stand):
    def test_confirmed_through_hole_becomes_an_explicit_cut_in_a_block(self):
        from types import SimpleNamespace

        x, y = np.meshgrid(np.arange(120) + .5, np.arange(100) + .5)
        alpha = ((abs(x - 60) < 32) & (abs(y - 50) < 27) & (np.hypot(x - 60, y - 50) > 8)).astype(float)
        shots = {}
        for name, yaw in (("front", 0), ("back", 180)):
            cam = Sight(yaw, 0, 0, 4, [0, 0, 0], [60, 50], size=(120, 100))
            shots[name] = SimpleNamespace(name=name, whole=True, cam=cam, alpha=alpha, solid=alpha > .5)
        masks = {name: shot.solid for name, shot in shots.items()}
        cuts = form_propose.opening_cuts(shots, masks, np.array([[-8, -4, -7], [8, 4, 7]]))
        self.assertEqual(1, len(cuts))
        self.assertEqual("y", cuts[0]["axis"])
        self.assertAlmostEqual(2, cuts[0]["outline"]["circle"], delta=.2)
        shots["back"].solid = ndimage.binary_fill_holes(shots["back"].solid)
        self.assertEqual([], form_propose.opening_cuts(shots, masks, np.array([[-8, -4, -7], [8, 4, 7]])))

    def test_wrong_first_candidate_is_replaced_in_assembled_views(self):
        from types import SimpleNamespace

        worker = form_propose.Proposal.__new__(form_propose.Proposal)
        cube = form_shapes.manifold().Manifold.cube((1, 1, 1))
        first, next_best = cube, cube.translate((2, 0, 0))
        worker.bodies, worker.rejected = {"part": first}, {}
        worker.ranked = {"part": [(2., 2., "block", {"kind": "box"}, next_best)]}
        proposed = {"parts": [{"name": "part", "material": "paint", "kind": "turned", "profile": [[1, 0], [1, 1]]}]}
        fits = {"part": {"kind": "turned", "off_pct": 1.}}
        label = np.zeros((10, 10), dtype=int)
        regions = SimpleNamespace(names=["part"], label={"front": label},
                                  shots={"front": SimpleNamespace(whole=True, solid=np.ones_like(label, bool))})
        with (
            patch.object(form_fit, "Drawn", side_effect=lambda bodies: bodies),
            patch("workbench.form_measure.owners", side_effect=lambda bodies, *_: {
                "front": label if bodies["part"] is next_best else np.full_like(label, -1)}),
        ):
            worker.validate(proposed, regions, fits)
        self.assertEqual("box", proposed["parts"][0]["kind"])
        self.assertNotIn("profile", proposed["parts"][0])
        self.assertEqual({"kind": "turned", "replacement": "box"}, worker.rejected["part"])

    def test_same_material_labels_are_not_a_hard_assembly_boundary(self):
        from types import SimpleNamespace

        worker = form_propose.Proposal.__new__(form_propose.Proposal)
        cube = form_shapes.manifold().Manifold.cube((1, 1, 1))
        worker.bodies, worker.ranked = {"left": cube, "right": cube.translate((2, 0, 0))}, {}
        names = list(worker.bodies)
        proposed = {"parts": [{"name": name, "kind": "box", "material": "paint"} for name in names]}
        fits = {name: {"kind": "box", "off_pct": 15.} for name in names}
        labels = np.zeros((12, 12), dtype=int)
        labels[:, 6:] = 1
        regions = SimpleNamespace(names=names, label={"front": labels},
                                  shots={"front": SimpleNamespace(whole=True, solid=np.ones_like(labels, bool))})
        with (
            patch.object(form_fit, "Drawn"),
            patch("workbench.form_measure.owners", return_value={"front": 1 - labels}),
        ):
            worker.validate(proposed, regions, fits)
        self.assertEqual([0., 0.], [fit["assembled_off_pct"] for fit in fits.values()])

    def test_clean_proposal_refuses_a_carved_placeholder(self):
        with patch.object(form_propose, "Proposal") as proposal:
            work = proposal.return_value
            work.form.return_value = stand(), {"plate": {"kind": "carved", "off_pct": 2.}}
            work.questions = []
            work.surface.shots = form_views.shots_of(self.dir / "sheet_views.json")[1]
            path = self.dir / "must-author.json"
            got = form_propose.propose(self.dir / "sheet_views.json", path, clean=True)
        self.assertFalse(got["ok"])
        self.assertEqual(["plate"], got["unresolved"])
        self.assertFalse(path.exists())

    def test_rough_job_record_carries_uncertainty_in_form_millimetres(self):
        body = form_shapes.manifold().Manifold.cube((3, 4, 5))
        path = self.dir / "rough.glb"
        assemble.write(path, {"group": assemble.part(body)})
        record = self.dir / "rough-job.json"
        record.write_text(json.dumps({"shape": path.name, "uncertainty_mm": [.2, .3, .5],
                                      "to_form_mm": assemble.move(10, 0, 0).tolist()}))
        xyz, error = form_propose.rough_input(record)
        np.testing.assert_allclose(xyz.min(0), [10, 0, 0], atol=.001)
        np.testing.assert_allclose(xyz.max(0), [13, 4, 5], atol=.001)
        np.testing.assert_allclose(error, [.2, .3, .5])

    def test_a_shadow_on_a_coloured_part_does_not_add_a_material(self):
        import cv2

        orange = np.linspace(.23, 1., 12)[:, None] * [.65, .11, .02]
        rgb = np.array([*orange, [.08, .36, .04]], "f4")
        lab = cv2.cvtColor(rgb[:, None, :], cv2.COLOR_LRGB2Lab)[:, 0] * [.55, 1.4, 1.4]
        centres = form_propose.materials({"side": (None, lab)}, [np.full(len(lab), 100.)])
        self.assertEqual(2, len(centres))

    def test_proposed_material_swatch_uses_unweighted_lab(self):
        import cv2

        rgb = np.array([[[32, 128, 208]]], "f4") / 255
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0] * [.55, 1.4, 1.4]
        swatch = form_propose.hexed(lab)
        np.testing.assert_allclose([int(swatch[i:i + 2], 16) for i in (1, 3, 5)], [32, 128, 208], atol=1)

    def test_flat_unshaded_colour_needs_only_one_material_centre(self):
        colour = np.tile([20., 40., 60.], (2, 1))
        centres = form_propose.materials({"front": (None, colour)}, [[100., 50.]])
        np.testing.assert_array_equal(centres, colour[:1])

    def test_a_thin_stripe_gets_a_seed(self):
        mask = np.zeros((20, 20), bool)
        mask[2:18, 10] = True
        marks = form_propose.spots(mask)
        self.assertTrue(marks)
        self.assertTrue(all(mask[y, x] for x, y in marks))

    def test_a_poor_primitive_fit_does_not_tell_the_user_to_split_the_part(self):
        with patch.object(form_propose, "Proposal") as proposal:
            work = proposal.return_value
            work.form.return_value = stand(), {"plate": {"kind": "carved", "off_pct": 46.}}
            work.questions = []
            work.surface.shots = form_views.shots_of(self.dir / "sheet_views.json")[1]
            got = form_propose.propose(self.dir / "sheet_views.json", self.dir / "poor.json")
        self.assertIn("check its named pixels, outline and openings", got["several"][0])

    def test_primitive_choices_use_camera_directions_with_numeric_view_names(self):
        original = form_views.Regions(stand(), self.dir / "sheet_views.json")
        names = {"front": "000", "back": "180", "left": "090", "right": "270", "below": "bottom"}
        for attr in ("shots", "label"):
            setattr(original, attr, {names.get(key, key): value for key, value in getattr(original, attr).items()})
        for name, shot in original.shots.items():
            shot.name = name
        points = np.array([[x, y, z] for x in (-8, 8) for y in (-8, 8) for z in (10, 50)])
        candidates = form_propose.choices("post", points, original)
        self.assertTrue(any(word == "round" and row["profile"]["view"] in names.values() for word, row in candidates))

    def test_similar_bounds_do_not_make_a_mirrored_copy(self):
        model = {"parts": [
            {"name": "left", "kind": "box", "material": "metal", "seen": {}},
            {"name": "right", "kind": "box", "material": "metal", "seen": {},
             "joint": {"with": "left", "how": "rests on"}}]}
        p = form_propose.Proposal.__new__(form_propose.Proposal)
        p.surface = type("Surface", (), {"size": 30})()
        p.answers, p.questions = {}, []
        mf = form_shapes.manifold().Manifold
        a = mf.cube((10, 10, 10)).translate((-15, 0, 0))
        b = a.mirror((1, 0, 0)) - mf.cube((20, 4, 4)).translate((0, 3, 3))
        p.bodies = {"left": a, "right": b}
        boxes = {n: np.reshape(body.bounding_box(), (2, 3)) for n, body in p.bodies.items()}
        p.twins(model, boxes, None, {})
        self.assertEqual(model["parts"][1]["kind"], "box")

    def test_proposal_reuses_the_solid_it_already_scored(self):
        p = form_propose.Proposal.__new__(form_propose.Proposal)
        p.bodies = {}
        row = {"name": "part", "material": "metal", "seen": {}}
        with patch.object(form_propose, "choices", return_value=[("round", {"kind": "turned"})]), \
             patch.object(p, "built", side_effect=[(2., object()), (5., None)]) as built:
            self.assertEqual(2., p.choose(row, None, {}, None)["off_pct"])
        self.assertEqual(2, built.call_count)
    def test_crumbs_go_to_the_neighbour_with_the_longest_border(self):
        side, kind = 40, np.zeros((40, 40), int)
        kind[:, 20:] = 1
        kind[10:12, 5:7] = kind[30, 18:20] = 1                       # in the first half, and one that hangs on the second
        kind[5:35:3, 25:35:3] = 2                                    # forty stains
        number = np.arange(side * side).reshape(side, side)
        surf = form_propose.Surface.__new__(form_propose.Surface)
        surf.pairs = np.vstack([np.stack([number[:, :-1], number[:, 1:]], -1).reshape(-1, 2), np.stack([number[:-1], number[1:]], -1).reshape(-1, 2)])
        surf.area = np.ones(side * side)
        surf.middle = np.stack([*np.divmod(number.ravel(), side), 0 * number.ravel()], 1).astype(float)
        own, tone = surf.pieces(kind.ravel(), .004)
        self.assertEqual(own.max(), 1)
        want = np.zeros((side, side), int)
        want[:, 20:] = want[30, 18:20] = 1
        np.testing.assert_array_equal(tone.reshape(side, side), want)

    def test_parts_kinds_and_a_form_that_builds(self):
        out = form_propose.propose(self.dir / "sheet_views.json", self.dir / "first.json")
        self.assertTrue(out["ok"], out)
        self.assertLessEqual(3, len(out["parts"]))
        self.assertIn("turned", [p["kind"] for p in out["parts"].values()])
        for line in out["questions"]:
            self.assertRegex(line, r"\((yes or no|A or B); assumed ")
        built = form_build.build(self.dir / "first.json", self.dir / "first")
        self.assertLess(built["outline_mean_pct"], 5)

    def test_answer_refreshes_only_its_own_form_and_questions(self):
        out, notes = self.dir / "reply.json", self.dir / "reply.questions.json"
        sheet = self.dir / "sheet_views.json"
        original = sheet.read_bytes()

        def two_questions(work):
            tiles = [("front", [np.array([[100, 90], [180, 150]])], [])]
            for key in ("plate", "peg"):
                work.ask(key, "Which shape?", ["A", "B"], "B", 1, tiles)
            return stand(), {}

        self.enterContext(patch.object(form_propose.Proposal, "form", two_questions))
        first = form_propose.propose(sheet, out)
        self.assertTrue(first["ok"], first)
        question = json.loads(notes.read_text())["questions"][0]
        answer = question["answers"][0]
        command = [str(sheet), "--out", str(out), "--answer", f"1={answer}"]
        with contextlib.redirect_stdout(io.StringIO()) as response:
            self.assertEqual(form_propose.main(command), 0, response.getvalue())
        self.assertEqual(json.loads(notes.read_text())["answered"][question["key"]], answer)
        self.assertEqual(len(json.loads(notes.read_text())["questions"]), 1)
        self.assertEqual(sheet.read_bytes(), original)
        self.assertTrue(out.is_file())
        before = notes.read_bytes()
        next_answer = json.loads(before)["questions"][0]["answers"][0]
        linked_sheet = self.dir / "reply-input.json"
        source = json.loads(original)
        source["views"][0]["image"] = "reply.questions.jpg"
        linked_sheet.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, "reply.questions.jpg"):
            form_propose.propose(linked_sheet, out, {"1": next_answer})
        out.write_bytes(b"hand edited")
        with self.assertRaisesRegex(ValueError, "reply.json"):
            form_propose.propose(sheet, out, {"1": next_answer})
        self.assertEqual((out.read_bytes(), notes.read_bytes()), (b"hand edited", before))

    def test_an_answer_must_be_one_that_was_offered(self):
        (self.dir / "x.questions.json").write_text(json.dumps({"questions": [{"number": 1, "key": "k", "answers": ["yes", "no"]}], "answered": {}}))
        with self.assertRaises(form.FormError) as caught:
            form_propose.propose(self.dir / "sheet_views.json", self.dir / "x.json", {"1": "maybe"})
        self.assertEqual("yes, no", caught.exception.row["allowed"])


if __name__ == "__main__":
    unittest.main()
