"""One picture onto named parts, the camera from marks on alike things, the twelve views and closed bodies, on small made-up things."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")        # before numpy loads: other work runs on the same machine

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]
import quads as q
from capabilities.retexture import raster
from capabilities.retexture.mesh import to_srgb
from workbench import check_surface, closed, finish_check, frompicture, likeness, patches, photograph, sight, unwrap
from workbench.posed import Model

ROOMS = bool(shutil.which("bwrap")) and subprocess.run(["bwrap", "--unshare-all", "--ro-bind", "/", "/", "true"], capture_output=True).returncode == 0


def ready(tool):
    try:
        return ROOMS and tool().is_file()
    except (OSError, ValueError, RuntimeError):
        return False


class Temp(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)


class PhotoBudget(Temp):
    def test_three_large_photos_are_budgeted_before_opening_pixels(self):
        dimensions = [(6144, 4096)] * 3
        plan = frompicture.photo_budget(dimensions, free_mib=12288, disk_mib=32768)
        self.assertTrue(plan.mapped)
        self.assertLess(plan.ratio, 1.)
        self.assertLessEqual(plan.estimated_mib, 12288 - 2048)
        self.assertEqual(frompicture.photo_budget([(1536, 1024)] * 3, 12288, 32768).ratio, 1.)
        with self.assertRaisesRegex(ValueError, "free memory.*smaller pictures"):
            frompicture.photo_budget(dimensions, free_mib=1024, disk_mib=32768)

    def test_mapped_photo_values_and_scaled_marks(self):
        image = self.dir / "photo.png"
        Image.new("RGBA", (20, 12), (50, 70, 100, 255)).save(image)
        cam = sight.Sight(0, 0, 0, 2, (0, 0, 0), (10, 6), size=(20, 12))
        entry = {**cam.told(), "image": image.name}
        store = frompicture.PhotoStore(self.dir)
        self.addCleanup(store.close)
        work = types.SimpleNamespace(look={"marks": [{"kind": "stain", "at": [16, 8, 2]}]})
        original = frompicture.Eye(work, entry, self.dir, "front")
        mapped = frompicture.Eye(work, entry, self.dir, "front", store=store)
        self.assertIsInstance(mapped.picture, np.memmap)
        np.testing.assert_array_equal(mapped.picture, original.picture)
        prepared = self.dir / "prepared.png"
        scaled = frompicture.Eye(work, entry, self.dir, "front", store=store, ratio=.5, prepared=prepared)
        work.eyes = [scaled]
        self.assertEqual(scaled.cam.size, (10, 6))
        np.testing.assert_allclose(scaled.cam.pixel, [5, 3])
        self.assertEqual(scaled.cam.scale, 1)
        self.assertTrue(scaled.marked(("stain",))[4, 8])
        self.assertTrue(prepared.is_file())


class TinySurface(unittest.TestCase):
    def test_a_single_tone_cell_can_spread_over_a_thin_small_part(self):
        work = frompicture.Work.__new__(frompicture.Work)
        work.threads = 1
        points = np.array([[.1, .1, .1], [.2, .2, .1]])
        part = types.SimpleNamespace(p=points, n=np.array([[0., 0., 1.]] * len(points)),
                                     piece=6., place=lambda xyz: xyz)
        _, node, count, _, spread = work.net(part)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(node, [0, 0])
        np.testing.assert_allclose(spread(np.array([[.1, .2, .3]])), [[.1, .2, .3]] * 2)


class OutputNames(Temp):
    def test_saved_photo_sheet_uses_each_photos_own_lighting(self):
        work = frompicture.Work.__new__(frompicture.Work)
        work.parts = []
        base = photograph.LIGHT
        side = {**base, "sun": {**base["sun"], "direction_camera": [0., 0., 1.],
                                "strength_watts_per_square_metre": .1}}
        cam = sight.Sight(0, 0, 0, 1, (0, 0, 0), (8, 8))
        work.eyes = []
        for name, recipe in (("front", base), ("side", side)):
            entry = {**cam.told(), "name": name, "image": f"{name}.png"}
            Image.new("RGBA", (16, 16)).save(self.dir / entry["image"])
            work.eyes.append(types.SimpleNamespace(view=entry, recipe=recipe))
        with mock.patch.object(frompicture.quads, "write", return_value={}):
            work.write(self.dir)
        sheet = json.loads((self.dir / "views.json").read_text())
        model = self.dir / "model.glb"
        model.touch()
        surface = types.SimpleNamespace(position=np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]]))
        lights = {}

        def draw(job, views, work, *_):
            for view in views:
                lights[view["name"]] = (view["sun_direction_camera"], job["lighting"]["sun"]["strength_watts_per_square_metre"])
                Image.new("RGBA", (16, 16)).save(work / f"{view['name']}.png")
            return {"ok": True}

        with mock.patch.object(photograph.sheet_render, "draw_registered", side_effect=draw):
            seen, missing = photograph.sheet_render.matched_renders(model, surface, sheet, self.dir, sheet["views"], None, 1)
        self.assertEqual(set(seen), {0, 1})
        self.assertEqual(missing, {})
        self.assertEqual(lights["view_0"], (base["sun"]["direction_camera"], 2.2))
        self.assertEqual(lights["view_1"], ([0., 0., 1.], .1))

    def test_invalid_finish_values_cannot_wrap_as_texture_bytes(self):
        for field, value in (("rough", -0.1), ("metal", 1.1), ("shine", float("nan"))):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, rf"cover.*{field}.*0.*1"):
                    frompicture.checked({"parts": {"cover": {field: value}}})

    def test_rendered_finish_records_only_explicit_material_declarations(self):
        work = frompicture.Work.__new__(frompicture.Work)
        work.eyes = [types.SimpleNamespace(view={}, recipe={})]
        work.parts = [types.SimpleNamespace(
            name=name, get=lambda key, default=None, settings=settings: settings.get(key, default),
            tri=np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]),
            uv=np.array([[[0., 0.], [1., 0.], [0., 1.]]]), size=(1, 1),
            x=np.array([0]), y=np.array([0]), colour=np.log([[.1, .2, .3]]),
            share=np.ones((1, 1)), t={"depth": np.zeros(1)}, hidden=True,
        ) for name, settings in (("guessed", {}), ("declared", {"rough": .9}))]
        work.write(self.dir)
        sheet = json.loads((self.dir / "views.json").read_text())
        self.assertEqual(sheet["part_finish"], {"declared": {"roughness": [.85, .95], "from": "look.json"}})

    def test_odd_part_names_keep_separate_maps_and_exact_materials(self):
        work = frompicture.Work.__new__(frompicture.Work)
        work.eyes = [types.SimpleNamespace(view={}, recipe={})]
        names = ("plate[1]", "bracket/front", "case", "Case", "CON")
        work.parts = []
        for i, name in enumerate(names):
            work.parts.append(types.SimpleNamespace(
                name=name, get=lambda key, default=None: default,
                tri=np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]),
                uv=np.array([[[0., 0.], [1., 0.], [0., 1.]]]), size=(1, 1),
                x=np.array([0]), y=np.array([0]), colour=np.log([[.1 + .1 * i, .2, .3]]),
                share=np.ones((1, 1)), t={"depth": np.zeros(1)}, hidden=True,
            ))
        work.write(self.dir)
        model = Model(self.dir / "model.glb")
        self.assertEqual(set(model.parts), set(names))
        self.assertEqual({row["name"] for row in model.doc["materials"]}, set(names))
        folders = [path.parent.name for path in (self.dir / "maps").glob("*/color.png")]
        self.assertEqual(len(set(name.casefold() for name in folders)), len(names))
        self.assertNotIn("CON", folders)
        self.assertEqual(len(model.doc["images"]), 2 * len(names))


SIZE = 420
CAM = sight.Sight(30, 25, 0, 4.2, (0, 0, 35), (SIZE / 2, SIZE / 2), 420, (SIZE, SIZE))
LAMP = np.array([.4, .7, .59])


def albedo(name, p):
    """Red-brown post with fine grain and one stain, blue-green foot with specks: no colour of the one is on the other."""
    grain = .10 * np.sin(p[:, 0] * 2.1 + 3 * np.sin(p[:, 2] * .21)) * np.sin(p[:, 1] * 1.7 + 1) + .06 * np.sin(p[:, 2] * 1.3 + p[:, 0])
    if name == "post":
        out = np.array([.42, .20, .11]) * np.exp(grain)[:, None]
        return np.where((np.linalg.norm(p - stain_at(), axis=1) < 3.2)[:, None], (.02, .02, .02), out)
    return np.array([.10, .24, .33]) * np.exp(grain)[:, None]


def stain_at():
    a = np.arctan2(CAM.back[1], CAM.back[0])
    return np.array([12 * np.cos(a), 12 * np.sin(a), 45.])


def scene(folder):
    """A post on a foot, and its picture under an even sky with one lamp."""
    shot = taken(folder, "p", CAM, LAMP)
    (folder / "views.json").write_text(json.dumps({"views": [shot]}))


def taken(folder, called, cam, lamp, exposure=1., slant=0., things=None):
    """The picture of one camera under its own lamp, darker by `slant` where the surface turns away, and its row for the views file."""
    q.write(folder / "m.glb", things or {"foot": q.block((60, 50, 12), (0, 0, 6), bevel=1), "post": q.turned([(0, 12), (12, 12), (12, 70), (0, 70)], 48)})
    parts = Model(folder / "m.glb").parts
    tri = np.concatenate([v[t] for v, t in ((sight.from_glb(v), t) for v, t in parts.values())])
    owner = np.repeat(np.arange(len(parts)), [len(t) for _, t in parts.values()])
    px, deep = cam.project(tri.reshape(-1, 3))
    face, bary, *_ = raster.fill(px.reshape(-1, 3, 2), (SIZE, SIZE), deep.reshape(-1, 3))
    y, x = np.nonzero(face >= 0)
    f, b = face[y, x], bary[y, x][:, None]
    p = (tri[f] * b.transpose(0, 2, 1)).sum(1)
    n = np.cross(tri[f, 1] - tri[f, 0], tri[f, 2] - tri[f, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    light = .6 * (.6 + .4 * n[:, 2]) + 1.1 * np.clip(n @ np.stack([cam.right, cam.up, cam.back]).T @ (lamp / np.linalg.norm(lamp)), 0, None)
    colour = np.zeros((len(p), 3))
    for i, name in enumerate(parts):
        colour[owner[f] == i] = albedo(name, p[owner[f] == i])
    colour *= np.exp(-slant * (1 - (n @ cam.back).clip(0)) ** 2)[:, None]
    image = np.zeros((SIZE, SIZE, 4), "u1")
    image[y, x] = np.column_stack((np.rint(255 * to_srgb(np.clip(exposure * colour * light[:, None], 0, 1))), np.full(len(p), 255)))
    Image.fromarray(image).save(folder / f"{called}.png")
    return {"name": called, "image": f"{called}.png", "size": [SIZE, SIZE], **cam.told()}


class SurfaceCommands(Temp):
    def test_finish_and_check_tiny_registered_model_through_the_commands(self):
        cam = sight.Sight(25, 20, 0, 2, (0, 0, 4), (32, 32), size=(64, 64))
        with mock.patch(f"{__name__}.SIZE", 64):
            photo = taken(self.dir, "front", cam, LAMP, things={"post": q.block((14, 12, 8), (0, 0, 4))})
        sheet = self.dir / "views.json"
        sheet.write_text(json.dumps({"views": [photo]}))
        out = self.dir / "finished"
        workbench = ROOT / "tools/artpipe/workbench"

        def cli(command, *args):
            return subprocess.run([sys.executable, str(workbench / command), *map(str, args)],
                                  capture_output=True, text=True)

        finish = cli("frompicture.py", self.dir / "m.glb", sheet, "--out", out, "--threads", 1, "--rounds", 0)
        self.assertEqual(finish.returncode, 0, finish.stderr + finish.stdout)
        self.assertIn("post", json.loads(finish.stdout)["parts"])
        checked = cli("finish_check.py", out / "model.glb", sheet, "--threads", 1, "--size", 64)
        self.assertEqual(checked.returncode, 2, checked.stderr + checked.stdout)
        report = json.loads(checked.stdout)
        self.assertEqual(report["status"], "not checked")  # there is no matched-light reference
        self.assertGreater(sum(row.get("pixels", 0) for row in report["materials"]), 20)
        self.assertIn("coverage", report)


class Surface(unittest.TestCase):
    """The whole block without the renderer: one run, looked at from several sides."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.dir = Path(temp.name)
        scene(cls.dir)
        at = CAM.project(stain_at()[None])[0][0]
        cls.look = {"parts": {"*": {"rough": .9}}, "marks": [{"kind": "stain", "at": [*at, 19]}], "lamp": {"towards": LAMP.tolist()},
                    "unseen": [{"part": "foot", "facing": [0, 0, -1], "kind": "plain", "tone": -.5}]}
        cls.work = frompicture.Work(cls.dir / "m.glb", cls.dir / "views.json", cls.look, threads=2)
        cls.work.open_sky()
        cls.work.fit_lamp()
        cls.work.found = cls.work.spots()
        cls.work.paint()
        cls.parts = {p.name: p for p in cls.work.parts}

    def test_light_is_taken_off(self):
        """The lit and the shaded side of the post differ much in the picture and little in the colour."""
        p = self.parts["post"]
        t, bare = p.t, self.work.bare(p, p.t) @ frompicture.LUMA
        use = t["seen"] & (t["facing"] > .35) & (t["depth"] > 2) & (np.abs(p.n[:, 2]) < .3) & ~p.spot
        side = p.n[use] @ CAM.right
        far = lambda v: abs(np.median(v[side > .5]) - np.median(v[side < -.5]))
        self.assertGreater(far(np.log(t["colour"][use] @ frompicture.LUMA)), .35)
        self.assertLess(far(bare[use]), .12)

    def test_no_colour_crosses_from_part_to_part(self):
        red, blue = (np.exp(self.parts[n].colour) for n in ("post", "foot"))
        self.assertGreater((red[:, 0] > red[:, 2]).mean(), .97)
        self.assertGreater((blue[:, 2] > blue[:, 0]).mean(), .99)

    def test_a_stain_stays_where_it_is_and_nowhere_else(self):
        p = self.parts["post"]
        dark = p.colour @ frompicture.LUMA < np.log(.09)
        away = np.linalg.norm(p.p - stain_at(), axis=1)
        self.assertGreater(dark[away < 2].mean(), .8)
        self.assertLess(dark[(away > 6) & (p.p[:, 2] > 14)].mean(), .002)

    def test_slanting_places_give_no_detail_and_unseen_ones_are_alive(self):
        for p in self.parts.values():
            self.assertFalse(p.detail[p.t["facing"] < np.sin(np.radians(15))].any())
            self.assertFalse(p.share[~p.t["seen"]].any())
        p = self.parts["post"]
        behind = (p.n @ CAM.back < -.3) & (p.p[:, 2] > 20)
        front = (p.share[:, 0] > .9) & ~p.spot
        self.assertGreater(p.made[behind].std(), .4 * p.detail[front].std())

    def test_a_face_told_unseen_gets_its_tone(self):
        p = self.parts["foot"]
        under, side = p.n[:, 2] < -.9, (np.abs(p.n[:, 2]) < .2) & (p.share[:, 0] > .5)
        gap = np.median(p.colour[under], 0) - np.median(p.colour[side], 0)
        self.assertLess(np.abs(gap + .5).max(), .25)

    def test_a_photographed_face_told_unseen_keeps_its_photograph(self):
        """The top of the foot is in the picture: only what the post hides there may be continued."""
        p, rows = self.parts["foot"], self.work.look["unseen"]
        colour, share = p.colour, p.share
        with mock.patch.dict(self.work.look, {"unseen": [{"part": "foot", "facing": [0, 0, 1], "kind": "plain", "tone": -1.}]}):
            p.colour, p.share = colour.copy(), share.copy()
            try:
                self.work.behind()
                new, kept = p.colour, p.share
            finally:
                p.colour, p.share = colour, share
        top, seen = p.n[:, 2] > .9, share[:, 0] > .99
        self.assertGreater((top & seen).sum(), 500)
        np.testing.assert_allclose(new[top & seen], colour[top & seen], atol=.03)
        self.assertGreater(kept[top & seen].min(), .98)
        self.assertLess(np.median((new - colour)[top & (share[:, 0] < .01)]), -.4)
        self.assertIs(rows, self.work.look["unseen"])

    def test_files_and_what_is_told(self):
        done = self.work.write(self.dir / "out")
        self.assertEqual(done["faults"], {})
        with Image.open(self.dir / "out/maps/post/source.png") as image:
            colours = {c for _, c in image.convert("RGB").getcolors()}
        self.assertTrue({(40, 170, 70), (60, 90, 200), (210, 40, 40)} <= colours)
        self.assertEqual(list(Model(self.dir / "out/model.glb").parts), list(self.parts))
        views = json.loads((self.dir / "out/views.json").read_text())
        light = views["lighting"]
        self.assertEqual({n: r["roughness"] for n, r in views["part_finish"].items()}, {n: [.85, .95] for n in self.parts})
        render = lambda path, surface, doc, folder, entries, size, threads: ({0: check_surface.picture(folder, entries[0], size)[1]}, {})
        with mock.patch.object(finish_check, "matched_renders", side_effect=render):        # the file answers what the finish check asks for
            told = finish_check.check(self.dir / "out/model.glb", self.dir / "out/views.json", size=256)
        self.assertEqual(told["status"], "not checked")
        self.assertGreater(told["coverage"]["face_count"], 0)
        self.assertEqual([m["status"] for m in told["materials"]], ["pass", "pass"])
        self.assertTrue(all("look.json" in m["calibrated_properties"] for m in told["materials"]))
        self.assertTrue(np.allclose(light["sun"]["direction_camera"], LAMP / np.linalg.norm(LAMP), atol=.01))

    def test_mistakes_are_told_in_one_line(self):
        for look, said in (({"part": {}}, "knows no part"), ({"parts": {"*": {"ruff": 1}}}, "knows no ruff"), ({"parts": {"post": {"directed": "wod"}}}, "directed"), ({"marks": [{"kind": "scar", "at": [1, 2, 3]}]}, "a mark needs"),
                           ({"unseen": [{"kind": "plain"}]}, "facing"), ({"lamp": {"glints": [[2, 2]]}}, "misses the model")):
            (self.dir / "look.json").write_text(json.dumps(look))
            with mock.patch("sys.stdout", io.StringIO()) as out:
                self.assertEqual(frompicture.main([str(self.dir / "m.glb"), str(self.dir / "views.json"), "--out", str(self.dir / "bad"), "--look", str(self.dir / "look.json"), "--threads", "2"]), 1)
            self.assertIn(said, json.loads(out.getvalue())["error"])

    def test_like_group_mixes_turned_and_flat_parts(self):
        """A turned part and a non-turned part sharing `like` have different place widths and must not fail in continue_detail."""
        look = {"parts": {"post": {"like": "same", "rough": .9, "turned": {"at": [0, 0, 0], "axis": [0, 0, 1]}},
                          "foot": {"like": "same", "rough": .9}},
                "lamp": {"towards": LAMP.tolist()}}
        work = frompicture.Work(self.dir / "m.glb", self.dir / "views.json", look, threads=1)
        work.open_sky()
        work.fit_lamp()
        work.found = work.spots()
        work.paint(last=True)
        parts = {p.name: p for p in work.parts}
        self.assertTrue(parts["post"].round and not parts["foot"].round)
        self.assertTrue(np.isfinite(parts["post"].colour).all() and np.isfinite(parts["foot"].colour).all())


class Two(unittest.TestCase):
    """Two pictures from nearly opposite sides, each with its own lamp and exposure."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.dir = Path(temp.name)
        cls.back, lamp = sight.Sight(190, 12, 0, 4.2, (0, 0, 35), (SIZE / 2, SIZE / 2), 420, (SIZE, SIZE)), np.array([-.6, .5, .62])
        rows = [taken(cls.dir, "front", CAM, LAMP), taken(cls.dir, "back", cls.back, lamp, .6)]
        (cls.dir / "views.json").write_text(json.dumps({"views": rows}))
        cls.look = {"parts": {"*": {"rough": .9}}, "lamp": {"towards": LAMP.tolist()}, "lamps": {"back": {"towards": lamp.tolist()}}}
        cls.work = frompicture.Work(cls.dir / "m.glb", cls.dir / "views.json", cls.look, threads=2)
        cls.work.open_sky()
        cls.work.fit_lamp()
        cls.work.found = cls.work.spots()
        cls.work.paint()
        cls.parts = {p.name: p for p in cls.work.parts}

    def test_the_darker_picture_is_brought_to_the_first(self):
        """The second picture has .6 of the exposure (half a step in the logarithm); its places must not stay darker."""
        p = self.parts["post"]
        off = (p.colour - np.log(albedo("post", p.p))) @ frompicture.LUMA
        side = [(p.t["from"] == k) & (p.share[:, 0] > .9) & ~p.spot & (np.abs(p.n[:, 2]) < .2) for k in (0, 1)]
        self.assertGreater(min(u.sum() for u in side), 500)
        self.assertLess(abs(np.median(off[side[0]]) - np.median(off[side[1]])), .17)        # a lamp alone is known to .12

    def test_no_edge_runs_where_the_pictures_meet(self):
        p = self.parts["post"]
        wall = (np.abs(p.n[:, 2]) < .2) & (p.p[:, 2] > 16) & (p.p[:, 2] < 66) & (np.linalg.norm(p.p - stain_at(), axis=1) > 6)
        around = (np.degrees(np.arctan2(p.p[:, 1], p.p[:, 0])) // 12).astype(int) + 15
        off = (p.colour - np.log(albedo("post", p.p))) @ frompicture.LUMA
        level = np.array([np.median(off[wall & (around == k)]) for k in range(30)])
        seen = np.array([p.share[wall & (around == k), 0].mean() for k in range(30)]) > .5
        step = np.abs(level - np.roll(level, 1))
        self.assertLess(step[seen & np.roll(seen, 1)].max(), .12)
        self.assertLess(step.max(), .14)          # beside the side that no picture shows chance pieces lie
        self.assertLess(np.ptp(level), .35)       # the exposures differ by .51

    def test_what_one_picture_shows_alone_stays_whole(self):
        p = self.parts["post"]
        dark = p.colour @ frompicture.LUMA < np.log(.09)
        away = np.linalg.norm(p.p - stain_at(), axis=1)
        self.assertGreater(dark[away < 2].mean(), .8)
        self.assertLess(dark[(away > 6) & (p.p[:, 2] > 14)].mean(), .002)

    def test_a_metals_shine_is_taken_out_of_each_picture(self):
        """A broad light patch in one picture of a metal is a mirrored window; on an unpolished surface it is colour."""
        p, rng = self.parts["post"], np.random.default_rng(2)
        patch = .8 * np.exp(-.5 * (np.linalg.norm(p.p - stain_at(), axis=1) / 9) ** 2)
        for metal, least, most in ((1., -.05, .3), (0., .7, .85)):
            with mock.patch.object(p, "get", side_effect=lambda key, default=None: metal if key == "metal" else default):
                seen = [types.SimpleNamespace(value=np.full((len(p.p), 3), -1.) + rng.normal(0, .02, (len(p.p), 1)) + patch[:, None] * (k == 0), trust=(p.n @ eye.cam.back).clip(0),
                                              sharp=(p.n @ eye.cam.back > .3) * 1., spot=np.zeros(len(p.p), bool), mirrored=np.zeros(len(p.p), bool),
                                              t={"facing": p.n @ eye.cam.back}) for k, eye in enumerate(self.work.eyes)]
                with mock.patch.object(self.work, "parts", [p]):
                    self.work.balance([seen])
            level = seen[0].value[:, 0]
            middle, off = patch > .7, (patch < .02) & (seen[0].trust > .5)
            self.assertTrue(least < level[middle].mean() - level[off].mean() < most, (metal, level[middle].mean() - level[off].mean()))

    def test_each_metal_part_is_brought_to_the_first_picture_by_itself(self):
        """The second picture shows one of two metal parts darker: it mirrors a darker room there. On paint that is colour. A dark place at a
        steep slant is no wear."""
        work, rng = self.work, np.random.default_rng(3)
        for metal, least, most in ((1., -.04, .04), (0., -.35, -.1)):
            told = [mock.patch.object(p, "get", side_effect=lambda key, default=None: {"metal": metal, "like": "iron"}.get(key, default)) for p in work.parts]
            rows = []
            for p in work.parts:
                some = []
                for k, eye in enumerate(work.eyes):
                    facing = (p.n @ eye.cam.back).clip(0)
                    turned = np.arctan2(eye.cam.back[1], eye.cam.back[0]) + np.radians(72)
                    near = np.linalg.norm(p.p - (12 * np.cos(turned), 12 * np.sin(turned), 45), axis=1) < 5
                    dark = (k == 1) * (.3 * (p.name == "post") + .9 * near)[:, None]
                    some.append(types.SimpleNamespace(value=-1 - dark + rng.normal(0, .02, (len(p.p), 1)) * np.ones(3), trust=facing, sharp=(facing > .2) * 1., near=near,
                                                      spot=np.zeros(len(p.p), bool), mirrored=np.zeros(len(p.p), bool), t={"facing": facing}))
                rows.append(some)
            with told[0], told[1]:
                work.balance(rows)
            foot, post = (rows[[p.name for p in work.parts].index(n)] for n in ("foot", "post"))
            level = [np.median(s[1].value[s[1].trust > .5]) for s in (foot, post)]
            self.assertTrue(least < level[1] - level[0] < most, (metal, level))
            steep = post[1].near & (post[1].t["facing"] > .25) & (post[1].t["facing"] < .35)
            self.assertGreater(steep.sum(), 50)
            self.assertFalse(post[1].spot[steep].any())
            (self.assertLess if metal else self.assertGreater)(post[1].sharp[steep].mean(), .3 if metal else .9)

    def test_a_burnt_out_shine_comes_off_with_its_rim_and_pale_wear_stays(self):
        eye = self.work.eyes[0]
        own = eye.own[::2, ::2] == [p.name for p in self.work.parts].index("post")
        y, x = np.argwhere(own).mean(0)
        yy, xx = np.indices(own.shape)
        hill = np.exp(-.5 * ((yy - y) ** 2 + (xx - x) ** 2) / 12 ** 2)[..., None]
        plain = np.where(own[..., None], .2, .5) * np.ones(3)
        plain[int(y) + 14:int(y) + 16, int(x):int(x) + 8] *= .5         # a scratch under the shine
        for top, gone in ((1.7, True), (.5, False)):                    # burnt out, and merely pale
            photo = np.clip(plain * np.exp(top * hill), 0, 1)
            with (mock.patch.dict(eye.__dict__, {"picture": photo}),
                  mock.patch.object(self.parts["post"], "get", side_effect=lambda key, default=None: 1. if key == "metal" else default)):
                light, burnt = frompicture.Eye.glare.func(eye)
            if not gone:
                self.assertEqual((light.max(), burnt.max()), (0, 0))
                continue
            left = np.log(photo) - light
            around = ndimage.binary_erosion(own, iterations=8) & (np.abs(yy - y) < 40) & (plain[..., 0] == .2) & ~ndimage.binary_dilation(plain[..., 0] < .15, iterations=5)
            self.assertLess(np.ptp(left[around]), .25)                  # of 1.6 before
            self.assertLess(left[plain[..., 0] < .15].mean() - left[around].mean(), -.35)

    def test_the_lamp_is_read_from_its_shine(self):
        """The shine that came off the colour has to come from the lamp again: its way and its power follow from the burnt-out core."""
        eye, post = self.work.eyes[0], [p.name for p in self.work.parts].index("post")
        yy, xx = np.indices(eye.mask.shape)
        ways = {(x, y): eye.mirrored(x, y) for y, x in np.argwhere(eye.own[::2, ::2] == post)[::7]}
        (x, y), way = min(ways.items(), key=lambda k: np.linalg.norm(k[1] - LAMP / np.linalg.norm(LAMP)))
        core = (np.hypot(xx - x, yy - y) < 4.5) & (eye.own[::2, ::2] == post)
        with mock.patch.dict(eye.__dict__, {"glare": (None, core * 1.)}):
            shine = eye.shine()
            self.assertGreater(shine["way"] @ way, .97)
            with mock.patch.object(self.parts["post"], "get", side_effect=lambda key, default=None: .35 if key == "rough" else default):
                self.assertLess(eye.shine()["power"], .2 * shine["power"])        # a smoother metal burns out under a weaker lamp
        with mock.patch.dict(eye.__dict__, {"glare": (None, core * 0.)}):
            self.assertIsNone(eye.shine())

    def test_the_gloss_of_the_render_is_not_taken_from_a_slanting_metal_again(self):
        """Its slant is measured by itself. Taken off twice, round after round, it left pale blotches at both rims."""
        eye, p = self.work.eyes[0], self.parts["post"]
        haze = np.full_like(eye.picture, .03)
        self.enterContext(mock.patch.object(self.work, "eyes", [eye]))          # one photo
        for metal in (0., 1.):
            with mock.patch.object(p, "get", side_effect=lambda key, default=None: metal if key == "metal" else default):
                plain, less = eye.look_at(p), eye.look_at(p, haze)
            gone, facing = (plain["colour"] - less["colour"]).mean(1), plain["facing"]
            self.assertAlmostEqual(np.median(gone[plain["seen"] & (facing > .87)]), .03, delta=.004)
            rim = np.median(gone[plain["seen"] & (facing > .3) & (facing < .6)])
            self.assertAlmostEqual(rim, 0 if metal else .03, delta=.004)

    def test_with_several_photos_the_render_tells_a_metals_brightness_and_no_pattern(self):
        eye, p = self.work.eyes[0], self.parts["post"]
        haze = np.full_like(eye.picture, .02)
        haze[:, :SIZE // 2] = -.05                  # where the photo showed a lamp and the render does not
        haze[:SIZE // 2 + 60] = .02
        with mock.patch.object(p, "get", side_effect=lambda key, default=None: 1. if key == "metal" else default):
            plain, less = eye.look_at(p), eye.look_at(p, haze)
        gone = (plain["colour"] - less["colour"])[plain["seen"] & (plain["colour"].min(1) > .05)]
        self.assertLess(np.ptp(gone), 1e-6)
        self.assertAlmostEqual(gone.mean(), .02, delta=.001)

    def test_one_material_does_not_ask_for_another_exposure(self):
        """The foot of the second picture is far darker than the first shows it: that is its colour there, and the post tells the exposure."""
        seen = [[types.SimpleNamespace(value=np.full((len(p.p), 3), -1. - .4 * k - 1.5 * k * (p.name == "foot")), trust=(p.n @ eye.cam.back > .3) * (np.abs(p.n[:, 2]) < .5) * 1.,
                                       sharp=np.ones(len(p.p)), spot=np.zeros(len(p.p), bool), mirrored=np.zeros(len(p.p), bool)) for k, eye in enumerate(self.work.eyes)] for p in self.work.parts]
        area = {p.name: sum((s.trust > .3).sum() for s in some) / p.per_mm ** 2 for p, some in zip(self.work.parts, seen)}
        self.assertGreater(area["post"], area["foot"])
        self.work.balance(seen)
        level = {p.name: np.median(some[1].value) for p, some in zip(self.work.parts, seen)}
        self.assertAlmostEqual(level["post"], -1, delta=.02)
        self.assertAlmostEqual(level["foot"], -2.9 + .4 + .35, delta=.02)

    def test_the_exposure_of_a_picture_is_not_counted_again_each_round(self):
        """The model stands in the first picture's exposure. A render that is right in it must tell the second picture nothing to take off."""
        def shoot(model, folder, cameras, **_):
            folder.mkdir()
            for eye, view in zip(self.work.eyes, cameras["views"], strict=True):
                self.assertEqual(eye.name, view["name"])
                level = np.exp(eye.brought[eye.own[::2, ::2]])
                image = np.dstack([to_srgb(np.clip(eye.picture * level, 0, 1)), eye.mask])
                Image.fromarray(np.rint(255 * image).astype("u1")).save(folder / view["image"])

        self.work.paint()                   # another test may have balanced made-up values
        self.assertGreater(self.work.eyes[1].brought[:2].mean(), .3)
        with mock.patch.object(photograph, "take", side_effect=shoot), mock.patch.object(photograph, "beside"):
            more, _ = self.work.compare(self.dir)
        for eye, haze in zip(self.work.eyes, more):
            self.assertLess(np.abs(haze[eye.mask]).max(), .02)

    def test_a_part_that_only_peeps_out_takes_the_surface_of_its_kind(self):
        """Of the foot nothing but a few places are seen: its colour is no material, the post of the same kind tells it."""
        work = self.work
        foot, post = (next(p for p in work.parts if p.name == n) for n in ("foot", "post"))
        taken = work.taken_by

        def few(p, *rest):
            s = taken(p, *rest)
            if p is foot:
                keep = np.zeros(len(p.p), bool)
                keep[np.flatnonzero(s.trust > .3)[:12]] = True
                s.trust, s.sharp = s.trust * keep, s.sharp * keep
            return s
        alike = [mock.patch.object(p, "get", lambda key, default=None, old=p.get: "clay" if key == "like" else old(key, default)) for p in (foot, post)]
        with mock.patch.object(work, "taken_by", few), alike[0], alike[1]:
            work.paint()
        self.assertTrue(foot.hidden)
        self.assertEqual("post", foot.lent)
        work.paint()

    def test_unknown_picture_is_refused(self):
        for more in ({"lamps": {"bakc": {}}}, {"marks": [{"kind": "stain", "at": [9, 9, 2], "view": "bakc"}]}):
            with self.assertRaisesRegex(ValueError, "no picture is named bakc. There are: front, back"):
                frompicture.Work(self.dir / "m.glb", self.dir / "views.json", more, threads=1)


class Slanting(Temp):
    def test_what_metal_mirrors_at_a_slant_leaves_no_streak_beside_the_unseen_side(self):
        """A metal lid gets darker where it turns away. Kept to the edge of trust and dropped there, that stood as two streaks across it."""
        shot = taken(self.dir, "p", CAM, LAMP, slant=1.6, things={"lid": q.turned([(0, 18), (40, 18), (40, 22), (0, 38)], 64)})
        (self.dir / "views.json").write_text(json.dumps({"views": [shot]}))
        look = {"parts": {"lid": {"metal": 1, "rough": .2, "turned": {"at": [0, 0, 0], "axis": [0, 0, 1]}}}, "lamp": {"towards": LAMP.tolist()}}
        work = frompicture.Work(self.dir / "m.glb", self.dir / "views.json", look, threads=2)
        work.open_sky()
        work.fit_lamp()
        work.found = work.spots()
        work.paint()
        p, = work.parts
        r = np.hypot(p.p[:, 0], p.p[:, 1])
        around = (np.degrees(np.arctan2(p.p[:, 1], p.p[:, 0]) - np.arctan2(CAM.back[1], CAM.back[0])) % 360 // 10).astype(int)
        off = (p.colour - np.log(albedo("lid", p.p))) @ frompicture.LUMA
        level = np.array([np.median(off[(p.n[:, 2] > .5) & (r > 12) & (r < 36) & (around == k)]) for k in range(36)])
        rims = min(level[5:14].min(), level[22:31].min())
        self.assertGreater(rims - min(level[16:20].mean(), level[[0, 1, 34, 35]].mean()), -.25)       # it was -.51


class Directed(unittest.TestCase):
    """The strength of a direction is measured, never set: what is continued has the numbers of what is seen."""
    PIXEL = .6

    @staticmethod
    def cloth(shape, along, seed=2, spots=0):
        """Made-up detail: noise drawn out `along` times, and dark spots."""
        rng = np.random.default_rng(seed)
        out = sum(k * ndimage.gaussian_filter(rng.normal(size=shape), (w, w * along), mode="wrap") * w * along ** .5 for w, k in ((1, .1), (3, .1)))
        dots = ndimage.gaussian_filter((rng.uniform(size=shape) < .002).astype(float), 2, mode="wrap")
        return (out - spots * dots)[..., None] * np.array([1., 1.1, 1.3])

    def numbers(self, sheet):
        return likeness.Seen().add(sheet @ likeness.LUMA, np.ones(sheet.shape[:2], bool)).told()

    def test_a_direction_is_told_from_none(self):
        even, drawn = (self.numbers(self.cloth((300, 400), along)) for along in (1, 6))
        self.assertLess(np.abs(np.log(even["direction"][:4])).max(), np.log(1.25))
        self.assertGreater(drawn["direction"][:3].min(), 2)
        self.assertGreater(drawn["lines"][1], 1.7 * even["lines"][1])
        self.assertLess(self.numbers(self.cloth((300, 400), 1, spots=8))["dark"][1], -.8)

    def test_a_swatch_takes_the_numbers_of_the_seen(self):
        for along in (1, 4):
            want = self.numbers(self.cloth((300, 400), along))
            for start in (1, 2.5):
                got = self.numbers(likeness.matched(self.cloth((260, 300), start, seed=5) * 2, want))
                off = likeness.apart(got, want)
                self.assertLess(off["contrast"], 1.1, (along, start))
                self.assertLess(off["direction"], 1.2, (along, start))

    def test_marks_drawn_out_towards_the_eye_are_stood_up(self):
        a, b = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
        leaning = ndimage.affine_transform(self.cloth((256, 256), 3)[..., 0], [[.94, .34], [-.34, .94]], mode="wrap")[..., None] * np.ones(3)
        lean = lambda v: np.corrcoef((np.roll(v, (4, 4), (0, 1))).ravel(), v.ravel())[0, 1] - np.corrcoef(np.roll(v, (4, -4), (0, 1)).ravel(), v.ravel())[0, 1]
        self.assertGreater(abs(lean(leaning[..., 0])), .15)
        self.assertLess(abs(lean(likeness.upright(leaning)[..., 0])), .05)

    def board(self):
        half, faces = np.array([40., 10., 80.]), []
        for axis in range(3):
            u, v = [k for k in range(3) if k != axis]
            a, b = np.meshgrid(np.arange(-half[u] + .15, half[u], .3), np.arange(-half[v] + .15, half[v], .3), indexing="ij")
            for side in (-1., 1.):
                p, n = np.zeros((a.size, 3)), np.zeros((a.size, 3))
                p[:, u], p[:, v], p[:, axis], n[:, axis] = a.ravel(), b.ravel(), side * half[axis], side
                faces.append((p, n))
        return (np.concatenate(v) for v in zip(*faces))

    def test_the_swatch_runs_round_a_board_without_a_break_and_keeps_its_numbers(self):
        p, n = self.board()
        laid, cell = likeness.Laid(p, n, (0, 0, 1)), likeness.CELL * self.PIXEL
        swatch = self.cloth((700, 600), 3)
        out = likeness.laid_round(laid, swatch, swatch, cell, (0, 0))
        got = likeness.measured([{"laid": laid, "value": out, "good": np.ones(len(p), bool), "clear": None}], self.PIXEL)
        off = likeness.apart(got, self.numbers(swatch))
        self.assertLess(off["contrast"], 1.25, off)
        self.assertLess(off["direction"], 1.25, off)
        # Over the edge between two faces the value changes no more than it does within a face.
        edge = (np.abs(p[:, 0]) > 39.6) & (p[:, 1] > 9.6)
        tree = [(p[k], out[k] @ likeness.LUMA) for k in (edge & (np.abs(n[:, 0]) > .9), edge & (n[:, 1] > .9))]
        near = [np.abs(tree[1][0] - q).sum(1).argmin() for q in tree[0][0][::7]]
        self.assertLess(np.abs(tree[0][1][::7] - tree[1][1][near]).mean(), .8 * out[:, 0].std())

    def test_a_slanting_view_does_not_speak_for_fine_marks(self):
        p, n = self.board()
        laid = likeness.Laid(p, n, (0, 0, 1))
        good = n[:, 0] > .9
        value = np.random.default_rng(1).normal(size=(len(p), 1)) * np.ones(3)
        straight, steep = (likeness.measured([{"laid": laid, "value": value, "good": good, "clear": np.full(len(p), c)}], self.PIXEL) for c in (1., .3))
        self.assertTrue(straight["held"][0] and not steep["held"][:2].any() and steep["held"][3], (straight["held"], steep["held"]))

    def test_a_broad_face_speaks_for_more_than_a_narrow_edge(self):
        """The picture shows all of a rough edge and little of the calm face: the numbers are those of the board, not of the edge."""
        p, n = self.board()
        laid, wide = likeness.Laid(p, n, (0, 0, 1)), np.abs(n[:, 1]) > .9
        value = np.random.default_rng(3).normal(size=len(p)) * np.where(wide, .05, .2)
        good = (n[:, 0] > .9) | (n[:, 1] > .9) & (p[:, 0] > 20)
        told = likeness.measured([{"laid": laid, "value": value[:, None] * np.ones(3), "good": good, "clear": None}], self.PIXEL)["contrast"][0]
        alone = [likeness.measured([{"laid": laid, "value": np.random.default_rng(3).normal(size=(len(p), 1)) * k * np.ones(3), "good": good, "clear": None}], self.PIXEL)["contrast"][0] for k in (.05, .2)]
        share = 160 / 200                       # the two faces of an 80 by 20 board
        self.assertAlmostEqual(told, np.sqrt(share * alone[0] ** 2 + (1 - share) * alone[1] ** 2), delta=.12 * told)

    def test_marks_are_brought_to_another_strength_scale_by_scale(self):
        flat = self.cloth((260, 300), 1)
        whole = np.ones(flat.shape[:2], bool)
        whole[:, 200:] = False
        numbers = lambda v: likeness.Seen().add(v @ likeness.LUMA, whole).told()["contrast"]
        gain = np.array([1., 1., .5, .5, .5])
        got = numbers(likeness.evened(flat * whole[..., None], whole, gain)) / numbers(flat)
        np.testing.assert_allclose(got[[0, 3]], gain[[0, 3]], atol=.12)
        np.testing.assert_allclose(likeness.evened(flat, whole, np.ones(5)), flat, atol=1e-9)

    def test_an_oval_bar_is_not_turned(self):
        a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(0, 300, 31), indexing="ij")
        for oval in (1., .65):
            p = np.stack([14 * np.cos(a), 14 * oval * np.sin(a), z], -1)
            n = np.stack([np.cos(a) * oval, np.sin(a), 0 * z], -1)
            cut = lambda v: np.concatenate([np.stack([v[:-1, :-1], v[1:, :-1], v[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([v[:-1, :-1], v[1:, 1:], v[:-1, 1:]], 2).reshape(-1, 3, 3)])
            self.assertEqual(bool(frompicture.Part("bar", cut(p), cut(n), {}, 1.).round), oval == 1)


class AllRound(unittest.TestCase):
    """What the seen side shows alone, a shine or a shadow, is not led round a part; a ring in the paint is."""

    def test_only_what_all_sides_show_goes_round(self):
        a, z = (v.ravel() for v in np.meshgrid(np.arange(0, 2 * np.pi, .02), np.arange(0, 100, .8)))
        p = types.SimpleNamespace(p=np.column_stack((50 * np.cos(a), 50 * np.sin(a), z)), round={"at": [0, 0, 0], "axis": [0, 0, 1]}, frame=np.eye(3), piece=20., per_mm=1.5)
        noise = np.random.default_rng(1).normal(size=len(a)) * .05
        ring, shade = (z > 20) & (z < 32), (z > 55) & (z < 80) & (a > 2.2)
        value = (np.log(.3) + noise - .8 * ring - .9 * shade)[:, None] * np.ones(3)
        for wide, held in ((np.pi * .95, True), (np.pi * .4, False)):
            out = frompicture.Work.steady(p, value, ((a > .1) & (a < wide)) * 1.)[:, 0] - np.log(.3)
            behind = a > np.pi
            self.assertLess(np.abs(out[behind & (z > 50)]).max(), .12)
            middle = np.median(out[behind & (z > 24) & (z < 28)])
            self.assertLess(middle, -.6) if held else self.assertGreater(middle, -.12)


class Edge(unittest.TestCase):
    def test_the_outline_lies_where_half_a_pixel_is_covered(self):
        """Bars of odd widths on an even ground, drawn finely and made small: their width comes back, not a pixel more."""
        for width in (20.3, 37.5, 61.8):
            fine = np.full((960, 1600, 3), 230, "u1")
            fine[80:880, 401:401 + int(round(8 * width))] = (90, 60, 40)
            small = np.asarray(Image.fromarray(fine).resize((200, 120), Image.BOX))
            share, _ = sight.cover_of(small)
            self.assertAlmostEqual(share[60].sum(), width, delta=.25)
            self.assertAlmostEqual((~sight.ground_of(small)[0][60]).sum(), width, delta=.8)
            clear = np.dstack([small, np.rint(255 * share)]).astype("u1")
            self.assertAlmostEqual(sight.cover_of(clear)[0][60].sum(), width, delta=.25)


class Pieces(unittest.TestCase):
    def sheet(self, detail, known, source=None):
        y, x = np.mgrid[:96, :150] * .5
        p = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        n, count = np.tile((0., 0, 1), (len(p), 1)), len(p)
        value, known = np.repeat(detail(p)[:, None], 3, 1), known(p)
        row = {"points": p, "normals": n, "grain": np.array([1., 0, 0]), "second": np.array([0, 1., 0]), "detail": value * known[:, None], "known": known,
               "source": known & (source(p) if source else True), "place": np.zeros((count, 2))}
        (made,), told = patches.continue_detail([row], 9., .5, most=300)
        return p, value[:, 0], known, made[:, 0], told

    def test_the_seen_stays_and_pieces_are_never_mirrored(self):
        """Loose ticks that all lean one way: a mirrored piece would let some lean the other way."""
        ticks = np.random.default_rng(4).uniform((0, 0), (75, 48), (110, 2))

        def lean(p):
            q = p[:, None, :2] - ticks
            return .3 * ((np.abs(q @ (.7071, .7071)) < 1.8) & (np.abs(q @ (.7071, -.7071)) < .45)).any(1)

        p, value, known, made, told = self.sheet(lean, lambda p: p[:, 0] < 40)
        self.assertGreater(told["pieces"], 5)
        self.assertTrue(np.allclose(made[known], value[known], atol=1e-6))
        image = made.reshape(96, 150)[4:-4, 92:-4]
        along, across = np.gradient(ndimage.gaussian_filter(image, 1))
        self.assertLess((along * across).sum() / np.abs(along * across).sum(), -.4)
        self.assertGreater(image.std(), .5 * value.std())

    def test_a_mark_is_never_a_source(self):
        spot = lambda p: np.linalg.norm(p[:, :2] - (20, 24), axis=1)
        rng = np.random.default_rng(3)
        p, value, known, made, _ = self.sheet(lambda p: np.where(spot(p) < 3, -2., rng.normal(0, .05, len(p))), lambda p: p[:, 0] < 40, lambda p: spot(p) > 4)
        self.assertLess(value[known].min(), -1.9)
        self.assertGreater(made[~known].min(), -.6)


class Flat(unittest.TestCase):
    def test_one_scale_and_no_face_on_another(self):
        for m in (q.block((60, 40, 10), (0, 0, 5), bevel=1), q.turned([(0, 0), (12, 0), (12, 3), (5, 9), (5, 60), (9, 64), (0, 66)], 40)):
            tri = m["points"][q.triangles(m)]
            uv, size, per_mm = unwrap.flat(tri, unwrap.axes_of(tri.reshape(-1, 3)), 4)
            face, _, hits = raster.fill(uv, size)
            self.assertLess((hits > 1).sum(), .01 * (hits > 0).sum())
            self.assertTrue((uv >= 0).all() and (uv <= size).all())
            long = lambda v: np.linalg.norm(v[:, 1] - v[:, 0], axis=1)
            share = long(uv) / long(tri) / per_mm
            self.assertGreater(share.min(), .5)
            self.assertLess(share.max(), 1.001)


class Views(Temp):
    def test_twelve_views_with_one_scale_from_one_command(self):
        q.write(self.dir / "m.glb", {"foot": q.block((60, 40, 10), (0, 0, 5))})
        shot = {}

        def shoot(model, light, jobs, work, **_):
            shot.update(light=light, jobs=jobs)
            for j in jobs:
                Image.new("RGBA", (64, 64), (90, 60, 40, 255)).save(Path(work) / f"{j['name']}.png")
            return {"ok": True, "seconds": 0, "peak_mib": 0}

        light = {**photograph.LIGHT, "sun": {**photograph.LIGHT["sun"], "direction_camera": [0, 0, 1]}}
        (self.dir / "light.json").write_text(json.dumps({"lighting": light, "views": []}))
        with mock.patch.object(photograph.sheet_render, "shoot", shoot), mock.patch("sys.stdout", io.StringIO()) as out:
            self.assertEqual(photograph.main([str(self.dir / "m.glb"), str(self.dir / "s"), "--size", "64", "--light", str(self.dir / "light.json")]), 0)
        self.assertTrue(json.loads(out.getvalue())["ok"])
        sheet = json.loads((self.dir / "s/views.json").read_text())
        self.assertEqual([(v["yaw"], v["pitch"]) for v in sheet["views"]], [(y, 0) for y in range(0, 360, 45)] + [(0, 90), (0, -90), (45, 40), (225, 40)])
        self.assertEqual(len({v["scale"] for v in sheet["views"]}), 1)
        self.assertEqual(sheet["lighting"]["sun"]["direction_camera"], [0, 0, 1])
        self.assertTrue(all((self.dir / "s" / v["image"]).is_file() for v in sheet["views"]))
        self.assertTrue((self.dir / "s/contact.png").is_file())


class Marks(Temp):
    """The camera from what alike legs, a known distance and lines of a turned body tell."""
    cam = sight.Sight(36, 20, 0, 1.6, (0, 0, 200), (500, 500), 1500, (1000, 1000))

    def row(self, noise=.4):
        rng = np.random.default_rng(2)
        see = lambda p: (self.cam.project(np.array(p, float))[0] + rng.normal(0, noise, np.shape(p)[:-1] + (2,))).tolist()
        t = np.linspace(.3, 5.8, 12)
        legs = lambda x, y, z, keep: {a + b: see((float(a + "1") * x, float(b + "1") * y, z)) for a, b in keep}
        return {"lens": "free", "hint": {"yaw": 30, "pitch": 15}, "rings": {"seat": {"axis": "z", "at": [0, 0, None], "radius": None, "seen": see(np.stack([150 * np.cos(t), 150 * np.sin(t), np.full(12, 400.)], -1))}},
                "copies": {"foot": {"at": [None, None, 0], "seen": legs(170, 140, 0, ("++", "-+", "+-", "--"))}, "knee": {"at": [None, None, None], "seen": legs(120, 100, 250, ("++", "+-", "--"))}},
                "sizes": {"spread": {"between": ["foot++", "foot-+"], "along": "x", "mm": 340}, "high": {"between": ["foot+-", "knee+-"], "along": "z", "mm": 250}}}

    def test_alike_legs_and_two_sizes_hold_the_camera(self):
        got, found, _ = sight.solve(self.row(), (1000, 1000))
        self.assertTrue(found["sure"], found["said"])
        self.assertLess(abs(got.yaw - 36), 1)
        self.assertLess(abs(got.pitch - 20), 1)
        self.assertAlmostEqual(found["found"]["foot.y"]["mm"], 140, delta=2.5)
        self.assertAlmostEqual(found["found"]["seat.radius"]["mm"], 150, delta=2.5)
        self.assertIn("left", found["said"][0])
        self.assertEqual(found["said"][-1], "The camera is sure.")

    def test_a_size_may_name_the_sides_of_a_pair(self):
        row = self.row()
        left, right = (self.cam.project(np.array([x, -40., 300.]))[0].tolist() for x in (90, -90))
        row["pairs"] = {"eyes": {"left": left, "right": right}}
        row["sizes"] = {"apart": {"between": ["eyes.left", "eyes.right"], "along": "x", "mm": 180}, "high": row["sizes"]["high"]}
        got, found, _ = sight.solve(row, (1000, 1000))
        self.assertTrue(found["sure"], found["said"])
        self.assertLess(abs(got.yaw - 36), 1)
        self.assertAlmostEqual(found["found"]["eyes.y"]["mm"], -40, delta=3)
        self.assertAlmostEqual(found["found"]["foot.x"]["mm"], 170, delta=3)

    def test_a_wrong_leg_is_named(self):
        row = self.row()
        row["copies"]["foot"]["seen"]["--"][0] += 60
        found = sight.solve(row, (1000, 1000))[1]
        self.assertFalse(found["sure"])
        self.assertIn("NOT sure", found["said"][-1])
        self.assertGreater(max(max(v) for k, v in found["residuals_px"].items() if k.startswith("copies.")), 5)

    def test_unknown_names_are_refused(self):
        row = self.row()
        for change, said in (({"sizes": {"a": {"between": ["foot++", "hand"], "mm": 3}}}, "no point, no copy"), ({"copies": {"foot": {"at": [None, None, 0], "seen": {"left": [1, 2]}}}, "sizes": {}}, "signs of x and y")):
            with self.assertRaisesRegex(ValueError, said):
                sight.solve({**row, **change}, (1000, 1000))

    def test_a_ring_snaps_to_its_line_and_its_edge(self):
        y, x = np.mgrid[:200, :200] + .5
        r = np.hypot(x - 100, y - 100)
        t = np.linspace(0, 5.5, 12)
        rough = np.stack([100 + 62.5 * np.cos(t), 100 + 62.5 * np.sin(t)], -1).tolist()
        for kind, value in (("line", np.where(np.abs(r - 60) < 1, 60, 180)), ("edge", np.where(r < 60, 60, 180))):
            image = Image.fromarray(value.astype("u1"))
            seen = np.array(sight.snapped({"rings": {"a": {"snap": kind, "seen": rough}}}, image)["rings"]["a"]["seen"])
            self.assertLess(np.abs(np.hypot(*(seen - 100).T) - 60).max(), .8, kind)

    def test_profile_reads_a_turned_post_from_above(self):
        image = np.full((1000, 1000, 3), 230, "u1")
        half = lambda z: 20 + 8 * np.cos(z / 40)
        turn = np.linspace(0, 2 * np.pi, 200)
        page = Image.fromarray(image)
        draw = ImageDraw.Draw(page)
        for z in np.arange(0, 400, .5):
            draw.polygon([tuple(p) for p in self.cam.project(np.stack([half(z) * np.cos(turn), half(z) * np.sin(turn), np.full(200, z)], -1))[0]], fill=(90, 60, 40))
        rows = sight.profile(self.cam, np.asarray(page), (0, 0, 40), (0, 0, 360), 20)
        self.assertTrue(all(r["edges"] == 2 for r in rows), rows)
        self.assertLess(max(abs(r["half"] - half(40 + r["along"])) for r in rows), 1.5, rows)
        self.assertLess(max(abs(r["beside_axis"]) for r in rows), .7)


@unittest.skipUnless(ready(closed.cad_python), "requires bubblewrap and the CAD Python")
class Bodies(Temp):
    def test_thread_is_closed_and_holds(self):
        """A screw in its own nut shares no volume, pulled straight it does; an open body is refused."""
        script = self.dir / "in.py"
        script.write_text("""import json, numpy as np
from partkit import box, closed_body, screw
bolt = screw(8, 2, 14)
nut = closed_body(box(-7, 7, -7, 7, 3, 9)) - screw(8, 2, 14, play=.2)
points, faces = np.eye(4)[:, :3] * 5, [(0, 2, 1), (0, 1, 3), (1, 2, 3)]
try:
    closed_body((points, faces)); said = "taken"
except ValueError as error:
    said = str(error)
json.dump({"in": (bolt ^ nut).volume(), "pulled": (bolt.translate((0, 0, 1)) ^ nut).volume(), "bodies": [len(m.decompose()) for m in (bolt, nut)], "open": said}, open("/work/said.json", "w"))
""")
        done = closed.run("cad", script, self.dir / "job", threads=1)
        self.assertTrue(done["ok"], done)
        said = json.loads((self.dir / "job/said.json").read_text())
        self.assertLess(said["in"], 1e-3)
        self.assertGreater(said["pulled"], 5)
        self.assertEqual(said["bodies"], [1, 1])
        self.assertIn("not closed", said["open"])

    def test_sight_join_and_meet(self):
        cam1 = sight.Sight(35, 18, 0, 1.5, (0, 0, 120), (512, 512), 1200, (1024, 1024))
        cam2 = sight.Sight(-145, -10, 0, 1.6, (0, 0, 120), (512, 512), 1150, (1024, 1024))
        cam3 = sight.Sight(120, 8, 0, 1.5, (0, 0, 120), (512, 512), 1200, (1024, 1024))
        d1, d2, d3 = self.dir / "e1", self.dir / "e2", self.dir / "e3"
        for d, name, cam, extra in ((d1, "shot", cam1, {"lighting": {"key": [1, 2, 3]}}),
                                    (d2, "shot", cam2, {}), (d3, "side", cam3, {})):
            d.mkdir()
            Image.new("L", (1024, 1024)).save(d / f"{name}.png")
            (d / "views.json").write_text(json.dumps({"views": [{"name": name, "image": f"{name}.png", **cam.told()}], **extra}))
        out = self.dir / "both.json"
        res = sight.join_views([d1 / "views.json", d2 / "views.json", d3 / "views.json"], out)
        self.assertTrue(res["ok"])
        self.assertEqual(res["names"], ["shot", "shot_2", "side"])
        merged = json.loads(out.read_text())
        self.assertEqual(merged["lighting"], {"key": [1, 2, 3]})
        self.assertEqual(merged["views"][0]["image"], str((d1 / "shot.png").resolve()))
        target = np.array([-98.5, 12.0, 73.1])
        p1, _ = cam1.project(target[None, :])
        p2, _ = cam2.project(target[None, :])
        p3, _ = cam3.project(target[None, :])
        got = sight.meet([cam1, cam2], [p1[0], p2[0]])
        np.testing.assert_allclose(got["mm"], target, atol=0.05)
        self.assertLess(got["miss_mm"], 0.05)
        self.assertLess(max(got["off_px"].values()), 0.05)
        # Skip one view with None / '-' via CLI
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = sight.main(["meet", str(out), f"{p1[0,0]:.3f},{p1[0,1]:.3f}", "-", f"{p3[0,0]:.3f},{p3[0,1]:.3f}"])
        self.assertEqual(code, 0)
        cli = json.loads(buf.getvalue())
        np.testing.assert_allclose(cli["mm"], target, atol=0.05)
        self.assertEqual(set(cli["off_px"]), {"shot", "side"})
        # Parallel rays raise ValueError
        with self.assertRaisesRegex(ValueError, "parallel"):
            sight.meet([cam1, cam1], [p1[0], p1[0]])


if __name__ == "__main__":
    unittest.main()
