"""The difference list against small manufactured things, each with one known fault, in real renders."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]

import quads as q
from workbench import closed, difference
from workbench.check_surface import Surface, registered_details
from workbench.sheet_render import matched_renders
from workbench.sight import Sight


class Grouping(unittest.TestCase):
    def test_differences_without_a_surface_location_are_not_merged_across_views(self):
        rows = [{"view": view, "part": None, "at_mm": [0, 0, 0], "size_mm": [10, 10],
                 "kind": "missing shape", "score": 5.0} for view in ("front", "back")]
        result = difference.gather(rows)
        self.assertEqual([row["view"] for row in result], ["front", "back"])

SIZE = 300
LIGHT = {
    "camera_axes": ["right", "up", "toward_camera"],
    "sun": {"direction_camera": [.5, .5, .70710678], "strength_watts_per_square_metre": 2.2, "angular_diameter_radians": .2},
    "environment": {"type": "constant", "linear_rgb": [.8, .85, .9], "strength": .75},
    "exposure_stops": 0, "tone_curve": "Blender Standard", "look": "None", "gamma": 1, "display": "sRGB",
    "transparent_background": True, "low_side_override": {"sun_direction_camera": [.96, 0, .28]},
    "image_mapping": {"views": "standard", "details.standard": "standard", "details.low_side": "low_side_override"},
    "render": {"integrator": "Blender Cycles", "samples": 6, "seed": 17, "denoise": True, "max_bounces": 2,
               "diffuse_bounces": 1, "glossy_bounces": 1, "transmission_bounces": 2}}
SHAPE = {*difference.SHAPE, "ripples or flat bands"}


class ComparisonSheet(unittest.TestCase):
    def test_clearing_a_cropped_component_keeps_the_full_frame_margin(self):
        size = (29, 36)
        for cut in ((slice(0, 6), slice(3, 10)),
                    (slice(10, 16), slice(12, 19)),
                    (slice(23, 29), slice(29, 36))):
            with self.subTest(cut=cut):
                shape = np.zeros(size, bool)
                component = np.eye(6, 7, dtype=bool)
                shape[cut] = component
                free = np.indices(size).sum(0) % 3 == 0
                expected = free & ~ndimage.binary_dilation(shape, iterations=5)
                difference.clear_nearby(free, component, cut, 5)
                np.testing.assert_array_equal(free, expected)

    def test_comparison_sheet_keeps_both_colours_and_both_grey_panels(self):
        ref = np.tile(np.uint8([120, 40, 20, 255]), (8, 8, 1))
        rendered = np.tile(np.uint8([40, 140, 30, 255]), (8, 8, 1))
        grey = np.full((8, 8, 3), 153, dtype=np.uint8)
        entries = [{"name": "front", "lighting_role": "views"},
                   {"name": "joint", "lighting_role": "details.standard"},
                   {"name": "missing", "lighting_role": "details.low_side"}]
        pictures = {name: (ref, rendered, grey) for name in ("front", "joint")}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.png"
            self.assertTrue(difference.comparison_sheet(entries, pictures, path, px=8))
            with Image.open(path) as sheet:
                self.assertEqual(sheet.size, (64, 68))
                self.assertEqual(sheet.getpixel((6, 25)), (120, 40, 20))
                self.assertEqual(sheet.getpixel((22, 25)), (40, 140, 30))
                red, green, blue = sheet.getpixel((38, 25))
                self.assertEqual(red, green)
                self.assertEqual(green, blue)
                self.assertEqual(sheet.getpixel((54, 25)), (153, 153, 153))
                self.assertEqual(sheet.getpixel((62, 60)), (153, 153, 153))


def ring(inner):
    return q.turned([(inner, -3), (12, -3), (12, 3), (inner, 3)], 64, (24, 0, 20), (0, 1, 0), ring=True)


def parts(rivet=(-24, 20), bevel=1., wave=0., inner=6., marked=True):
    """A plate with a rivet, a ring to look through and a smooth post, front towards -Y."""
    z = np.linspace(-26, 26, 105)
    profile = [(0, -26), *((9 + wave * np.sin(v * 2.2), v) for v in z), (0, 26)]
    out = {"plate": q.block((72, 6, 30), (0, 0, -8), bevel=bevel), "ring": ring(inner),
           "post": q.turned(profile, 96, (0, 14, 0))}
    if rivet:
        dome = [(0, 2.4), (1.4, 2.1), (2.5, 1.3), (3, 0), (0, 0)]
        out["rivet"] = q.turned(dome[::-1], 32, (rivet[0], -3, rivet[1] - 30), (0, -1, 0))
    return out


@unittest.skipUnless(shutil.which("bwrap"), "needs the closed work area")
class Difference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            closed.blender()
        except ValueError as error:
            raise unittest.SkipTest(str(error))
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        cls.sheet = cls.folder / "sheet_views.json"
        views = [{"name": name, "image": name + ".png", "yaw": yaw, "pitch": pitch, "size": SIZE, "scale": 3600, "centre": [0, 0]}
                 for name, yaw, pitch in (("front", 0, 0), ("raised", 30, 35))]
        doc = {"views": views, "lighting": LIGHT, "details": [
            {"name": "rivet", "standard": "rivet.png", "low_side": "rivet_side.png",
             "camera": {"yaw": 0, "pitch": 0, "size": SIZE, "scale": 14000, "centre": [-.024, -.010]}}]}
        cls.model = cls.write("same", parts())
        entries = doc["views"] + [v for pair in registered_details(doc) for v in pair]
        for entry in entries:
            Image.new("RGBA", (SIZE, SIZE)).save(cls.folder / entry["image"])
        # The sheet comes from another random seed, so that its noise is not the model's.
        other = json.loads(json.dumps(doc))
        other["lighting"]["render"]["seed"] = 5
        shots, missing = matched_renders(cls.model, Surface(cls.model), other, cls.folder, entries, None, 1)
        assert not missing, missing
        for i, shot in shots.items():
            Image.fromarray(shot).save(cls.folder / entries[i]["image"])
        cls.sheet.write_text(json.dumps(doc))

    @classmethod
    def write(cls, name, thing):
        path = cls.folder / (name + ".glb")
        q.write(path, thing)
        return path

    def differences(self, name, views=(), **change):
        model = self.write(name, parts(**change)) if change else self.model
        return difference.check(model, self.sheet, self.folder / ("out_" + name), views=views)

    def first(self, result, part, kinds=SHAPE):
        self.assertTrue(result["differences"], "the fault was not found")
        row = result["differences"][0]
        self.assertEqual(row["part"], part, row)
        self.assertIn(row["kind"], kinds, row)
        return row

    def test_same_model_gives_an_empty_list_and_open_surface_is_not_passed(self):
        result = self.differences("same")
        self.assertEqual(result["differences"], [])
        self.assertEqual(len(result["compared"]), 4)
        back = next(r for r in result["not_seen"] if r["part"] == "plate" and r["state"] == "not seen")
        self.assertGreater(back["share"], .3)
        self.assertNotIn("pass", json.dumps(result))

    def test_small_shift(self):
        row = self.first(self.differences("shift", ["front", "rivet"], rivet=(-23.4, 20)), "rivet")
        self.assertEqual(row["view"], "rivet")

    def test_missing_rivet_with_crops(self):
        result = self.differences("bare", ["front", "rivet"], rivet=None)
        row = self.first(result, "plate")
        self.assertEqual(row["view"], "rivet")
        self.assertLess(np.linalg.norm(np.subtract(row["at_mm"], [-24, -3, -10])), 4)
        with Image.open(self.folder / "out_bare" / row["crop"]) as crop:
            self.assertGreater(crop.width, 900)

    def test_changed_bevel(self):
        self.first(self.differences("bevel", ["front", "raised"], bevel=2.4), "plate")

    def test_ripple_in_a_smooth_surface(self):
        self.first(self.differences("ripple", ["front", "raised"], wave=.12), "post", {"ripples or flat bands"})

    def test_wrong_opening(self):
        row = self.first(self.differences("opening", ["front", "raised"], inner=4.5), "ring")
        self.assertIn(row["kind"], ("opening", "edge or profile in another place"))

    def test_unknown_view_is_named(self):
        with self.assertRaisesRegex(ValueError, "no view side"):
            difference.check(self.model, self.sheet, self.folder / "none", views=["side"])


class Pictured(unittest.TestCase):
    """The bookkeeping of the list on painted pictures, without the renderer."""

    def compare(self, things, views=1, shift=0, size=SIZE, scale=1., top=40):
        cam = Sight(0, 0, 0, scale, (0, 0, 0), (size / 2, size / 2), size=(size, size))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            q.write(folder / "thing.glb", things)
            scene = Surface(folder / "thing.glb")
            face = scene.rasterize(cam, cam.size)[0]
            sheet = np.zeros((size, size, 4), np.uint8)
            sheet[face >= 0] = (110, 113, 120, 255)
            Image.fromarray(sheet).save(folder / "sheet.png")
            rows = [{"name": f"front {i}", "image": "sheet.png", **cam.told()} for i in range(views)]
            (folder / "sheet.json").write_text(json.dumps({"views": rows, "lighting": LIGHT}))
            drawn = np.roll(sheet, shift, axis=1)
            return difference.check(folder / "thing.glb", folder / "sheet.json", folder / "out", top=top,
                                    render=lambda *_: ({i: drawn for i in range(views)}, {}))

    def test_a_tiny_part_behind_a_large_one_is_reported_as_not_seen(self):
        for screen, scale in ((400, .5), (10000, .02)):
            things = {"screen": q.block((screen, 40, screen)), "catch": q.block((10, 10, 10), (0, 300, 0))}
            rows = self.compare(things, scale=scale)["not_seen"]
            share = {r["part"]: r["share"] for r in rows if r["state"] == "not seen"}
            self.assertEqual(share.get("catch"), 1., rows)
            self.assertAlmostEqual(share["screen"], .5, delta=.1)

    def test_a_part_close_behind_another_is_not_taken_as_seen_in_a_coarse_picture(self):
        things = {"screen": q.block((10000, 40, 10000)), "catch": q.block((500, 10, 500), (0, 100, 0))}
        rows = self.compare(things, scale=.01)["not_seen"]
        share = {r["part"]: r["share"] for r in rows if r["state"] == "not seen"}
        self.assertEqual(share.get("catch"), 1., rows)
        things["catch"] = q.block((500, 10, 500), (0, -100, 0))
        rows = self.compare(things, scale=.01)["not_seen"]
        self.assertAlmostEqual(next(r["share"] for r in rows if r["part"] == "catch"), .5, delta=.1)

    def test_the_score_of_a_view_does_not_depend_on_what_other_views_show(self):
        """Folding one place seen in several views into one entry must not make a model look better."""
        things = {"plate": q.block((200, 10, 120))}
        one, three = (self.compare(things, views, shift=5) for views in (1, 3))
        self.assertEqual(one["score_sum"], three["score_sum"])
        self.assertAlmostEqual(one["score_by_view"]["front 0"], one["score_sum"], delta=.5)
        self.assertEqual(three["score_by_view"], {f"front {i}": one["score_by_view"]["front 0"] for i in range(3)})

    def test_memory_does_not_grow_with_the_number_of_views(self):
        things = {"plate": q.block((200, 10, 120))}
        live, peak = [], []
        gather = difference.gather

        def counted(rows):
            live.append(sum(r["mask"].nbytes for r in rows) / len(rows))
            return gather(rows)

        with patch.object(difference, "gather", counted):
            for views in (2, 8):
                tracemalloc.start()
                try:
                    result = self.compare(things, views, shift=5, size=400, top=1)
                    peak.append(tracemalloc.get_traced_memory()[1])
                finally:
                    tracemalloc.stop()
                self.assertEqual(len(result["compared"]), views)
                self.assertGreater(result["differences_found"], 0)
        self.assertLess(max(live), 400 * 400 / 10)
        # Less than one byte for each pixel of the six further pictures.
        self.assertLess(peak[1] - peak[0], 6 * 400 * 400)


class LongSheet(unittest.TestCase):
    """A sheet with many views on a busy machine: each run of the renderer may stop at its time limit."""

    def renders(self, per_run, stopped="time: over 300 s", *, block_large_batch=False):
        runs = []

        def renderer(engine, script, work, **limits):
            names = [v["name"] for v in json.loads((work / "render.json").read_text())["views"]]
            runs.append(names)
            completed = 0 if block_large_batch and len(names) > 3 else per_run
            for name in names[:completed]:
                Image.new("RGBA", (8, 8), (len(runs), 0, 0, 255)).save(work / (name + ".png"))
            if completed < len(names):
                (work / (names[completed] + ".png")).write_bytes(b"half a picture")
                return {"ok": False, "stopped": stopped, "error": {"what": "stopped, " + stopped}}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = folder / "plate.glb"
            q.write(model, {"plate": q.block((20, 6, 20))})
            views = [{"name": f"v{i}", "image": "blank.png", "yaw": 30 * i, "pitch": 0, "size": 8, "scale": 200, "centre": [0, 0]}
                     for i in range(5)]
            Image.new("RGBA", (8, 8)).save(folder / "blank.png")
            with patch.object(closed, "run", side_effect=renderer):
                shots, missing = matched_renders(model, Surface(model), {"lighting": LIGHT}, folder, views, None, 1)
        return runs, shots, missing

    def test_views_after_the_time_limit_are_rendered_in_further_runs(self):
        runs, shots, missing = self.renders(2)
        self.assertEqual([len(r) for r in runs], [5, 3, 1])
        self.assertEqual(sorted(shots), [0, 1, 2, 3, 4])
        self.assertEqual(missing, {})

    def test_batches_that_time_out_before_the_first_frame_are_split(self):
        runs, shots, missing = self.renders(3, block_large_batch=True)
        self.assertEqual([len(batch) for batch in runs], [5, 2, 3])
        self.assertEqual(sorted(shots), [0, 1, 2, 3, 4])
        self.assertEqual(missing, {})

    def test_a_single_view_without_progress_or_another_stop_ends_the_attempts(self):
        runs, shots, missing = self.renders(0)
        self.assertEqual((len(runs), shots, sorted(missing)), (9, {}, [0, 1, 2, 3, 4]))
        runs, shots, missing = self.renders(2, "memory: over 6144 MiB")
        self.assertEqual((len(runs), sorted(shots), sorted(missing)), (1, [0, 1], [2, 3, 4]))
        self.assertIn("memory", missing[2])


if __name__ == "__main__":
    unittest.main()
