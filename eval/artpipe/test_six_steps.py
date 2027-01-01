"""A made-up character folder goes through every step's check; each fault is named in one sentence."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import six_page
import six_steps as six


def glb(path, skin=(), shapes=(), hole=False):
    points = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    faces = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]
    faces = faces[:-3] if hole else faces
    data = b"".join(struct.pack("<3f", *p) for p in points) + struct.pack(f"<{len(faces)}H", *faces)
    data += b"\0" * (-len(data) % 4)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}] + [{"name": b} for b in skin],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}], "extras": {"targetNames": list(shapes)}}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]},
                         {"bufferView": 1, "componentType": 5123, "count": len(faces), "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96}, {"buffer": 0, "byteOffset": 96, "byteLength": 2 * len(faces)}],
           "buffers": [{"byteLength": len(data)}]}
    if skin:
        doc["skins"] = [{"joints": list(range(1, len(skin) + 1))}]
    head = json.dumps(doc).encode()
    head += b" " * (-len(head) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(head) + len(data)) + struct.pack("<II", len(head), 0x4E4F534A) + head
                     + struct.pack("<II", len(data), 0x004E4942) + data)


def picture(path, alpha=False, wide=200):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA" if alpha else "RGB", six.SIZE)
    ImageDraw.Draw(im).rectangle((300, 100, 300 + wide, 1100), fill="white")
    im.save(path)


CAMERA = dict(distance_m=5, height_m=1, views={str(int(a)): dict(focal_pixels=3000, axis_column=416, middle_row=608, turn=int(a), tilt_down_degrees=0)
                                              for a in six.TURN})
LAYERS = [dict(id="coat", name="long coat", kind="cloth", hangs=True, material="wool", colour="#c49546", under=["hair"], seed=1),
          dict(id="hair", name="hair", kind="hair", material="hair", colour="#101010", under=["base"], seed=2)]


class PortableCostTests(unittest.TestCase):
    def test_running_a_step_does_not_require_unix_resource_accounting(self):
        command = [sys.executable, "fixture.py"]
        child = mock.Mock(pid=17)
        child.wait.return_value = 0
        with (mock.patch.dict(sys.modules, {"resource": None}), mock.patch.object(six.subprocess, "Popen", return_value=child) as start,
              mock.patch.object(six.threading, "Thread"), mock.patch.object(six, "spend") as spend):
            self.assertEqual(six.measure(Path("fixture"), "1-sheet", 0, command), 0)
        start.assert_called_once_with(command)
        self.assertIsNone(spend.call_args.kwargs["processor_seconds"])
        self.assertIsNone(spend.call_args.kwargs["memory_peak_mib"])


class SixSteps(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        six.write(self.root / "character.json", dict(schema="artpipe.character/1", id="T", words="A grown baker.", style="flat", age=40, trunk="own", seed=7))

    def make(self, last):
        r = self.root
        for step in six.STEPS[:six.STEPS.index(last) + 1]:
            d, own = r / step, {}
            if step in ("1-sheet", "3-base"):
                d.mkdir()
                six.write(d / "camera.json", CAMERA)
                for a in six.ANGLES:
                    picture(d / f"{'view' if step == '1-sheet' else 'base'}_{a}.png")
                    picture(d / f"cut_{a}.png", alpha=True)
                own = {"trunk": "own"} if step == "3-base" else {}
            if step == "1-sheet":
                picture(d / "sheet.png")
            if step == "2-layers":
                own = {"layers": LAYERS}
                for name in ("coat", "hair"):
                    for a in six.ANGLES:
                        picture(d / name / f"without_{a}.png")
                        picture(d / name / f"object_{a}.png", alpha=True)
            if step == "4-model":
                glb(d / "model.glb")
                own = {"layout": "human-1"}
                for a in six.ANGLES:
                    picture(d / f"render_{a}.png", alpha=True)
            if step == "5-rig":
                glb(d / "rig.glb", six.BONES, six.SHAPES)
            if step == "6-objects":
                for name in ("coat/object", "hair/object", "dressed"):
                    glb(d / f"{name}.glb", ["hips", "head"])
                for a in six.TURN:
                    picture(d / f"turn_{a}.png")
            if step in ("5-rig", "6-objects"):
                for p in six.POSES:
                    for a in ("000", "090"):
                        picture(d / f"pose_{p}_{a}.png")
            six.stamp(r, step, **own)
            six.review(r, step, "pass", "test", "looks right")

    def fault(self, step, verdict, words):
        row = six.check(self.root, step)
        self.assertEqual(row["verdict"], verdict, row)
        self.assertIn(words, row["reason"])

    def test_a_side_view_in_a_stride_is_named_until_somebody_passes_the_sheet(self):
        self.make("1-sheet")
        d = self.root / "1-sheet"
        im = Image.new("RGBA", six.SIZE)
        draw = ImageDraw.Draw(im)
        draw.rectangle((350, 100, 480, 700), fill="white")
        for x in (240, 520):
            draw.polygon([(360, 700), (470, 700), (x + 90, 1100), (x, 1100)], fill="white")
        im.save(d / "cut_270.png")
        self.assertEqual(six.strides(d), ["270"])
        (d / "review.json").unlink()
        six.stamp(self.root, "1-sheet")
        self.fault("1-sheet", "retry", "stride in side view 270")
        six.review(self.root, "1-sheet", "pass", "test", "accepted as it is")
        self.fault("1-sheet", "pass", "Still open: The legs stand in a stride in side view 270")

    def test_whole_folder_passes_and_is_gathered(self):
        self.make("6-objects")
        rows = six.gather(self.root)
        self.assertEqual([(r["step"], r["verdict"]) for r in rows], [(s, "pass") for s in six.STEPS])
        self.assertEqual(list(six.read(self.root / "character.json")["steps"]), list(six.STEPS))
        self.assertEqual([r["verdict"] for r in six.gather(self.root)], ["pass"] * 6)      # gathering changes nothing the steps rest on

    def test_a_layer_without_object_needs_a_reason(self):
        self.make("6-objects")
        folder = self.root / "6-objects"
        (folder / "hair/object.glb").unlink()
        six.stamp(self.root, "6-objects")
        self.assertEqual(six.absent(self.root), {"hair": "no object yet, its raw shape starts by itself"})
        with self.assertRaisesRegex(six.Fault, "no object.glb for hair. Make them, or give the reason"):
            six.check_objects(self.root, folder)
        for empty in ({"hair": " "}, {"coat": "wrong one"}, ["hair"]):
            six.stamp(self.root, "6-objects", without=empty)
            with self.assertRaisesRegex(six.Fault, "for hair"):
                six.check_objects(self.root, folder)
        six.stamp(self.root, "6-objects", without={"hair": "worn under a hood that never comes off"})
        six.check_objects(self.root, folder)
        self.assertIn("left out on purpose: worn under a hood", six.absent(self.root)["hair"])

    def test_a_thing_the_poses_pull_apart_is_refused_and_stays(self):
        self.make("6-objects")
        folder = self.root / "6-objects"
        before = six.files(folder)
        six.stamp(self.root, "6-objects", tries=1, edge_stretch={"limit_percent": 40, "failures": {}, "maxima": {}})
        six.check_objects(self.root, folder)
        six.stamp(self.root, "6-objects", tries=1, edge_stretch={"failures": {"coat": {"walk": {"edges": 3, "growth_mm": 61.2, "percent": 88.0}, "squat": {"error": "Vertex count changed"}}}})
        self.fault("6-objects", "retry", "pull things apart: coat in walk (61 mm), squat (Vertex count changed)")
        self.assertEqual(six.files(folder), before)
        (folder / "hair/object.glb").unlink()
        six.stamp(self.root, "6-objects", without={"hair": "worn under a hood"}, edge_stretch={"failures": {"hair": {"walk": {"growth_mm": 9.0}}}})
        six.check_objects(self.root, folder)      # left out on purpose: its measure does not count

    def test_step_2_tells_which_layers_have_no_object(self):
        import contextlib, io
        self.make("2-layers")
        with contextlib.redirect_stdout(io.StringIO()) as said:
            six.main([str(self.root), "2-layers"])
        self.assertIn("hair: no object yet", said.getvalue())

    def test_bare_skin_below_the_neck_is_refused(self):
        folder = self.root / "3-base"
        folder.mkdir()
        for a in six.ANGLES:
            im = Image.new("RGB", six.SIZE, (190, 191, 194))
            d = ImageDraw.Draw(im)
            d.rectangle((250, 260, 580, 900), fill=(140, 140, 142))
            d.ellipse((365, 100, 465, 230), fill=(205, 150, 125))
            d.rectangle((385, 200, 445, 270), fill=(205, 150, 125))
            d.rectangle((170, 600, 220, 680), fill=(205, 150, 125))      # a hand is allowed
            im.save(folder / f"base_{a}.png")
        six.neckline(folder, "base")
        d.rectangle((280, 265, 560, 420), fill=(200, 150, 125))
        im.save(folder / "base_180.png")
        with self.assertRaisesRegex(six.Fault, "base_180.png shows bare skin below the neck"):
            six.neckline(folder, "base")

    def test_first_missing_step_ends_the_list(self):
        self.make("2-layers")
        self.assertEqual(six.gather(self.root)[-1], {"step": "3-base", "verdict": "retry", "need": "make", "reason": "3-base has not been made yet"})

    def test_each_fault_is_named(self):
        self.make("4-model")
        glb(self.root / "4-model/model.glb", hole=True)
        self.fault("4-model", "retry", "not the ones that were recorded")
        six.stamp(self.root, "4-model", layout="human-1")
        self.fault("4-model", "retry", "not closed: 3 open edges")
        glb(self.root / "4-model/model.glb")
        picture(self.root / "4-model/render_000.png", alpha=True, wide=100)
        six.stamp(self.root, "4-model", layout="human-1")
        self.fault("4-model", "stop", "(after 3 tries)")

    def test_step_4_may_correct_the_camera_of_a_side(self):
        self.make("4-model")
        folder = self.root / "4-model"
        self.assertEqual(six.last_camera(self.root).name, "1-sheet")
        def go(view="180", top=None, **change):
            data = json.loads(json.dumps(CAMERA))
            data["views"][view].update(change)
            six.write(folder / "camera.json", {**data, **(top or {})})
            six.check_model(self.root, folder)
        go()
        self.assertEqual(six.last_camera(self.root).name, "4-model")
        go(middle_row=608 + 45)
        go(axis_column=416 - 45)
        go("0", middle_row=608 + 45)      # the front is corrected like any other view
        go(focal_pixels=3000 * 1.06)
        go("45", middle_row=608 + 25)
        for wrong, words in ((dict(view="0", middle_row=654), "moves the figure by 46.0"), (dict(turn=181), "changes turn"), (dict(top={"height_m": 1.1}), "only in its views"),
                             (dict(middle_row=654), "moves the figure by 46.0"), (dict(axis_column=370), "moves the figure by 46.0"),
                             (dict(focal_pixels=3000 * 1.07), "lens by 7.0%"), (dict(middle_row=float("nan")), "left_out"),
                             (dict(view="45", middle_row=634), "at most 25 pixels")):
            with self.assertRaisesRegex(six.Fault, words):
                go(**wrong)

    def test_a_view_that_fits_less_than_it_should_is_named_and_nothing_stops(self):
        self.make("4-model")
        folder = self.root / "4-model"
        with mock.patch.object(six, "outlines", return_value={"000": .92, "090": .95}):
            six.stamp(self.root, "4-model", **{k: v for k, v in six.read(folder / "step.json").items() if k in ("layout", "left_out")}, drawings_disagree=[{"views": ["090"], "place": "nape", "what": "said by the step"}])
            six.check_model(self.root, folder)
            own = six.read(folder / "step.json")
            self.assertEqual([r["views"] for r in own["drawings_disagree"]], [["090"]])
            self.assertEqual([(r["views"], r["difference"], r["limit"]) for r in own["model_misses"]], [(["000"], .92, six.AIM)])
            self.assertTrue(own["needs_review"])
        with mock.patch.object(six, "outlines", return_value={"000": .89}), self.assertRaisesRegex(six.Fault, "000 0.890"):
            six.check_model(self.root, folder)
        import six_page
        page = six_page.disagree(own)
        self.assertLess(page.index("contradict each other"), page.index("The model misses these drawings"))
        self.assertGreater(page.index("View 000, outline of the whole body"), page.index("The model misses these drawings"))
        self.assertIn("limit 0.94", page)
        self.assertEqual(six_page.disagree({}), "")

    def test_the_sheet_has_one_lens_and_the_bare_drawings_their_own(self):
        self.make("4-model")
        folder = self.root / "4-model"
        for a in six.ANGLES:      # the made-up model is one metre high, so is the drawn figure
            im = Image.new("RGBA", six.SIZE)
            ImageDraw.Draw(im).rectangle((300, 600, 500, 1100), fill="white")
            im.save(self.root / f"1-sheet/cut_{a}.png")
        def go(views=None, base=None, every=None):
            data = json.loads(json.dumps(CAMERA))
            data["base_views"] = {a: dict(data["views"][a]) for a in ("0", "90", "180", "270")}
            for v in data["views"].values():
                v.update({"focal_pixels": 3050, "middle_row": 610, **(every or {})})
            for group, changes in (("views", views), ("base_views", base)):
                for a, change in (changes or {}).items():
                    data[group][a].update(change)
            six.write(folder / "camera.json", data)
            six.check_model(self.root, folder)
        go()
        go(base={"180": dict(middle_row=640)}, views={"90": dict(axis_column=406), "270": dict(axis_column=406)}, every=dict(tilt_down_degrees=.1, middle_row=612))
        for wrong, words in ((dict(base={"0": dict(middle_row=654)}), "moves the figure by 46.0"), (dict(base={"180": dict(middle_row=654)}), "moves the figure by 46.0"),
                             (dict(views={"45": dict(focal_pixels=3000)}), "share one lens"), (dict(views={"90": dict(turn=91)}), "changes turn"),
                             (dict(views={"180": dict(middle_row=617)}), "7.0 pixels apart"), (dict(views={"90": dict(axis_column=406)}), "both by the same amount"),
                             (dict(views={"0": dict(axis_column=417)}), "only move at 90 and 270"), (dict(views={"0": dict(axis_column=float("nan"))}), "only move at 90 and 270"),
                             (dict(every=dict(middle_row=590)), "crown stands 10.0 pixels above"), (dict(every=dict(middle_row=float("nan"))), "apart")):
            with self.assertRaisesRegex(six.Fault, words):
                go(**wrong)
        def top(row, *angles):
            for a in angles:
                im = Image.new("RGBA", six.SIZE)
                ImageDraw.Draw(im).rectangle((300, 600, 500, 1100), fill="white")
                ImageDraw.Draw(im).rectangle((380, row, 420, 600), fill="white")
                im.save(self.root / f"1-sheet/cut_{a}.png")
        go()
        self.assertEqual(six_page.high(self.root), [])
        self.assertEqual(six_page.refused(self.root, self.root / "2-layers/coat/_rejected"), "")
        (self.root / "2-layers/coat/_rejected").mkdir(parents=True)
        Image.new("RGBA", (40, 60)).save(self.root / "2-layers/coat/_rejected/object_000.png")
        self.assertIn("refused for this reason", six_page.refused(self.root, self.root / "2-layers/coat/_rejected"))
        top(400, *six.ANGLES)      # a tall hat, seen from everywhere
        go()
        self.assertIn("crown lies 210 pixels below the top", six_page.high(self.root)[0])
        self.assertIn(six_page.high(self.root)[0], six_page.corrected(self.root))
        top(420, "180")
        go()
        top(421, "180")
        with self.assertRaisesRegex(six.Fault, "189.0 pixels below the top of the drawn figure at 180 and 210.0 at 000"):
            go()

    def test_a_new_camera_alone_keeps_the_rig_and_makes_the_fitting_old(self):
        self.make("6-objects")
        new = json.loads(json.dumps(CAMERA))
        new["views"]["180"]["middle_row"] += 5
        (self.root / "4-model/_new").mkdir()
        six.write(self.root / "4-model/_new/camera.json", new)
        self.assertRegex(six.take(self.root, "4-model", "first camera"), "so 5-rig stays valid. 6-objects is older")
        six.review(self.root, "4-model", "pass", "test", "good")
        self.assertEqual([six.check(self.root, s)["verdict"] for s in ("4-model", "5-rig")], ["pass", "pass"])
        self.fault("6-objects", "retry", "4-model/camera.json changed after 6-objects was made")

    def test_an_object_drawn_again_makes_the_fitting_old(self):
        self.make("6-objects")
        picture(self.root / "2-layers/_new/coat/object_000.png", alpha=True, wide=150)
        six.take(self.root, "2-layers", "the coat drawn by itself")
        six.review(self.root, "2-layers", "pass", "test", "good")
        self.fault("6-objects", "retry", "2-layers/coat/object_000.png changed after 6-objects was made")

    def test_the_render_is_compared_through_the_camera_of_the_poses(self):
        self.make("4-model")
        data = {**json.loads(json.dumps(CAMERA)), "base_views": json.loads(json.dumps(CAMERA["views"]))}
        data["views"]["90"].update(axis_column=436, middle_row=618)
        six.write(self.root / "4-model/camera.json", data)
        self.assertEqual([im.getbbox() for im in six.model_renders(self.root, "000")], [(300, 100, 501, 1101)] * 2)
        self.assertEqual([im.getbbox() for im in six.model_renders(self.root, "090")], [(300, 100, 501, 1101), (320, 110, 521, 1111)])

    def test_a_view_that_fits_no_camera_is_left_out(self):
        self.make("4-model")
        folder = self.root / "4-model"
        def go(*out):
            six.stamp(self.root, "4-model", layout="human-1", left_out=list(out))
            six.check_model(self.root, folder)
        picture(folder / "render_180.png", alpha=True, wide=100)
        with self.assertRaisesRegex(six.Fault, "misses the base drawings at 180"):      # nobody said so
            go()
        go("180")
        go("180", "090")
        for out, words in ((("000",), "without the front"), (("090", "270"), "without any side"), (("18",), "must list views")):
            with self.assertRaisesRegex(six.Fault, words):
                go(*out)
        data = json.loads(json.dumps(CAMERA))
        data["views"]["180"]["middle_row"] += 5
        six.write(folder / "camera.json", data)
        with self.assertRaisesRegex(six.Fault, "keep its camera"):
            go("180")

    def test_earlier_step_changed(self):
        self.make("3-base")
        picture(self.root / "2-layers/coat/without_000.png", wide=90)
        self.fault("3-base", "retry", "2-layers changed after 3-base was made")

    def repaired(self, wide):
        """The front of the base drawn again, laid into _new with its cut-out."""
        for name, alpha in (("base_000.png", False), ("cut_000.png", True)):
            picture(self.root / "3-base/_new" / name, alpha=alpha, wide=wide)
            with Image.open(self.root / "3-base/_new" / name) as im:
                im = im.copy()
            ImageDraw.Draw(im).rectangle((350, 300, 360, 310), fill="red")
            im.save(self.root / "3-base/_new" / name)

    def test_a_repair_of_colours_leaves_later_steps_valid(self):
        self.make("5-rig")
        old = six.files(self.root / "3-base")
        self.repaired(202)
        said = six.take(self.root, "3-base", "the cheek had an edge")
        self.assertIn("The outline moved 2.0 pixels at most, so 4-model, 5-rig stay valid", said)
        self.assertEqual(six.files(self.root / "3-base/_old-1") | {}, old)
        self.assertTrue((self.root / "3-base/_old-1/review.json").exists())
        self.assertFalse((self.root / "3-base/_new").exists())
        self.assertIn("look at the pictures again", six.check(self.root, "3-base")["reason"])
        six.review(self.root, "3-base", "pass", "test", "good")
        self.assertEqual([r["verdict"] for r in six.gather(self.root)][:5], ["pass"] * 5)
        held = six.read(self.root / "4-model/step.json")["input_changed"][0]
        self.assertEqual((held["step"], held["why"], held["outline_moved_px"]), ("3-base", "the cheek had an edge", 2.0))
        self.assertEqual(six.read(self.root / "3-base/step.json")["trunk"], "own")
        self.assertIn("the cheek had an edge", six.read(self.root / "3-base/step.json")["repairs"])

    def test_a_repair_that_moves_the_outline_makes_later_steps_old(self):
        self.make("5-rig")
        self.repaired(203)
        self.assertIn("The outline moved 3.0 pixels, so 4-model, 5-rig are older", six.take(self.root, "3-base", "the arm was cut"))
        self.assertIn("3-base changed after 4-model was made", six.check(self.root, "4-model")["reason"])

    def test_a_thing_without_a_drawing_holds_nobody_up_and_can_come_later(self):
        self.make("5-rig")
        d, told = self.root / "2-layers", six.read(self.root / "2-layers/step.json")
        for a in six.ANGLES:
            (d / f"coat/object_{a}.png").unlink()
        self.assertIn("object_000.png is missing", self.check_layers_with(told, None))
        self.assertEqual(self.check_layers_with(told, "it could not be drawn alone: too thin"), "good")
        self.assertIn("no drawing of it alone, it could not be drawn alone: too thin", six.absent(self.root)["coat"])
        self.assertIn("undrawn must say why", self.check_layers_with(told, " "))
        self.check_layers_with(told, "too thin")
        before = six.read(self.root / "2-layers/step.json")
        six.write(self.root / "3-base/step.json", {**six.read(self.root / "3-base/step.json"), "from": six.files(d)})
        for a in six.ANGLES:
            picture(d / f"_new/coat/object_{a}.png", alpha=True)
        self.assertIn("so 3-base, 4-model, 5-rig stay valid", six.take(self.root, "2-layers", "the coat drawn by itself"))
        self.assertIn("undrawn", before["layers"][0])
        self.assertNotIn("undrawn", six.read(d / "step.json")["layers"][0])
        six.review(self.root, "2-layers", "pass", "test", "good")
        self.assertEqual([r["verdict"] for r in six.gather(self.root)][:5], ["pass"] * 5)

    def test_a_refused_stage_holds_the_step_until_it_is_taken_off_again(self):
        self.make("3-base")
        d = self.root / "2-layers"
        rows = [{**r, "refused": ["000: something hangs beside the body that 180 does not show"]} if r["id"] == "coat" else r for r in six.read(d / "step.json")["layers"]]
        six.stamp(self.root, "2-layers", tries=1, layers=rows)
        six.review(self.root, "2-layers", "pass", "test", "good")
        got = six.check(self.root, "2-layers")
        self.assertEqual(got["verdict"], "retry")
        self.assertIn("without coat, 000: something hangs beside the body that 180 does not show", got["reason"])
        for a, name in (("000", "object"), ("000", "without")):      # a new drawing of the coat alone changes nothing, a new stage does
            picture(d / f"_new/coat/{name}_{a}.png", alpha=name == "object", wide=205)
            six.take(self.root, "2-layers", f"{name} drawn again")
            self.assertEqual("refused" in six.read(d / "step.json")["layers"][0], name == "object")

    def check_layers_with(self, told, why):
        rows = [{**r, **({"undrawn": why} if why is not None and r["id"] == "coat" else {})} for r in told["layers"]]
        six.stamp(self.root, "2-layers", tries=1, layers=rows)
        six.review(self.root, "2-layers", "pass", "test", "good")
        return six.check(self.root, "2-layers")["reason"]

    def test_a_new_model_brings_its_own_fields_and_side_drawings(self):
        self.make("4-model")
        d = self.root / "4-model"
        six.write(d / "step.json", {**six.read(d / "step.json"), "left_out": ["180"], "repairs": ["first"]})
        for a in ("090", "270"):
            for name in ("side", "render"):
                picture(d / f"_new/{name}_{a}.png", alpha=True, wide=150)
        six.write(d / "_new/step.json", {"layout": "human-1", "left_out": [], "repairs": []})
        six.take(self.root, "4-model", "a deeper chest")
        own = six.read(d / "step.json")
        self.assertEqual((own["left_out"], own["repairs"]), ([], ["first", "a deeper chest"]))
        six.check_model(self.root, d)      # against its own side drawings, not those of 3-base
        for a in ("090", "270"):
            (d / f"side_{a}.png").unlink()
        with self.assertRaisesRegex(six.Fault, "090 0"):
            six.check_model(self.root, d)

    def test_a_new_drawing_brings_its_large_one(self):
        self.make("3-base")
        d = self.root / "2-layers"
        for name, extra in (("coat", "_large"), ("coat", "_straight"), ("hair", "_large")):
            picture(d / name / extra / "000.png", alpha=True)
        old = six.digest(d / "coat/_large/000.png")
        picture(d / "_new/coat/object_000.png", alpha=True, wide=150)
        picture(d / "_new/coat/_large/000.png", alpha=True, wide=160)
        six.take(self.root, "2-layers", "the side was wrong")
        self.assertNotEqual(six.digest(d / "coat/_large/000.png"), old)
        self.assertEqual(six.digest(d / "_old-1/coat/_large/000.png"), old)
        self.assertFalse((d / "coat/_straight").exists())
        self.assertTrue((d / "_old-1/coat/_straight/000.png").exists())
        self.assertTrue((d / "hair/_large/000.png").exists())

    def test_a_repair_nobody_can_measure_makes_later_steps_old(self):
        self.make("4-model")
        (self.root / "3-base/_new").mkdir()
        six.write(self.root / "3-base/_new/camera.json", {**CAMERA, "distance_m": 6})
        self.assertIn("camera.json cannot be compared by outline, so 4-model is older", six.take(self.root, "3-base", "wrong distance"))

    def test_a_repair_does_not_hide_an_older_fault(self):
        self.make("4-model")
        picture(self.root / "2-layers/coat/object_000.png", alpha=True, wide=150)
        self.repaired(200)
        six.take(self.root, "3-base", "a spot")
        self.assertIn("2-layers changed after 3-base was made", six.check(self.root, "3-base")["reason"])
        picture(self.root / "3-base/cut_090.png", alpha=True, wide=90)
        self.repaired(200)
        with self.assertRaisesRegex(six.Fault, "changed: 3-base/cut_090.png.*_new"):
            six.take(self.root, "3-base", "a spot")
        self.assertTrue((self.root / "3-base/_new").exists())

    def test_review_counts_only_for_the_files_it_saw(self):
        self.make("1-sheet")
        six.review(self.root, "1-sheet", "stop", "test", "looks like a known figure")
        self.fault("1-sheet", "stop", "known figure")
        picture(self.root / "1-sheet/view_090.png", wide=90)
        six.stamp(self.root, "1-sheet")
        self.fault("1-sheet", "retry", "look at the pictures again")

    def test_camera_turns_round_the_figure(self):
        for angle, point in (("000", (.5, 1, 0)), ("090", (0, 1, -.5)), ("180", (-.5, 1, 0)), ("270", (0, 1, .5))):
            column, row = six.project(CAMERA, angle, point)
            self.assertAlmostEqual(column, 716)
            self.assertAlmostEqual(row, 608)

    def test_the_crown_lies_at_one_height_in_all_views(self):
        self.make("1-sheet")
        tilted = json.loads(json.dumps(CAMERA))
        tilted["views"]["180"]["middle_row"] += 27      # the real fault: 27 rows, 4.5 cm
        six.write(self.root / "1-sheet/camera.json", tilted)
        six.stamp(self.root, "1-sheet", tries=1)
        self.fault("1-sheet", "retry", "crown at different heights: 000 1.847 m, 090 1.847 m, 180 1.892 m")

    def test_height_undoes_the_camera_also_when_it_looks_down(self):
        for tilt in (0, 2.3, -4):
            camera = json.loads(json.dumps(CAMERA))
            camera["views"]["90"]["tilt_down_degrees"] = tilt
            self.assertAlmostEqual(six.height(camera, "090", six.project(camera, "090", (0, 1.84, 0))[1]), 1.84)

    def test_a_figure_on_its_head_is_refused(self):
        """A small model passed such a picture three times out of three."""
        self.make("4-model")
        for a in six.ANGLES:      # wide shoulders, narrow feet
            im = Image.new("RGBA", six.SIZE)
            ImageDraw.Draw(im).polygon([(200, 100), (600, 100), (430, 1100), (370, 1100)], fill="white")
            im.save(self.root / f"4-model/render_{a}.png")
        body = Image.new("RGB", six.SIZE)
        body.paste(im, mask=im)
        low = Image.new("RGB", six.SIZE)
        ImageDraw.Draw(low).rectangle((250, 700, 550, 1100), fill="white")
        folder = self.root / "5-rig"
        folder.mkdir()
        for a in ("000", "090"):
            for p in six.POSES:
                (low if p == "squat" else body).save(folder / f"pose_{p}_{a}.png")
        six.poses(self.root, folder)
        for p, a, good in (("arms_up", "000", body), ("squat", "090", low)):
            good.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(folder / f"pose_{p}_{a}.png")
            with self.assertRaisesRegex(six.Fault, f"pose_{p}_{a}.png stands on its head"):
                six.poses(self.root, folder)
            good.save(folder / f"pose_{p}_{a}.png")
        picture(folder / "pose_blink_000.png", wide=100)
        with self.assertRaisesRegex(six.Fault, "does not show the body"):
            six.poses(self.root, folder)

    def test_costs_are_summed_and_a_run_counts_once(self):
        self.make("1-sheet")
        run = self.root / "run.json"
        graph = dict(batch_size=2, seconds=10.5, peak_vram_mib=9000, device="cuda:0 Some Card : cudaMallocAsync")
        run.write_text(json.dumps({"id": "r1", "state": "failed", "steps": [{"graphs": [graph, {"batch_size": 1}]}]}))
        for _ in (0, 1):
            self.assertEqual(six.main([str(self.root), "1-sheet", "--run", str(run)]), 0)
        self.assertEqual(six.main([str(self.root), "1-sheet", "--measure", "3", "--", sys.executable, "-c", "sum(range(10**7))"]), 0)
        six.gather(self.root)
        cost = six.read(self.root / "character.json")["steps"]["1-sheet"]["cost"]
        self.assertEqual([cost[k] for k in ("made", "card_seconds", "card_peak_mib", "cards")], [5, 10.5, 9000, ["Some Card"]])
        self.assertGreater(cost["processor_seconds"], 0)
        self.assertGreater(cost["memory_peak_mib"], 1)

    def test_a_shape_painted_and_opened_later_is_one_shape(self):
        self.make("1-sheet")
        run, out = self.root / "run.json", lambda kind: {"primary": {"type": kind}}
        run.write_text(json.dumps({"id": "r2", "state": "ok", "steps": [
            {"id": "cut", "inputs": {"front.png": {}}, "seconds": 1, "outputs": out("image")},
            {"id": "shape", "inputs": {"@cut/front.png": {}}, "graphs": [{"seconds": 9}], "outputs": out("glb")},
            {"id": "paint", "inputs": {"@shape": {}, "@cut/front.png": {}}, "seconds": 2, "outputs": out("glb")},
            {"id": "open", "inputs": {"@paint": {}}, "seconds": 3, "outputs": out("glb")}]}))
        self.assertEqual(six.main([str(self.root), "1-sheet", "--run", str(run)]), 0)
        six.gather(self.root)
        self.assertEqual(six.read(self.root / "character.json")["steps"]["1-sheet"]["cost"]["made"], 1)

    def test_age_and_layers_are_strict(self):
        self.make("2-layers")
        six.stamp(self.root, "2-layers", layers=[dict(LAYERS[0], under=["base"]), dict(LAYERS[1], under=["coat"])])
        self.fault("2-layers", "retry", "taken off later")
        c = six.read(self.root / "character.json")
        six.write(self.root / "character.json", {**c, "age": 17})
        self.fault("1-sheet", "stop", "from 18 up")

    def test_limb_pieces_and_close_ones_have_their_own_files(self):
        self.make("2-layers")
        forms = lambda a, b: [dict(LAYERS[0], form=a), dict(LAYERS[1], form=b)]
        six.stamp(self.root, "2-layers", tries=1, layers=forms("limb", "object"))
        self.fault("2-layers", "retry", "coat/_straight lacks 000.png")
        six.stamp(self.root, "2-layers", tries=1, layers=forms("tube", "object"))
        self.fault("2-layers", "retry", "form must be one of object, limb, close, band, hair, beard")
        for a in six.ANGLES:
            (self.root / f"2-layers/hair/object_{a}.png").unlink()
        self.stamp(forms("object", "object"), "hair/object_000.png is missing")
        self.stamp(forms("object", "close"), "hair/outline_000.png is missing")
        for a in ("000", "090", "270"):
            picture(self.root / f"2-layers/hair/outline_{a}.png", alpha=True)
        self.stamp(forms("object", "close"), "sample.png, the colour sample, is missing")
        picture(self.root / "2-layers/hair/sample.png")
        self.stamp(forms("object", "close"))
        self.stamp(forms("beard", "close"), "layer coat: the form beard belongs to kind hair")
        for a in ("000", "090", "270"):      # its hidden back is not asked for
            picture(self.root / f"2-layers/hair/object_{a}.png", alpha=True)
        self.stamp(forms("object", "beard"), "hair/_large/000.png is missing")
        for a in ("000", "090", "270"):
            picture(self.root / f"2-layers/hair/_large/{a}.png", alpha=True)
        self.stamp(forms("object", "beard"))
        self.stamp(forms("close", "close"), "coat/outline_back.png is missing")      # not hair: back and palm

    def stamp(self, rows, fault=None):
        six.stamp(self.root, "2-layers", tries=1, layers=rows)
        if fault:
            self.fault("2-layers", "retry", fault)
        else:
            six.review(self.root, "2-layers", "pass", "test", "good")
            self.assertEqual(six.check(self.root, "2-layers")["verdict"], "pass")

    def test_a_band_is_a_flat_strip_with_its_line(self):
        self.make("2-layers")
        rows, own = [dict(LAYERS[0], form="band"), LAYERS[1]], self.root / "2-layers/coat"
        self.stamp(rows, "coat/strip.png is missing")
        picture(own / "strip.png", alpha=True)      # upright
        self.stamp(rows, "flat and level")
        im = Image.new("RGBA", (900, 100))
        ImageDraw.Draw(im).rectangle((10, 20, 880, 70), fill="brown")
        im.save(own / "strip.png")
        line = {"strip_width_mm": 40, "views": {"000": [[300, 500], [500, 500]], "090": [[380, 500], [430, 505]], "180": [], "270": []}}
        six.write(own / "line.json", line)
        self.stamp(rows, "coat/fitting_000.png is missing")
        for a, wide in (("000", 80), ("090", 10)):
            im = Image.new("RGBA", (100, 100))
            ImageDraw.Draw(im).rectangle((5, 30, 4 + wide, 69), fill="grey")
            im.save(own / f"fitting_{a}.png")
        self.stamp(rows, "fitting needs width_mm")
        metal = {"at": [[400, 500]], "width_mm": 60, "height_mm": 30, "depth_mm": 7.5}
        six.write(own / "line.json", {**line, "fitting": {**metal, "depth_mm": 30}})
        self.stamp(rows, "depth_mm to height_mm is 1.00, but the drawing shows 0.25")
        six.write(own / "line.json", {**line, "fitting": metal})
        self.stamp(rows)
        six.write(own / "line.json", {**line, "fitting": False})
        self.stamp(rows)
        six.write(own / "line.json", {**line, "fitting": False, "views": {**line["views"], "090": [[380, 5000], [430, 505]]}})
        self.stamp(rows, "views.090 must list points")
        six.write(own / "line.json", {**line, "fitting": False, "strip_width_mm": 0})
        self.stamp(rows, "strip_width_mm")

    def test_a_side_nobody_can_see_needs_a_reason_not_a_picture(self):
        import contextlib, io
        self.make("2-layers")
        own, line = self.root / "2-layers/coat", {"hidden": {"180": "the cape covers it"}}
        (own / "object_180.png").unlink()
        self.stamp(LAYERS, "coat/object_180.png is missing")
        six.write(own / "line.json", line)
        self.stamp(LAYERS)
        self.assertEqual(six.unseen(self.root), {"coat": {"180": "the cape covers it"}})
        with contextlib.redirect_stdout(io.StringIO()) as said:
            six.main([str(self.root), "2-layers"])
        self.assertIn("coat: no picture of 180, hidden on the figure: the cape covers it", said.getvalue())
        (own / "object_270.png").unlink()
        self.stamp(LAYERS, "coat/object_270.png is missing")      # one reason does not excuse another gap
        for wrong, words in (({"180": " "}, "must give the reason"), (["180"], "must give the reason"), ({"18": "x"}, "must give the reason"),
                             ({a: "x" for a in six.ANGLES}, "at least one must be drawn")):
            six.write(own / "line.json", {"hidden": wrong})
            self.stamp(LAYERS, words)
        six.write(own / "line.json", {**line, "views": {"180": [[300, 500], [400, 500]]}})
        self.stamp(LAYERS, "views shows the piece there")

    def test_hair_is_a_cap_with_locks(self):
        self.make("2-layers")
        rows, own = [LAYERS[0], dict(LAYERS[1], form="hair")], self.root / "2-layers/hair"
        self.stamp(rows, "hair/outline_000.png is missing")
        for a in six.ANGLES:
            picture(own / f"outline_{a}.png", alpha=True)
        self.stamp(rows, "hair/cap.png is missing")
        picture(own / "cap.png", alpha=True)
        picture(own / "lock.png", alpha=True)
        back, side = [[400, 60, 9], [402, 190, 7], None], [[450, 60, 9], None, [470, 260, 3]]
        good = {"combing": "tie", "locks": {"tail": {"views": {"180": back, "090": side}}}}
        tail = lambda **views: {**good, "locks": {"tail": {"views": {k[1:]: v for k, v in views.items()}}}}
        for line, fault in (({**good, "combing": "up"}, "combing must be tie"), ({**good, "combing": "part"}, "part needs the line"),
                            (tail(_180=back, _000=back), "one from a side"), (tail(_180=back, _090=side[:2]), "at least two points"),
                            (tail(_180=back, _090=[*side, [470, 300, 2]]), "same numbered points"), (tail(_180=back, _090=[*side[:1], [460, 99, 5], None]), "same numbered points"),
                            (tail(_180=[[400, 1900, 9], *back[1:]], _090=side), "at least two points"), (good, None),
                            ({"combing": "part", "part": {"000": [[410, 44], [412, 60]]}, "locks": {}}, None)):
            six.write(own / "line.json", line)
            self.stamp(rows, fault)

    def test_a_pouch_comes_off_with_its_belt(self):
        self.make("2-layers")
        for a in six.ANGLES:
            (self.root / f"2-layers/hair/without_{a}.png").unlink()
        self.stamp(LAYERS, "hair/without_000.png is missing")
        self.stamp([LAYERS[0], {**LAYERS[1], "with": "coat"}])
        self.stamp([LAYERS[0], {**LAYERS[1], "with": "belt"}], "with must name the layer")


if __name__ == "__main__":
    unittest.main()
