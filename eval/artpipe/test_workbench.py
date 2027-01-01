"""The closed area, the comparison with pictures, the picture gate and the trial tools, on small made-up models."""
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside"), str(ROOT / "tools/dev/buildtrial")]
import assemble as a
import quads as q
import score
import start
from workbench import agree, closed, finish, match, moves, photograph, place
from workbench.posed import Model
from workbench.sight import Sight, from_glb

ROOMS = bool(shutil.which("bwrap")) and subprocess.run(["bwrap", "--unshare-all", "--ro-bind", "/", "/", "true"], capture_output=True).returncode == 0


def ready(engine):
    try:
        return ROOMS and engine().is_file()
    except ValueError:
        return False


QUADS = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def block(x, y, z, w, d, h):
    """A box by its low corner and size, in mm with Z up."""
    return [(x + i * w, y + j * d, z + k * h) for k in (0, 1) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))], QUADS


def joined(*shapes):
    points, faces = [], []
    for p, f in shapes:
        faces += [tuple(i + len(points) for i in q) for q in f]
        points += p
    return points, faces


BODY = joined(block(-40, -20, 0, 80, 40, 60), block(10, -20, 60, 30, 40, 40))       # an L from the front
KNOBS = {f"knob_{i}": block(x, -23, z, 10, 3, 10) for i, (x, z) in enumerate(((-34, 8), (-34, 40), (-8, 8), (-8, 40), (22, 8), (22, 40)))}


class Workbench(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def test_pinned_cad_package_has_a_bundled_texture_provenance_record(self):
        version = "threejs-materials==1.2.5"
        lock = (ROOT / "workflows/artpipe/setup/cad.txt").read_text()
        self.assertIn(version, lock)
        guide = ROOT / "docs/artpipe/WORKBENCH-BUILD.md"
        index = guide.with_name("WORKBENCH.md")
        builder = ROOT / "docs/dev/3D-BUILDERS.md"
        self.assertIn(f"](../dev/{builder.name})", index.read_text())
        self.assertIn(f"](../artpipe/{guide.name})", builder.read_text())
        page = guide.with_name("CAD-TEXTURES.md")
        self.assertIn(f"]({page.name})", guide.read_text())
        self.assertIn(f"docs/artpipe/{page.name}", lock)
        sources = page.read_text()
        for marker in (version, "Apache-2.0", "Metal009", "Metal032", "wood.ash()", "unresolved"):
            self.assertIn(marker, sources)

    def test_guide_finish_help_command_runs_from_the_project_root(self):
        guide = (ROOT / "docs/dev/3D-BUILDERS.md").read_text()
        command = re.search(r"`(python [^`]*finish\.py --help)`", guide)
        self.assertIsNotNone(command)
        _, *arguments = shlex.split(command[1])
        result = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--mesh-only", result.stdout)

    def model(self, name, parts, poses=()):
        a.write(self.dir / name, {n: a.part(p, "#202020" if n.startswith("knob") else "#c0c0c0") for n, p in parts.items()}, poses)
        return self.dir / name

    def test_plate_cap_keeps_a_concave_notch_open(self):
        outline = [(0, 0), (8, 0), (8, 8), (5, 8), (5, 2), (3, 2), (3, 8), (0, 8)]
        for border in (outline, outline[::-1]):
            plate = q.plate(border, 0, 1)
            self.assertEqual(q.faults(plate), {})
            faces = plate["points"][q.triangles(plate)]
            for z in (0, 1):
                cap = faces[(faces[:, :, 2] == z).all(1)]
                normals = np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0])
                self.assertAlmostEqual(np.abs(normals[:, 2]).sum() / 2, 52)
                self.assertTrue((normals[:, 2] * (2 * z - 1) > 0).all())

    def test_plate_export_keeps_tiny_representable_edges(self):
        plate = q.plate([(0, 0), (.00003, 0), (10, 0), (10, 10), (0, 10)], 0, 1)
        self.assertEqual(q.faults(plate), {})
        output = self.dir / "plate.glb"
        result = q.write(output, {"plate": plate})
        points, faces = Model(output).parts["plate"]
        welded, same = np.unique(points, axis=0, return_inverse=True)
        fused = same[faces]
        self.assertTrue((np.diff(np.sort(fused, axis=1), axis=1) > 0).all())
        self.assertEqual(q.faults(q.taken(welded, fused)), {})
        self.assertEqual(result["triangles"], len(faces))
        self.assertEqual(len(faces), len(q.triangles(plate)))

    def photos(self, path, folder="views", size=400, without={}):
        """Flat coloured pictures of a model, drawn with the comparison's own camera. `without` {view: part} leaves one out."""
        parts, folder = Model(path).parts, self.dir / folder
        folder.mkdir()
        views = photograph.plan(np.concatenate([v for v, _ in parts.values()]), photograph.ROUND, size)
        for name, cam in match.cameras(views).items():
            use = {n: p for n, p in parts.items() if without.get(name) != n}
            points, sizes = np.concatenate([v for v, _ in use.values()]), np.cumsum([0, *(len(v) for v, _ in use.values())])
            mask, face = match.render(points, np.concatenate([f + s for (_, f), s in zip(use.values(), sizes)]), cam)
            tone = np.array([40 if n.startswith("knob") else 190 for n, (_, f) in use.items() for _ in f])
            grey = np.where(mask, tone[face], 0).astype("u1")
            Image.fromarray(np.dstack((grey, grey, grey, 255 * mask.astype("u1")))).save(folder / f"{name}.png")
        (folder / "views.json").write_text(json.dumps(views))
        return views, folder

    def test_capture_registration_undoes_independent_pixel_rounding(self):
        directions = [(name, yaw, 0) for name, yaw in
                      (("front", 0), ("left", 90), ("back", 180), ("right", 270))]
        directions.append(("raised", 45, 40))
        points = np.array([[-.02, -.04, .07], [.08, .05, .13], [.08, -.04, .07]])
        captures = photograph.plan(points, directions, 1024)["views"]
        original, extra = captures[:-1], captures[-1:]
        ratio, shift = 1.25, np.array([.03, .02, -.01])
        existing = []
        for view, noise in zip(original, (.75, -.75, .75, -.75)):
            camera = Sight.read(view)
            scale = view["scale"] / ratio
            exact = ratio * np.asarray(view["centre"]) + np.array([
                from_glb(shift) @ camera.right, from_glb(shift) @ camera.up,
            ]) / 1000
            existing.append({**view, "scale": scale, "centre": (exact + noise / scale).tolist(),
                             "section_rows_px": [512]})

        published, residual = photograph.register_captures(original, existing, extra)

        self.assertAlmostEqual(residual, .75)
        for capture, result in zip(captures, published, strict=True):
            expected, _ = Sight.read(capture).project(from_glb(points))
            actual, _ = Sight.read(result).project(from_glb(ratio * points + shift))
            np.testing.assert_allclose(actual, expected, atol=1e-9)
            self.assertEqual(result["scale"], capture["scale"] / ratio)
        self.assertEqual(published[0]["section_rows_px"], [512])
        self.assertEqual(photograph.register_captures(original, [], extra), (captures, 0.))

    def test_outline_parts_and_fusion(self):
        good = self.model("good.glb", {"body": BODY, **KNOBS})
        views, folder = self.photos(good)
        want = {"parts": ["body", *KNOBS]}
        same = match.compare(good, views, folder, want, truth=Model(good))
        self.assertLess(same["outline"]["worst_pct"], .4)
        self.assertEqual(same["parts"]["missing"], [])
        long = match.compare(self.model("long.glb", {"body": joined(block(-40, -20, 0, 80, 40, 60), block(10, -20, 60, 30, 40, 45)), **KNOBS}), views, folder, want, truth=Model(good))
        self.assertGreater(long["outline"]["worst_pct"], 4)
        self.assertAlmostEqual(long["truth"]["parts"]["body"]["size_off_pct"], 5, delta=.3)
        rest = {n: p for n, p in KNOBS.items() if n != "knob_0"}
        fused = match.compare(self.model("fused.glb", {"body": joined(BODY, KNOBS["knob_0"]), **rest}), views, folder, want, truth=Model(good))
        self.assertEqual(fused["parts"]["missing"], ["knob_0"])
        self.assertEqual(fused["truth"]["parts"]["knob_0"], {"there": False, "merged_into": "body"})
        self.assertLess(fused["outline"]["worst_pct"], .4)

    def test_the_numbers_of_alike_parts_are_free(self):
        views, _ = self.photos(self.model("good.glb", {"body": BODY, **KNOBS}))
        true = Model(self.dir / "good.glb")
        turned = dict(zip(KNOBS, reversed(KNOBS.values())))
        rows = match.against(Model(self.model("turned.glb", {"body": BODY, **turned})), true, views["height"])["parts"]
        self.assertTrue(all(r["there"] and r["size_off_pct"] == 0 for r in rows.values()), rows)
        astray = match.against(Model(self.model("astray.glb", {"body": BODY, **turned, "knob_0": block(-34, 10, 70, 10, 3, 10)})), true, views["height"])["parts"]
        self.assertEqual(sum(not r["there"] for r in astray.values()), 1)

    def test_a_model_in_another_unit_is_told_so(self):
        views, folder = self.photos(self.model("good.glb", {"body": BODY}))
        small = self.model("small.glb", {"body": ([tuple(v / 1000 for v in p) for p in BODY[0]], BODY[1])})
        self.assertIn("metres", match.compare(small, views, folder)["outline"]["hint"])

    def test_movement_faults(self):
        parts = {"base": block(-50, -10, 0, 100, 20, 10), "arm": block(-5, -10, 10.2, 10, 20, 60)}
        swing = lambda angle, at=(0, 0, 10): [{"arm": a.turn((0, -1, 0), at, angle * i / 60)} for i in range(61)]
        joint = {"a": "base", "b": "arm", "at": [0, .01, 0], "axis": [0, 0, 1], "type": "pin"}
        views, folder = self.photos(self.model("still.glb", parts))
        look = lambda poses, **more: match.compare(self.model("moving.glb", parts, poses), views, folder, {"parts": list(parts), **more})["movement"]
        lift = look([{"arm": a.move(0, 0, .5 * i)} for i in range(61)], joints=[joint])
        self.assertEqual([r["part"] for r in lift["loose"]], ["arm"])
        self.assertEqual(lift["open_joints"][0]["joint"], ["base", "arm"])
        self.assertEqual(look(swing(60))["clashes"][0]["parts"], ["base", "arm"])
        spin = look([{"arm": a.turn((0, 0, 1), (0, 0, 0), 6 * i)} for i in range(61)], ranges=[{"part": "arm", "to": "base", "axis": [0, 1, 0], "turn": 360}])
        self.assertGreaterEqual(spin["poses"], 61)
        self.assertEqual((spin["clashes"], spin["loose"], spin["wrong_movement"]), ([], [], []))
        short = look([{"arm": a.turn((0, 0, 1), (0, 0, 0), i)} for i in range(61)], ranges=[{"part": "arm", "to": "base", "axis": [0, 1, 0], "turn": 360}])
        self.assertEqual(short["wrong_movement"][0]["part"], "arm")

    def test_delivery_movement_gate_cannot_pass_an_open_surface(self):
        points, quads = block(-10, -10, 0, 20, 20, 25)
        source = self.model("solid.glb", {"body": (points, quads)})
        _, images = self.photos(source, size=96)
        given, expected, result = (self.dir / name for name in ("given", "expected", "result"))
        shutil.copytree(images, given / "views")
        shutil.copytree(images, expected / "hidden")
        (expected / "build").mkdir()
        shutil.copyfile(source, expected / "build/truth.glb")
        (expected / "expected.json").write_text(json.dumps({"parts": ["body"]}))
        result.mkdir()
        for faces, status in ((quads, "pass"), ([quads[0][:3], *quads[1:]], "not checked")):
            with self.subTest(status=status), mock.patch.object(match.moves, "GRID", 24):
                path = self.model("moving.glb", {"body": (points, faces)})
                shutil.copyfile(path, result / "model.glb")
                outcome = score.judge(result, given, expected, poses=1)
                self.assertEqual(outcome["passed"]["movement"], status == "pass")
                self.assertEqual(outcome["movement"]["status"], status)

    def test_translation_range_uses_direction_independently_of_axis_length(self):
        parts = Model(self.model("travel.glb", {"slider": block(0, 0, 0, 20, 15, 25)})).parts
        start = np.eye(4)
        end = np.eye(4)
        end[0, 3] = .005
        poses = [{"slider": pose} for pose in (start, end)]
        with mock.patch.object(moves, "GRID", 24):
            for axis in ([1, 0, 0], [2, 0, 0]):
                with self.subTest(axis=axis):
                    plan = {"part": "slider", "axis": axis, "move": .01}
                    result = moves.check(parts, poses, .025, match.LIMITS["percent"], ranges=[plan])
                    self.assertEqual(result["wrong_movement"], [{"part": "slider", "moves": .005, "wanted": .01}])
                    enough = moves.check(parts, poses, .025, match.LIMITS["percent"], ranges=[{**plan, "move": .005}])
                    self.assertEqual(enough["wrong_movement"], [])
            with self.assertRaisesRegex(ValueError, "nonzero"):
                moves.check(parts, poses, .025, match.LIMITS["percent"],
                            ranges=[{"part": "slider", "axis": [0, 0, 0], "move": .01}])

    def test_pose_list_equals_animation(self):
        parts = {"base": block(0, 0, 0, 10, 10, 10), "arm": block(0, 0, 11, 10, 10, 30)}
        model = Model(self.model("m.glb", parts, [{"arm": a.turn((0, -1, 0), (5, 0, 11), 3 * i)} for i in range(48)]))
        table = [{"arm": [{"turn": 3 * i, "axis": [0, 0, 1], "at": [.005, .011, 0]}]} for i in range(48)]
        for one, other in zip(model.poses(48), model.poses(48, table)):
            np.testing.assert_allclose(one["arm"][0], other["arm"][0], atol=1e-5)

    def test_linkage_stays_closed(self):
        points = O, A, B, D = (0, 0), (0, 10), (50, 40), (60, 0)
        for angle in range(0, 360, 15):
            crank, rod, rocker = a.four_bar(*points, angle)
            spun = lambda p, at, t: np.array(at) + [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]] @ (np.array(p, float) - at)
            pin = spun(A, O, np.radians(crank))
            np.testing.assert_allclose(pin + spun(np.subtract(B, A), (0, 0), np.radians(rod)), spun(B, D, np.radians(rocker)), atol=1e-9)
        with self.assertRaisesRegex(ValueError, "cannot reach"):
            a.four_bar((0, 0), (0, 40), (50, 40), (60, 0), 90)

    def test_a_glb_comes_back_in_its_place(self):
        path = self.model("m.glb", {"body": BODY, "knob_0": KNOBS["knob_0"]})
        points, _ = a.load(path, "knob_0")
        np.testing.assert_allclose([points.min(0), points.max(0)], [(-34, -23, 8), (-24, -20, 18)], atol=1e-3)
        self.assertEqual(len(a.load(path)[1]), 36)

    def test_generated_part_finds_its_place(self):
        views, _ = self.photos(self.model("m.glb", {"body": BODY}))
        spec, true = {}, Model(self.dir / "m.glb").parts["body"]
        for name in ("000", "090"):
            Image.fromarray(255 * match.render(*true, match.cameras(views)[name])[0].astype("u1")).save(self.dir / f"{name}.png")
            spec[name] = f"{name}.png"
        self.model("part.glb", {"x": ([tuple(np.array(p) * 7 + 90) for p in BODY[0]], BODY[1])})
        out = place.place(views, {"body": {"mesh": "part.glb", "masks": spec}}, self.dir)
        row = out["place"][0]
        self.assertAlmostEqual(row["scale"], 1 / 7, delta=.001)
        np.testing.assert_allclose(row["at"], [0, 0, 0], atol=6e-4)
        with self.assertRaisesRegex(ValueError, "quarter turn"):
            place.place(views, {"body": {"mesh": "part.glb", "masks": {"000": "000.png"}}}, self.dir)

    def test_gate(self):
        path = self.model("m.glb", {"body": BODY, **KNOBS})
        views, folder = self.photos(path, size=640)
        self.assertEqual(agree.check(views, folder)["verdict"], "agree")
        keep = Image.open(folder / "045.png").copy()
        edit = lambda im: im.save(folder / "045.png")
        flipped = np.array(keep)[:, ::-1]
        edit(Image.fromarray(flipped.copy()))
        out = agree.check(views, folder)
        self.assertEqual((out["verdict"], out["suspect"]["view"]), ("contradiction", "045"))
        edit(Image.fromarray(np.roll(np.array(keep), round(.012 * views["height"] * views["views"][0]["scale"]), 1)))
        out = agree.check(views, folder)
        self.assertEqual((out["verdict"], [s["view"] for s in out["shifts"]]), ("small shift", ["045"]))
        _, lacking = self.photos(path, "lacking", 640, {"000": "knob_2"})
        out = agree.check(views, lacking)
        self.assertEqual((out["verdict"], {c["view"] for c in out["counts"]}), ("contradiction", {"000"}))

    def test_reference_checks_ignore_a_conflicting_preview(self):
        path = self.model("reference.glb", {"body": block(-20, -12, 0, 40, 24, 24)})
        views, folder = self.photos(path, size=128)
        views["views"] = [entry for entry in views["views"] if entry["name"] in ("000", "090", "top")]
        preview = {**views["views"][0], "name": "preview", "image": "preview.png", "reference": False}
        with Image.open(folder / views["views"][0]["image"]) as image:
            from PIL import ImageFilter
            image.filter(ImageFilter.MinFilter(17)).save(folder / preview["image"])
        model = Model(path)
        for checker, key, expected in ((agree.check, "verdict", "agree"),
                                       (lambda sheet, root: match.outlines(model, sheet, root), "worst_pct", 0.)):
            with (self.subTest(check=key), mock.patch.object(agree, "CELLS", 64),
                  mock.patch.object(agree, "counts", return_value=[]), mock.patch.object(agree, "mirrored", return_value=[])):
                self.assertEqual(checker(views, folder)[key], expected)
                mixed = {**views, "views": [*views["views"], preview]}
                self.assertEqual(checker(mixed, folder)[key], expected)
                preview["reference"] = True
                try:
                    self.assertNotEqual(checker(mixed, folder)[key], expected)
                finally:
                    preview["reference"] = False

    def test_registered_gate_catches_a_one_pixel_camera_conflict_on_a_thin_silhouette(self):
        path = self.model("rod.glb", {"body": block(-5, -5, 0, 10, 10, 540)})
        views, folder = self.photos(path, size=640)
        views["views"] = [v for v in views["views"] if v["name"] in {"000", "090", "180", "270"}]
        before = agree.check(views, folder)
        self.assertEqual(before["verdict"], "agree")
        self.assertNotIn("registered_outline_conflicts", before)
        for row in views["views"]:
            if row["name"] == "180":
                row["centre"][0] += 1 / row["scale"]
        after = agree.check(views, folder)
        self.assertEqual(after["verdict"], "contradiction")
        self.assertLess(after["off_pct"], match.LIMITS["agree_pct"])
        pair, = after["registered_outline_conflicts"]
        self.assertEqual(pair["views"], ["000", "180"])
        self.assertGreater(pair["minimum_worst_outline_pct"], match.LIMITS["outline_pct"])


    def test_change_touches_only_what_it_should(self):
        views, _ = self.photos(self.model("m.glb", {"body": BODY, **KNOBS}))
        long = joined(block(-40, -20, 0, 80, 40, 60), block(10, -20, 60, 30, 40, 60))
        swap = block(-34, -30, 8, 10, 10, 10)
        want = {"parts": ["body", *KNOBS], "altered": {"part": "body", "axes": [[0, 1, 0]], "factor": 1.2}, "swapped": "knob_0"}
        self.model("swap.glb", {"any": swap})
        read = lambda name, parts: Model(self.model(name, parts))
        before, new = Model(self.dir / "m.glb"), Model(self.dir / "swap.glb")
        judge = lambda parts: score.change(before, read("after.glb", parts), want, new, views["height"])
        self.assertTrue(judge({"body": long, **KNOBS, "knob_0": swap})["ok"])
        self.assertEqual(judge({"body": BODY, **KNOBS, "knob_0": swap})["faults"], ["body grew by 1.000 instead of 1.2"])
        self.assertEqual(judge({"body": long, **KNOBS})["faults"], ["knob_0 is not the given part in its place"])
        self.assertEqual(judge({"body": long, **KNOBS, "knob_0": swap, "knob_4": block(22, -23, 8, 10, 3, 14)})["faults"], ["knob_4 changed too"])

    @unittest.skipUnless(ROOMS, "requires bubblewrap")
    def test_closed_area_holds(self):
        with mock.patch.object(closed, "cad_python", lambda: Path("/usr/bin/python3")):
            def go(text, **limits):
                script = self.dir / "s.py"
                script.write_text(text)
                return closed.run("cad", script, self.dir / "job", **{"threads": 1, "memory": 512, **limits})
            good = go("open('out.txt', 'w').write('x'); print('made')")
            self.assertEqual((good["ok"], good["said"], [f["file"] for f in good["files"]]), (True, "made", ["out.txt"]))
            self.assertIn("OSError", go(f"open({str(self.dir / 'outside')!r}, 'w')")["error"]["what"] + " OSError" * (not (self.dir / "outside").exists()))
            self.assertFalse((self.dir / "outside").exists())
            net = go("import socket\nsocket.create_connection(('127.0.0.1', 8188), 2)")
            self.assertFalse(net["ok"])
            self.assertTrue(net["error"]["line"].endswith("s.py:2"))
            self.assertIn("time", go("while True: pass", seconds=1)["stopped"])
            self.assertIn("killed by the system", go("import os, signal; os.kill(os.getpid(), signal.SIGKILL)")["error"]["what"])
            self.assertEqual(go("import os; os.symlink('/etc/passwd', 'link')")["refused"], ["link"])

    def test_finishing_names_what_does_not_fit(self):
        low = self.model("low.glb", {"body": BODY, "knob_1": KNOBS["knob_1"]})
        plain = {"kind": "paint", "color": "#506070"}
        for settings, high, said in (({"parts": {"body": plain}}, low, "no surface is given for: knob_1"),
                                     ({"parts": {"*": plain}, "colour": 1}, low, "unknown settings: colour"),
                                     ({"parts": {"*": plain}}, self.model("high.glb", {"body": BODY}), "same parts: knob_1")):
            with mock.patch.object(closed, "run") as ran, self.assertRaisesRegex(ValueError, said):
                finish.finish(settings, low, high, self.dir / "out")
            ran.assert_not_called()

    def test_part_accepts_both_cad_tolerances(self):
        shape = mock.Mock()
        shape.tessellate.return_value = ([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
        for fine, expected in ((.07, (.07, .2)), ((.07, .32), (.07, .32))):
            self.assertEqual(a.part(shape, fine=fine)["faces"].tolist(), [[0, 1, 2]])
            shape.tessellate.assert_called_with(*expected)

    @unittest.skipUnless(ROOMS, "requires bubblewrap")
    def test_closed_external_script_does_not_replace_a_job_source(self):
        job = self.dir / "job"
        job.mkdir()
        existing = job / "build.py"
        existing.write_text("print('job source')")
        external = self.dir / "build.py"
        external.write_text("print('external source')")
        with mock.patch.object(closed, "cad_python", lambda: Path("/usr/bin/python3")):
            result = closed.run("cad", external, job, threads=1)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["said"], "external source")
            self.assertEqual(existing.read_text(), "print('job source')")
            result = closed.run("cad", existing, job, threads=1)
            self.assertEqual(result["said"], "job source")

    @unittest.skipUnless(ROOMS, "requires bubblewrap")
    def test_closed_checks_the_disk_budget_after_a_fast_child_exits(self):
        job = self.dir / "job"
        job.mkdir()
        script = job / "write.py"
        script.write_text("from pathlib import Path\nfor name in ('a', 'b'):\n    Path(name).write_bytes(b'x' * 700_000)\n")
        with mock.patch.object(closed, "cad_python", lambda: Path("/usr/bin/python3")):
            result = closed.run("cad", script, job, threads=1, disk=1)
            self.assertFalse(result["ok"], result)
            self.assertEqual(result["stopped"], "disk: over 1 MiB")
            self.assertTrue(closed.run("cad", script, job, threads=1, disk=2)["ok"])

    @unittest.skipUnless(ROOMS, "requires bubblewrap")
    def test_closed_script_can_be_relative_to_job(self):
        job = self.dir / "job"
        job.mkdir()
        (job / "entry.py").write_text("print('job-relative script')")
        with mock.patch.object(closed, "cad_python", lambda: Path("/usr/bin/python3")):
            result = closed.run("cad", "entry.py", job, threads=1)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["said"], "job-relative script")

    @unittest.skipUnless(ready(closed.cad_python), "requires bubblewrap and the CAD Python")
    def test_closed_cad_hides_custom_wood_and_keeps_other_maps(self):
        script = self.dir / "wood.py"
        script.write_text("from pathlib import Path\n"
                          "import threejs_materials\n"
                          "assets = Path(threejs_materials.__file__).parent / 'pbr_properties/_assets'\n"
                          "assert not (assets / 'ash/color.png').exists()\n"
                          "assert not (assets / 'walnut/normal.png').exists()\n"
                          "assert (assets / '_brush/normal.png').is_file()\n")
        result = closed.run("cad", script, self.dir / "job", threads=1)
        self.assertTrue(result["ok"], result)

    @unittest.skipUnless(ready(closed.cad_python), "requires bubblewrap and the CAD Python")
    def test_closed_cad_lettering_uses_an_explicit_font(self):
        fonts = sorted(p for p in Path("/usr/share/fonts").rglob("*.ttf")
                       if p.name in {"LiberationSans-Regular.ttf", "DejaVuSans.ttf", "NotoSans-Regular.ttf"})
        if not fonts:
            self.skipTest("requires a system Latin TrueType font")
        inputs = self.dir / "fonts"
        inputs.mkdir()
        shutil.copyfile(fonts[0], inputs / "letters.ttf")
        script = self.dir / "label.py"
        script.write_text("from partkit import lettering\n"
                          "label = lettering('A0', 10, '/in/letters.ttf')\n"
                          "assert len(label.faces()) == 2 and len(label.edges()) > 8\n")
        result = closed.run("cad", script, self.dir / "job", inputs, threads=1)
        self.assertTrue(result["ok"], result)

    @unittest.skipUnless(ready(closed.blender), "requires bubblewrap and the portable Blender")
    def test_finishing_bakes_each_part_in_its_own_colour_and_places_copies(self):
        two = self.model("two.glb", {"body": block(0, 0, 0, 40, 40, 40), "cap": block(100, 0, 0, 40, 40, 10)})
        settings = {"parts": {"body": {"kind": "plastic", "color": "#c02020"}, "c*": {"kind": "plastic", "color": "#2020c0"}}, "size": 128, "samples": 1}
        one = finish.finish(settings, two, two, self.dir / "one", threads=1)
        self.assertEqual((one["parts"], one["triangles"], one["open_edges"]), (2, 24, 0))
        color = np.asarray(Image.open(self.dir / "one/color.png").convert("RGB")).astype(int)
        for strong, weak in ((0, 2), (2, 0)):
            self.assertGreater((color[..., strong] > color[..., weak] + 80).mean(), .05)
        plan = {"offset": {"body": 0, "cap": 100}, "place": [["body", 0, 0, 0, 0, 1, 1, 1], ["cap", 0, 0, 40, 0, 1, 1, 1], ["cap", 0, 0, 50, 0, 1, 1, 1]]}
        out = finish.finish({**settings, "assembly": plan, "bake": False}, two, two, self.dir / "many", threads=1)
        points = np.concatenate([v for v, _ in Model(out["model"]).parts.values()])
        self.assertEqual(len(Model(out["model"]).parts), 3)
        np.testing.assert_allclose(sorted(np.ptp(points, axis=0)), sorted((np.array([40, 40, 60]) / 1000)), atol=1e-4)

    @unittest.skipUnless(ready(closed.cad_python), "requires bubblewrap and the CAD Python")
    def test_one_description_gives_sharp_round_and_cut_edges(self):
        script = self.dir / "kit.py"
        script.write_text("""import json
from partkit import Kit, box
out = {}
for level in ("shape", "high", "low"):
    k = Kit(level)
    body = k.ease(box(0, 20, 0, 20, 0, 20), lambda c, e: c.Z > 19, 2)
    bar = k.turned([(0, 3), (.5, 5), (1, 3)], (0, 0, 0), (30, 0, 0)).bounding_box()
    out[level] = [body.volume, len(body.faces()), round(bar.size.X, 3), len(k.sharp)]
json.dump(out, open("kit.json", "w"))
""")
        done = closed.run("cad", script, self.dir / "job", threads=1)
        self.assertTrue(done["ok"], done)
        got = json.loads((self.dir / "job/kit.json").read_text())
        self.assertAlmostEqual(got["shape"][0], 8000, places=3)
        self.assertEqual([got[n][2:] for n in got], [[30, 0]] * 3)
        self.assertEqual(got["shape"][1], 6)
        self.assertTrue(all(7700 < got[n][0] < 8000 and got[n][1] >= 10 for n in ("high", "low")), got)

    def trial(self):
        trial = self.dir / "trial"
        for folder in ("given/thing/views", "truth/thing/build", "programs/A", "programs/B", "home/data/artpipe/keys"):
            (trial / folder).mkdir(parents=True)
        (trial / "given/thing/BRIEF.md").write_text("# A thing\n")
        (trial / "truth/thing/build/truth.glb").write_bytes(b"secret")
        (trial / "home/data/artpipe/keys/one").write_text("key")
        for name in "AB":
            (trial / f"programs/{name}/art.py").write_text("")
        conf = {"methods": {n: {"program": f"programs/{n}", "guide": [f"{n}.md"]} for n in "AB"}, "runs": 2, "minutes": 5, "home": str(trial / "home"), "hide": ["keys"], "model": "none", "provider": "none"}
        (trial / "trial.json").write_text(json.dumps(conf))
        return trial, conf

    def test_limits_are_fixed_before_the_first_run(self):
        trial, conf = self.trial()
        self.assertIsNone(start.changed(trial))
        with self.assertRaisesRegex(ValueError, "Freeze first"):
            start.go(trial, conf, "A", "thing", 1)
        start.freeze(trial)
        self.assertEqual(start.changed(trial), [])
        with self.assertRaisesRegex(ValueError, "there already"):
            start.freeze(trial)
        (trial / "truth/thing/build/truth.glb").write_bytes(b"other")
        self.assertEqual(start.changed(trial), ["truth/thing/build/truth.glb"])

    @unittest.skipUnless(ROOMS, "requires bubblewrap")
    def test_a_run_ends_with_all_it_started(self):
        trial, conf = self.trial()
        script = self.dir / "agent.py"
        script.write_text("import subprocess; subprocess.Popen(['sleep', '300'], start_new_session=True); print('done')")
        (self.dir / "account.json").write_text(json.dumps({"providers": {"none": {"settings": {"apiKey": "secret"}}}}))
        conf |= {"account": str(self.dir / "account.json"), "agent": ["/usr/bin/python3", "-I", str(script)], "show": [str(script)]}
        (trial / "trial.json").write_text(json.dumps(conf))
        start.freeze(trial)
        with mock.patch.object(start, "gate", return_value="small shift"), self.assertRaisesRegex(ValueError, "do not agree"):
            start.go(trial, conf, "A", "thing", 1)
        with mock.patch.object(start, "gate", return_value="agree"), mock.patch.object(score, "score", return_value={"verdict": "failed"}):
            out = start.go(trial, conf, "A", "thing", 1)
        record = json.loads((Path(out["folder"]) / "run.json").read_text())
        self.assertEqual((record["left_running"], record["ended"], (Path(out["folder"]) / "agent.jsonl").read_text()), (1, "by itself", "done\n"))
        self.assertFalse((Path(out["folder"]) / "agent/settings").exists())

    def test_every_method_gets_the_same_task(self):
        trial, conf = self.trial()
        tasks = []
        for name in "AB":
            run = start.prepare(trial, conf, name, "thing", start.place(trial, conf, name, "thing", 1))
            tasks.append((run / "TASK.md").read_text().replace(str(run), "RUN"))
            self.assertNotIn("{", (run / "METHOD.md").read_text().split("```")[0])
            with self.assertRaisesRegex(ValueError, "never repeated"):
                start.prepare(trial, conf, name, "thing", run)
        self.assertEqual(*tasks)
        self.assertEqual([r[2] for r in start.every(trial, conf)], [2, 2])

    @unittest.skipUnless(ROOMS, "requires bubblewrap")
    def test_probe_tells_a_closed_room_from_an_open_one(self):
        trial, conf = self.trial()
        run = start.prepare(trial, conf, "A", "thing", start.place(trial, conf, "A", "thing", 1))
        inside = {k: v for k, v in conf.items()}
        with mock.patch.object(start.Path, "home", lambda: Path("/home/nobody")):
            shut = start.probe(trial, conf, "A", "thing", run)
            self.assertTrue(shut["ok"], shut)
            opened = start.probe(trial, {**inside, "show": [str(trial / "truth")], "hide": []}, "A", "thing", run)
        self.assertFalse(opened["ok"])
        self.assertIn(str((trial / "truth/thing").resolve()), opened["seen"])


if __name__ == "__main__":
    unittest.main()
