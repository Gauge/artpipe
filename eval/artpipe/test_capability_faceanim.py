import json
import struct
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capabilities.faceanim import plan, run
from face_fixture import face


class FaceTests(unittest.TestCase):
    def test_cue_timeline_preserves_rest_gaps_and_sample_wide_plateaus(self):
        import numpy as np

        step = {"mapping": {"A": {"Jaw": .8}, "*": {"Jaw": .3}}, "expressions": {}, "ramp_ms": 0, "jaw": "Jaw"}
        cues = [{"start": .25, "end": .4375, "text": "spoken"}, {"start": .4375, "end": .625, "value": "A"},
                {"start": .75, "end": .875, "value": "X"}]
        times, weights, intervals = run.timeline(step, {"metadata": {"duration": 1}, "mouthCues": cues}, 1, 16)
        expected = [0, .25, .3125, .375, .4375, .5, .5625, .625, .75, .8125, .875, 1]
        np.testing.assert_array_equal(times, expected)
        np.testing.assert_array_equal(weights["Jaw"], [0, 0, .3, .3, 0, .8, .8, 0, 0, 0, 0, 0])
        self.assertEqual(intervals, [(.25, .4375), (.4375, .625)])

        step["ramp_ms"] = 125
        apart = [{"start": .125, "end": .25, "value": "A"}, {"start": .5, "end": .75, "value": "A"}]
        times, weights, _ = run.timeline(step, apart, 1, 16)
        np.testing.assert_array_equal(times, [0, .125, .1875, .25, .5, .625, .75, 1])
        np.testing.assert_array_equal(weights["Jaw"], [0, 0, .8, 0, 0, .8, 0, 0])
        for raw, diagnostic in (
            ({"metadata": {"duration": .5}, "mouthCues": cues}, "^Mouth cue duration differs from audio$"),
            ([], "^Expected lipsync mouthCues or a voice cue list$"),
            ([None], "^Expected object at cue 0$"),
            ([{"start": "bad", "end": .5, "value": "A"}], "^Cue 0 overlaps or falls outside audio$"),
            ([{"start": 0, "end": 1.02, "value": "A"}], "^Cue 0 overlaps or falls outside audio$"),
            ([{"start": 0, "end": 0, "value": "A"}], "^Cue 0 overlaps or falls outside audio$"),
        ):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, diagnostic):
                run.timeline(step, raw, 1, 16)
        with self.assertRaisesRegex(ValueError, "^Blink key outside audio$"):
            run.timeline({**step, "expressions": {"Blink": [[0, 0], [2, 1]]}}, apart, 1, 16)
        times, weights, _ = run.timeline({**step, "ramp_ms": 0},
                                         [{"start": .25, "end": .40625, "value": "A"}], 1, 16)
        np.testing.assert_array_equal(times, [0, .25, .328125, .40625, 1])
        np.testing.assert_array_equal(weights["Jaw"], [0, 0, .8, 0, 0])
        end = 1 + 1e-7
        times, _, intervals = run.timeline(step, [{"start": .75, "end": end, "value": "A"}], 1, 16)
        self.assertEqual((times[-1], intervals), (1, [(.75, 1)]))

    def test_a_last_cue_that_ends_with_the_rounded_sound_is_accepted_at_every_length(self):
        import numpy as np
        from capabilities.lipsync import run as lipsync

        step = {"mapping": {"A": {"Jaw": .8}}, "expressions": {}, "ramp_ms": 30, "jaw": "Jaw"}
        for n in (24001, 24002, 24003):
            for spoken in (1.0, 0.9):        # the last cue is a vowel, or the rest behind it
                samples = np.full((n, 1), 3000, np.int16)
                heard = {"metadata": {}, "mouthCues": [{"start": 0, "end": 5, "value": "A"}]}
                with self.subTest(samples=n, spoken=spoken), tempfile.TemporaryDirectory() as tmp:
                    with patch.object(lipsync, "recognize", return_value=heard):
                        said = [{"start": 0, "end": spoken, "text": "ah"}]
                        raw = lipsync.sentences({}, samples, 24000, said, Path(tmp))
                    times, weights, _ = run.timeline(step, raw, n / 24000, 24000)
                    self.assertEqual(times[-1], n / 24000)
                    self.assertEqual(weights["Jaw"][-1], 0)

    def test_a_cue_further_out_or_not_the_last_is_still_refused(self):
        step = {"mapping": {"A": {"Jaw": .8}}, "expressions": {}, "ramp_ms": 0, "jaw": "Jaw"}
        for cues in ([(0, 1.02)], [(0, 1.0000004), (1.0000004, 1.0000005)], [(1.000001, 1.005)]):
            with self.subTest(cues=cues), self.assertRaisesRegex(ValueError, "overlaps or falls outside audio"):
                run.timeline(step, [{"start": a, "end": b, "value": "A"} for a, b in cues], 1, 24000)

    def test_face_run_writes_separate_expression_clip_and_exact_jaw_audio_rms(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            face(root / "base.glb")
            pcm = np.full(64, 16384, dtype="<i2")
            pcm[31] = 8192
            with wave.open(str(root / "audio.wav"), "wb") as stream:
                stream.setparams((1, 2, 64, 0, "NONE", ""))
                stream.writeframes(pcm.tobytes())
            cues = root / "cues.json"
            cues.write_text(json.dumps([{"start": .125, "end": .5, "value": "A"}]), encoding="utf-8")
            blink = [[0, 0], [.25, 1], [.5, 0]]
            step = {"input": "base.glb", "audio": "audio.wav", "cues": "cues.json",
                    "mapping": {"A": {"Jaw": .8}}, "jaw": "Jaw", "ramp_ms": 0,
                    "name": "Speak", "expressions": {"Blink": blink}, "blink": "Blink",
                    "expression_name": "Express"}
            output = run.run(step, root, root.joinpath, None)
            self.assertEqual(output, root / "face.glb")
            report = json.loads((root / "timing.json").read_text(encoding="utf-8"))
            self.assertEqual((report["name"], report["rate"], report["seconds"], report["blink"]), ("Speak", 64, 1, blink))
            self.assertEqual(report["expression_clip"]["name"], "Express")
            self.assertEqual(report["jaw"], [{"start": .125, "end": .5, "rms": float(np.sqrt((23 * .25 + .0625) / 24))}])
            self.assertEqual(run.measure(step, output), {"jaw_rms": report["jaw"][0]["rms"]})
            doc, _, _ = run.glbcheck._parse_glb_container(output)
            self.assertEqual([clip["extras"] for clip in doc["animations"]], [
                {"targets": ["Jaw"], "reference": "rest"}, {"targets": ["Blink"], "reference": "rest"},
            ])
            cues.write_text(json.dumps([{"start": .001, "end": .002, "value": "A"}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "^Jaw cue shorter than one audio sample$"):
                run.run(step, root, root.joinpath, None)
            cues.write_text(json.dumps([{"start": .125, "end": .5, "value": "A"}]), encoding="utf-8")
            fallback = {k: v for k, v in step.items() if k not in {"name", "expression_name"}}
            selected = run.run(fallback, root, root.joinpath, None)
            self.assertEqual(json.loads(selected.with_name("timing.json").read_text())["name"], "Face")

    def test_export_checks_embedded_buffers_and_one_sample_error_boundary(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            src, dest = Path(directory) / "base.glb", Path(directory) / "face.glb"
            for buffers in ([], [{"uri": "external.bin"}]):
                with (patch.object(run.spatial, "glb_info", return_value={"buffers": buffers}),
                      self.assertRaisesRegex(ValueError, "^Use a GLB with one embedded BIN chunk$")):
                    run.append_clip(src, dest, [], {})
            face(src)
            times = np.array([0, .25, .5])
            curves = {"Jaw": [0, 1, 0]}
            run.append_clip(src, dest, times, curves)
            self.assertEqual(run.verify(dest, times + 1 / 64, curves, 64)["max_error_samples"], 1)
            with self.assertRaisesRegex(ValueError, "^Exported keys collapse or drift by more than one audio sample$"):
                run.verify(dest, times + 2 / 64, curves, 64)

    def test_adjacent_visemes_and_independent_expression(self):
        import glbcheck
        import numpy as np

        cues = [dict(start=0, end=.16, value="C"), dict(start=.16, end=.22, value="D"),
                dict(start=.22, end=1, value="X")]
        step = dict(mapping={"C": {"Jaw": .6}, "*": {"Jaw": 1}}, ramp_ms=30,
                    expressions={"Smile": [[0, 0], [.16-.03, .8], [1, 0]]}, expression_name="Feeling")
        plan.validate(step)
        t, curves, _ = run.timeline(step, cues, 1, 24000)
        self.assertGreater(np.interp(.16, t, curves["Jaw"]), .6)
        self.assertFalse(curves["Jaw"][t >= .22].any())
        self.assertTrue((np.diff(t.astype("f")) > 0).all())
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, edit = [Path(tmp) / (name+".glb") for name in ("head", "speech", "edit")]
            face(src)
            smile = curves.pop("Smile")
            run.append_clip(src, dst, t, curves, "Talk", {"Feeling": {"Smile": smile}})
            run.append_clip(dst, edit, t, {"Jaw": curves["Jaw"]*.5}, "Talk")
            doc, data, _ = glbcheck._parse_glb_container(dst)
            new, raw, _ = glbcheck._parse_glb_container(edit)
            self.assertTrue(raw.startswith(data))
            self.assertEqual(new["animations"][1], doc["animations"][1])
            self.assertEqual(len(new["animations"]), 2)
            self.assertEqual(run.verify(edit, t, {"Smile": smile}, 24000, "Feeling")["name"], "Feeling")
            self.assertEqual(run.verify(edit, t, {"Jaw": curves["Jaw"]*.5}, 24000, "Talk")["name"], "Talk")

    def test_cue_and_expression_on_one_float32_tick(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "head.glb", Path(tmp) / "face.glb"
            face(src)
            for start in (.5, 8., 128.):
                with self.subTest(start=start):
                    step = dict(mapping={"A": {"Jaw": .8}}, ramp_ms=20,
                                expressions={"Blink": [[0, 0], [start + 1e-8, 1], [start + .1, 0]]})
                    cue = dict(start=start, end=start + .2, value="A")
                    times, values, _ = run.timeline(step, [cue], start + 1, 24000)
                    self.assertTrue(np.all(np.diff(times.astype("<f4")) > 0))
                    self.assertAlmostEqual(max(values["Blink"]), 1)
                    run.append_clip(src, dst, times, values)
                    self.assertLess(run.verify(dst, times, values, 24000)["max_error_samples"], 1)

    def test_export_round_trip(self):
        step = dict(mapping={"A": {"Jaw": .8}}, jaw="Jaw", ramp_ms=20,
                    expressions={"Blink": [[0, 0], [.25, 1], [.3, 0]]}, blink="Blink")
        plan.validate(step)
        cue = dict(start=.1, end=.4, value="A")
        times, curves, ranges = run.timeline(step, {"mouthCues": [cue]}, 1, 16000)
        self.assertEqual(ranges, [(.1, .4)])
        self.assertEqual(curves["Jaw"][list(times).index(.25)], .8)
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "head.glb", Path(tmp) / "face.glb"
            face(src)
            run.append_clip(src, dst, times, curves)
            self.assertLess(run.verify(dst, times, curves, 16000)["max_error_samples"], 1)
            curves["Blink"][1] = .5
            with self.assertRaisesRegex(ValueError, "Blink"):
                run.verify(dst, times, curves, 16000)
        for raw in ([cue, cue], [dict(cue, end=2)], [dict(cue, value="unknown")]):
            with self.assertRaises(ValueError):
                run.timeline(step, raw, 1, 16000)


def head(path, *, eyeballs=False):
    """A round head without shapes, about 0.2 m. The mouth is a painted line that `marks` point at."""
    import numpy as np
    import trimesh

    pieces = [trimesh.creation.icosphere(4, .1)]
    if eyeballs:
        for x in (-.05, .05):
            ball = trimesh.creation.icosphere(3, .03)
            ball.apply_translation([x, .085, .05])
            pieces.append(ball)
    trimesh.Scene(pieces).export(path)
    return np.array([len(p.vertices) for p in pieces])


MARKS = {"mouth": [.5, .7], "width": .25, "chin": [.5, .85], "eyes": [[.35, .4], [.65, .4]]}


class ShapeTests(unittest.TestCase):
    def moved(self, path, name):
        """World points at rest, moves and triangles of a shape."""
        import numpy as np
        from capabilities.faceanim import shapes

        made = shapes.Head(path)
        moves, start = np.zeros(made.points.shape), 0
        for part in made.parts:
            mesh = made.doc["meshes"][part["mesh"]]
            prim = mesh["primitives"][part["prim"]]
            names = mesh.get("extras", {}).get("targetNames", [])
            if name in names:
                moves[start:start + part["count"]] = made.values(prim["targets"][names.index(name)]["POSITION"])
            start += part["count"]
        return made, moves

    def test_lips_part_and_the_movement_stays_near_the_mouth(self):
        import numpy as np
        from capabilities.faceanim import shapes

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "head.glb", Path(tmp) / "shaped.glb"
            head(src)
            report = shapes.make(src, dst, ["Jaw"], {"Blink": "both"}, marks=MARKS)
            self.assertEqual((report["names"], report["notes"], report["mouth"]["inside"]), (["Jaw", "Blink"], [], "pocket"))
            run.glbcheck.inspect_glb(dst, allow_open=True, check_quality=False)
            made, move = self.moved(dst, "Jaw")
            p, far = made.points, np.linalg.norm(move, axis=1)
            self.assertAlmostEqual(far.max(), report["mouth"]["opens"], delta=.15 * far.max())
            self.assertEqual(far[p[:, 1] > .02].max(), 0, "nothing above the mouth moves")
            self.assertLess(far[p[:, 2] < -.03].max(initial=0), .02 * far.max(), "nor the back of the head")
            self.assertEqual(shapes.judge(dst, {"Jaw"}, {"Blink"}), [], "its own shapes pass the test for foreign ones")
            # smooth: along no edge of the skin does the movement jump, but across the lips it does
            skin = made.owner == 0
            edges = made.faces[skin[made.faces[:, 0]]][:, [0, 1]]
            step = np.linalg.norm(move[edges[:, 0]] - move[edges[:, 1]], axis=1)
            self.assertLess(step.max(), .3 * far.max())
            _, blink = self.moved(dst, "Blink")
            self.assertEqual(np.abs(blink[p[:, 1] < -.02]).max(), 0)

    def test_a_mouth_on_the_throat_below_a_muzzle_is_doubted(self):
        from types import SimpleNamespace
        from capabilities.faceanim import shapes

        muzzle = SimpleNamespace(front=lambda x, y: 1. if y > -.7 else 1 + 4 * (y + .7))  # straight down, then back to the throat
        face = dict(eyes=[[-.5, 0], [.5, 0]], width=.5, by="words")
        self.assertEqual(shapes.doubt(dict(face, mouth=[0, -.55]), muzzle), "")
        self.assertIn("throat", shapes.doubt(dict(face, mouth=[0, -.83]), muzzle))
        self.assertEqual(shapes.doubt(dict(face, mouth=[0, -.83], by="marks"), muzzle), "")

    def test_a_doubtful_mouth_stays_shut_and_the_block_asks_for_marks(self):
        import numpy as np
        from capabilities.faceanim import shapes

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "head.glb", Path(tmp) / "shaped.glb"
            head(src)
            source = shapes.Head(src)
            front = shapes.View(source)
            side = front.side
            for image in (front.rgb, front.bare, front.depth):
                image.setflags(write=False)
            render = shapes.View

            def front_for_same_mesh(mesh, box=None):
                if box is not None:
                    return render(mesh, box)
                np.testing.assert_array_equal(mesh.points, source.points)
                np.testing.assert_array_equal(mesh.faces, source.faces)
                return front
            at = lambda q: [q[0] * side, q[1] * side]  # noqa: E731

            def shaped(mouth=MARKS["mouth"], width=MARKS["width"], eyes=MARKS["eyes"], by="words"):
                row = dict(eyes=[at(e) for e in eyes], eyes_apart=side * (eyes[-1][0] - eyes[0][0]) or 50, chin=at(MARKS["chin"]), angle=0,
                           width=width * side, mouth_by=by, mouth=at(mouth), box=[0, 0, side, side])
                return shapes.make(src, dst, ["Jaw"], {"Blink": "both"}, find=lambda _: {"faces": [row]})
            sure = shaped()
            self.assertEqual(sure["names"], ["Jaw", "Blink"])
            self.assertRegex(sure["notes"][0], "word search.*marks")
            self.assertEqual(shaped(by="points")["notes"], [])
            x, y = MARKS["mouth"]
            top = MARKS["eyes"][0][1]
            # Each rejected mark is tested against the same unmodified raster.
            # The accepted marks above still invoke the complete render path.
            with patch.object(shapes, "View", side_effect=front_for_same_mesh):
                for wrong, said in ((dict(mouth=[x + .2, y]), "between the eyes"), (dict(mouth=[x, top + .01]), "too near"), (dict(width=.9), "too wide"),
                                    (dict(eyes=MARKS["eyes"][:1]), "only one eye")):
                    for by in ("words", "points"):
                        report = shaped(by=by, **wrong)
                        self.assertIsNone(report["mouth"], wrong)
                        self.assertNotIn("Jaw", report["names"])
                        self.assertRegex(" ".join(report["notes"]), f"not sure of the mouth.*{said}.*marks")

    def test_an_eyeball_gets_lids_and_keeps_its_shape(self):
        import numpy as np
        from capabilities.faceanim import shapes

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "frog.glb", Path(tmp) / "shaped.glb"
            counts = head(src, eyeballs=True)
            nobody = lambda _: {"faces": []}  # noqa: E731
            report = shapes.make(src, dst, ["Jaw"], {"eyeBlinkLeft": "left", "eyeBlinkRight": "right"}, find=nobody)
            self.assertIsNone(report["mouth"])
            self.assertRegex(report["notes"][0], "no mouth to open")
            self.assertEqual(set(report["bows"]), {"eyeBlinkLeft", "eyeBlinkRight"})
            made, move = self.moved(dst, "eyeBlinkLeft")
            self.assertEqual(np.abs(move[:counts.sum()]).max(), 0, "neither the ball nor the head moves")
            lid = made.owner == made.owner.max() - (made.points[-1, 0] < 0)
            _, bow = self.moved(dst, "eyeBlinkLeftBow")
            centre = np.array([.05, .085, .05])
            for w in (0, .5, 1):
                at = made.points[lid] + w * move[lid] + 4 * w * (1 - w) * bow[lid]
                self.assertGreater(np.linalg.norm(at - centre, axis=1).min(), .03, "the lid turns over the ball, not through it")
            shut = made.points[lid] + move[lid] - centre
            self.assertTrue((shut[:, 2] > .02).any())

    def test_a_clip_on_a_head_without_shapes_and_a_silent_mouth(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            head(root / "frog.glb", eyeballs=True)
            with wave.open(str(root / "audio.wav"), "wb") as stream:
                stream.setparams((1, 2, 1600, 0, "NONE", ""))
                stream.writeframes(np.full(1600, 9000, "<i2").tobytes())
            (root / "cues.json").write_text(json.dumps([{"start": .1, "end": .5, "value": "D"}]), encoding="utf-8")
            step = {"input": "frog.glb", "audio": "audio.wav", "cues": "cues.json", "mapping": {"*": {"Jaw": 1}}, "ramp_ms": 0,
                    "expressions": {"Blink": [[0, 0], [.1, 1], [.2, 0]]}, "expression_name": "Look"}
            with patch("face_find.find", return_value={"faces": [], "missing": {}}):
                run.run(step, root, root.joinpath, None)
            self.assertRegex(run.warnings(step, root)[0], "no mouth to open")
            doc = run.spatial.glb_info(root / "face.glb")
            self.assertEqual([c["extras"]["targets"] for c in doc["animations"]], [["Blink", "BlinkBow"]])
            head(root / "plain.glb")
            with patch("face_find.find", return_value={"faces": [], "missing": {}}), self.assertRaisesRegex(ValueError, "No eyes were found"):
                run.run(dict(step, input="plain.glb"), root, root.joinpath, None)
            with self.assertRaisesRegex(ValueError, "Missing GLB targets"):
                run.run(dict(step, input="plain.glb", shapes="file"), root, root.joinpath, None)

    def test_crude_shapes_of_a_file_are_named(self):
        import numpy as np
        from capabilities.faceanim import shapes

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "head.glb", Path(tmp) / "crude.glb"
            head(src, eyeballs=True)
            made = shapes.Head(src)
            p = made.points
            jaw = np.zeros(p.shape)
            jaw[(made.owner == 0) & (p[:, 1] < -.03) & (p[:, 2] > 0), 1] = -.05
            flat = np.zeros(p.shape)
            flat[made.owner == 1, 1] = .085 - p[made.owner == 1, 1]
            shapes.save(made, {"Jaw": jaw, "Blink": flat}, dst)
            notes = shapes.judge(dst, {"Jaw"}, {"Blink"})
            self.assertRegex(" ".join(notes), "Jaw pulls the skin down and parts no lips")
            self.assertRegex(" ".join(notes), "Blink squashes an eyeball")

    def test_sparse_shapes_are_read_and_draco_is_refused(self):
        import numpy as np
        from capabilities.faceanim import shapes

        with tempfile.TemporaryDirectory() as tmp:
            dense, sparse = Path(tmp) / "dense.glb", Path(tmp) / "sparse.glb"
            face(dense)
            shapes.make(dense, dense.with_name("shaped.glb"), ["Jaw"], {"Blink": "both"}, marks=MARKS)
            doc, blob, _ = run.glbcheck._parse_glb_container(dense.with_name("shaped.glb"))
            blob, before = bytearray(blob), shapes.Head(dense.with_name("shaped.glb"))
            targets = [t["POSITION"] for mesh in doc["meshes"] for prim in mesh["primitives"] for t in prim.get("targets", ())]
            want = {index: np.array(before.values(index)) for index in targets}

            def view(raw):
                blob.extend(b"\0" * (-len(blob) % 4))
                doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
                blob.extend(raw)
                return len(doc["bufferViews"]) - 1

            for index, full in want.items():        # as Blender writes them: only what moves, and no buffer view
                moved, row = np.flatnonzero(full.any(1)), doc["accessors"][index]
                row.pop("bufferView"), row.pop("byteOffset", None)
                if len(moved):
                    row["sparse"] = {"count": len(moved), "indices": {"bufferView": view(moved.astype("<u4").tobytes()), "componentType": 5125},
                                     "values": {"bufferView": view(full[moved].astype("<f4").tobytes())}}
            doc["extensionsUsed"] = doc["extensionsRequired"] = ["KHR_mesh_quantization"]       # says nothing about packing
            blob.extend(b"\0" * (-len(blob) % 4))
            doc["buffers"][0]["byteLength"] = len(blob)

            def write():
                text = json.dumps(doc).encode()
                text += b" " * (-len(text) % 4)
                sparse.write_bytes(struct.pack("<3I", 0x46546C67, 2, 28 + len(text) + len(blob)) + struct.pack("<2I", len(text), 0x4E4F534A)
                                   + text + struct.pack("<2I", len(blob), 0x004E4942) + bytes(blob))

            write()
            self.assertTrue(any(full.any() for full in want.values()))
            after = shapes.Head(sparse)
            for index, full in want.items():
                np.testing.assert_allclose(after.values(index), full, atol=1e-7)
            self.assertEqual(shapes.judge(sparse, {"Jaw"}, {"Blink"}), shapes.judge(dense.with_name("shaped.glb"), {"Jaw"}, {"Blink"}))
            doc["accessors"][targets[0]].pop("sparse", None)
            doc["extensionsUsed"] = ["KHR_draco_mesh_compression"]
            write()
            with self.assertRaisesRegex(ValueError, "uncompressed"):
                shapes.Head(sparse).values(targets[0])

    def test_names_and_marks(self):
        step = {"mapping": {"A": {"jawOpen": 1, "Wide": .2}}, "expressions": {"eyeBlinkLeft": [], "eyeBlink_R": [], "Blink": [], "Smile": []}}
        self.assertEqual(plan.wanted(step), (["jawOpen"], {"eyeBlinkLeft": "left", "eyeBlink_R": "right", "Blink": "both"}))
        good = {"mapping": {"A": {"Jaw": 1}}, "expressions": {}}
        plan.validate(dict(good, marks=MARKS))
        for bad in ({}, {"mouth": [2, 0]}, {"nose": [0, 0]}, {"eyes": [[0, 0]] * 3}, {"width": 0}):
            with self.assertRaisesRegex(ValueError, "marks needs"):
                plan.validate(dict(good, marks=bad))

    def test_wav2arkit_names_its_files_before_a_run(self):
        import model_registry

        rows = model_registry.load_locks()
        self.assertEqual(plan.weights({}, rows), [])
        self.assertEqual({row["path"] for row in plan.weights({"engine": "wav2arkit"}, rows)},
                         {"models/wav2arkit/wav2arkit_cpu.onnx", "models/wav2arkit/wav2arkit_cpu.onnx.data"})
        self.assertEqual(plan.needs({"engine": "wav2arkit"}), {"packages": ["onnxruntime"]})

    def test_wav2arkit_engine_maps_arkit_targets_and_refuses_non_arkit_head(self):
        import numpy as np
        from capabilities.faceanim import wav2arkit

        plan.validate({"input": "head.glb", "audio": "a.wav", "engine": "wav2arkit", "expressions": {}})
        with self.assertRaisesRegex(ValueError, "cues is required"):
            plan.validate({"input": "head.glb", "audio": "a.wav", "engine": "default", "mapping": {"A": {"Jaw": 1}}, "expressions": {}})

        times = np.array([0.0, 0.5, 1.0])
        bs = np.zeros((3, len(wav2arkit.ARKIT_52)), dtype=np.float64)
        bs[1, wav2arkit.ARKIT_INDEX["jawOpen"]] = 0.6
        bs[1, wav2arkit.ARKIT_INDEX["mouthPucker"]] = 0.4
        bs[1, wav2arkit.ARKIT_INDEX["mouthUpperUpLeft"]] = 0.2
        bs[1, wav2arkit.ARKIT_INDEX["mouthUpperUpRight"]] = 0.4
        bs[1, wav2arkit.ARKIT_INDEX["eyeBlinkLeft"]] = 0.9

        t_out, curves, _ = wav2arkit.map_to_targets(
            times, bs, {"jawOpen", "mouthPucker", "mouthUpperUp", "blinkLeft"}
        )
        np.testing.assert_array_equal(t_out, times)
        self.assertEqual(set(curves), {"jawOpen", "mouthPucker", "mouthUpperUp", "blinkLeft"})
        self.assertAlmostEqual(curves["mouthUpperUp"][1], 0.3)
        self.assertAlmostEqual(curves["blinkLeft"][1], 0.9)

        with self.assertRaisesRegex(ValueError, "no ARKit mouth blendshapes"):
            wav2arkit.map_to_targets(times, bs, {"Jaw", "Blink", "Smile"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            face(root / "jaw_only.glb")
            with wave.open(str(root / "audio.wav"), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(np.full(16000, 4000, "<i2").tobytes())

            class FakeSession:
                def run(self, names, feeds):
                    n_f = int(np.ceil(30.0 * feeds["audio_waveform"].shape[1] / 16000.0))
                    out = np.zeros((1, n_f, 52), dtype=np.float32)
                    if np.any(feeds["audio_waveform"]):
                        out[0, 10:20, wav2arkit.ARKIT_INDEX["jawOpen"]] = 0.5
                        out[0, 10:20, wav2arkit.ARKIT_INDEX["mouthPucker"]] = 0.3
                    return [out]

            step = {"input": "jaw_only.glb", "audio": "audio.wav", "engine": "wav2arkit", "expressions": {}}
            with patch.object(wav2arkit, "load_session", return_value=FakeSession()), \
                 self.assertRaisesRegex(ValueError, "no ARKit mouth blendshapes"):
                run.run(step, root, root.joinpath, None)

            doc, data, _ = run.glbcheck._parse_glb_container(root / "jaw_only.glb")
            doc["meshes"][0]["extras"]["targetNames"] = ["jawOpen", "eyeBlinkLeft", "mouthPucker"]
            buf = run.glb_animation.binary_buffer(root / "jaw_only.glb", doc)
            buf.write(root / "arkit.glb", doc)

            with patch.object(wav2arkit, "load_session", return_value=FakeSession()):
                out = run.run(dict(step, input="arkit.glb"), root, root.joinpath, None)
            self.assertEqual(out, root / "face.glb")
            report = json.loads((root / "timing.json").read_text(encoding="utf-8"))
            self.assertEqual(report["engine"], "wav2arkit")
            self.assertEqual(report["matched_targets"], ["eyeBlinkLeft", "jawOpen", "mouthPucker"])
            self.assertEqual(report["active_targets"], ["jawOpen", "mouthPucker"])

    def test_sparse_morph_accessors_work_for_both_rhubarb_and_wav2arkit(self):
        import numpy as np
        from capabilities.faceanim import shapes, wav2arkit

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            face(root / "dense.glb")
            doc, blob, _ = run.glbcheck._parse_glb_container(root / "dense.glb")
            doc["meshes"][0]["extras"]["targetNames"] = ["jawOpen", "eyeBlinkLeft", "mouthPucker"]
            buf = bytearray(blob)

            def append_bytes(raw):
                while len(buf) % 4:
                    buf.append(0)
                off = len(buf)
                buf.extend(raw)
                doc["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
                return len(doc["bufferViews"]) - 1

            for prim in doc["meshes"][0]["primitives"]:
                for tgt in prim["targets"]:
                    acc_idx = tgt["POSITION"]
                    dense = run.glbcheck._read_accessor_array(
                        acc_idx, doc["accessors"], doc["bufferViews"], [blob]
                    ).astype("<f4")
                    nz = np.flatnonzero(np.any(dense != 0, axis=1))
                    acc = doc["accessors"][acc_idx]
                    del acc["bufferView"]
                    acc.pop("byteOffset", None)
                    if len(nz):
                        ibv = append_bytes(nz.astype("<u2").tobytes())
                        vbv = append_bytes(dense[nz].astype("<f4").tobytes())
                        acc["sparse"] = {
                            "count": int(len(nz)),
                            "indices": {"bufferView": ibv, "componentType": 5123},
                            "values": {"bufferView": vbv},
                        }
                    else:
                        ibv = append_bytes(struct.pack("<H", 0))
                        vbv = append_bytes(struct.pack("<3f", 0.0, 0.0, 0.0))
                        acc["sparse"] = {
                            "count": 1,
                            "indices": {"bufferView": ibv, "componentType": 5123},
                            "values": {"bufferView": vbv},
                        }
            while len(buf) % 4:
                buf.append(0)
            doc["buffers"][0]["byteLength"] = len(buf)
            js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
            while len(js) % 4:
                js += b" "
            total = 12 + 8 + len(js) + 8 + len(buf)
            sparse_glb = root / "sparse_arkit.glb"
            sparse_glb.write_bytes(
                struct.pack("<3I", 0x46546C67, 2, total)
                + struct.pack("<2I", len(js), 0x4E4F534A) + js
                + struct.pack("<2I", len(buf), 0x004E4942) + bytes(buf)
            )

            with wave.open(str(root / "audio.wav"), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(np.full(16000, 4000, "<i2").tobytes())
            cues_p = root / "cues.json"
            cues_p.write_text(json.dumps([{"start": 0.1, "end": 0.6, "value": "D"}]), encoding="utf-8")

            rh_dir = root / "out_rh"
            rh_dir.mkdir()
            rh_step = {
                "input": str(sparse_glb), "audio": str(root / "audio.wav"), "cues": str(cues_p),
                "mapping": {"D": {"jawOpen": 0.9}, "X": {}}, "expressions": {}, "ramp_ms": 20, "jaw": "jawOpen",
            }
            rh_out = run.run(rh_step, rh_dir, Path, None)
            self.assertTrue(rh_out.is_file())
            self.assertIsInstance(shapes.judge(sparse_glb, {"jawOpen"}, {"eyeBlinkLeft"}), list)

            class FakeSession:
                def run(self, names, feeds):
                    n_f = int(np.ceil(30.0 * feeds["audio_waveform"].shape[1] / 16000.0))
                    out = np.zeros((1, n_f, 52), dtype=np.float32)
                    if np.any(feeds["audio_waveform"]):
                        out[0, 5:25, wav2arkit.ARKIT_INDEX["jawOpen"]] = 0.5
                        out[0, 5:25, wav2arkit.ARKIT_INDEX["mouthPucker"]] = 0.3
                    return [out]

            w2a_dir = root / "out_w2a"
            w2a_dir.mkdir()
            w2a_step = {"input": str(sparse_glb), "audio": str(root / "audio.wav"), "engine": "wav2arkit", "expressions": {}}
            with patch.object(wav2arkit, "load_session", return_value=FakeSession()):
                w2a_out = run.run(w2a_step, w2a_dir, Path, None)
            self.assertTrue(w2a_out.is_file())
            t_grid = np.linspace(0.0, 1.0, 30)
            m_rh = wav2arkit.measure_lip_gap(rh_out, t_grid)
            m_w2a = wav2arkit.measure_lip_gap(w2a_out, t_grid)
            self.assertGreater(float(m_rh["gap_mm"].max()), 100.0)
            self.assertGreater(float(m_w2a["gap_mm"].max()), 50.0)
            silent_then_loud = np.zeros((16000, 1), dtype="<i2")
            silent_then_loud[8000:, 0] = 4000
            t_s, bs_s = wav2arkit.predict(FakeSession(), silent_then_loud, 16000)
            self.assertEqual(float(bs_s[t_s < 0.4, wav2arkit.ARKIT_INDEX["jawOpen"]].max()), 0.0)
