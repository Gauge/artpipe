import io
import json
import subprocess
import tempfile
import wave
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import registry
from capabilities.lipsync import run as lip
from capabilities.lipsync.run import close_tail, measure


class LipsyncTests(unittest.TestCase):
    def test_plan_preview_needs_and_timed_cue_source(self):
        from unittest.mock import patch
        from capabilities.lipsync import plan

        self.assertEqual(plan.outputs({"preview": False}), {})
        self.assertEqual(plan.outputs({"preview": True}), {
            "preview.png": {"type": "image", "deliver": True},
            "preview.webm": {"type": "video", "deliver": True},
        })
        path = "packages/gapkit/Rhubarb-Lip-Sync-1.14.0-Linux/rhubarb"
        with patch.object(plan, "runtime_path", side_effect=Path):
            self.assertEqual(plan.needs({"preview": False}), {"commands": [path], "packages": ["numpy"]})
            self.assertEqual(plan.needs({"preview": True}), {"commands": [path, "ffmpeg"], "packages": ["numpy", "PIL"]})
        plan.validate({"recognizer": "pocketSphinx", "cues": "$timings"})
        plan.validate({"recognizer": "phonetic"})
        self.assertIn("mouths.png", plan.outputs({"preview": True, "face": "f.png"}))
        locks = [{"group": "face-points"}, {"group": "klein"}]
        self.assertEqual(plan.weights({"face": "f.png"}, locks), locks[:1])
        self.assertEqual(plan.weights({}, locks), [])
        plan.validate({"recognizer": "phonetic", "preview": True, "face": "f.png"})
        plan.validate({"recognizer": "phonetic", "preview": True, "face": "f.png", "mouth_box": [.4, .5, .2, .1]})
        for wrong, why in (({"preview": False, "face": "f.png"}, "preview=true"), ({"preview": True, "mouth_box": [.4, .5, .2, .1]}, "belongs to a face"),
                           ({"preview": True, "face": "f.png", "mouth_box": [.4, .95, .2, .1]}, "canvas fractions")):
            with self.assertRaisesRegex(ValueError, why):
                plan.validate({"recognizer": "phonetic", **wrong})
        with self.assertRaisesRegex(ValueError, "^transcript requires pocketSphinx$"):
            plan.validate({"recognizer": "phonetic", "cues": "$timings"})

    def test_noise_after_last_word(self):
        import numpy as np

        for rate in (8000, 24000, 44100):
            samples = np.ones((rate, 1)) * 1200
            data = dict(metadata=dict(duration=1), mouthCues=[
                dict(start=0., end=.7, value="D"), dict(start=.7, end=1., value="B")])
            close_tail(data, samples, rate, .43)
            self.assertEqual(data["mouthCues"], [dict(start=0, end=.43, value="D"),
                                                dict(start=.43, end=1, value="X")])
            with self.assertRaisesRegex(ValueError, "WAV"):
                close_tail(data, samples, rate, 1.1)

    def test_voice_edge_and_optional_sheet(self):
        line = {"id": "line", "kind": "voice", "text": "One two"}
        sync = {"id": "sync", "kind": "lipsync", "input": "@line", "preview": True}
        job = main.plan({"steps": [line, sync]})
        self.assertIn("preview.png", registry.outputs(job["steps"][1]))
        self.assertIn("preview.webm", registry.outputs(job["steps"][1]))
        main.plan({"steps": [line, {**sync, "cues": "@line/cues.json"}]})
        with self.assertRaisesRegex(ValueError, "transcript"):
            main.plan({"steps": [line, {**sync, "cues": "@line/cues.json", "transcript": "One"}]})
        self.assertNotIn("preview.png", registry.outputs({**sync, "preview": False}))
        with self.assertRaisesRegex(ValueError, "transcript"):
            main.plan({"steps": [line, {**sync, "recognizer": "phonetic", "transcript": "One"}]})
        with self.assertRaisesRegex(ValueError, "audio"):
            main.plan({"steps": [line, {**sync, "input": "@line/cues.json"}]})

    def test_timing(self):
        path = Mock()
        for start, end, shape, ok in [(0, 1, "X", True), (0.1, 1, "A", False),
                                       (0, 0.5, "B", False), (0, 1, "Z", False)]:
            path.read_text.return_value = json.dumps({"metadata": {"duration": 1},
                "mouthCues": [{"start": start, "end": end, "value": shape}]})
            self.assertEqual(measure({}, path)["timeline"], ok)


class LipsyncArtifactTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = self.root / "spoken.wav"
        self.step = dict(input=self.source.name, recognizer="pocketSphinx", preview=False)

    @staticmethod
    def write_wav(path, samples, rate):
        with wave.open(str(path), "wb") as stream:
            stream.setparams((samples.shape[1], 2, rate, 0, "NONE", ""))
            stream.writeframes(samples.astype("<i2").tobytes())

    def test_each_mouth_has_its_expected_geometry_teeth_and_tongue(self):
        background, mouth, teeth, tongue = (248, 250, 252), (41, 35, 56), (255, 255, 255), (218, 114, 109)
        original = ImageDraw.ImageDraw.text

        def collect(self, position, label, **kwargs):
            original(self, position, label, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", autospec=True, side_effect=collect) as text:
            for shape, box in {"A": (30, 31, 71, 34), "B": (27, 27, 74, 38), "C": (28, 22, 73, 43),
                               "D": (30, 15, 71, 50), "E": (36, 21, 65, 44), "F": (42, 26, 59, 39),
                               "G": (30, 26, 71, 39), "H": (29, 22, 72, 43), "X": (36, 31, 65, 34)}.items():
                with self.subTest(shape=shape):
                    tile = lip.tile(shape)
                    self.assertEqual((tile.mode, tile.size), ("RGB", (100, 80)))
                    self.assertEqual(tile.getpixel((0, 0)), background)
                    area = np.asarray(tile)[:55]
                    y, x = np.nonzero(np.any(area != background, axis=-1))
                    self.assertEqual((x.min(), y.min(), x.max()+1, y.max()+1), box)
                    self.assertTrue(np.any(np.all(area == mouth, axis=-1)))
                    self.assertEqual(np.any(np.all(area == teeth, axis=-1)), shape in "BGH")
                    self.assertEqual(np.any(np.all(area == tongue, axis=-1)), shape == "H")
                    if shape in "BGH":
                        self.assertEqual(tile.getpixel((36, box[1]+2)), teeth)
                        self.assertEqual(tile.getpixel((64, box[1]+2)), teeth)
                        self.assertNotEqual(tile.getpixel((35, box[1]+2)), teeth)
                        self.assertNotEqual(tile.getpixel((65, box[1]+2)), teeth)
                        self.assertEqual(tile.getpixel((36, box[1]+6)), teeth)
                    if shape == "H":
                        self.assertEqual(tile.getpixel((43, 35)), tongue)
                        self.assertEqual(tile.getpixel((50, 40)), tongue)
                        self.assertNotEqual(tile.getpixel((42, 35)), tongue)
                        self.assertNotEqual(tile.getpixel((58, 35)), tongue)
                    self.assertEqual(text.call_args.args[1:], ((50, 60), shape))
                    self.assertEqual(text.call_args.kwargs, dict(anchor="mt", fill="#243b54"))

    def figure(self, mouth=None):
        """A flat drawn man with an apron, head small and high, as in the picture that failed."""
        path = self.root / "man.png"
        picture = Image.new("RGB", (768, 768), "#c5dfe8")
        draw = ImageDraw.Draw(picture)
        draw.rectangle((210, 540, 570, 768), fill="#8a5026")
        draw.ellipse((270, 100, 500, 410), fill="#ffd3b4")
        for x in (330, 440):
            draw.ellipse((x - 12, 230, x + 12, 254), fill="#111111")
        draw.line((385, 280, 392, 302, 380, 302), fill="#c98a63", width=4)
        if mouth:
            draw.ellipse(mouth, fill="#7a1220")
        picture.save(path)
        place = dict(kind="person", found_by="points", score=.8, eyes=[[330, 242], [440, 242]], eyes_apart=110., angle=0., nose=[385., 298.],
                     chin=[385., 408.], mouth=[385., 353.], width=60., open=0., mouth_by="between nose and chin",
                     outline=[[275, 250], [300, 130], [385, 100], [470, 130], [495, 250], [470, 350], [385, 412], [300, 350]])
        return path, picture, place

    def test_the_mouth_moves_in_the_face_and_the_rest_of_the_picture_stays(self):
        path, picture, place = self.figure()
        frames, seen, share = lip.face_frames(path, place, 768)
        self.assertEqual((set(frames), seen["was"]), (set("ABCDEFGHX"), "none"))
        self.assertGreater(share, .95)
        tall = {}
        for shape, frame in frames.items():
            x0, y0, x1, y1 = ImageChops.difference(frame, picture).getbbox()
            self.assertTrue(270 <= x0 < x1 <= 500 and 290 <= y0 < y1 <= 420, (shape, x0, y0, x1, y1))
            x0, y0, x1, y1 = ImageChops.difference(frame, frames["X"]).getbbox() or (0, 0, 0, 0)
            tall[shape] = y1 - y0
        self.assertEqual((tall["X"], tall["A"]), (0, 0))
        self.assertLess(tall["B"], tall["D"])
        self.assertEqual(lip.face_frames(path, place, 384)[0]["D"].size, (384, 384))

    def test_an_open_mouth_is_taken_out_before_the_lips_close(self):
        path, picture, place = self.figure(mouth=(345, 330, 425, 376))
        frames, seen, _ = lip.face_frames(path, dict(place, width=80., open=46., mouth_by="points"), 768)
        self.assertEqual(seen["was"], "open")
        rest = np.asarray(frames["X"]).astype(int)[325:385, 340:430]
        red = (np.abs(rest - (0x7a, 0x12, 0x20)).max(2) < 30).mean()
        self.assertLess(red, .08)
        wide = np.abs(np.asarray(frames["D"]).astype(int) - np.asarray(frames["X"]).astype(int)).max(2) > 90
        self.assertLess(np.ptp(np.nonzero(wide)[1]), 110, "no streaks beside the corners")

    def test_full_closed_lips_are_no_open_mouth(self):
        """The word finder gives the height of the lips, not of a gap between them."""
        path, picture, place = self.figure()
        place = dict(place, width=80., open=32., mouth_by="words")
        draw = ImageDraw.Draw(picture)
        draw.ellipse((345, 337, 425, 369), fill="#c87a72")
        draw.line((345, 353, 425, 353), fill="#30100c", width=3)
        picture.save(path)
        frames, seen, _ = lip.face_frames(path, place, 768)
        self.assertEqual(seen["was"], "drawn")
        self.assertIsNone(ImageChops.difference(frames["X"], picture.convert("RGB")).getbbox())
        draw.ellipse((345, 330, 425, 376), fill="#7a1220")
        picture.save(path)
        place["outline"] = [[x, y] for x, y in place["outline"] if x < 400] + [[400, 260], [400, 420]]     # the head ends at x = 400
        frames, seen, _ = lip.face_frames(path, place, 768)
        self.assertEqual(seen["was"], "open")
        beyond = (430, 300, 500, 400)
        self.assertIsNone(ImageChops.difference(frames["X"].crop(beyond), picture.convert("RGB").crop(beyond)).getbbox())

    def test_the_film_is_large_enough_to_see_the_mouth(self):
        self.assertEqual(lip.preview_edge((1024, 1024), 106), 512)
        self.assertEqual(lip.preview_edge((1024, 1024), 49), 836)
        self.assertEqual(lip.preview_edge((1536, 864), 10), 1536)
        self.assertEqual(lip.preview_edge((300, 200), 10), 300)
        face, _, place = self.figure()
        self.assertNotIn("note", self.step_on(face, [place])[0])
        self.assertIn("only 8 pixels wide", self.step_on(face, [dict(place, width=8.)])[0]["note"])

    def test_the_mouth_rests_in_a_silent_pause(self):
        rate = 1000
        samples = np.full((2000, 1), 3000)
        samples[1000:1400] = 2
        shapes = lambda: [dict(start=0, end=.5, value="A"), dict(start=.5, end=1.2, value="C"),  # noqa: E731
                          dict(start=1.2, end=1.39, value="B"), dict(start=1.39, end=1.6, value="E"), dict(start=1.6, end=2., value="B")]
        data = dict(metadata=dict(duration=2.), mouthCues=shapes())
        lip.rest_in_pauses(data, samples, rate)
        self.assertEqual([(c["start"], c["value"]) for c in data["mouthCues"]], [(0, "A"), (.5, "C"), (1.04, "X"), (1.39, "E"), (1.6, "B")])
        self.assertTrue(lip.timeline(data))
        samples[1100:1400] = 3000                                   # the stop of a consonant is no pause
        data["mouthCues"] = shapes()
        lip.rest_in_pauses(data, samples, rate)
        self.assertEqual(data["mouthCues"], shapes())

    def test_the_mouth_turns_with_the_head(self):
        path, _, place = self.figure()
        frames, *_ = lip.face_frames(path, dict(place, angle=25., nose=[408, 303], chin=[362, 403]), 768)
        moved = np.abs(np.asarray(frames["D"]).astype(int) - np.asarray(frames["X"]).astype(int)).max(2) > 90
        ys, xs = np.nonzero(moved)
        left, right = ys[xs < 370].mean(), ys[xs > 400].mean()
        self.assertGreater(right - left, 8)

    def step_on(self, face, found, **options):
        self.write_wav(self.source, np.ones((3200, 1), dtype="<i2") * 90, 8000)
        mouth = dict(metadata=dict(duration=.4), mouthCues=[dict(start=0, end=.4, value="D")])
        step = {**self.step, "preview": True, "face": face.name, **options}
        import face_find
        with (patch.object(lip, "recognize", return_value=mouth), patch.object(lip, "preview"),
              patch.object(face_find, "find", return_value={"faces": found}) as find):
            path = lip.run(step, self.root, self.root.joinpath, None)
        self.assertEqual(find.call_count, 1)
        return json.loads(path.read_text())["metadata"]["face"], lip.measure(step, path)

    def test_a_voice_without_a_picture_passes_the_checks(self):
        import acceptance
        import registry
        path = self.root / "mouth.json"
        place = dict(outline=None, mouth_box=[.4, .4, .1, .1], moving_inside_face=0)
        for face in ({}, {"face": place}):
            path.write_text(json.dumps(dict(metadata=dict(duration=.4, **face), mouthCues=[dict(start=0, end=.4, value="D")])))
            acceptance.Gates({}, {}).measure(registry.PLUGINS["lipsync"], lip, path)

    def test_a_mouth_on_the_apron_fails_the_check_and_the_found_one_passes(self):
        face, _, place = self.figure()
        report, checks = self.step_on(face, [place])
        self.assertEqual(checks, {"timeline": True, "mouth_in_face": True})
        self.assertEqual((report["mouth_by"], report["found_by"], report["own_mouth"]), ("between nose and chin", "points", "none"))
        x, y, w, h = report["mouth_box"]
        self.assertAlmostEqual(x + w / 2, 385 / 768, delta=.002)
        self.assertAlmostEqual(y + h / 2, 353 / 768, delta=.002)
        with Image.open(self.root / "mouths.png") as sheet:
            self.assertEqual(sheet.size, (3 * 512, 512))
        report, checks = self.step_on(face, [place], mouth_box=[.405, .638, .19, .085])     # the box of the failed run
        self.assertEqual(checks, {"timeline": True, "mouth_in_face": False})
        self.assertEqual((report["mouth_by"], report["moving_inside_face"]), ("mouth_box", 0))

    def test_a_laughing_shaded_face_is_reported(self):
        face, _, place = self.figure()
        frame = Image.new("RGBA", (64, 64))
        for was, flat, noted in (("open", False, True), ("open", True, False), ("drawn", False, False)):
            with self.subTest(was=was, flat=flat), patch.object(
                    lip, "face_frames", return_value=(dict.fromkeys("ABCDEFGHX", frame), {"was": was, "flat_colours": flat}, 1.)):
                report, _ = self.step_on(face, [place])
                self.assertEqual("may look painted" in report.get("note", ""), noted)

    def test_a_box_sets_the_place_and_the_face_its_tilt(self):
        face, _, place = self.figure()
        box = [.44, .44, .12, .04]
        found = lip.find_mouth(face, box, find=lambda path, near: {"faces": [dict(place, angle=12.)]})
        self.assertEqual((found["angle"], found["mouth_by"]), (12., "mouth_box"))
        self.assertAlmostEqual(found["width"], .12 * 768)
        report, checks = self.step_on(face, [], mouth_box=box)      # no face known: drawn as asked, nothing to compare with
        self.assertEqual((checks, report["outline"]), ({"timeline": True, "mouth_in_face": True}, None))

    def test_no_face_and_no_box_says_what_to_do(self):
        face, *_ = self.figure()
        with self.assertRaisesRegex(ValueError, "No face was found.*mouth_box.*install"):
            lip.find_mouth(face, find=lambda path, near: {"faces": [], "missing": {"points": "./art install"}})

    def test_mouth_check_rejects_a_card_and_allows_an_unobstructed_chin(self):
        face = self.root / "face.png"
        portrait = Image.new("RGB", (768, 768), "#a0afb2")
        draw = ImageDraw.Draw(portrait)
        draw.ellipse((150, 115, 620, 660), fill="#efbca3")
        draw.rectangle((0, 705, 768, 768), fill="#29496b")
        portrait.save(face)
        box = [.42, .56, .16, .1]
        lip.reject_mouth_obstruction(face, box)
        draw.rectangle((263, 479, 511, 660), fill="#c1e2f7")
        portrait.save(face)
        with self.assertRaisesRegex(ValueError, "card-like rectangle covers the mouth or chin"):
            self.step_on(face, [], mouth_box=box, reject_mouth_obstruction=True)

    def test_painted_lips_can_be_taken_out(self):
        path, picture, place = self.figure(mouth=(355, 347, 415, 359))
        seen = {clear: lip.face_frames(path, dict(place, mouth_by="points"), 768, clear_mouth=clear)[0]["X"] for clear in (False, True)}
        red = lambda im: int((np.abs(np.asarray(im).astype(int) - (0x7a, 0x12, 0x20)).max(2) < 12).sum())  # noqa: E731
        self.assertIsNone(ImageChops.difference(seen[False], picture).getbbox())
        self.assertLess(red(seen[True]), .3 * red(picture))
        self.assertIsNone(ImageChops.difference(seen[True].crop((0, 0, 768, 290)), picture.crop((0, 0, 768, 290))).getbbox())

    def test_preview_reuses_tile_bytes_for_centisecond_frames_and_wraps_after_eight(self):
        shapes = "ABCDEFGHX"
        ends = [2, 3, 6, 8, 13, 15, 16, 18, 73]
        cues = [dict(start=start/100, end=end/100, value=shape)
                for start, end, shape in zip([0, *ends], ends, shapes)]
        stream = io.BytesIO()
        process = Mock(stdin=stream, returncode=0)
        manager = Mock()
        manager.__enter__ = Mock(return_value=process)
        manager.__exit__ = Mock(return_value=None)
        original = ImageDraw.ImageDraw.text
        with (
            patch.object(lip.subprocess, "Popen", return_value=manager) as spawn,
            patch.object(lip.capacity, "threads", return_value=2),
            patch.object(ImageDraw.ImageDraw, "text", autospec=True, side_effect=original) as text,
        ):
            lip.preview(cues, self.root, self.source)
        spawn.assert_called_once_with(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "100x80", "-r", "100",
             "-i", "pipe:0", "-i", str(self.source), "-map", "0:v", "-map", "1:a", *lip.VP9,
             "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "libopus",
             str(self.root / "preview.webm")],
            stdin=subprocess.PIPE)
        expected = b"".join(lip.tile(shape).tobytes() * (end-start)
                            for start, end, shape in zip([0, *ends], ends, shapes))
        self.assertEqual(stream.getvalue(), expected)
        self.assertEqual([call.args[1:] for call in text.call_args_list[9:]],
                         [((100*(i % 8)+4, 80*(i // 8)+4), f"{cue['start']:.2f}s")
                          for i, cue in enumerate(cues)])
        with Image.open(self.root / "preview.png") as preview:
            self.assertEqual((preview.mode, preview.size), ("RGB", (800, 160)))
            self.assertEqual(preview.getpixel((750, 36)), (218, 114, 109))
            self.assertEqual(preview.getpixel((50, 112)), (41, 35, 56))
            self.assertEqual(preview.getpixel((150, 112)), (248, 250, 252))
        process.returncode = 7
        with patch.object(lip.subprocess, "Popen", return_value=manager):
            with self.assertRaisesRegex(ValueError, "^ffmpeg mouth preview failed$"):
                lip.preview(cues, self.root, self.source)

    def test_recognizer_arguments_unicode_transcript_duration_and_error(self):
        detected = dict(metadata=dict(duration=.31), mouthCues=[dict(start=0, end=.31, value="B")])
        def external(command, *, capture_output, text):
            self.assertTrue(capture_output and text)
            self.assertEqual(command[:6], ["fixture-rhubarb", "-f", "json", "-r", "pocketSphinx", "--quiet"])
            self.assertEqual(command[-1], str(self.source))
            if "-d" in command:
                transcript = Path(command[-2])
                self.assertEqual(command[-3], "-d")
                self.assertEqual(transcript.name, "dialogue.txt")
                self.assertEqual(transcript.read_bytes(), "café — one".encode("utf-8"))
            return subprocess.CompletedProcess(command, 0, json.dumps(detected), "")

        with (
            patch.object(lip, "needs", return_value={"commands": ["fixture-rhubarb"]}),
            patch.object(lip.subprocess, "run", side_effect=external) as run,
        ):
            self.assertEqual(lip.recognize(self.step, self.source, .30, self.root, "café — one"), detected)
            self.assertFalse(Path(run.call_args.args[0][-2]).exists())
            self.assertEqual(lip.recognize(self.step, self.source, .31, self.root), detected)
            self.assertEqual(len(run.call_args.args[0]), 7)
            with self.assertRaisesRegex(ValueError, "^Rhubarb duration differs from the WAV$"):
                lip.recognize(self.step, self.source, .298, self.root)
            run.side_effect = None
            run.return_value = subprocess.CompletedProcess([], 2, "", "head" + "x"*995 + "érror")
            with self.assertRaises(ValueError) as raised:
                lip.recognize(self.step, self.source, .31, self.root)
            self.assertEqual(str(raised.exception), "Rhubarb failed: " + "x"*995 + "érror")

    def test_timed_sentences_cut_exact_stereo_samples_and_insert_silence(self):
        rate = 8000
        samples = np.arange(1600, dtype="<i2").reshape(-1, 2)
        transcript = [dict(start=.023, end=.078, text="À un"), dict(start=.078, end=.088, text="two & <more>"),
                      dict(start=.089, end=.1, text="three")]
        expected = [(.023, .078, "À un"), (.078, .088, "two &amp; &lt;more&gt;"), (.089, .1, "three")]
        seen = []
        def recognize(step, source, seconds, dest, line):
            start, end, words = expected[len(seen)]
            self.assertEqual((source.name, step, dest, line), ("segment.wav", self.step, self.root, words))
            with wave.open(str(source), "rb") as wav:
                self.assertEqual(wav.getparams()[:3], (2, 2, rate))
                self.assertEqual(wav.getparams()[4], "NONE")
                self.assertEqual(wav.readframes(wav.getnframes()), samples[round(rate*start):round(rate*end)].tobytes())
                self.assertEqual(seconds, wav.getnframes()/rate)
            seen.append(source)
            return dict(metadata=dict(duration=seconds), mouthCues=[dict(start=0, end=seconds+.001, value="C")])
        with patch.object(lip, "recognize", side_effect=recognize):
            actual = lip.sentences(self.step, samples, rate, transcript, self.root)
        self.assertEqual(actual, dict(metadata=dict(duration=.1), mouthCues=[
            dict(start=0, end=.023, value="X"), dict(start=.023, end=.078, value="C"),
            dict(start=.078, end=.088, value="C"), dict(start=.088, end=.089, value="X"),
            dict(start=.089, end=.1, value="C"),
        ]))
        self.assertTrue(all(not path.exists() for path in seen))
        for transcript in [[dict(start=0, end=.009, text="x")], [dict(start=.05, end=.101, text="x")],
                           [dict(start=0, end=.08, text="x"), dict(start=.06, end=.09, text="x")]]:
            with patch.object(lip, "recognize", return_value={"mouthCues": [dict(start=0, end=.08, value="C")]}):
                with self.assertRaisesRegex(ValueError, "at least 10 ms within the WAV"):
                    lip.sentences(self.step, samples, rate, transcript, self.root)

    def test_fractional_sample_duration_rounds_before_reporting_trailing_silence(self):
        samples = np.zeros((442, 1), dtype="<i2")
        cue = dict(start=0, end=.01, value="D")
        with patch.object(lip, "recognize", return_value={"mouthCues": [cue]}):
            data = lip.sentences(self.step, samples, 44100, [dict(start=0, end=.01, text="x")], self.root)
        self.assertEqual(data, dict(metadata={"duration": .010023}, mouthCues=[
            cue, dict(start=.01, end=.010023, value="X")]))

    def test_wav_entrypoint_exports_reports_and_routes_transcripts_and_preview(self):
        self.write_wav(self.source, np.ones((3200, 1), dtype="<i2") * 90, 8000)
        mouth = dict(metadata=dict(duration=.4), mouthCues=[dict(start=0, end=.4, value="D")])
        with (
            patch.object(lip, "recognize", return_value=mouth) as recognize,
            patch.object(lip, "preview") as preview,
        ):
            path = lip.run({**self.step, "preview": True, "transcript": "Un, deux", "speech_end": .19},
                           self.root, self.root.joinpath, None)
        self.assertEqual(path, self.root / "mouth.json")
        recognize.assert_called_once_with(self.step | dict(preview=True, transcript="Un, deux", speech_end=.19),
                                          self.source, .4, self.root, "Un, deux")
        expected = dict(metadata=dict(duration=.4, speechEnd=.19, soundFile="spoken.wav", recognizer="pocketSphinx"),
                        mouthCues=[dict(start=0, end=.19, value="D"), dict(start=.19, end=.4, value="X")])
        self.assertEqual(path.read_text(encoding="utf-8"), json.dumps(expected, indent=2))
        preview.assert_called_once_with(expected["mouthCues"], self.root, self.source)
        self.assertEqual(lip.measure(self.step, path), {"timeline": True, "mouth_in_face": True})
        (self.root / "cues.json").write_text('[{"start":0.03,"end":0.11,"text":"café"}]', encoding="utf-8")
        with (
            patch.object(lip, "sentences", return_value=expected) as sentences,
            patch.object(lip, "preview") as preview,
        ):
            self.assertEqual(lip.run(self.step | {"cues": "cues.json"}, self.root, self.root.joinpath, None), path)
        args = sentences.call_args.args
        self.assertEqual(args[0], self.step | {"cues": "cues.json"})
        self.assertEqual(args[2:], (8000, [dict(start=.03, end=.11, text="café")], self.root))
        np.testing.assert_array_equal(args[1], np.full((3200, 1), 90))
        preview.assert_not_called()
        self.write_wav(self.source, np.zeros((79, 1), dtype="<i2"), 8000)
        with self.assertRaisesRegex(ValueError, "^Rhubarb needs at least 10 ms of audio$"):
            lip.run(self.step, self.root, self.root.joinpath, None)

    def test_low_level_audio_threshold_tail_merge_and_zero_length_cue(self):
        samples = np.zeros((4000, 1), dtype="<i2")
        samples[480:640] = 1
        data = dict(metadata=dict(duration=.5), mouthCues=[dict(start=0, end=.5, value="F")])
        lip.close_tail(data, samples, 8000)
        self.assertEqual(data, dict(metadata=dict(duration=.5, speechEnd=.18), mouthCues=[
            dict(start=0, end=.18, value="F"), dict(start=.18, end=.5, value="X")]))
        data = dict(metadata=dict(duration=.5), mouthCues=[
            dict(start=0, end=.2, value="D"), dict(start=.2, end=.5, value="X")])
        lip.close_tail(data, samples, 8000, speech_end=.3)
        self.assertEqual(data["mouthCues"], [dict(start=0, end=.2, value="D"), dict(start=.2, end=.5, value="X")])
        data = dict(metadata=dict(duration=.5), mouthCues=[dict(start=0, end=.5, value="A")])
        lip.close_tail(data, samples, 8000, speech_end=.5)
        self.assertEqual(data["mouthCues"], [dict(start=0, end=.5, value="A")])
        path = self.root / "mouth.json"
        data["mouthCues"].append(dict(start=.5, end=.5, value="X"))
        path.write_text(json.dumps(data))
        self.assertEqual(lip.measure(self.step, path), {"timeline": False, "mouth_in_face": True})
