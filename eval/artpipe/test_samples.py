"""The sample report on a private home: recipes, fresh draws, ledger, findings, marks and the page data."""
import http.client
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/dev"), str(ROOT / "tools/artpipe")]
import samples
import samples_choice
import samples_inputs as si
import samples_lead
import samples_pool

RECIPE = {"category": "voice", "look_for": "Words stay clear.", "inputs": {"speech": {"make": "speech"}},
          "steps": [{"id": "sample", "kind": "voicefx", "input": "$speech", "drive": {"$range": [0.0, 4.0]}}],
          "awkward": ["quiet", "long_text"]}


class Home(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        patcher = patch.object(samples, "runtime_home", self.home)  # never the real reports
        patcher.start()
        self.addCleanup(patcher.stop)

    def report(self, name, rows):
        rows = [dict(dict(id=f"{r['kind']}-1", index=0, number=1, category="3d", status="done", findings=[], made={},
                          outputs=[], prepared=[], steps=[], inputs={}, seed=1, awkward=None), **r) for r in rows]
        doc = dict(report=name, seed=1, missing={}, command="", kinds={r["kind"]: dict(category="3d", look_for="") for r in rows})
        samples.write(self.home / "output/samples" / name / "report.json", dict(doc, samples=rows))


class WindowsProcessTests(Home):
    def test_run_starts_without_a_hangup_signal(self):
        signal = SimpleNamespace(SIGTERM=15, SIGINT=2, SIG_IGN=1, getsignal=lambda _: 0, signal=Mock())
        args = SimpleNamespace(action="run", n=1, plan=False, priority=1, tickets=1, on=[], no_gpu=True, jobs=1)
        report = SimpleNamespace(samples={}, meta={"seed": 8, "missing": []})
        with (patch.object(samples, "signal", signal), patch.object(samples, "plan", return_value=(self.home, None)),
              patch.object(samples, "Report", return_value=report), patch.object(samples, "execute") as execute):
            self.assertTrue(samples.command(args)["ok"])
        execute.assert_called_once()
        self.assertEqual([call.args[0] for call in signal.signal.call_args_list], [15, 2])

    def test_windows_cancels_the_tracked_process_tree(self):
        child = Mock(pid=52)
        child.poll.return_value = None
        with patch.object(samples, "os", wraps=os) as windows, patch.object(samples.subprocess, "run") as run:
            windows.name = "nt"
            run.return_value.returncode = 0
            samples.kill(child, force=True)
        command = run.call_args.args[0]
        self.assertEqual(Path(command[0]).name, "taskkill.exe")
        self.assertEqual(command[1:], ["/PID", "52", "/T", "/F"])
        child.kill.assert_not_called()


class RecipeTests(Home):
    def test_every_recipe_follows_the_format_and_draws_safe_words(self):
        errors = {k: r["error"] for k, r in si.load().items() if "error" in r}
        self.assertEqual(errors, {})
        for i in range(300):
            brief = si.Brief(f"words:{i}")
            for name in brief.lists:
                self.assertIsNone(si.UNSAFE.search(brief[name]), brief)

    def test_inpaint_sample_mask_reaches_the_feet_of_tall_central_props(self):
        picture = self.home / "picture.png"
        Image.new("RGB", (1024, 1024), "#808078").save(picture)
        recipe = si.load()["inpaint"]["inputs"]["mask"]
        made = si.makers()["middle"]({**recipe, "on": picture}, random.Random(17), self.home)
        with Image.open(made) as mask:
            self.assertEqual(mask.getpixel((380, 920)), 255)
            self.assertEqual(mask.getpixel((644, 920)), 255)
            self.assertEqual(mask.getpixel((0, 1023)), 0)

    def test_every_inpaint_sample_declares_the_masked_edit_method(self):
        import main

        recipe = si.load()["inpaint"]
        used = samples_choice.counter()
        Image.new("RGB", (64, 64), "blue").save(self.home / "robot.png")
        Image.new("L", (64, 64), 255).save(self.home / "mask.png")
        for index in range(recipe["samples"]):
            sample = dict(kind="inpaint", category="edit", id=f"inpaint-{index + 1}",
                          **si.draw("inpaint", recipe, f"17:inpaint:{index}:0", index))
            samples_choice.name_models(sample, used)
            sample["made"] = {"picture": {"path": "robot.png"}, "mask": {"path": "mask.png"}}
            with patch.object(main, "local", self.home.joinpath):
                result = main.plan(samples.job_of(sample))
            self.assertTrue(result["ok"])
            self.assertEqual(result["steps"][0]["method"], "fill")

    def test_a_case_that_shows_something_else_also_says_so_in_its_prompt(self):
        inputs = {"picture": {"make": "picture", "of": "object", "prompt": "{object}, whole. {style}."}}
        def recipe(change):
            return dict(RECIPE, inputs=inputs, steps=[dict(id="sample", kind="mesh", input="$picture")],
                        awkward=[dict(name="a creature", inputs=dict(picture=change))])
        with self.assertRaisesRegex(ValueError, "keeps the written prompt"):
            si.check("mesh", recipe({"of": "creature"}))
        si.check("mesh", recipe({"of": "creature", "prompt": "{creature}, whole. {style}."}))

    def test_broken_recipes_are_named(self):
        bad = [({"category": "songs"}, "category"), ({"extra": 1}, "unknown fields"),
               ({"steps": [{"id": "sample", "kind": "lathe"}]}, "kind voicefx"),
               ({"steps": [{"id": "sample", "kind": "voicefx", "seed": 4}]}, "seed"),
               ({"steps": [{"id": "sample", "kind": "voicefx", "input": "$voice"}]}, "no input named"),
               ({"steps": [{"id": "sample", "kind": "voicefx", "prompt": "always the same"}]}, "would repeat"),
               ({"steps": [{"id": "sample", "kind": "voicefx", "prompt": "a {sbject}"}]}, "unknown brief word"),
               ({"awkward": ["dark"]}, "no input to act on"), ({"where": ["cloud"]}, "where"), ({"where": ["cpu"]}, "tool itself")]
        for change, reason in bad:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                si.check("voicefx", {**RECIPE, **change})

    def test_drawn_values(self):
        draw = lambda v, i=0: si.expand(v, si.Brief(f"k{i}"), "x")
        self.assertTrue(all(256 <= draw({"$range": [256, 512, 64]}, i) <= 512 and draw({"$range": [256, 512, 64]}, i) % 64 == 0
                            for i in range(40)))
        self.assertEqual({draw({"$range": [1, 3]}, i) for i in range(60)}, {1, 2, 3})
        rows = draw({"$list": {"n": [4, 6], "of": [{"$ramp": [0.0, 1.0]}, {"$range": [2, 9]}]}})
        self.assertEqual((rows[0][0], rows[-1][0]), (0, 1))
        self.assertEqual([r[0] for r in rows], sorted(r[0] for r in rows))
        self.assertEqual({tuple(draw({"a": {"$maybe": 1}}, i)) for i in range(40)}, {(), ("a",)})
        self.assertRegex(draw({"$colour": True}), "^#[0-9A-F]{6}$")

    def test_one_in_three_is_awkward(self):
        cases = [si.draw("voicefx", RECIPE, f"s:{i}", i)["awkward"] for i in range(6)]
        self.assertEqual(cases, [None, None, "quiet", None, None, "long_text"])


class LedgerTests(Home):
    def test_a_replay_repeats_and_a_new_seed_never_does(self):
        path = self.home / "ledger.jsonl"
        first = [si.fresh("voicefx", RECIPE, 5, i, si.Ledger(path)) for i in range(3)]
        self.assertEqual([si.fresh("voicefx", RECIPE, 5, i, si.Ledger(path)) for i in range(3)], first)
        other = si.fresh("voicefx", RECIPE, 6, 0, si.Ledger(path))
        self.assertNotEqual(other["inputs"], first[0]["inputs"])

    def test_known_text_is_refused_and_redrawn(self):
        path = self.home / "ledger.jsonl"
        plain = si.draw("voicefx", RECIPE, "5:voicefx:0:0", 0, si.rng(5, "voicefx").randrange(1000))
        known = {si.text_key(plain["inputs"]["speech"]["text"].upper())}
        again = si.fresh("voicefx", RECIPE, 5, 0, si.Ledger(path, known))
        self.assertEqual(again["attempt"], 1)
        # The corpus may change later. The replay still finds the second draw.
        self.assertEqual(si.fresh("voicefx", RECIPE, 5, 0, si.Ledger(path)), again)
        fixed = dict(RECIPE, inputs={}, steps=[{"id": "sample", "kind": "voicefx"}], awkward=[])
        si.fresh("voicefx", fixed, 1, 0, si.Ledger(path))
        with self.assertRaisesRegex(ValueError, "varies too little"):
            si.fresh("voicefx", fixed, 2, 0, si.Ledger(path))
        fixed["inputs"] = {"sprite": {"make": "shape"}}  # its file is new each time, so equal settings are fine
        for seed in range(3):
            si.fresh("webimage", fixed, seed, 0, si.Ledger(path))

    def test_a_cut_last_line_is_survived(self):
        path = self.home / "ledger.jsonl"
        si.Ledger(path).add(["t:a"], "one")
        with path.open("a") as out:
            out.write('{"key": "t:b", "ow')
        si.Ledger(path).add(["t:c"], "one")
        book = si.Ledger(path)
        self.assertEqual(set(book.rows), {"t:a", "t:c"})
        with self.assertRaises(si.Seen):
            book.add(["t:c"], "two")
        dry = si.Ledger(path, dry=True)
        dry.add(["t:d"], "one")
        self.assertNotIn("t:d", si.Ledger(path).rows)

    def test_corpus_and_battery_count_as_used(self):
        used = si.used_elsewhere(self.home)
        battery = json.loads((ROOT / "eval/artpipe/battery/battery.json").read_text())
        self.assertIn(si.text_key(battery["cases"][0]["job"]["steps"][0]["prompt"]), used)
        self.assertTrue(any(k.startswith("f:") for k in used))


class FindingTests(Home):
    def test_only_partial_mono_loss_is_advisory(self):
        import wavcheck
        row = dict(kind="score", category="music", steps=[dict(id="sample", goal="score")],
                   outputs=["wavcheck.json"], awkward=None)
        pcm = np.array([[1000, 0], [0, 1000], [100, -100]], dtype=np.int16)
        report = wavcheck.analyze_pcm(pcm, 8000)
        self.assertFalse(report["ok"])
        self.assertEqual(report["mono_downmix"]["cancellation_risk"], "moderate")
        path = self.home / "wavcheck.json"
        samples.write(path, report)
        self.assertEqual(samples.inspect(row, self.home), [])
        wide = wavcheck.analyze_pcm(np.array([[1000, -180], [-180, 1000]], dtype=np.int16), 8000)
        self.assertEqual((wide["mono_downmix"]["cancellation_risk"], wide["mono_downmix"]["mono_to_stereo_ratio"] >= .5), ("high", True))
        samples.write(path, wide)
        self.assertEqual(samples.inspect(row, self.home), [])
        for bad in (wavcheck.analyze_pcm(pcm, 8000, loop=True, bpm=120),
                    wavcheck.analyze_pcm(np.array([[1000, -1000]], dtype=np.int16), 8000),
                    dict(report, integrity_ok=False)):
            samples.write(path, bad)
            self.assertTrue(samples.inspect(row, self.home))

    def test_a_discarded_try_of_a_good_result_is_no_finding(self):
        tries = [dict(seed=1, ok=False), dict(seed=2, ok=True)]
        self.assertEqual(list(samples.failed_checks(dict(ok=True, tries=tries))), [])
        self.assertEqual(list(samples.failed_checks(dict(check=dict(ok=True, tries=tries)))), [])
        self.assertTrue(list(samples.failed_checks(dict(ok=False, tries=tries[:1]))))
        self.assertTrue(list(samples.failed_checks(dict(ok=None, tries=tries[:1]))))

    def test_raw_comfy_audio_is_not_a_delivered_take(self):
        import samples_make
        root = self.home / "run/sample"
        root.mkdir(parents=True)
        samples_make._wav(root / "music.wav", np.full(8000, .1), 8000)
        raw = root / "pass-01.flac"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=8000", "-t", "1", str(raw)], check=True)
        report = SimpleNamespace(folder=self.home / "report")
        row = dict(id="music-1", kind="music", steps=[dict(id="sample", kind="music")],
                   category="music", awkward=None, bundle={"sample": ["music.wav"]})
        result = dict(results={"sample": "run/sample/music.wav"})
        def findings():
            row["outputs"], _ = samples.collect(report, row, result)
            return samples.inspect(row, report.folder / "samples/music-1")
        self.assertEqual(findings(), [])
        self.assertTrue(raw.is_file())
        row["bundle"]["sample"].append(raw.name)
        self.assertEqual(findings(), ["pass-01.flac: silent"])
        row["bundle"] = {}
        result["results"]["sample"] = "run/sample/pass-01.flac"
        self.assertEqual(findings(), ["pass-01.flac: silent"])

    def test_planted_faults_are_found_and_clean_files_pass(self):
        import numpy as np
        from PIL import Image
        import samples_make
        step = {"id": "sample", "kind": "x", "width": 64, "height": 64}
        noise = np.random.default_rng(1).integers(0, 255, (64, 64, 3), np.uint8)
        clear = Image.new("RGBA", (64, 64))
        pictures = {"good.png": (Image.fromarray(noise), None), "black.png": (Image.new("RGB", (64, 64)), "black picture"),
                    "flat.png": (Image.new("RGB", (64, 64), "#778899"), "one flat colour"), "clear.png": (clear, "fully transparent"),
                    "size.png": (Image.fromarray(noise[:32]), "wrong size: 64x32")}
        for name, (image, reason) in pictures.items():
            image.save(self.home / name)
            self.check(step, name, reason)
        pictures["black.png"][0].save(self.home / "labels.png")  # numbers of parts, nearly black to the eye
        self.check(step, "labels.png", None)
        self.assertEqual(samples.telling(["out/outside-diff.png", "out/labels.png", "out/retouched.png"])[0], "out/retouched.png")
        t = np.arange(22050) / 22050
        for name, level, reason in (("good.wav", .5, None), ("silent.wav", 0, "silent"), ("loud.wav", 4, "clipped")):
            samples_make._wav(self.home / name, np.sin(t * 2765) * level, 22050)
            self.check({"id": "sample", "seconds": 1}, name, reason)
        self.check({"id": "sample", "seconds": 3}, "good.wav", "wrong length")
        samples_make._wav(self.home / "raw.wav", np.sin(np.arange(66150) / 9) * .5, 22050)  # a loop is cut from a longer take
        row = dict(kind="ambienceloop", inputs={}, made={}, steps=[{"id": "sample", "seconds": 1}], category="sound", awkward=None)
        self.assertEqual(samples.inspect(dict(row, outputs=["raw.wav", "good.wav"]), self.home), [])
        (self.home / "report.json").write_text('{"ok": true, "checks": [{"name": "seam", "pass": false}]}')
        self.check(step, "report.json", "failed check: seam")
        for ok, reason in (("true", None), ("false", "failed check")):  # a mesh before its repair is no fault of the result
            (self.home / "report.json").write_text('{"ok": %s, "stages": [{"stage": "decoded", "ok": false}, {"stage": "repair", "ok": true}]}' % ok)
            self.check(step, "report.json", reason)
        for stages, reason in (('{"stage": "repair", "ok": true}, {"stage": "reduced", "ok": false}', None), ('{"stage": "decoded", "ok": false}', "failed check")):
            (self.home / "stages.json").write_text(f"[{stages}]")
            self.check(step, "stages.json", reason)
        (self.home / "broken.glb").write_bytes(b"glTF")
        self.check(step, "broken.glb", "cannot be read")

    def test_look_sound_judges_native_channels_without_downmix_boost(self):
        import wave
        rate = 48000
        t = np.arange(rate) / rate
        def write_stereo(name, left, right):
            pcm = np.clip(np.rint(np.column_stack([left, right]) * 32767), -32768, 32767).astype("<i2")
            path = self.home / name
            with wave.open(str(path), "wb") as out:
                out.setnchannels(2)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(pcm.tobytes())
            return path

        # Equal correlated stereo at -2.6 dBFS (~0.741 peak) must not clip from a +3 dB mono downmix.
        tone_26db = np.sin(2 * np.pi * 440 * t) * (10 ** (-2.6 / 20))
        sec, found = samples.look_sound(write_stereo("equal_stereo.wav", tone_26db, tone_26db))
        self.assertAlmostEqual(sec, 1.0, places=3)
        self.assertEqual(found, [])

        # Clipping present in one channel only (0.2% > 0.1% limit in L, unclipped in R) must still be reported.
        one_clipped = tone_26db * 0.4
        one_clipped[:96] = 1.0
        _, found = samples.look_sound(write_stereo("left_clipped.wav", one_clipped, tone_26db * 0.3))
        self.assertEqual(len(found), 1, found)
        self.assertIn("clipped:", found[0])

        # Silent only when all channels are silent.
        _, found = samples.look_sound(write_stereo("one_silent_ch.wav", np.zeros(rate), tone_26db * 0.2))
        self.assertEqual(found, [])
        _, found = samples.look_sound(write_stereo("all_silent_ch.wav", np.full(rate, 0.001), np.full(rate, 0.002)))
        self.assertEqual(found, ["silent"])

        # A long header, and one for more than 4 GB, still lead to the samples.
        for name, extra in (("notes.wav", ["-metadata", "comment=" + "x" * 60001]), ("notes.flac", ["-metadata", "comment=" + "x" * 60001]),
                            ("large.wav", ["-rf64", "always"])):
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.home / "equal_stereo.wav"), *extra, str(self.home / name)], check=True)
            self.assertEqual(samples.look_sound(self.home / name), (1.0, []), name)

    def check(self, step, name, reason):
        row = dict(kind="image", inputs={}, made={}, steps=[step], outputs=[name], category="image", awkward=None)
        found = samples.inspect(row, self.home)
        with self.subTest(name=name):
            self.assertEqual(len(found), int(bool(reason)), found)
            self.assertIn(reason or "", " ".join(found))

    def test_makers_write_new_valid_files(self):
        import samples_make
        for name, options, look in (("shape", {}, samples.look_image), ("tone", {}, samples.look_sound), ("shape", {"awkward": "odd_size", "size": [351, 433]}, None)):
            hashes = set()
            for seed in (1, 1, 2):
                out = Path(tempfile.mkdtemp(dir=self.home))
                path = getattr(samples_make, name)(dict(options), random.Random(seed), out)
                hashes.add(si.digest(path))
                if look:
                    result = look(path)
                    self.assertEqual(result[1] if isinstance(result, tuple) else result, [])
                else:
                    self.assertEqual(samples.look_image(path)[0], (351, 433))
            self.assertEqual(len(hashes), 2, name)

    def test_2d_makers_draw_what_their_blocks_need(self):
        made = si.makers()
        for seed in range(4):
            out = Path(tempfile.mkdtemp(dir=self.home))
            alpha = {name: np.asarray(Image.open(made[name]({}, random.Random(seed), out)).convert("RGBA"))
                     for name in ("patch", "inked")}
            self.assertTrue(.01 < (alpha["patch"][..., 0] > 128).mean() < .15)
            inked = alpha["inked"]
            colours, counts = np.unique(inked[inked[..., 3] == 255][:, :3], axis=0, return_counts=True)
            self.assertGreaterEqual((counts > 100).sum(), 8)  # the ink and at least seven flat colours

    def test_marks_of_wear_lie_on_the_object_in_its_own_colours(self):
        base = Image.new("RGBA", (240, 200))
        ImageDraw.Draw(base).ellipse((40, 30, 200, 180), fill=(150, 90, 50, 255))
        base.save(self.home / "base.png")
        solid = np.asarray(base)[..., 3] > 0
        for seed in range(4):
            marks = {}
            for part in ("worn", "cracks", "bite"):
                with Image.open(si.makers()["wear"](dict(on=self.home / "base.png", part=part), random.Random(seed), self.home)) as image:
                    marks[part] = np.asarray(image).astype(int)
                alpha = marks[part][..., 3]
                self.assertEqual(alpha.shape, solid.shape)
                self.assertEqual(alpha[~solid].max(), 0)
                share = (alpha[solid] > 100).mean()
                self.assertTrue(.01 < share < .5, (part, share))
            red, _, blue = (marks["cracks"][..., i][marks["cracks"][..., 3] == 255] for i in range(3))
            self.assertTrue((red >= blue).all() and red.mean() < 100)  # dark brown on brown, no white glass
            from scipy.ndimage import binary_dilation
            self.assertTrue((binary_dilation(marks["bite"][..., 3] > 0, iterations=4) & (marks["cracks"][..., 3] > 0)).any())

    def test_spoken_lines_are_good_english_and_a_cast_line_is_new(self):
        for name, texts in si.words().items():
            for text in texts:
                self.assertNotRegex(text, r"\{_n\}th|\{_ob\}s", name)
        recipe = si.load("cast")["cast"]
        for index in (0, 1):
            for key in range(8):
                anchor, cast = si.draw("cast", recipe, f"line:{key}", index)["steps"]
                self.assertEqual(anchor["text"], cast["transcript"])
                for sentence in cast["lines"][0]["text"].split("."):
                    self.assertTrue(not sentence or sentence.strip() not in anchor["text"], sentence)

    def test_a_recipe_that_wants_a_drawn_picture_gets_no_stock(self):
        row = dict(inputs={"a": {"make": "picture", "of": "scene"}, "b": {"make": "picture", "of": "scene", "from": "new"}})
        samples.from_stock(row)
        self.assertEqual([i["from"] for i in row["inputs"].values()], ["stock", "new"])
        self.assertEqual(si.load("layershadow")["layershadow"]["inputs"]["picture"]["from"], "new")

    def test_the_films_of_a_report_show_different_scenes(self):
        for seed in range(5):
            ledger = si.Ledger(self.home / f"{seed}.jsonl")
            moves = {samples_pool.brief(seed, f"film-{i}", ledger).split(" | ")[1] for i in range(1, 7)}
            self.assertEqual(len(moves), 6)

    def test_a_flaw_lies_inside_the_patch_of_its_picture(self):
        for seed, size in enumerate(((300, 200), (256, 256))):
            Image.effect_noise(size, 40).convert("RGB").save(self.home / "whole.png")
            whole = np.asarray(Image.open(self.home / "whole.png")).astype(int)
            made = {}
            for name in ("flaw", "patch"):  # each input has numbers of its own
                (self.home / name).mkdir(exist_ok=True)
                made[name] = np.asarray(Image.open(si.makers()[name](dict(on=self.home / "whole.png"), random.Random(f"{seed}{name}"), self.home / name))).astype(int)
            changed = np.abs(made["flaw"] - whole).max(axis=2) > 0
            self.assertFalse((changed & (made["patch"] == 0)).any())
            self.assertGreater(changed.sum(), .15 * (made["patch"] > 0).sum())

    def test_a_film_is_cut_to_size_and_a_dropped_thing_lands_on_the_floor(self):
        import samples_make
        folder = self.home / "shots"
        folder.mkdir()
        for i in range(24):
            image = Image.new("RGB", (96, 64), "#406080")
            ImageDraw.Draw(image).rectangle((i * 3, 20, i * 3 + 16, 44), fill="#E0C080")
            image.save(folder / f"{i:04d}.png")
        source = dict(file=str(samples_make.encode(sorted(folder.iterdir()), 16, self.home / "film.mp4")))
        out = Path(tempfile.mkdtemp(dir=self.home))
        self.assertEqual(samples.look_clip(samples_make.film(dict(file=source, seconds=1, fps=12, size=[64, 64]), random.Random(1), out)), [])
        frames = sorted(samples_make.film(dict(file=source, count=6, size=[48, 32]), random.Random(1), out).iterdir())
        self.assertEqual((len(frames), Image.open(frames[0]).size), (6, (48, 32)))
        with self.assertRaisesRegex(ValueError, "without a gap"):
            samples_make.encode([folder / "0000.png", folder / "0002.png"], 16, out / "x.mp4")
        Image.new("RGBA", (60, 60), "#803020").save(self.home / "thing.png")
        Image.new("RGB", (300, 200), "#C8C0B0").save(self.home / "room.png")
        made = samples_make.drop(dict(file=dict(file=str(self.home / "thing.png")), behind=dict(file=str(self.home / "room.png")), size=[160, 120], seconds=2),
                                 random.Random(3), Path(tempfile.mkdtemp(dir=self.home)))
        low = [np.nonzero(np.asarray(Image.open(p).convert("RGB"))[:, 80, 2] < 60)[0].max(initial=0) / 120 for p in sorted((made.parent / "frames").iterdir())]
        self.assertEqual(low[0], 0)  # the first frame is the bare room
        self.assertAlmostEqual(max(low), .93, delta=.02)
        self.assertLess(min(low[int(np.argmax(np.array(low) > .88)):]), .84)  # it bounces

    def test_the_pool_takes_films_from_earlier_runs(self):
        ids = samples_pool.ids
        self.assertNotIn("film-1", ids("any"))
        sample = dict(owner="1:videocut:0", inputs={"a": {"make": "film"}, "b": {"make": "film"}})
        samples_pool.assign(sample, 0)
        names = [spec["subject"] for spec in sample["inputs"].values()]
        self.assertEqual((len(set(names)), {n.split("-")[0] for n in names}), (2, {"film"}))
        self.assertEqual(samples_pool.group_of("guidedvideo", "a windmill"), "film")
        words = si.Brief("x")
        for _ in range(20):
            self.assertEqual(len(words.fill("{film}").split(" | ")), 2)
            words = si.Brief(words.key + "x")
        with self.assertRaises(ValueError):
            samples_pool.pick({"prop-1": {}}, "film-1")


def small_model():
    """A box of 2 x 4 x 6 that moves with one bone, in a clip that lifts it by 3."""
    import samples_models
    points = np.array([[x, y, z] for x in (-1, 1) for y in (10, 14) for z in (0, 6)], "<f4")
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], "<u4")
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0, 1])], bufferViews=[], accessors=[],
               nodes=[dict(name="Bone"), dict(name="Box", mesh=0, skin=0), ], materials=[dict(name="Red")])
    blob = bytearray()

    def add(array, kind, code):
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=array.nbytes))
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]) - 1, componentType=code, count=len(array) if kind != "SCALAR" else array.size, type=kind))
        if kind == "VEC3":
            doc["accessors"][-1].update(min=array.min(0).tolist(), max=array.max(0).tolist())
        blob.extend(array.tobytes())
        return len(doc["accessors"]) - 1
    where = add(points, "VEC3", 5126)
    bones, share = np.zeros((8, 4), "<u2"), np.tile(np.array([1, 0, 0, 0], "<f4"), (8, 1))
    doc["meshes"] = [dict(name="Box", primitives=[dict(attributes=dict(POSITION=where, JOINTS_0=add(bones, "VEC4", 5123), WEIGHTS_0=add(share, "VEC4", 5126)),
                                                       indices=add(faces, "SCALAR", 5125), material=0)])]
    doc["skins"] = [dict(joints=[0], inverseBindMatrices=add(np.eye(4, dtype="<f4").reshape(1, 16), "MAT4", 5126))]
    doc["animations"] = [dict(name=name, channels=[dict(sampler=0, target=dict(node=0, path="translation"))], samplers=[dict(
        input=add(np.array([0, 1], "<f4"), "SCALAR", 5126), output=add(np.array([[0, 0, 0], [0, high, 0]], "<f4"), "VEC3", 5126))])
        for name, high in (("Armature|Walk", 3), ("Jump", 9))]
    return samples_models.write(doc, bytes(blob))


class ModelTests(Home):
    """The free models of models.lock.json. Nothing here goes to the network."""
    def setUp(self):
        super().setUp()
        import samples_make
        import samples_models
        self.pool, self.make = samples_models, samples_make
        self.pool.folder(self.home).mkdir(parents=True)
        for patcher in (patch.object(samples_make, "runtime_home", self.home),
                        patch.object(samples_models, "download", side_effect=AssertionError("no network in tests"))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def put(self, name, **row):
        data = self.pool.form(small_model(), dict(dict(height=2.), **row))
        (self.pool.folder(self.home) / f"{name}.glb").write_bytes(data)
        return data

    def size(self, data):
        p = self.pool.points(*self.pool.read(data))
        return p.min(0), p.max(0)

    def test_every_model_is_pinned_free_and_described(self):
        rows = self.pool.rows()
        self.assertGreaterEqual(len(rows), 60)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertGreaterEqual(sum("rigged" in r["tags"] for r in rows), 12)
        for r in rows:
            with self.subTest(r["id"]):
                self.assertTrue(r["about"] and r["source"].startswith("https://") and r["height"] > 0 and r["triangles"] > 0)
                self.assertRegex(r["sha256"], "^[0-9a-f]{64}$")
                for name, url, size, sha in r["files"]:
                    self.assertFalse(Path(name).is_absolute() or ".." in Path(name).parts)
                    self.assertIn(url.split("/")[2], self.pool.HOSTS)
                    self.assertTrue(url.startswith("https://") and 0 < size <= self.pool.LIMIT)
                    self.assertRegex(sha, "^[0-9a-f]{64}$")
        self.assertEqual(json.loads(self.pool.LOCK.read_text())["license"], "CC0-1.0")

    def test_the_form_is_upright_on_the_ground_in_metres(self):
        low, high = self.size(self.put("box", turn=90))
        np.testing.assert_allclose(low, [-1.5, 0, -.5], atol=1e-4)  # its 6 long side now lies along x, at half its size
        np.testing.assert_allclose(high, [1.5, 2, .5], atol=1e-4)
        doc, blob = self.pool.read(small_model())
        doc["nodes"].insert(0, dict(name="Spare", mesh=0))  # hidden: no scene shows it
        doc["scenes"], doc["skins"][0]["joints"], doc["nodes"][2]["name"] = [dict(nodes=[1, 2])], [1], "Box"
        for clip in doc["animations"]:
            clip["channels"][0]["target"]["node"] = 1
        doc, blob = self.pool.read(self.pool.form(self.pool.write(doc, blob), dict(height=2.)))
        self.assertEqual([n["name"] for n in doc["nodes"]], ["Bone", "Box", "Model"])
        self.assertEqual((doc["skins"][0]["joints"], doc["animations"][0]["channels"][0]["target"]["node"]), ([0], 0))

    def test_a_picked_model_is_a_new_file_and_keeps_one_clip(self):
        self.put("box")
        data = self.make.pooled(dict(id="box", size=1.05, clip="walk"))
        self.assertAlmostEqual(np.ptp(self.pool.points(*self.pool.read(data))[:, 1]), 2.1, 3)
        self.assertEqual([a["name"] for a in self.pool.read(data)[0]["animations"]], ["walk"])
        for share, floor in ((0, 0), (1, 1.5)):  # 3 of 4 units, 2 metres tall
            still = self.pool.still(self.put("box"), "Armature|Walk", share)
            self.assertAlmostEqual(self.size(still)[0][1], floor, 4)
            self.assertFalse({"skins", "animations"} & set(self.pool.read(still)[0]))

    def test_samples_of_a_kind_show_different_models(self):
        for kind, recipe in si.load().items():
            known = si.makers()
            if not any(hasattr(known.get(s["make"]), "models") for s in recipe.get("inputs", {}).values()):
                continue
            for seed in range(3):
                picked = {}
                for i in range(recipe.get("samples", 3)):
                    inputs = si.draw(kind, recipe, f"{seed}:{kind}:{i}", i)["inputs"]
                    own = {n: s for n, s in inputs.items() if "id" in s and "same" not in s}
                    self.assertEqual({s["id"] for s in inputs.values() if "same" in s} - {s["id"] for s in own.values()}, set(), kind)
                    self.assertEqual(len({s["id"] for s in own.values()}), len(own), kind)  # no model twice in a picture
                    for name, spec in own.items():
                        picked.setdefault(name, []).append(spec["id"])
                self.assertTrue(picked)
                self.assertGreater(max(len(set(ids)) / len(ids) for ids in picked.values()), .99, (kind, picked))

    def test_models_that_no_report_showed_come_first(self):
        ids = [row["id"] for row in self.pool.fitting({})]
        used = {i: {"rig"} for i in ids[3:]}
        for i in ids[3:-3]:
            used[i] = {"lod"}
        got = {self.pool.choose({}, random.Random(5), at, 1, taken, used, "lod") for at, taken in ((0, ()), (0, ids[:1]), (0, ids[:2]))}
        self.assertLessEqual(got, set(ids[:3]))
        self.assertIn(self.pool.choose({}, random.Random(5), 0, 1, ids[:3], used, "lod"), ids[-3:])  # shown, but not with this kind

    def test_few_new_models_go_to_all_samples_of_a_kind_first(self):
        ids = [row["id"] for row in self.pool.fitting({"is": ["plain-top"]})]
        old, new = ids[:-3], ids[-3:]
        used = {**{i: {"charfit"} for i in old}, **{i: {"rig"} for i in new}}
        for seed in range(6):
            got = [self.pool.choose({"is": ["plain-top"]}, random.Random(seed), i, 3, (), used, "charfit") for i in range(3)]
            self.assertEqual((len(set(got)), set(got) & set(old)), (3, set()))

    def test_the_report_says_which_model_is_not_new(self):
        ledger = si.Ledger(self.home / "ledger.jsonl", dry=True)
        args = SimpleNamespace(n=1, no_gpu=False)
        recipes = si.load("lod")
        ledger.models = {row["id"]: {"rig", "lod"} for row in self.pool.rows()}
        row = samples.draw_kinds(["lod"], recipes, {"lod"}, 3, ledger, args)[0][0]
        self.assertEqual(row["seen"], {row["inputs"]["model"]["id"]: ["lod", "rig"]})
        ledger.models = {}
        self.assertEqual(samples.draw_kinds(["lod"], recipes, {"lod"}, 3, ledger, args)[0][0]["seen"], {})

    def test_thin_cases_get_thin_models(self):
        thin = {r["id"] for r in self.pool.rows() if "thin" in r["tags"]}
        recipe = si.load("litscene")["litscene"]
        self.assertIn(si.draw("litscene", recipe, "1:litscene:2", 2)["inputs"]["model"]["id"], thin)
        self.assertNotIn(si.draw("litscene", recipe, "1:litscene:0", 0)["inputs"]["model"]["id"], thin)

    def test_takes_of_one_sound_are_not_copies(self):
        recipe = si.load("soundpick")["soundpick"]
        steps = si.draw("soundpick", recipe, "1:soundpick:0", 0)["steps"]
        self.assertEqual(len({s["seed"] for s in steps if s["kind"] == "sfx"}), 3)
        self.assertEqual(len({s["prompt"] for s in steps if "prompt" in s}), 1)

    def test_a_changed_source_file_is_refused(self):
        name = self.pool.rows()[0]["id"]
        with patch.object(self.pool, "download", return_value=b"other"), self.assertRaisesRegex(ValueError, "pinned"):
            self.pool.one(self.home, name)
        self.assertFalse(list(self.pool.folder(self.home).iterdir()))
        with self.assertRaisesRegex(ValueError, "no model fits"):
            self.pool.choose({"of": "person", "is": ["closed", "scan", "food"]}, random.Random(1), 0, 3)


class ResumeTests(Home):
    def planned(self, rows):
        folder = self.home / "output/samples/one"
        rows = [dict(dict(id=f"{r['kind']}-1", index=0, number=1, owner="one", attempt=0, category="audio", status="planned", findings=[], made={},
                          outputs=[], prepared=[], steps=[dict(id="sample", kind=r["kind"])], inputs={}, seed=1, awkward=None), **r)
                for r in rows]
        samples.write(folder / "plan.json", dict(report="one", seed=1, missing={}, command="", kinds={}, samples=rows))
        return folder

    def run_report(self, folder, card, estimates=(), times=()):
        ran = []

        def prepare(report, sample):
            sample["estimate"] = dict(estimates).get(sample["kind"], 1)
            return True

        def run_one(report, sample, limit):
            ran.append(sample["kind"])
            report.finish(sample, "done")

        with patch.object(samples, "prepare", prepare), patch.object(samples, "run_one", run_one), \
             patch.object(samples, "patience", lambda s: 1), patch.object(samples, "usual", lambda home=None: dict(times)), \
             patch.object(samples, "SCRATCH", self.home / "scratch"):
            report = samples.Report(folder)
            samples.execute(report, si.Ledger(self.home / "ledger.jsonl"), card=card, jobs_at_once=1, tickets=1, remote=True)
        return report, ran

    def test_blocks_that_take_the_card_by_themselves_are_card_work(self):
        for step in (dict(kind="depth"), dict(kind="litsprite"), dict(kind="voice", engine="qwen"), dict(kind="light_split"),
                     dict(kind="machine_read"), dict(kind="transcriptalign", device="auto"),
                     dict(kind="dircheck", identity_check=True), dict(kind="textblock", mode="remove", fill="klein"),
                     dict(kind="dialoguebank", engine="qwen")):
            with self.subTest(step):
                self.assertTrue(samples.needs([dict(step, id="a")])[1])
        for step in (dict(kind="litsprite", method="bevel"), dict(kind="voice"), dict(kind="voice", engine="qwen", device="cpu"),
                     dict(kind="light_split", engine="cpu"), dict(kind="machine_read", layout="given"), dict(kind="transcriptalign"),
                     dict(kind="dircheck"), dict(kind="textblock", mode="remove"), dict(kind="voicefx")):
            with self.subTest(step):
                self.assertFalse(samples.needs([dict(step, id="a")])[1])

    def test_a_room_only_the_card_makes_leaves_the_sample_planned(self):
        folder = self.planned([dict(kind="compose", inputs=dict(back=dict(make="room", room="room-0")))])
        with patch.object(samples, "fill_pool", lambda *_: None), patch.object(samples.samples_pool, "load", lambda _: {}), \
             patch.object(samples.si, "makers", lambda: dict(room=None)):
            report, ran = self.run_report(folder, card=False)
        sample = report.samples["compose-1"]
        self.assertEqual((sample["status"], sample["findings"], ran), ("planned", [], []))
        self.assertIn("no room to show", sample["waits"])
        self.assertEqual(list(report.meta["waiting"]["why"]), ["compose-1"])

    def test_short_samples_go_first_long_ones_last_and_nothing_runs_twice(self):
        folder = self.planned([dict(kind=k) for k in ("image", "video", "cutout", "sfx", "trace", "voicefx")])
        with patch.object(samples, "needs", lambda steps: (["cpu"], steps[0]["kind"] not in ("trace", "voicefx"))):
            report, ran = self.run_report(folder, card=True, estimates=dict(cutout=300), times=dict(image=90, trace=9, voicefx=1))
            self.assertEqual([k for k in ran if k in ("trace", "voicefx")], ["voicefx", "trace"])
            card = [k for k in ran if k not in ("trace", "voicefx")]
            self.assertEqual((sorted(card[:2]), sorted(card[2:])), (["sfx", "video"], ["cutout", "image"]))
            self.assertEqual(self.run_report(folder, card=True)[1], [])

    def test_a_stopped_run_ends_its_jobs_and_records_nothing(self):
        tool = self.home / "art"
        tool.write_text('#!/bin/sh\necho $$ > "$(dirname "$0")/pid"\nexec sleep 60\n')
        tool.chmod(0o755)
        script = ("import signal, sys, threading; from pathlib import Path\n"
                  "sys.path[:0] = sys.argv[2:]\nimport samples\n"
                  "samples.code_root = Path(sys.argv[1]); signal.signal(signal.SIGTERM, samples.stop)\n"
                  "def job():\n    samples.art('run'); (samples.code_root / 'recorded').touch()\n"
                  "threading.Thread(target=job).start()\nsignal.pause()\n")
        root = Path(samples.__file__).resolve().parents[2]
        run = subprocess.Popen([sys.executable, "-B", "-c", script, str(self.home), str(root / "tools/dev"), str(root / "tools/artpipe")])
        self.addCleanup(run.kill)
        pid = self.home / "pid"
        for _ in range(300):
            if pid.is_file() and pid.read_text().strip():
                break
            time.sleep(.1)
        run.terminate()
        self.assertEqual(run.wait(40), 143)
        self.assertFalse(Path(f"/proc/{pid.read_text().strip()}").exists())
        self.assertFalse((self.home / "recorded").exists())


class PoolTests(Home):
    def catalog(self, rows):
        import sqlite3
        from PIL import Image, ImageDraw
        (self.home / "data/artpipe").mkdir(parents=True)
        db = sqlite3.connect(self.home / "data/artpipe/catalog.sqlite3")
        db.execute("CREATE TABLE assets (id TEXT, kind TEXT, detail TEXT)")
        for i, (kind, prompt) in enumerate(rows):
            path = self.home / f"output/{i}/pass-01.png"
            path.parent.mkdir(parents=True)
            image = Image.new("RGB", (200, 300), "white")
            ImageDraw.Draw(image).ellipse((50, 60, 150, 280), (i * 9 % 255, 40, 90))
            image.save(path)
            db.execute("INSERT INTO assets VALUES (?,?,?)", (f"r{i}", kind, json.dumps(
                dict(brief=dict(prompt=prompt), files=[dict(path=str(path.relative_to(self.home)))]))))
        db.commit()
        db.close()

    def test_groups_come_from_the_prompt(self):
        import samples_pool as sp
        for kind, prompt, group in (("character", "Full-length view of one bald man in a vest", "character"),
                                    ("prop", "One small round toy robot", "creature"), ("illustration", "A curled fox asleep", "creature"),
                                    ("prop", "A green succulent on white", "plant"), ("icon", "A golden bell", "prop"), ("background", "A tea room", "room"),
                                    ("illustration", "Alpine mountain lake", None), ("illustration", "Head and shoulders of an elderly woman", None)):
            with self.subTest(prompt=prompt):
                self.assertEqual(sp.group_of(kind, prompt), group)

    def test_subjects_are_new_each_report_and_a_bad_cutout_is_replaced(self):
        import samples_pool as sp
        from PIL import Image
        self.catalog([("prop", f"A brass bell number {i}") for i in range(4)])
        ledger, empty = si.Ledger(self.home / "ledger.jsonl"), []

        def run(steps):
            done = {}
            for s in steps:
                image = Image.open(si.code_root / s["input"]).convert("RGBA")
                rgba = np.asarray(image).copy()
                rgba[..., 3] = (rgba[..., 2] < 200) * 255 if empty else 0  # the first job finds nothing
                done[s["id"]] = self.home / f"cut-{len(empty)}-{s['id']}.png"
                Image.fromarray(rgba).save(done[s["id"]])
            empty.append(1)
            return done

        with patch.object(si, "code_root", self.home):
            one = sp.fill(self.home / "a", ["prop-1"], 1, self.home, self.home / "scratch", ledger, run)
            again = sp.fill(self.home / "a", ["prop-1"], 1, self.home, self.home / "scratch", ledger, None)
            two = sp.fill(self.home / "b", ["prop-1", "prop-2", "prop-3"], 2, self.home, self.home / "scratch", ledger, run)
        self.assertEqual(one, again)
        self.assertEqual(Image.open(one["prop-1"]["file"]).size, (101, 221))
        self.assertEqual(len(empty), 3)
        self.assertFalse({v["source"] for v in one.values()} & {v["source"] for v in two.values()})
        self.assertEqual(len(two), 2)  # four pictures: one refused, one used by the first report
        self.assertIn(sp.pick(two, "prop-3")["file"], {v["file"] for v in two.values()})
        with self.assertRaises(ValueError):
            sp.pick(two, "room-1")

    def test_new_subjects_load_each_model_once(self):
        import samples_pool as sp
        from PIL import Image
        drawn, cut = [], []

        def draw(steps):
            drawn.append([s["kind"] for s in steps])
            Image.new("RGB", (64, 40), "teal").save(self.home / "p.png")
            return {s["id"]: self.home / "p.png" for s in steps if s["kind"] == "illustration"}

        names = ["character-1", "film-1", "plant-1", "prop-1", "room-1"]
        with patch.object(si, "code_root", self.home):
            sp.fill(self.home / "a", names, 1, self.home, self.home / "s", si.Ledger(self.home / "l"), lambda s: cut.append(s) or {}, draw)
        self.assertEqual(drawn[:2], [["illustration"] * 5, ["video"]])
        self.assertEqual([(s["id"], s["device"]) for s in cut[0]], [("character-1", "cpu"), ("plant-1", "cpu"), ("prop-1", "cpu")])  # none on the card

    def test_a_new_colour_is_far_from_the_old_one(self):
        for old, near in (("#3B155D", "#7B2FBE"), ("#8F5832", "#E8651A"), ("#1B8040", "#1FA34A")):
            for i in range(20):
                new = si.unlike(si.rng(i), old, "dye")
                self.assertGreater(sum(abs(int(new[k:k + 2], 16) - int(near[k:k + 2], 16)) for k in (1, 3, 5)), 60, (old, new))
        recipe = si.load("meshparts")["meshparts"]
        colours = {si.draw("meshparts", recipe, f"1:meshparts:{i}:0", 0)["steps"][0]["parts"]["Body"]["color"] for i in range(12)}
        self.assertTrue(all(c.startswith("#") for c in colours))
        self.assertGreater(len(colours), 8)

    def test_a_hard_case_without_a_field_makes_no_input_for_it(self):
        recipe = si.load("branching")["branching"]
        self.assertEqual([list(si.draw("branching", recipe, "1:branching:2:0", 2, offset=i)["inputs"]) for i in range(4)], [[], ["spray"], ["spray"], []])

    def test_a_job_waits_for_a_stopped_server(self):
        answers = [dict(ok=False, error="ComfyUI is not running. Start it with ./art comfy start"), dict(ok=True)]
        up = [True, False]
        with patch.object(samples, "art", lambda *_, **__: (answers.pop(0), 0, 1)), patch.object(samples, "PAUSE", 0), \
             patch.object(samples, "server_answers", up.pop):
            self.assertEqual(samples.run_job("j", 1, 5)[0], {"ok": True})
        self.assertEqual(up, [])
        broken = (dict(ok=False, error="no face found"), 1, 1)
        with patch.object(samples, "art", lambda *_, **__: broken):
            self.assertIs(samples.run_job("j", 1, 5), broken)

    def test_shared_pictures_go_first_in_the_queue(self):
        asked = []

        def fill(folder, names, seed, home, scratch, ledger, run, draw):
            for kind in ("illustration", "video"):
                draw([dict(id="a", kind=kind)])
            return {}

        report = SimpleNamespace(scratch=self.home, folder=self.home, pool={}, meta={"seed": 1})
        with patch.object(samples.samples_pool, "fill", fill), patch.object(samples, "art", lambda *a, **_: asked.append(a[-1]) or ({}, 0, 0)):
            samples.fill_pool(report, ["film-1"], None, True)
        self.assertEqual(asked, ["2", "1"])

    def test_a_picture_without_a_clean_cutout_gets_a_new_brief_and_nobody_judges_it(self):
        import samples_pool as sp
        from PIL import Image
        asked, clean = [], iter([False, True])

        def draw(steps):
            asked.append([s["prompt"] for s in steps])
            Image.new("RGB", (64, 40), "teal").save(self.home / "prop.png")
            return {s["id"]: self.home / "prop.png" for s in steps}

        def trim(path, target, old):
            if ok := next(clean):
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.open(path).save(target)
            return ok

        with patch.object(sp, "trim", trim), patch.object(si, "code_root", self.home):
            found = sp.fill(self.home / "a", ["prop-1"], 1, self.home, self.home / "scratch", si.Ledger(self.home / "l"),
                            lambda steps: {s["id"]: self.home / "prop.png" for s in steps}, draw)
            self.assertEqual((len(asked), found["prop-1"]["prompt"].split(" | ")[0]), (2, asked[1][0]))
            self.assertNotEqual(*asked)
            clean = iter([False, True])      # a run that was cut off keeps its pictures
            again = sp.fill(self.home / "b", ["prop-1"], 1, self.home, self.home / "scratch", si.Ledger(self.home / "l"),
                            lambda steps: {s["id"]: self.home / "prop.png" for s in steps}, self.fail)
        self.assertEqual(again["prop-1"]["prompt"].split(" | ")[0], asked[1][0])

    def test_cutouts_with_a_rim_or_loose_pieces_are_refused(self):
        import samples_pool as sp
        from PIL import Image, ImageDraw
        source, target = Image.new("RGB", (300, 300), "white"), self.home / "t.png"
        ImageDraw.Draw(source).ellipse((80, 40, 220, 260), "navy")
        source.save(self.home / "s.png")
        for name, shapes, good in (("clean", [(80, 40, 220, 260)], True), ("rim", [(60, 20, 240, 280)], False),
                                   ("pieces", [(80, 40, 220, 260), (10, 10, 60, 60)], False)):
            with self.subTest(name=name):
                mask = Image.new("L", source.size)
                for box in shapes:
                    ImageDraw.Draw(mask).ellipse(box, 255)
                cut = source.convert("RGBA")
                cut.putalpha(mask)
                cut.save(self.home / "c.png")
                self.assertEqual(sp.trim(self.home / "c.png", target, self.home / "s.png"), good)

    def test_a_sample_shows_different_subjects(self):
        import samples_pool as sp
        sample = dict(owner="1:layers:0", inputs={n: dict(make="subject", of="prop") for n in "abc"})
        sp.assign(sample, 0)
        self.assertEqual(len({i["subject"] for i in sample["inputs"].values()}), 3)

    def test_two_clips_can_show_one_figure(self):
        import samples_inputs as si
        import samples_pool as sp
        recipe = si.load("transition")["transition"]
        for turn in range(8):
            sample = dict(owner="1:transition:0", **si.draw("transition", recipe, f"pair:{turn}", turn))
            sp.assign(sample, turn)
            one, two = sample["inputs"]["one"], sample["inputs"]["two"]
            self.assertEqual((one["subject"], one["flip"], one["size"]), (two["subject"], two["flip"], two["size"]))
            self.assertNotEqual(one["move"], two["move"])
        broken = dict(recipe, inputs=dict(recipe["inputs"], one=dict(recipe["inputs"]["one"], **{"as": "two"})))
        with self.assertRaisesRegex(ValueError, "earlier input"):
            si.check("transition", broken)

    def test_recipes_show_what_the_block_is_for(self):
        import samples_inputs as si
        for i in range(12):
            flow = si.draw("surfaceflow", si.load("surfaceflow")["surfaceflow"], f"flow:{i}", 0)
            self.assertFalse(flow["inputs"])  # a repeating material streams, not a picture of a place
            scene = si.draw("scene3d", si.load("scene3d")["scene3d"], f"scene:{i}", 0)["steps"][0]
            self.assertEqual(scene["place"][0]["name"], "room")
            for row in scene["place"][1:]:
                self.assertTrue(abs(row["at"][0]) < 1.8 and abs(row["at"][-1]) < 1.4, row)  # inside the two walls
            self.assertEqual({row["model"] for row in scene["place"]}, set(range(len(scene["models"]))))

    def test_doll_parts_fit_and_partners_touch(self):
        from PIL import Image
        import samples_inputs as si
        makers, recipe = si.makers(), si.load("modsprite")["modsprite"]
        self.assertEqual({spec["make"] for spec in recipe["inputs"].values()}, {"doll"})
        box = {}
        for part in ("body", "shirt", "hat"):
            for seed in range(4):
                out = Path(tempfile.mkdtemp(dir=self.home))
                box[part] = Image.open(makers["doll"]({"part": part}, random.Random(seed), out)).getchannel("A").getbbox()
                self.assertTrue(0 < box[part][0] and box[part][2] < 256 and box[part][3] < 256, (part, box[part]))
            self.assertLess(abs(box[part][0] + box[part][2] - 256), 20, part)
        self.assertTrue(box["hat"][3] < 72 and box["shirt"][1] > 95)
        art = Image.new("RGBA", (120, 300), (200, 60, 30, 255))
        art.save(self.home / "art.png")
        for i in range(6):
            pair = si.draw("pairedanim", si.load("pairedanim")["pairedanim"], f"pair:{i}", i)
            alpha = []
            for name in ("one", "two"):
                out = Path(tempfile.mkdtemp(dir=self.home))
                made = makers["frames"](dict(pair["inputs"][name], file=dict(file=str(self.home / "art.png"), group="character")), random.Random(i), out)
                alpha.append([np.asarray(Image.open(p))[..., 3] for p in sorted(made.iterdir())])
            for key in pair["steps"][-1]["contacts"]:
                for frames, frame, (x, y), edge in zip(alpha, (key["a"], key["b"]), key["points"][0], (0, -1)):
                    h, w = frames[frame].shape
                    rows = np.nonzero(frames[frame][:, int(x * w)])[0]
                    self.assertLess(abs(rows[edge] - y * h), .05 * h)  # the top of one meets the feet of the other

    def test_the_sample_cape_hangs(self):
        import registry
        import samples_inputs as si
        for i in range(4):
            out = Path(tempfile.mkdtemp(dir=self.home))
            step = si.draw("secmotion", si.load("secmotion")["secmotion"], f"cape:{i}", i)["steps"][0]
            registry.run_module("secmotion").run(registry.normalize(dict(step, seed=1)), out, None, None)
            links = step["springs"][0]["links"] * step["springs"][0]["link_length"]
            for frame in json.loads((out / "clip.json").read_text())["frames"]:
                cape = frame["springs"]["cape"]
                self.assertGreater(cape[-1]["tip_y"] - cape[0]["y"], .7 * links)

    def test_multiview_gets_a_cut_out_subject(self):
        import samples_inputs as si
        for i in range(3):  # a painted ground would be turned along with the subject
            steps = si.draw("multiview", si.load("multiview")["multiview"], f"views:{i}", i)["steps"]
            views = next(s for s in steps if s["kind"] == "multiview")
            self.assertIn(views["input"], ["@" + s["id"] for s in steps if s["kind"] == "cutout"])

    def test_a_subject_moves_and_stays_whole(self):
        import samples_make
        from PIL import Image, ImageDraw
        art = Image.new("RGBA", (120, 300), (0, 0, 0, 0))
        ImageDraw.Draw(art).ellipse((0, 0, 119, 299), (200, 60, 30, 255))
        art.save(self.home / "art.png")
        entry = dict(file=str(self.home / "art.png"), group="character")
        for seed in range(6):
            out = Path(tempfile.mkdtemp(dir=self.home))
            frames = [np.asarray(Image.open(p)) for p in sorted(samples_make.frames(dict(file=entry, count=8, size=[160, 160]), random.Random(seed), out).iterdir())]
            self.assertGreater(max(np.abs(f.astype(int) - frames[0]).mean() for f in frames), .5)
            for f in frames:
                self.assertFalse(f[[0, -1], :, 3].any() or f[:, [0, -1], 3].any(), seed)

    def test_a_clip_in_a_room_has_the_room_behind_and_a_panning_camera(self):
        import samples_make
        import samples_pool as sp
        from PIL import Image
        spec = dict(make="clip", fps=12, seconds=1.25, size=[320, 240], background="room")
        sample = dict(owner="1:videofill:0", inputs={"clip": dict(spec)})
        sp.assign(sample, 0)
        self.assertIn("room", sample["inputs"]["clip"])
        Image.new("RGBA", (40, 100), (200, 60, 30, 255)).save(self.home / "art.png")
        stripes = np.zeros((240, 640, 3), np.uint8)
        stripes[:, (np.arange(640) // 40) % 2 == 0] = 255
        Image.fromarray(stripes).save(self.home / "room.png")
        shown = dict(sample["inputs"]["clip"], file=dict(file=str(self.home / "art.png"), group="character"),
                     behind=dict(file=str(self.home / "room.png"), group="room"), count=6)
        out = Path(tempfile.mkdtemp(dir=self.home))
        found = [np.asarray(Image.open(p).convert("RGB"))[4].astype(int) for p in sorted(samples_make.frames(dict(shown, background="drawn"), random.Random(1), out).iterdir())]
        self.assertGreater(found[0].std(), 100)
        self.assertGreater(np.abs(found[-1] - found[0]).mean(), 60)

    def test_the_moving_picture_kinds_ask_a_living_subject_to_move(self):
        recipes = si.load()
        for i in range(40):
            for kind in ("video", "guidedvideo"):
                drawn = si.draw(kind, recipes[kind], f"moving:{i}", i)
                step = next(s for s in drawn["steps"] if s["id"] == "sample")
                if drawn["awkward"] == "camera move":  # there the view moves, through a place without people
                    self.assertIn("no people", drawn["inputs"]["first"]["prompt"])
                    continue
                self.assertTrue(step["prompt"].startswith(drawn["words"]["actor"]), step["prompt"])
                if kind == "guidedvideo":  # the picture shows who is asked to move
                    self.assertTrue(drawn["inputs"]["first"]["prompt"].startswith(drawn["words"]["actor"]))

    def test_grids_and_known_figures_are_refused(self):
        from PIL import Image
        r = np.random.default_rng(1)
        photo = np.kron(r.integers(60, 200, (16, 16, 3)), np.ones((32, 32, 1))).astype("uint8")
        photo = photo + r.integers(0, 40, photo.shape, dtype="uint8")
        grid = photo.copy()
        grid[:, 250:262] = grid[250:262] = 255
        for name, a in (("photo", photo), ("grid", grid)):
            Image.fromarray(a).save(self.home / f"{name}.png")
        self.assertTrue(si.sheet_like(self.home / "grid.png"))
        self.assertFalse(si.sheet_like(self.home / "photo.png"))
        self.assertTrue(si.NO_PICTURE.search("a comparison grid of samplers"))
        self.assertTrue(si.KNOWN.search("a cat as darth vader"))


class StockTests(unittest.TestCase):
    def test_a_stock_prompt_with_a_figure_is_left_out(self):
        for prompt in ("landscape shot of a forest ((female), a creative genius wearing gold", "Two aliens whispering by a lake", "a mermaid at the beach",
                       "a castle and a red-haired sorceress", "a fisherman in a boat", "street with two girls"):
            self.assertTrue(si.PEOPLE.search(prompt) or si.UNSAFE.search(prompt), prompt)
        for prompt in ("A watercolor painting of a lighthouse at a moonlit beach", "a wolf in a desert canyon", "a cozy living room with a teapot"):
            self.assertFalse(si.PEOPLE.search(prompt), prompt)

    def test_a_stock_prompt_after_a_named_artist_is_left_out(self):
        for prompt in ("a small town, bold strokes, inspired by Henri Matisse", "a harbour, art by Ivan de Jongh", "a tram, in the style of Ron Miller", "sunflowers, van gogh"):
            self.assertTrue(si.ARTIST.search(prompt), prompt)
        for prompt in ("a hut by the sea", "a barn lit by Sunset light", "By the river, a mill", "a road by a mountain, style of old maps"):
            self.assertFalse(si.ARTIST.search(prompt), prompt)


class UnsafeStockTests(Home):
    def test_stock_database_is_selected_from_the_configured_installation(self):
        report = SimpleNamespace(scratch=self.home)
        sample = {"id": "case", "owner": "1:depth:0"}
        stock = self.home / "stock.sqlite3"
        missing = FileNotFoundError("fixture database")
        with patch.dict(os.environ, {"ARTPIPE_DEV_ROOT": "", "ARTPIPE_SAMPLE_STOCK": ""}):
            with self.assertRaisesRegex(ValueError, "Set ARTPIPE_SAMPLE_STOCK"):
                samples.make_stock(report, sample, "source", {}, None)
            os.environ["ARTPIPE_DEV_ROOT"] = str(self.home)
            with patch.object(si, "stock", side_effect=missing) as select, self.assertRaises(FileNotFoundError):
                samples.make_stock(report, sample, "source", {}, None)
            select.assert_called_once_with(self.home / "tmp/unliked/families.sqlite3", self.home, None, sample["owner"])
            os.environ["ARTPIPE_SAMPLE_STOCK"] = str(stock)
            with patch.object(si, "stock", side_effect=missing) as select, self.assertRaises(FileNotFoundError):
                samples.make_stock(report, sample, "source", {}, None)
            select.assert_called_once_with(stock, self.home, None, sample["owner"])

    def test_a_stock_picture_the_rules_refuse_today_is_replaced(self):
        import sqlite3
        (self.home / "output/review/unliked_sweep").mkdir(parents=True)
        with sqlite3.connect(self.home / "stock.sqlite3") as db:
            db.execute("CREATE TABLE candidates(id INTEGER, tier TEXT, file TEXT, sha256 TEXT, record TEXT)")
            for i, prompt in enumerate(("a forest path and a woman in gold", "a lighthouse at the sea in the evening")):
                Image.effect_noise((64, 64), 9).save(self.home / f"output/review/unliked_sweep/{i}.png")
                db.execute("INSERT INTO candidates VALUES(?,?,?,?,?)", (i + 1, "unliked", f"{i}.png", f"sha{i}", json.dumps(dict(prompt=prompt, nsfw_level="None"))))
        ledger = si.Ledger(self.home / "ledger.jsonl")
        ledger.add(["f:sha0"], "1:depth:0", {"stock": 1})
        self.assertEqual(si.stock(self.home / "stock.sqlite3", self.home, ledger, "1:depth:0")[2], 2)
        self.assertEqual(si.stock(self.home / "stock.sqlite3", self.home, ledger, "1:depth:0")[2], 2)  # and stays


class PageTests(Home):
    def test_the_most_telling_file_comes_first(self):
        for names, show, first in ((["out/damage.json", "out/intact/0/mask.png", "out/broken/0/albedo.png"], ["broken/*/albedo.png"], "out/broken/0/albedo.png"),
                                   (["out/a.json", "out/atlas.png", "out/preview.webp"], (), "out/preview.webp"), (["out/ao.png", "out/albedo.png"], (), "out/albedo.png"),
                                   (["out/x.json", "out/voice.wav"], (), "out/voice.wav"), (["out/base.png", "out/prop.glb"], (), "out/prop.glb")):
            with self.subTest(first=first):
                self.assertEqual(samples.telling(names, show)[0], first)

    def test_deep_maps_are_stretched_and_a_green_edge_is_found(self):
        from PIL import Image, ImageDraw
        Image.fromarray(np.linspace(900, 1400, 4096).reshape(64, 64).astype(np.uint16)).save(self.home / "h.png")
        shown = np.asarray(Image.open(samples.stretched(self.home / "h.png")))
        self.assertEqual((shown.min(), shown.max(), shown.dtype), (0, 255, np.uint8))
        for name, rim, body, found in (("green edge", (20, 220, 30), "navy", True), ("clean", "navy", "navy", False), ("green all over", "green", "green", False)):
            with self.subTest(name=name):
                image = Image.new("RGBA", (200, 200))
                ImageDraw.Draw(image).ellipse((40, 40, 160, 160), body, rim, 2)
                image.save(self.home / "c.png")
                self.assertIsNone(samples.stretched(self.home / "c.png"))
                self.assertEqual(samples.ground_rim(self.home / "c.png", (0, 255, 0)), found)

    def test_before_and_after_lead_and_tiny_pictures_come_last(self):
        from PIL import Image
        for name, size in (("in/picture.png", (40, 20)), ("out/recoloured.png", (40, 20)), ("out/preview.png", (1, 1))):
            (self.home / name).parent.mkdir(exist_ok=True)
            Image.new("RGB", size, "red").save(self.home / name)
        names = ["out/recoloured.png", "out/preview.png"]
        row = dict(kind="recolour", outputs=names, prepared=[], tiny=samples.tiny(self.home, names))
        self.assertIsNone(samples.lead(self.home, row, dict(lead=[{"file": "in/picture.png", "say": "before"}, {"file": "recol*.png", "say": "after"}])))
        with Image.open(self.home / "lead.webp") as image:
            self.assertEqual((image.width, image.height > 480, row["lead"]["size"][0]), (960 * 2 + 14 if 960 * 2 + 14 < 1560 else 960, True, image.width))
        self.assertIsNone(samples.lead(self.home, row, {}))  # without a lead: what went in and what came out
        self.assertIsNone(samples.lead(self.home, row, dict(lead=["in/picture.png", {"file": "layers/*shadow*.png", "maybe": True}])))
        self.assertIn("no file matches in/none.png", samples.lead(self.home, row, dict(lead=["in/none.png"])))
        self.assertNotIn("lead", row)
        last = samples.tiny(self.home, names)
        self.assertEqual(samples.telling(names, (), last), ["out/recoloured.png", "out/preview.png"])

    def test_lead_parts_play_tint_and_enlarge_without_smoothing(self):
        import samples_lead as sl
        from PIL import Image
        for bad, reason in (([], "list of parts"), ([{"say": "x"}], "has file"), ([{"file": "a", "all": "2"}], "all must be int"), ([{"file": "a", "by": "b"}], "by needs play")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                sl.check(bad)
        (self.home / "out").mkdir()
        sheet = Image.new("RGBA", (8, 4), "red")
        sheet.paste("blue", (4, 0, 8, 4))
        sheet.save(self.home / "out/atlas.png")
        boxes = [dict(frame=dict(x=x, y=0, w=4, h=4)) for x in (0, 4)]
        (self.home / "out/atlas.json").write_text(json.dumps(dict(frames=boxes)))
        got = sl.make(self.home, [{"file": "atlas.png", "play": 6, "by": "atlas.json"}], ["out/atlas.png", "out/atlas.json"])
        with Image.open(self.home / got["file"]) as image:
            self.assertEqual((image.n_frames, image.size), (2, (640, 640)))
        later = sl.make(self.home, [{"file": "atlas.png", "play": 6, "by": "atlas.json", "at": .5}], ["out/atlas.png", "out/atlas.json"])
        with Image.open(self.home / later["file"]) as image:
            first = np.asarray(image.convert("RGB")).mean((0, 1))
        self.assertGreater(first[2], first[0])  # it starts with the blue half
        [join] = sl.shaped([sheet], {"crop": [.75, 0, .5, 1]})  # past the right edge comes the left one
        self.assertEqual((join.size, join.getpixel((0, 0))[:3], join.getpixel((3, 0))[:3]), ((4, 4), (0, 0, 255), (255, 0, 0)))
        files = ["in/model.glb", "out/model.glb", "out/look.glb", "step/model.glb"]
        self.assertEqual(sl.matches("*.glb", files), files[1:])
        self.assertEqual(sl.matches("in/*.glb", files), files[:1])
        with self.assertRaisesRegex(ValueError, "no file matches hat.glb"):
            sl.part_frames({"file": "look.glb", "with": "hat.glb"}, files, self.home, self.home, 480, [])
        jobs = []
        sl.part_frames({"file": "look.glb", "over": "in/model.glb", "at": .5, "clip": "Go"}, files, self.home, self.home, 480, jobs)
        self.assertEqual((jobs[0]["over"], jobs[0]["at"], jobs[0]["clip"], jobs[0].get("frames")), ([str(self.home / "in/model.glb")], .5, "Go", None))
        self.assertEqual(sl.rects(dict(uvs=[[0, 0, .5, 1]], origin="bottom-left"), (8, 4)), [[0, 0, 4, 4]])
        mask = Image.new("RGBA", (8, 4), "black")
        mask.paste("white", (0, 0, 4, 4))
        tinted = np.asarray(sl.tint(Image.new("RGBA", (8, 4), "grey"), [mask])).astype(int)
        self.assertGreater(tinted[0, 0, 0] - tinted[0, 0, 2], 60)
        self.assertLess(np.ptp(tinted[0, 7, :3]), 4)
        self.assertEqual({*sl.fitted([sheet], 480, "light")[0].getdata()}, {(255, 0, 0), (0, 0, 255)})

    def test_colours_are_natural_and_fields_can_belong_together(self):
        for family in si.COLOURS:
            r, g, b = si.colour(random.Random(family), family)
            self.assertTrue(all(0 <= v <= 255 for v in (r, g, b)))
        step = si.expand({"a": 1, "$with": {"$pick": [{"b": 2, "c": 2}, {"b": 3, "c": 3}]}}, si.Brief("k"), "x")
        self.assertEqual((step["a"], step["b"]), (1, step["c"]))

    def test_the_hard_case_is_the_last_sample(self):
        cases = lambda n: [bool(si.draw("voicefx", dict(RECIPE, samples=n), f"s:{i}", i)["awkward"]) for i in range(n)]
        self.assertEqual([cases(1), cases(2), cases(3)], [[False], [False, True], [False, False, True]])

    def test_say_reads_the_report_file(self):
        (self.home / "r.json").write_text(json.dumps(dict(ok=True, bad=[], n=1, takes=[dict(d=2.0041), dict(d=0)])))
        self.assertEqual(samples.sentence("{ok} {n} {bad} {#takes} {takes.0.d} {takes.1.d} {no.way}", self.home, ["r.json"]), "yes 1 none 2 2 0 not given")
        self.assertEqual(samples.sentence("{takes.*.d}", self.home, ["r.json"]), "2")
        (self.home / "c.ttml").write_text("<p>Hello <b>there</b></p>")
        self.assertEqual(samples.sentence("Says: {text}", self.home, ["r.json", "c.ttml"]), "Says: Hello there")

    def test_page_check_names_broken_pages(self):
        import samples_page
        good = dict(ready="1", images=1, broken=[], empty=[], wide=False)
        doc = dict(report="r", samples=[dict(id="a-1", category="3d", status="done"), dict(id="b-1", category="3d", status="planned")])
        for change, ok in (({}, True), (dict(ready=None), False), (dict(broken=["x.png"]), False), (dict(empty=["b-1"]), True), (dict(empty=["a-1"]), False)):
            with self.subTest(change=change), patch.object(samples_page, "look", return_value={"3d": {**good, **change}}):
                self.assertEqual(samples_page.check(doc, "", 412, self.home)["ok"], ok)


class RunTests(Home):
    def test_one_failure_never_stops_the_rest_and_resume_runs_only_what_is_left(self):
        calls = []

        def art(*args, env=None, limit=0):
            if args[0] == "plan":
                return {"ok": True, "needs": ["blender"], "bundle": {"sample": ["a.txt"]}, "estimated_seconds": 1}, 0, .1
            doc = json.loads(Path(args[1]).read_text())
            calls.append(doc["name"])
            if doc["name"].endswith("-1"):
                refused = self.home / "output/artpipe/refused/sample/b.txt"
                refused.parent.mkdir(parents=True, exist_ok=True)
                refused.write_text("x")
                return {"ok": False, "error": "sample: exploded", "manifest": "output/artpipe/refused/manifest.json"}, 1, .1
            made = self.home / "output/artpipe" / doc["name"] / "sample/a.txt"
            made.parent.mkdir(parents=True, exist_ok=True)
            made.write_text("x")
            return {"ok": True, "results": {"sample": made.relative_to(self.home).as_posix()}, "manifest": "m"}, 0, .1

        fake = dict(RECIPE, inputs={}, awkward=[], steps=[{"id": "sample", "kind": "voicefx", "drive": {"$range": [0.0, 4.0]}}])
        with (patch.object(samples, "runtime_home", self.home), patch.object(samples, "SCRATCH", self.home / "scratch"),
              patch.object(samples, "art", art), patch.object(samples, "blocks", lambda recipes=(): ["voicefx", "terrain"]),
              patch.object(samples, "say"), patch.object(si, "load", lambda: {"voicefx": fake}),
              patch.object(samples, "base", lambda home=None: self.home / "output/samples")):
            args = SimpleNamespace(seed=3, only=[], category=None, n=None, plan=False, no_gpu=False, leave=["terrain"], add=["terrain"])
            folder, ledger = samples.plan(args)
            samples.execute(samples.Report(folder), ledger)
            doc = samples.view(self.home)
            self.assertEqual(sorted(s["status"] for s in doc["samples"]), ["done", "done", "failed"])
            self.assertEqual(doc["samples"][0]["findings"], ["failed: sample: exploded"])
            self.assertEqual(json.loads((folder / "samples/voicefx-1/sample.json").read_text())["outputs"], ["out/b.txt"])  # to judge the refusal
            self.assertEqual(doc["missing"], {"terrain": samples.LEFT})
            self.assertTrue(all(s["version"] for s in doc["samples"]))
            path = folder / "samples/voicefx-2/sample.json"
            samples.write(path, dict(json.loads(path.read_text()), status="planned"))
            calls.clear()
            samples.execute(samples.Report(folder), ledger)
            self.assertEqual(calls, ["samples-voicefx-2"])
            calls.clear()
            later = dict(fake, steps=[{"id": "sample", "kind": "voicefx", "drive": {"$range": [5.0, 9.0]}}])
            with patch.object(si, "load", lambda: {"voicefx": fake, "terrain": later}), patch.object(samples, "version", lambda: "later"):
                samples.add(folder, args, ledger)
                samples.execute(samples.Report(folder), ledger)
                samples.add(folder, args, ledger)  # again: the first ones move away
                samples.execute(samples.Report(folder), ledger)
            self.assertEqual(len(list((folder / "earlier").iterdir())), 3)
            doc = samples.view(self.home)
            self.assertEqual((sorted(calls), doc["missing"]), (sorted([f"samples-terrain-{i}" for i in (1, 2, 3)] * 2), {}))
            self.assertEqual({s["version"] == "later" for s in doc["samples"] if s["kind"] == "terrain"}, {True})
            self.assertEqual({s["version"] == "later" for s in doc["samples"] if s["kind"] == "voicefx"}, {False})

    def test_models_load_as_rarely_as_possible(self):
        rows = [dict(id=f"{k}-{i}", kind=k, needs=n) for i in (1, 2) for k, n in (
            ("a", ["comfy/sdxl"]), ("b", ["comfy/klein", "comfy/cutout"]), ("c", ["comfy/cutout"]), ("d", ["comfy/klein"]), ("e", []))]
        self.assertEqual([r["kind"] for r in samples.by_model(rows)], list("ddbbccaaee"))

    def test_without_the_card_gpu_kinds_wait(self):
        row = dict(kind="x", findings=[], made={}, outputs=[], prepared=[], seed=1, awkward=None, steps=[], number=1, index=0, status="planned")
        folder = self.home / "output/samples/20260101-000000-s1"
        picture = {"p": {"make": "picture", "prompt": "a", "size": [64, 64]}}
        samples.write(folder / "plan.json", dict(report=folder.name, samples=[
            dict(row, id="x-1", inputs=picture, steps=[{"id": "sample", "kind": "lathe"}]),
            dict(row, id="y-1", kind="y", inputs={}, steps=[{"id": "sample", "kind": "lathe"}]),
            dict(row, id="z-1", kind="z", inputs={}, steps=[{"id": "sample", "kind": "segment", "input": "a.png"}])]))
        report, ran = samples.Report(folder), []
        with (patch.object(samples, "say"), patch.object(samples, "prepare", return_value=True),
              patch.object(samples, "run_one", lambda r, s, limit: (ran.append(s["id"]), r.finish(s, "done")))):
            samples.execute(report, None, card=False)
        self.assertEqual((ran, report.meta["waiting"]), (["y-1"], dict(samples=2, input_pictures=1, kinds=["x", "z"])))

    def test_parallel_batches_write_only_inside_their_own_checkout(self):
        shared = self.home / "output/samples"
        neighbours = [shared / f"samples-{i}/report.json" for i in range(3)]
        for path in neighbours:
            samples.write(path, {"running": True})
        with (patch.object(samples, "base", return_value=shared), patch.object(samples, "CARD_LIMIT"),
              patch.object(samples, "SERVER_WAIT"), patch.object(samples, "execute",
                    lambda report, *a, **kw: samples.write(report.folder / "report.json", report.meta))):
            for name in ("samples-one", "samples-two"):
                checkout = self.home / "work" / name / "code"
                samples.write(checkout / "plan.json", dict(report="same", samples=[], batch=name))
                with patch.object(samples, "code_root", checkout):
                    samples.batch(checkout / "plan.json")
                self.assertTrue((checkout / "output/samples" / name / "report.json").is_file())
                self.assertEqual(set(shared.glob("*/report.json")), set(neighbours))

    def test_a_faulty_machine_hands_its_samples_back(self):
        folder = self.home / "output/samples/20260101-000000-s1"
        rows = [dict(id=f"x-{i}", kind="x", owner=f"1:x:{i}", findings=[], made={}, outputs=[], prepared=[], steps=[],
                     inputs={}, seed=1, awkward=None, number=2, index=i - 1, status="planned") for i in (1, 2)]
        samples.write(folder / "plan.json", dict(report=folder.name, samples=rows))
        report = samples.Report(folder)

        def node_run(command, **_):
            sent = Path(command[command.index("--with") + 1])
            self.assertEqual([f.name for f in sent.iterdir()], ["plan.json"])  # a log that grows in here would never copy cleanly
            back = self.home / "output/dev/lanes/results/general" / command[3] / "files/code/output/samples" / command[3] / "samples"
            samples.write(back / "x-1/sample.json", dict(rows[0], status="done", seconds=2))
            samples.write(back / "x-2/sample.json", dict(rows[1], status="failed", findings=["failed: no weights"]))
            return SimpleNamespace(returncode=0)
        with (patch.object(samples, "runtime_home", self.home), patch.object(samples, "code_root", self.home),
              patch.object(samples, "SCRATCH", self.home / "scratch"), patch.object(samples, "say"),
              patch.object(samples, "base", lambda home=None: self.home / "output/samples"),
              patch.object(samples.subprocess, "run", node_run),
              patch.dict(os.environ, ARTPIPE_SAMPLES_GENERAL_LANE="general")):
            report.scratch = self.home / "scratch"
            samples.send(report, list(report.samples.values()), "general", si.Ledger(self.home / "l.jsonl"))
            done, back = report.samples["x-1"], report.samples["x-2"]
            self.assertEqual((done["status"], done["machine"], back["status"], back["findings"]), ("done", "general", "planned", []))
            self.assertFalse(samples.fits(dict(back, where=["desktop"]), "general"))
            self.assertTrue(samples.fits(dict(back, where=["desktop"], elsewhere={}), "general"))  # it may be the block's fault
            with patch.object(samples, "art", lambda *_, **__: ({"ok": True}, 0, 1)), patch.object(samples, "leases", lambda _: []), \
                    patch.object(samples, "collect", lambda *_: (["a.txt"], [])), patch.object(samples, "inspect", lambda *_: []), \
                    patch.object(samples, "lead", lambda *_: None):
                report.meta["kinds"] = {}
                back.update(card=True, estimate=1)
                samples.run_one(report, back)
            self.assertEqual((back["status"], samples.unfit()), ("done", {"general": ["x"]}))  # the desktop did the same sample

    def test_a_mesh_is_judged_from_its_repair_on(self):
        rows = [dict(stage=n, ok=ok) for n, ok in (("decoded", False), ("weld_orient", False), ("repair", True), ("reduce", False))]
        self.assertEqual(list(samples.failed_checks(rows)), [])  # the block goes back to the good stage before a failed reduction
        self.assertEqual(list(samples.failed_checks([dict(r, ok=False) for r in rows[:3]])), ["[2]"])
        self.assertEqual(list(samples.failed_checks([dict(stage="a", ok=False)])), ["[0]"])

    def test_missing_weights_do_not_bar_the_kind(self):
        report = SimpleNamespace(scratch=self.home, folder=self.home, meta={"kinds": {}}, finish=lambda s, status, *_, **__: s.update(status=status))
        with (patch.object(samples, "base", lambda home=None: self.home), patch.object(samples, "art", lambda *_, **__: ({"ok": True}, 0, 1)),
              patch.object(samples, "leases", lambda _: []), patch.object(samples, "collect", lambda *_: (["a.txt"], [])),
              patch.object(samples, "inspect", lambda *_: []), patch.object(samples, "lead", lambda *_: None)):
            for said, barred in (("failed: Missing weights for cutout engine 'pixelmatte'", {}), ("failed: broken", {"laptop": ["x"]})):
                samples.run_one(report, dict(id="x-1", kind="x", category="3d", steps=[], card=True, estimate=1, elsewhere={"laptop": [said]}))
                self.assertEqual(samples.unfit(), barred)

    def test_a_stop_for_lack_of_memory_does_not_bar_the_kind(self):
        folder = self.home / "output/samples/20260101-000000-s1"
        row = dict(id="x-1", kind="x", owner="1:x:1", findings=[], made={}, outputs=[], prepared=[], steps=[], inputs={}, seed=1, awkward=None,
                   number=1, index=0, status="planned", where=["laptop"])
        samples.write(folder / "plan.json", dict(report=folder.name, samples=[row], kinds={}))
        report = samples.Report(folder)
        report.scratch = self.home / "scratch"

        def node_run(command, **_):
            back = self.home / "output/dev/lanes/results/laptop" / command[3] / "files/code/output/samples" / command[3] / "samples"
            samples.write(back / "x-1/sample.json", dict(row, status="stopped", note=samples.HELD + " This says nothing about the block: resume runs it again."))
            return SimpleNamespace(returncode=0)
        sample = report.samples["x-1"]
        with (patch.object(samples, "runtime_home", self.home), patch.object(samples, "code_root", self.home), patch.object(samples, "say"),
              patch.object(samples, "base", lambda home=None: self.home / "output/samples"), patch.object(samples.subprocess, "run", node_run),
              patch.object(samples, "art", lambda *_, **__: ({"ok": True}, 0, 1)), patch.object(samples, "leases", lambda _: []),
              patch.object(samples, "collect", lambda *_: (["a.txt"], [])), patch.object(samples, "inspect", lambda *_: []), patch.object(samples, "lead", lambda *_: None)):
            for again in (True, False):  # it may go there once more, then this machine does it
                samples.send(report, [sample], "laptop", si.Ledger(self.home / "l.jsonl"))
                self.assertEqual((sample["status"], samples.fits(sample, "laptop")), ("planned", again))
            sample.update(card=True, estimate=1)
            samples.run_one(report, sample)
            self.assertEqual((sample["status"], samples.unfit()), ("done", {}))

    def test_every_recipe_has_enough_different_draws(self):
        made, tight = si.makers(), {}
        for kind, recipe in si.load().items():
            for index in (0, recipe.get("samples", 3) - 1) if "steps" in recipe else ():
                found = set()
                for n in range(40):
                    one = si.draw(kind, recipe, f"vary:{n}", index)
                    if any(i.get("make") in si.POOLED or not getattr(made.get(i.get("make")), "repeats", False) for i in one["inputs"].values()):
                        found.add(n)  # a file made for the sample is new by itself
                    else:
                        found.add(json.dumps([one["steps"], one["inputs"]], sort_keys=True))
                if len(found) < 36:  # about 200 different draws
                    tight[f"{kind} {index}"] = len(found)
        self.assertEqual(tight, {})

    def test_one_draw_for_every_place_of_a_name(self):
        same = {"$as": ["key", {"$pick": list(range(50))}]}
        one = si.draw("voicefx", dict(RECIPE, steps=[{"id": "a", "kind": "voicefx", "drive": same}, {"id": "sample", "kind": "voicefx", "drive": same}]), "k", 0)
        self.assertEqual(one["steps"][0]["drive"], one["steps"][1]["drive"])

    def test_a_quiet_input_may_give_quiet_parts(self):
        import wave
        with wave.open(str(self.home / "a.wav"), "wb") as out:
            out.setnchannels(1), out.setsampwidth(2), out.setframerate(22050)
            out.writeframes((np.sin(np.arange(22050) / 9) * 60).astype("<i2").tobytes())  # peak 0.0018
        sample = dict(kind="isolate", category="sound", outputs=["a.wav"], steps=[{"id": "sample", "kind": "isolate"}], inputs={}, made={}, awkward=None)
        self.assertEqual(samples.inspect(sample, self.home), ["a.wav: silent"])
        self.assertEqual(samples.inspect(dict(sample, awkward="quiet"), self.home), [])

    def test_what_a_case_sets_wins_over_fields_drawn_together(self):
        step = {"id": "sample", "kind": "voicefx", "$with": {"$pick": [{"drive": 1, "mix": 2}, {"drive": 3, "mix": 4}]}}
        recipe = dict(RECIPE, steps=[step], awkward=[{"name": "strong", "set": {"drive": 9, "mix": None}}])
        hard = si.draw("voicefx", recipe, "k", 2)["steps"][0]
        self.assertEqual((hard["drive"], "mix" in hard), (9, False))
        self.assertIn("mix", si.draw("voicefx", recipe, "k", 0)["steps"][0])

    def test_null_in_a_case_leaves_the_field_out(self):
        recipe = dict(RECIPE, awkward=[{"name": "plain", "set": {"drive": None}}])
        self.assertNotIn("drive", si.draw("voicefx", recipe, "k", 2)["steps"][0])
        self.assertIn("drive", si.draw("voicefx", recipe, "k", 1)["steps"][0])

    def test_the_tool_itself_says_what_needs_the_card(self):
        for step, card in (({"kind": "rig", "input": "a.glb"}, True), ({"kind": "rig", "input": "a.glb", "device": "cpu"}, False),
                           ({"kind": "lathe"}, False), ({"kind": "video", "prompt": "a"}, True),
                           ({"kind": "segment", "input": "a.png"}, True), ({"kind": "lookreview"}, False),
                           ({"kind": "lookreview", "device": "cuda"}, True), ({"kind": "image", "prompt": "a"}, True)):
            self.assertIs(samples.needs([{"id": "sample", **step}])[1], card, step)
        self.assertTrue(samples.needs([{"id": "a", "kind": "video", "prompt": "a"}, {"id": "sample", "kind": "rig", "input": "@a"}])[1])

    def test_card_and_processor_jobs_run_side_by_side_without_an_outer_lease(self):
        row = dict(findings=[], made={}, outputs=[], prepared=[], seed=1, awkward=None, number=1, index=0, status="planned", inputs={}, category="3d")
        models = ("klein", "sdxl", "klein", "sdxl", "klein")
        rows = [dict(row, id=f"c-{i}", kind="image", steps=[{"id": "sample", "kind": "image", "prompt": "a", "engine": m}]) for i, m in enumerate(models)]
        rows += [dict(row, id=f"p-{i}", kind="rig", steps=[{"id": "sample", "kind": "rig", "input": "a.glb", "device": "cpu"}]) for i in range(5)]
        folder = self.home / "output/samples/20260101-000000-s1"
        samples.write(folder / "plan.json", dict(report=folder.name, kinds={}, samples=rows))
        report, lock, now, most, order = samples.Report(folder), threading.Lock(), {"c": 0, "p": 0}, {"c": 0, "p": 0}, []
        processor_done, both, handed = threading.Event(), threading.Event(), []

        class Pool(samples.ThreadPoolExecutor):
            def submit(self, work, *args):
                if work.__name__ == "go":  # two jobs handed out together may arrive in either order
                    handed.append(args[0]["id"])
                return super().submit(work, *args)

        def art(command, path, *_, limit=0, **more):
            self.assertEqual((command, more), ("run", {}))  # no environment that would hide a job from the queue
            name = path.split("/")[-2]
            with lock:
                now[name[0]] += 1
                most[name[0]] = max(most[name[0]], now[name[0]])
                order.append(name)
                if now == {"c": 2, "p": 2}:
                    both.set()
            if name[0] == "p":
                self.assertTrue(both.wait(20))
            if name[0] == "c":  # a card job that waits in the queue holds up no processor job
                self.assertTrue(processor_done.wait(20))
            with lock:
                now[name[0]] -= 1
                if sum(n[0] == "p" for n in order) == 5 and not now["p"]:
                    processor_done.set()
            return {"ok": True, "manifest": f"output/artpipe/{name}/manifest.json"}, 0, 5
        with (patch.object(samples, "say"), patch.object(samples, "unfit", dict), patch.object(samples, "prepare", lambda r, s: s.update(estimate=30) or True),
              patch.object(samples, "art", art), patch.object(samples, "collect", lambda *_: (["out/a.png"], [])),
              patch.object(samples, "inspect", lambda *_: []), patch.object(samples, "lead", lambda *_: None), patch.object(samples, "leases", lambda _: [(4, 1)]),
              patch.object(samples, "ThreadPoolExecutor", Pool), patch.dict(samples.os.environ)):
            samples.os.environ.pop("ARTPIPE_BROKER_HELD", None)
            samples.execute(report, None)
        done = report.samples
        self.assertEqual(most, {"c": 2, "p": 2})
        self.assertEqual([models[int(n[2:])] for n in handed if n[0] == "c"], ["klein"] * 3 + ["sdxl"] * 2)
        self.assertEqual((done["c-0"]["status"], done["c-0"]["seconds"], done["c-0"]["on_card"], done["c-0"]["findings"]), ("done", 1, 1, []))
        self.assertIn("took the card", done["p-0"]["findings"][0])

    def test_each_sample_starts_when_its_own_inputs_are_there(self):
        import samples_pool as sp
        row = dict(findings=[], made={}, outputs=[], prepared=[], seed=1, awkward=None, number=1, index=0, status="planned", category="3d")
        rig = [{"id": "sample", "kind": "rig", "input": "a.glb", "device": "cpu"}]
        names = [*(f"character-{i}" for i in range(1, 7)), "film-1", "film-2"]  # three jobs: the pictures and each film
        rows = [dict(row, id="free", kind="rig", steps=rig, inputs={})]
        rows += [dict(row, id=n, kind="rig", steps=rig, inputs={"s": {"make": "subject", "subject": n}}) for n in names]
        rows += [dict(row, id="drawn", kind="rig", steps=rig, inputs={"p": {"make": "picture", "prompt": "a", "size": [64, 64]}})]
        folder = self.home / "output/samples/20260101-000000-s1"
        samples.write(folder / "plan.json", dict(report=folder.name, seed=1, kinds={}, samples=rows))
        report, ran, free, early = samples.Report(folder), [], threading.Event(), threading.Event()

        def fill(folder, names, *_):
            self.assertTrue(free.wait(20))  # the sample without a subject has run
            if names == ["film-2"]:
                self.assertTrue(early.wait(20))  # and so has one whose film came first
            return {n: dict(prompt="", file="") for n in names if n != "character-6"}  # that one could not be made: a stand-in is shown

        def run(report, sample, limit):
            ran.append(sample["id"])
            report.finish(sample, "done")
            {"free": free, "film-1": early}.get(sample["id"], threading.Event()).set()

        def made(report, sample, name, spec, ledger):
            sp.pick(report.pool, spec["subject"])
            sample["made"][name] = {}

        def picture(report, sample, name, spec, ledger):
            sample["made"][name] = {}
        with (patch.object(samples, "say"), patch.object(samples, "unfit", dict), patch.object(samples, "prepare", return_value=True),
              patch.object(sp, "fill", fill), patch.object(samples, "run_one", run),
              patch.object(samples, "make_cpu", made), patch.object(samples, "make_picture", picture)):
            samples.execute(report, None)
        self.assertEqual(sorted(ran), sorted(["free", "drawn", *names]))
        self.assertLess(ran.index("film-1"), ran.index("film-2"))
        self.assertEqual({s["status"] for s in report.samples.values()}, {"done"})

    def test_a_kind_that_is_held_stays_planned(self):
        row = dict(findings=[], made={}, outputs=[], prepared=[], seed=1, awkward=None, number=1, index=0, status="planned", category="image", inputs={},
                   steps=[{"id": "sample", "kind": "image", "prompt": "a"}])
        folder = self.home / "output/samples/20260101-000000-s1"
        samples.write(folder / "plan.json", dict(report=folder.name, seed=1, kinds={}, samples=[dict(row, id=k, kind=k) for k in ("image", "pose")]))
        report = samples.Report(folder)
        with (patch.object(samples, "say"), patch.object(samples, "unfit", dict), patch.object(samples, "prepare", return_value=True),
              patch.object(samples, "run_one", lambda report, sample, limit: report.finish(sample, "done"))):
            samples.execute(report, None, leave=["pose"])
        self.assertEqual({k: s["status"] for k, s in report.samples.items()}, {"image": "done", "pose": "planned"})

    def test_a_card_sample_starts_before_the_drawings_of_the_others_are_done(self):
        row = dict(findings=[], made={}, outputs=[], prepared=[], seed=1, awkward=None, number=1, index=0, status="planned", category="image", kind="image",
                   steps=[{"id": "sample", "kind": "image", "prompt": "a"}])
        drawn = {"p": {"make": "picture", "prompt": "a", "size": [64, 64]}}
        rows = [dict(row, id="ready", inputs={}), *(dict(row, id=f"d{i}", inputs=drawn) for i in range(3)), dict(row, id="bad", inputs=drawn)]
        folder = self.home / "output/samples/20260101-000000-s1"
        samples.write(folder / "plan.json", dict(report=folder.name, seed=1, kinds={}, samples=rows))
        report, ran, first, now, most = samples.Report(folder), [], threading.Event(), [], []

        def picture(report, sample, name, spec, ledger):
            now.append(1)
            most.append(len(now))
            if sample["id"] == "d2":
                self.assertTrue(first.wait(20))  # "d0", drawn before it, has run already
            now.pop()
            if sample["id"] == "bad":
                raise RuntimeError("no picture")
            sample["made"][name] = {}

        def run(report, sample, limit):
            ran.append(sample["id"])
            report.finish(sample, "done")
            if sample["id"] == "d0":
                first.set()
        with (patch.object(samples, "say"), patch.object(samples, "unfit", dict), patch.object(samples, "prepare", return_value=True),
              patch.object(samples, "run_one", run), patch.object(samples, "make_picture", picture)):
            samples.execute(report, None, tickets=2)
        self.assertEqual((sorted(ran), max(most) <= 2), (["d0", "d1", "d2", "ready"], True))
        self.assertIn("no picture", report.samples["bad"]["findings"][0])

    def test_another_machine_gets_samples_and_drawings_and_is_dropped_when_silent(self):
        row = dict(findings=[], made={}, outputs=[], prepared=[], seed=1, awkward=None, number=1, index=0, status="planned", category="layers", inputs={})
        drawn = {"p": {"make": "picture", "prompt": "a", "size": [64, 64]}}
        cut = [{"id": "sample", "kind": "segment", "input": "a.png"}]
        rows = [dict(row, id=f"segment-{i}", kind="segment", steps=cut) for i in range(4)]
        rows += [dict(row, id=f"video-{i}", kind="video", inputs=drawn, steps=[{"id": "sample", "kind": "video", "prompt": "a"}]) for i in range(2)]
        folder = self.home / "output/samples/20260101-000000-s1"
        samples.write(folder / "plan.json", dict(report=folder.name, seed=1, kinds={}, samples=rows))
        report, sent, ran = samples.Report(folder), [], []

        def send(report, part, machine, ledger):
            sent.append(sorted(s["id"] for s in part))
            if len(sent) == 3:
                return False
            for s in part:
                if s.get("drawing"):
                    report.samples[s["id"]]["made"]["p"] = {}
                elif s["id"] == "segment-1":
                    s["elsewhere"] = {machine: ["failed"]}
                else:
                    s.update(status="done", machine=machine)
            return True

        def run(report, sample, limit):
            ran.append(sample["id"])
            report.finish(sample, "done")

        def picture(report, sample, name, spec, ledger):
            sample["made"][name] = {}
        with (patch.object(samples, "say"), patch.object(samples, "unfit", dict), patch.object(samples, "prepare", return_value=True), patch.object(samples, "send", send),
              patch.object(samples, "run_one", run), patch.object(samples, "make_picture", picture),
              patch.object(samples.si, "load", lambda: {"segment": {"where": ["laptop", "desktop"]}})):
            samples.execute(report, None, on=["laptop"], tickets=1)
        self.assertLessEqual(len(sent[0]), samples.SENT)
        self.assertTrue(all(n.startswith("segment") for n in sent[0]))
        self.assertIn("segment-1", ran)  # what failed there runs here
        self.assertEqual({s["status"] for s in report.samples.values()}, {"done"})
        self.assertLessEqual(len(sent), 3)

    def test_another_machine_gets_short_kinds_first_and_a_slow_one_alone(self):
        rows = [dict(id=f"{kind}-{i}", kind=kind) for kind in ("slow", "short", "middle") for i in range(3)]
        times = {"slow": 1400, "short": 5, "middle": samples.SENT_SECONDS * 0.4}
        order = []
        while rows:
            part = samples.batch_of(rows, times)
            rows = [r for r in rows if r not in part]
            order.append([r["id"] for r in part])
        self.assertEqual(order[0], ["short-0", "short-1", "short-2", "middle-0", "middle-1"])
        self.assertEqual(order[1:], [["middle-2"], ["slow-0"], ["slow-1"], ["slow-2"]])
        many = [dict(id=f"new-{i}", kind="new", estimate=1) for i in range(samples.SENT + 5)]
        self.assertEqual(len(samples.batch_of(many, {})), samples.SENT)

    def test_text_before_the_answer_is_a_finding_and_no_failure(self):
        (self.home / "art").write_text('#!/bin/sh\necho Loading weights\necho \'{"ok": true, "results": {}}\'\n')
        (self.home / "art").chmod(0o755)
        with patch.object(samples, "code_root", self.home):
            doc, code, _ = samples.art("run")
        self.assertEqual((doc["ok"], doc["noise"], code), (True, "Loading weights", 0))

    def test_the_other_machine_ignores_shared_batches(self):
        base = self.home / "output/samples"
        sample = dict(id="x-1", kind="rig", made={}, inputs={}, steps=[], status="planned")
        for i, name in enumerate(("samples-1", "samples-2", "samples-3")):
            samples.write(base / name / "samples/x-1/sample.json", dict(sample, status="drawn"))
            os.utime(base / name, (i + 1, i + 1))
        samples.write(self.home / "plan.json", dict(report="r", batch="samples-4", samples=[sample]))
        seen, limit = [], samples.CARD_LIMIT
        with (patch.object(samples, "code_root", self.home / "code"), patch.object(samples, "base", lambda home=None: base),
              patch.object(samples, "CARD_LIMIT", limit), patch.object(samples, "SERVER_WAIT", 0),
              patch.object(samples, "execute", lambda report, *_, **__: seen.append((report.samples["x-1"]["status"], report.scratch.name)))):
            samples.batch(self.home / "plan.json")
        self.assertEqual(seen, [("planned", "r")])
        self.assertEqual(sorted(p.name for p in base.iterdir()), ["samples-1", "samples-2", "samples-3"])  # they may still be copied

    def test_a_card_held_by_another_program_is_not_the_blocks_fault(self):
        (self.home / "moss.log").write_text("RuntimeError: MOSS v2 on cuda:0 requires ~12000 MiB free VRAM (4224 MiB free). Options: ...")
        self.assertTrue(samples.card_was_taken("failed: MOSS worker exited 1, see moss.log (see gone/error.log)"))
        self.assertTrue(samples.card_was_taken("failed: lookreview needs about 10400 MiB VRAM, only 8410 MiB is free. Use device=cpu"))
        self.assertFalse(samples.card_was_taken("failed: GPU needs 20000 MiB VRAM, device has 15879 MiB (declared)"))

    def test_without_tickets_only_the_other_machine_works(self):
        row = dict(findings=[], made={}, outputs=[], prepared=[], seed=1, awkward=None, number=1, index=0, status="planned", category="image", inputs={})
        steps = {k: [{"id": "sample", "kind": k, "input": "a.png"}] for k in ("segment", "relight")}
        rows = [dict(row, id=f"{k}-{i}", kind=k, steps=steps[k]) for k in steps for i in range(2)]
        folder = self.home / "output/samples/20260101-000000-s1"
        samples.write(folder / "plan.json", dict(report=folder.name, seed=1, kinds={}, samples=rows))
        report = samples.Report(folder)

        def send(report, part, machine, ledger):
            for s in part:
                if s["id"] == "segment-1":
                    s["elsewhere"] = {machine: ["failed"]}
                else:
                    s.update(status="done", machine=machine)
            return True

        def never(*_, **__):
            raise AssertionError("this card was used")
        with (patch.object(samples, "say"), patch.object(samples, "unfit", dict), patch.object(samples, "send", send),
              patch.object(samples, "run_one", never), patch.object(samples, "make_picture", never), patch.object(samples, "fill_pool", never),
              patch.object(samples.si, "load", lambda: {"segment": {"where": ["laptop", "desktop"]}})):
            samples.execute(report, None, on=["laptop"], tickets=0)
        self.assertEqual({i: s["status"] for i, s in report.samples.items()},
                         {"segment-0": "done", "segment-1": "planned", "relight-0": "planned", "relight-1": "planned"})
        self.assertEqual(samples.read(folder / "report.json")["waiting"]["samples"], 3)

    def test_a_batch_waits_for_a_busy_machine(self):
        folder, asked = self.home / "output/samples/20260101-000000-s1", []
        row = dict(id="x-1", kind="x", owner="1:x:1", findings=[], made={}, outputs=[], prepared=[], steps=[], inputs={}, seed=1, status="planned")
        samples.write(folder / "plan.json", dict(report=folder.name, samples=[row]))
        report = samples.Report(folder)
        report.scratch = self.home / "scratch"

        def node_run(command, stdout, **_):
            asked.append(command[1])
            if len(asked) == 2:
                stdout.write(b"copying 3 files, 1 MiB\n")
                stdout.flush()
            if len(asked) == 3:
                back = self.home / "output/dev/lanes/results/laptop" / command[3] / "files/code/output/samples" / command[3] / "samples"
                samples.write(back / "x-1/sample.json", dict(row, status="done"))
            return SimpleNamespace(returncode=0 if len(asked) == 3 else 75)
        with (patch.object(samples, "code_root", self.home), patch.object(samples, "say"), patch.object(samples.time, "sleep"),
              patch.object(samples, "base", lambda home=None: self.home / "output/samples"), patch.object(samples.subprocess, "run", node_run)):
            self.assertTrue(samples.send(report, [report.samples["x-1"]], "laptop", si.Ledger(self.home / "l.jsonl")))
        self.assertEqual(asked, ["start", "start", "resume"])
        self.assertEqual(report.samples["x-1"]["status"], "done")

    def test_files_reach_the_disk_before_the_note_that_names_them(self):
        order, folder = [], self.home / "output/samples/20260101-000000-s1"
        samples.write(folder / "plan.json", dict(kinds={}, samples=[]))
        sample = dict(id="x-1", made={"p": {"files": ["in/p.png"]}}, outputs=["a.png"])
        with (patch.object(samples.si, "settle", lambda files: order.extend(f.name for f in files)),
              patch.object(samples, "write", lambda path, doc: order.append(path.name))):
            samples.Report(folder).save(sample)
        self.assertEqual(order, ["p.png", "a.png", "sample.json", "report.json"])

    def test_a_resume_after_a_crash_mends_the_inputs(self):
        folder = self.home / "report/x-1"
        (folder / "in").mkdir(parents=True)
        made = {}
        for name, stored, working in (("gone", "abc", None), ("cut", "abc", "a"), ("whole", "abc", "abc"), ("lost", "", "abc")):
            (folder / f"in/{name}.txt").write_text(stored)
            made[name] = dict(path=f"work/{name}.txt", files=[f"in/{name}.txt"])
            if working is not None:
                (self.home / "work").mkdir(exist_ok=True)
                (self.home / f"work/{name}.txt").write_text(working)
        sample = dict(made=made)
        with patch.object(samples, "code_root", self.home):
            samples.mend(sample, folder)
        self.assertEqual({p.stem: p.read_text() for p in (self.home / "work").iterdir()}, dict(gone="abc", cut="abc", whole="abc"))
        self.assertEqual(sorted(sample["made"]), ["cut", "gone", "whole"])
        samples.write(self.home / "r/plan.json", dict(report="r", samples=[dict(id="x-1", status="planned")]))
        (self.home / "r/samples/x-1").mkdir(parents=True)
        (self.home / "r/samples/x-1/sample.json").write_bytes(bytes(40))
        self.assertEqual(samples.Report(self.home / "r").samples["x-1"]["status"], "planned")

    def test_every_name_a_caller_can_write_has_a_row(self):
        import chain_recipes
        import steer
        recipes = si.load()
        names = samples.blocks(recipes)
        self.assertLessEqual({"inpaint", "portrait", "audio", *steer.FLOWS, *chain_recipes.RECIPES}, set(names))
        self.assertEqual([n for n in names if n not in recipes], [])

    def test_a_goal_runs_as_a_caller_writes_it_and_shows_all_its_steps(self):
        sample = dict(id="model-1", kind="model", seed=7, made=dict(picture=dict(path="in/a.png")), steps=[dict(id="sample", goal="model", prompt="a jug", lead="$picture")])
        self.assertEqual(samples.job_of(sample), dict(id="sample", goal="model", prompt="a jug", lead="in/a.png", seed=7))
        chain = dict(id="chain_picture-1", seed=7, made={}, steps=[dict(id="sample", goal="chain_picture", overrides=dict(picture=dict(prompt="a jug")))])
        self.assertEqual(samples.job_of(chain), dict(goal="chain_picture", overrides=dict(picture=dict(prompt="a jug")), seed=7))
        ran = samples.real(chain["steps"])
        self.assertEqual((ran[0]["id"], ran[0]["prompt"]), ("picture", "a jug"))
        self.assertTrue(samples.needs(chain["steps"])[1])
        with self.assertRaisesRegex(ValueError, "no kind and no steps"):
            si.check("model", dict(RECIPE, steps=[dict(id="a", kind="voice"), dict(id="sample", goal="model", prompt="{object}")]))
        run = self.home / "output/artpipe/r"
        for name in ("sample/a.png", "sample_mesh/surface.glb", "sample_mesh/parts/b.png", "sample_glbcheck/check.json"):
            (run / name).parent.mkdir(parents=True, exist_ok=True)
            (run / name).write_text(name)
        report = SimpleNamespace(folder=self.home / "report", meta=dict(kinds={}))
        steps = [dict(id="sample", goal="model", prompt="a jug")]
        results = {k: f"output/artpipe/r/{k}/{f}" for k, f in dict(sample="a.png", sample_mesh="surface.glb", sample_glbcheck="check.json").items()}
        with patch.object(samples, "runtime_home", self.home), patch.object(samples, "stretched", lambda _: None):
            made = samples.collect(report, dict(id="model-1", kind="model", steps=steps, bundle={}), dict(results=results))
        self.assertEqual(made, (["out/a.png", "out/sample_mesh/surface.glb", "out/sample_mesh/parts/b.png", "out/sample_glbcheck/check.json"], []))
        failed = dict(error="sample_mesh: no surface")
        self.assertEqual(samples.failure(failed, dict(steps=steps)), "failed in the step sample_mesh: sample_mesh: no surface")
        offline = dict(error="ComfyUI preflight failed", errors=[dict(cause="server_down", message="[Errno 104] reset")])
        self.assertIn("reset", samples.failure(offline, dict(steps=steps)))
        self.assertTrue(samples.away(offline))
        self.assertFalse(samples.away(dict(error="ComfyUI preflight failed", errors=[dict(cause="missing_node", class_type="X")])))
        checker = dict(error="Vision review incomplete (URLError: <urlopen error [Errno 111] Connection refused>)")
        with patch.object(samples, "server_answers", lambda: True):
            self.assertFalse(samples.away(checker))  # ComfyUI is up, so another service refused
            self.assertTrue(samples.away(dict(error="ComfyUI refused the connection for /prompt")))
        with patch.object(samples, "server_answers", lambda: False):
            self.assertTrue(samples.away(dict(error="<urlopen error [Errno 111] Connection refused>")))

    def test_a_lead_gets_the_files_of_earlier_steps_and_a_missing_one_is_a_finding(self):
        run = self.home / "output/artpipe/r"
        for name in ("find/elements.json", "find/standard/a.png", "find/standard/b.png", "find/rest/c.png", "sample/out.txt"):
            (run / name).parent.mkdir(parents=True, exist_ok=True)
            (run / name).write_text(name)
        row = dict(id="x-1", kind="x", category="3d", seed=1, inputs={}, made={}, findings=[], number=1, index=0, status="planned", card=False, estimate=1,
                   bundle={}, awkward=None, steps=[dict(id="find", kind="y"), dict(id="sample", kind="x")])
        folder = self.home / "report"
        samples.write(folder / "plan.json", dict(report="r", samples=[row], kinds=dict(x=dict(lead=["find/standard/*.png"]))))
        report = samples.Report(folder)
        report.scratch = self.home / "scratch"
        results = dict(ok=True, results=dict(find="output/artpipe/r/find/elements.json", sample="output/artpipe/r/sample/out.txt"))
        with (patch.object(samples, "runtime_home", self.home), patch.object(samples, "say"), patch.object(samples, "leases", lambda _: []),
              patch.object(samples, "stretched", lambda _: None), patch.object(samples, "art", lambda *_, **__: (results, 0, 1)),
              patch.object(samples_lead, "make", side_effect=ValueError("nothing to draw"))):
            samples.run_one(report, sample := report.samples["x-1"])
        self.assertEqual(sample["prepared"], ["out/find/elements.json", "out/find/standard/a.png", "out/find/standard/b.png"])
        self.assertEqual((sample["status"], sample["findings"]), ("done", ["no lead picture: ValueError: nothing to draw"]))

    def test_a_lead_keeps_the_picture_it_names_after_many_layers(self):
        run = self.home / "output/artpipe/r/sample"
        (run / "layers").mkdir(parents=True)
        for name in (*(f"layers/{i:03}.png" for i in range(70)), "composite.png", "layerset.json"):
            (run / name).write_text(name)
        report = SimpleNamespace(folder=self.home / "report", meta=dict(kinds=dict(x=dict(lead=["composite.png"]))))
        sample = dict(id="x-1", kind="x", steps=[dict(id="sample", kind="x")], bundle=dict(sample=["layers"]))
        with patch.object(samples, "runtime_home", self.home), patch.object(samples, "stretched", lambda _: None):
            outputs, _ = samples.collect(report, sample, dict(results=dict(sample="output/artpipe/r/sample/layerset.json")))
        self.assertEqual((len(outputs), outputs[:2]), (60, ["out/layerset.json", "out/composite.png"]))

    def test_every_generating_step_names_a_model_and_settings_and_the_checkpoints_take_turns(self):
        used, found = samples_choice.counter(), []
        for _ in range(4):
            row = dict(steps=[dict(id="sample", kind="image", prompt="a red kettle, oil painting")])
            samples_choice.name_models(row, used)
            step = row["steps"][0]
            found += row["checkpoints"]
            self.assertTrue({"steps", "sampler", "scheduler"} <= step.keys(), step)
        self.assertEqual(len(set(found)), 4, found)
        kept = dict(steps=[dict(id="sample", kind="image", prompt="a kettle", engine="klein", steps=4)])
        samples_choice.name_models(kept, used)
        self.assertEqual((kept["steps"][0]["engine"], kept["steps"][0]["steps"]), ("klein", 4))
        other = dict(steps=[dict(id="sample", kind="depth", input="a.png")])
        samples_choice.name_models(other, used)
        self.assertEqual(other, dict(steps=[dict(id="sample", kind="depth", input="a.png")]))

    def test_a_slow_block_is_stopped_not_failed_and_gets_more_time(self):
        base = self.home / "output/samples"
        samples.write(base / "20260101-000000-s1/report.json", dict(samples=[dict(kind="rig", seconds=900), dict(kind="lathe", seconds=5)]))
        rig = dict(id="rig-1", kind="rig", category="rig", card=False, estimate=30, status="planned", findings=[], made={}, inputs={}, steps=[], seed=1)
        self.assertEqual(samples.patience(rig, self.home), 9000)
        self.assertEqual(samples.patience(dict(rig, kind="lathe"), self.home), samples.CPU_LIMIT)
        self.assertEqual(samples.patience(dict(rig, limit=9000), self.home), 36000)
        folder = base / "20260102-000000-s2"
        samples.write(folder / "plan.json", dict(report=folder.name, kinds={}, samples=[rig]))
        report = samples.Report(folder)
        with (patch.object(samples, "say"), patch.object(samples, "leases", lambda _: []),
              patch.object(samples, "art", lambda *_, **__: (dict(ok=False, error="stopped", timeout=True), -1, 9000))):
            samples.run_one(report, sample := report.samples["rig-1"], 9000)
        self.assertEqual((sample["status"], sample["findings"], sample["limit"], samples.verdict(sample, {})), ("stopped", [], 9000, "not run"))
        self.assertIn("nothing about the block", sample["note"])
        with (patch.object(samples, "say"), patch.object(samples, "unfit", dict), patch.object(samples, "prepare", return_value=True),
              patch.object(samples, "patience", lambda s: 4 * s["limit"]),
              patch.object(samples, "run_one", lambda r, s, limit: r.finish(s, "done", again=limit))):
            samples.execute(report, None)
        self.assertEqual((sample["status"], sample["again"]), ("done", 36000))

    def test_leases_of_a_run_come_from_the_queue(self):
        import sqlite3
        (self.home / "data/artpipe").mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.home / "data/artpipe/broker.sqlite3") as db:
            db.execute("CREATE TABLE jobs (job TEXT, submitted REAL, claimed REAL, finished REAL)")
            db.executemany("INSERT INTO jobs VALUES (?,?,?,?)", [('{"step_scope": "run1/sample"}', 10, 15, 18), ('{"step_scope": "run2/sample"}', 1, 2, 3),
                                                                 ('{"model": "x"}', 1, 2, 3), ('{"step_scope": "run1/b"}', 20, None, 21)])
        with patch.object(samples, "runtime_home", self.home):
            self.assertEqual(samples.leases("output/artpipe/run1/manifest.json"), [(5, 3)])
            self.assertEqual(samples.leases(None), [])
            (self.home / "data/artpipe/cuda-1").mkdir()
            with sqlite3.connect(self.home / "data/artpipe/cuda-1/broker.sqlite3") as db:
                db.execute("CREATE TABLE jobs (job TEXT, submitted REAL, claimed REAL, finished REAL)")
                db.execute("INSERT INTO jobs VALUES (?,?,?,?)", ('{"step_scope": "run3/sample"}', 1, 351, 365))
            self.assertEqual(samples.leases("output/artpipe/run3/manifest.json"), [(350, 14)])


class ReviewTests(Home):
    def test_replay_command_uses_staging_only_when_configured(self):
        self.report("20260101-000000-s1", [dict(kind="lathe", findings=["black"])])
        for root, staged, expected in (("", "", "art-dev"), (str(self.home), "", "nvme-art"),
                                       (str(self.home), "0", "art-dev")):
            with self.subTest(root=root, staged=staged), patch.dict(
                os.environ, ARTPIPE_CANONICAL=str(self.home), ARTPIPE_DEV_ROOT=root, ARTPIPE_NVME=staged,
            ):
                issue, = samples.issues(self.home)["issues"]
                self.assertEqual(issue["replay"], f"tools/dev/{expected} samples replay 20260101-000000-s1 lathe-1")

    def test_marks_outlive_reports_and_decide_what_is_open(self):
        self.report("20260101-000000-s1", [dict(kind="lathe", findings=["black"]), dict(kind="lod")])
        save = lambda report, sample, mark, who="owner", note="": samples.mark(
            self.home, dict(report=report, sample=sample, mark=mark, reviewer=who, note=note))
        self.assertEqual([r["kind"] for r in samples.issues(self.home)["issues"]], ["lathe"])
        save("20260101-000000-s1", "lathe-1", "good")
        save("20260101-000000-s1", "lod-1", "problem", "second", "a hole")
        self.assertEqual([(r["kind"], r["notes"]) for r in samples.issues(self.home)["issues"]], [("lod", {"second": "a hole"})])
        self.report("20260102-000000-s2", [dict(kind="lod")])
        self.assertEqual(samples.issues(self.home)["open"], 0)
        doc = samples.view(self.home)
        self.assertEqual((doc["kinds"]["lod"]["state"], doc["kinds"]["lod"]["before"]["state"]), ("unmarked", "problem"))
        self.assertEqual(samples.view(self.home, "20260101-000000-s1")["samples"][0]["verdict"], "problem")
        save("20260101-000000-s1", "lod-1", None, "second")
        self.assertEqual(samples.marks(self.home)["20260101-000000-s1", "lod-1"], {})
        for bad in (dict(sample="none-1"), dict(mark="great"), dict(report="../x"), dict(reviewer="a/b")):
            with self.assertRaises((ValueError, OSError)):
                samples.mark(self.home, {**dict(report="20260102-000000-s2", sample="lod-1", mark="good"), **bad})

    def test_server_shows_files_of_a_sample_only(self):
        import review_server
        self.report("20260101-000000-s1", [dict(kind="lathe")])
        folder = self.home / "output/samples/20260101-000000-s1/samples/lathe-1/out"
        folder.mkdir(parents=True)
        (folder / "a b.txt").write_text("hello")
        (self.home / "secret.txt").write_text("no")
        with patch.object(review_server.feed_tags, "Tagger"), review_server.ReviewServer(self.home) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()

            def ask(method, path, body=None):
                link = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                link.request(method, path, body, {"Origin": f"http://{server.host}", "Content-Type": "application/json"} if body else {})
                answer = link.getresponse()
                return answer.status, answer.read()
            top = "/samples/file/20260101-000000-s1/lathe-1/"
            self.assertEqual(ask("GET", top + "out/a%20b.txt"), (200, b"hello"))
            self.assertEqual(ask("GET", top + "../../../../../secret.txt")[0], 404)
            self.assertEqual(ask("GET", "/samples/file/../x/secret.txt")[0], 404)
            self.assertEqual(json.loads(ask("GET", "/samples/data")[1])["kinds"]["lathe"]["state"], "unmarked")
            self.assertEqual(ask("GET", "/samples")[0], 200)
            sent = json.dumps(dict(report="20260101-000000-s1", sample="lathe-1", mark="good"))
            self.assertEqual(ask("POST", "/samples/mark", sent)[0], 200)
            self.assertEqual(ask("POST", "/samples/mark", sent.replace("good", "best"))[0], 400)
            self.assertEqual(json.loads(ask("GET", "/samples/data")[1])["kinds"]["lathe"]["state"], "good")
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
