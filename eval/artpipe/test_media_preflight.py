"""Media probes needed even when a job only decodes its input on some paths."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import main
import steer


class MediaPreflight(unittest.TestCase):
    def test_probe_dependencies(self):
        locks = main.locks()
        for kind in ("wavcheck", "audiopack", "audioqa", "audioupscale", "video",
                     "videocut", "videoexport", "videofill", "videoupscale", "colordeliver"):
            with self.subTest(kind=kind):
                step = steer.example(kind)
                if kind == "colordeliver":
                    step["input"] = "film.exr"
                commands = steer.dependencies([step], locks)["commands"]
                self.assertTrue({"ffmpeg", "ffprobe"} <= set(commands), commands)

    def test_pcm_input_and_reference_do_not_require_ffprobe(self):
        import tempfile
        import wave
        import paths

        scratch = paths.code_root / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            pcm = Path(tmp) / "clip.wav"
            with wave.open(str(pcm), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(bytes(128))
            step = dict(kind="wavcheck", input=str(pcm.relative_to(paths.code_root)))
            for ref in (None, step["input"], "@later"):
                if ref:
                    step["reference"] = ref
                commands = steer.dependencies([step], main.locks())["commands"]
                self.assertEqual("ffprobe" in commands, ref == "@later")

    def test_webm_refuses_broken_encoder_before_first_step(self):
        from unittest import mock
        import installation
        import model_registry
        import paths
        import subprocess

        import film_encode
        film_encode._opens_encoder.cache_clear()
        self.addCleanup(film_encode._opens_encoder.cache_clear)
        first = steer.example("airnoise")
        first["id"] = "wind"
        film = dict(steer.example("videoexport"), webm=True)

        def run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, int("libvpx-vp9" in cmd), stdout=b"encoded")

        with mock.patch.object(paths, "find_command", return_value="ffmpeg"), \
                mock.patch.object(subprocess, "run", side_effect=run):
            plan = installation.Plan(paths.runtime_home, model_registry.Registry(), [first, film], lambda names: [])
            self.assertFalse(plan.step_problems(first))
            self.assertIn("ffmpeg encoder libvpx-vp9", plan.step_problems(film))
            self.assertIn("--stage ffmpeg", plan.fix())
            with self.assertRaisesRegex(RuntimeError, "libvpx-vp9"):
                plan.require()

    def test_listed_but_broken_rubberband_uses_fallback(self):
        from unittest import mock
        import music_tempo
        import subprocess

        music_tempo._probe_rubberband.cache_clear()
        self.addCleanup(music_tempo._probe_rubberband.cache_clear)
        with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "rubberband")):
            self.assertFalse(music_tempo._has_rubberband())

    def test_only_demand_codecs_the_caller_uses(self):
        from film_encode import required_encoders

        def codecs(kind, **options):
            return set(required_encoders(dict(kind=kind, **options)))

        self.assertEqual(codecs("videoexport", webm=True), {"libvpx-vp9"})
        self.assertEqual(codecs("videoexport", audio="@mix"), {"aac"})
        self.assertEqual(codecs("lipsync", preview=True), {"libvpx-vp9", "libopus"})
        self.assertFalse(codecs("lipsync"))
        self.assertEqual(codecs("audiopack"), {"libvorbis", "libopus"})
        self.assertFalse(codecs("audiopack", channel_map={}))
        self.assertFalse(codecs("audiopack", formats=["wav"]))

    def test_source_audio_and_subtitle_encoders(self):
        import film_encode
        import subprocess
        import tempfile
        import paths
        from unittest import mock

        scratch = paths.code_root / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            src = Path(tmp) / "clip.mp4"
            src.touch()
            film = dict(kind="videoexport", input=str(src), webm=True, subtitles="@titles")
            cut = dict(kind="videocut", clips=["@future", str(src)])
            with mock.patch.object(paths, "find_command", return_value="ffprobe"), \
                    mock.patch.object(subprocess, "run") as run:
                run.return_value = subprocess.CompletedProcess([], 0, "audio\n")
                codecs = film_encode.required_encoders
                subs = {"mov_text", "libvpx-vp9", "webvtt"}
                self.assertEqual(set(codecs(film)), subs | {"aac", "libopus"})
                self.assertEqual(set(codecs(cut)), {"aac"})
                self.assertEqual(set(codecs(dict(film, keep_source_audio=False))), subs)
                self.assertFalse(list(codecs(dict(cut, keep_audio=False))))
                run.return_value = subprocess.CompletedProcess([], 0, "")
                self.assertEqual(set(codecs(film)), subs)
                run.side_effect = subprocess.TimeoutExpired("ffprobe", 10)
                self.assertFalse(list(codecs(cut)))
                self.assertEqual(set(codecs(film)), subs)

    def test_timeout_is_not_cached_or_a_refusal(self):
        from unittest import mock
        import film_encode
        import music_tempo
        import subprocess

        for probe, cache, args, unknown in (
                (film_encode.opens_encoder, film_encode._opens_encoder, ("ffmpeg", "aac"), None),
                (music_tempo._has_rubberband, music_tempo._probe_rubberband, (), False)):
            with self.subTest(probe=probe.__name__):
                cache.cache_clear()
                self.addCleanup(cache.cache_clear)
                results = [subprocess.TimeoutExpired("ffmpeg", 10), subprocess.CompletedProcess([], 0, b"ok")]
                with mock.patch.object(subprocess, "run", side_effect=results) as run:
                    self.assertIs(probe(*args), unknown)
                    self.assertIs(probe(*args), True)
                    self.assertIs(probe(*args), True)
                    self.assertEqual(run.call_count, 2)
                    self.assertEqual(run.call_args.kwargs["timeout"], film_encode.PROBE_TIMEOUT)
