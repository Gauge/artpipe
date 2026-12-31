from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.symbolic import plan, run
from wavcheck import read_wav16


def events(stream):
    """Decode the subset emitted by the score writer, including absolute end ticks."""
    tick = 0
    while stream.tell() < len(stream.getbuffer()):
        byte = stream.read(1)[0]
        delta = byte & 127
        while byte & 128:
            byte = stream.read(1)[0]
            delta = delta * 128 + (byte & 127)
        tick += delta
        status, key = stream.read(2)
        if status == 255:
            stream.read(stream.read(1)[0])  # short metadata in this fixture
        elif status & 240 != 192:
            stream.read(1)
        yield tick, status, key


class SymbolicTests(unittest.TestCase):
    def test_midi_encoding_uses_exact_deltas_and_metadata(self):
        self.assertEqual(run.vlq(16384), b"\x81\x80\x00")
        self.assertEqual(run.vlq(0x0fffffff), b"\xff\xff\xff\x7f")
        self.assertEqual(run.read_vlq(BytesIO(b"\xff\xff\xff\x7f")), 0x0fffffff)
        with self.assertRaisesRegex(ValueError, "^Invalid MIDI delta or length$"):
            run.read_vlq(BytesIO(b"\x80\x80\x80\x80"))
        step = {"bpm": 120, "meter": [3, 8], "instruments": {"reed": {}},
                "sections": [{"name": "motif", "bars": 2, "notes": {"reed": [[0, .5, 71, 96]]}}]}
        song = plan.score(step)
        midi = run.midi(song)
        conductor_size = int.from_bytes(midi[18:22], "big")
        self.assertEqual(midi[22:22 + 15], bytes.fromhex("00ff510307a12000ff580403031808"))
        instrument = midi[22 + conductor_size + 8:]
        self.assertEqual(list(events(BytesIO(instrument)))[:3], [(0, 255, 3), (0, 192, 0), (0, 144, 71)])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.mid"
            path.write_bytes(midi)
            same = run.readback(path, song)
            self.assertEqual(same, {"note_edges": 2, "max_frame_error": 0, "tempo_events": 1, "meter_events": 1})
            self.assert_rejected(lambda bad: run.readback(path, bad), {**song, "ticks": song["ticks"] + 1},
                                 "MIDI track length changed")
            for source, replacement, diagnostic in (
                (b"MTrk", b"ABCD", "Missing MIDI track"),
                (b"\xc0\x00", b"\x50\x00", "Unexpected MIDI event"),
                (b"\xff\x51\x03\x07\xa1\x20", b"\xff\x51\x03\x07\xa1\x21", "MIDI conductor changed"),
                (b"\xff\x58\x04\x03", b"\xff\x58\x04\x04", "MIDI conductor changed"),
            ):
                with self.subTest(diagnostic=diagnostic):
                    path.write_bytes(midi.replace(source, replacement, 1))
                    with self.assertRaisesRegex(ValueError, f"^{diagnostic}$"):
                        run.readback(path, song)
            path.write_bytes(midi)
            missing_frames = dict(song["instruments"]["reed"], note_frames=[])
            with self.assertRaisesRegex(ValueError, "zip[(][)] argument"):
                run.readback(path, {**song, "instruments": {"reed": missing_frames}})
            missing_notes = dict(missing_frames, notes=[])
            with self.assertRaisesRegex(ValueError, "zip[(][)] argument"):
                run.readback(path, {**song, "instruments": {"reed": missing_notes}})

    def test_midi_readback_checks_absolute_sample_clock_and_bad_outputs(self):
        step = {"kind": "symbolic", "synth": "additive", "bpm": 120, "meter": [4, 4], "instruments": {"reed": {}},
                "events": [{"bar": 0, "bpm": 120}],
                "sections": [{"name": "motif", "bars": 70, "notes": {"reed": [[250, 1, 71, 96]]}}]}
        song = plan.score(step)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            path = dest / "fixture.mid"
            path.write_bytes(run.midi(song))
            self.assertEqual(run.readback(path, song)["max_frame_error"], 0)
            path.write_bytes(b"malformed")
            self.assertEqual(run.measure(step, path), {"bar_grid": False})
            with (patch.object(run, "readback", return_value={"max_frame_error": 1}),
                  self.assertRaisesRegex(ValueError, "^Imported MIDI timestamps differ from stem timing$")):
                run.run(step, dest, None, None)
            self.assertFalse((dest / "mix.wav").exists())

    def test_additive_envelope_preserves_pitch_amplitude_and_note_edges(self):
        import numpy as np

        part = {"notes": [[0, 1, 81, 127]], "note_frames": [[5, 128]],
                "attack_ms": 1, "release_ms": .5, "gain": .5, "harmonics": [1, .5, 0]}
        wave = run.synth(part, 132)[:, 0]
        self.assertEqual(wave[:5].tolist(), [0] * 5)
        self.assertEqual(wave[128:].tolist(), [0] * 4)
        i = np.arange(123)
        phase = i * 2 * np.pi * 880 / 48000
        amplitude = (np.sin(phase) + .5 * np.sin(2 * phase)) / 3
        target = amplitude * np.minimum(1, i / 48) * np.minimum(1, (122 - i) / 24)
        np.testing.assert_allclose(wave[5:128], target, rtol=0, atol=2e-8)
        dry = run.synth({**part, "attack_ms": 0, "release_ms": 0}, 132)
        np.testing.assert_allclose(dry[5:128, 0], amplitude, rtol=0, atol=2e-8)
        high = {**part, "notes": [[0, 1, 127, 127]], "attack_ms": 0, "release_ms": 0}
        fundamental = 440 * 2 ** ((127 - 69) / 12)
        np.testing.assert_allclose(run.synth(high, 132)[5:128, 0],
                                   np.sin(i * 2 * np.pi * fundamental / 48000) / 3, atol=2e-8)
        with self.assertRaisesRegex(ValueError, "zip[(][)] argument"):
            run.synth({**part, "note_frames": []}, 132)

    def assert_rejected(self, action, value, diagnostic):
        with self.assertRaises(ValueError) as error:
            action(value)
        self.assertEqual(str(error.exception), diagnostic)

    def test_stem_declarations_and_instrument_settings(self):
        instruments = {"Viola": {"program": 127, "harmonics": [1, .5], "attack_ms": 0, "release_ms": 40},
                       "bass": {}}
        tracks = plan.instruments(instruments)
        self.assertEqual(tracks, {
            "Viola": dict(path="stems/Viola.wav", channel=0, program=127, harmonics=[1, .5],
                          gain=.2, attack_ms=0, release_ms=40, notes=[]),
            "bass": dict(path="stems/bass.wav", channel=1, program=0, harmonics=[1],
                         gain=.2, attack_ms=5, release_ms=20, notes=[]),
        })
        self.assertEqual(plan.outputs({"instruments": instruments}), {
            "stems/Viola.wav": {"type": "audio", "deliver": True},
            "stems/bass.wav": {"type": "audio", "deliver": True},
        })
        self.assertEqual([track["channel"] for track in plan.instruments(
            {f"voice{i:02}": {} for i in range(15)}
        ).values()], [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15])
        for settings, diagnostic in (
            ({}, "Use 1..15 unique instrument names"),
            ({"A": {}, "a": {}}, "Use 1..15 unique instrument names"),
            ({"bad name": {}}, "Use short alphanumeric instrument names: bad name"),
            ({"reed": {"unknown": 7}}, "Invalid instrument settings for reed"),
            ({"reed": {"harmonics": [0]}}, "Provide nonnegative harmonic amplitudes including a nonzero value"),
            ({"reed": {"harmonics": [1, -1]}}, "Invalid harmonic: -1"),
            ({"reed": {"program": 9.5}}, "Expected integer program in 0..127"),
        ):
            with self.subTest(settings=settings):
                self.assert_rejected(plan.instruments, settings, diagnostic)

    def test_phrase_positions_and_midi_byte_limits(self):
        phrase = lambda rows: list(plan.phrase(rows, 960))
        self.assertEqual(phrase([[.25, .25, 0, 1], [.5, .5, 127, 127]]),
                         [(240, 480, 0, 1), (480, 960, 127, 127)])
        for rows, diagnostic in (
            (["0000"], "Use [quarter, duration, key, velocity] per note"),
            ([[-.125, .25, 42, 100]], "Invalid quarter: -0.125"),
            ([[0, -.125, 42, 100]], "Invalid duration: -0.125"),
            ([[0, .25, 128, 100]], "Expected integer key in 0..127"),
            ([[0, .25, 42, 128]], "Expected integer velocity in 1..127"),
            ([[0, .5, 42, 100], [.25, .5, 42, 90]], "Overlapping notes on key 42 in the same instrument"),
        ):
            with self.subTest(rows=rows):
                self.assert_rejected(phrase, rows, diagnostic)

    def test_timeline_replaces_bar_zero_and_rejects_ambiguous_events(self):
        settings = {"bpm": 120, "meter": [4, 4]}
        grid = plan.Timeline({**settings, "events": [{"bar": 0, "meter": [3, 8], "bpm": 240}]})
        self.assertEqual(grid.meters, [[0, [3, 8]]])
        self.assertEqual(grid.tempos, [(0, 250000, 0)])
        self.assertEqual((grid.tick(1), grid.frame(grid.tick(1))), (1440, 18000))
        near_rounding_boundary = 60_000_000 / 500000.495
        self.assertEqual(plan.Timeline({**settings, "bpm": near_rounding_boundary}).tempos[0][1], 500000)
        for event_rows, diagnostic in (
            ([{"bar": 0}], "Each event needs bar and bpm or meter"),
            ([{"bar": 268435456, "bpm": 120}], "Expected integer bar in 0..268435455"),
            ([{"bar": 0, "quarter": -.25, "bpm": 120}], "Invalid quarter: -0.25"),
            ([{"bar": 0, "quarter": .5, "meter": [3, 4]}], "Meter changes must start a bar"),
            ([{"bar": 0, "meter": (3, 4)}], "Expected meter [numerator, denominator]"),
            ([{"bar": 0, "bpm": 1001}], "Invalid bpm: 1001"),
            ([{"bar": 0, "bpm": -1}], "Invalid bpm: -1"),
            ([{"bar": 0, "bpm": 90}, {"bar": 0, "bpm": 80}],
             "Events must increase in tick order and fall inside their bar"),
        ):
            with self.subTest(events=event_rows):
                self.assert_rejected(plan.Timeline, {**settings, "events": event_rows}, diagnostic)

    def test_score_metadata_section_guards_and_wav_limit(self):
        section = {"name": "motif", "bars": 1, "notes": {"bass": [[.25, .5, 49, 80]]}}
        step = {"meter": [4, 4], "bpm": 120, "instruments": {"bass": {}}, "sections": [section]}
        song = plan.score({**step, "sections": [{**section, "repeat": 2}]})
        self.assertEqual((song["version"], song["ticks"], song["frames"]), (1, 7680, 192000))
        self.assertEqual(song["tempo_us"], 500000)
        self.assertEqual(song["sections"], [
            dict(name="motif", bar=0, bars=1, tick=0, frame=0),
            dict(name="motif", bar=1, bars=1, tick=3840, frame=96000),
        ])
        self.assertEqual(song["instruments"]["bass"]["notes"], [[240, 720, 49, 80], [4080, 4560, 49, 80]])
        for bad, diagnostic in (
            ([], "Expected section name, bars, notes and optional repeat"),
            ({**section, "name": " "}, "Expected a section name"),
            ({**section, "notes": []}, "Map notes to declared instruments"),
            ({**section, "notes": {"reed": []}}, "Map notes to declared instruments"),
            ({**section, "notes": {}}, "Write at least one note per instrument"),
            ({**section, "bars": 268435456}, "Expected integer bars in 1..268435455"),
            ({**section, "repeat": 0}, "Expected integer repeat in 1..268435455"),
        ):
            with self.subTest(section=bad):
                self.assert_rejected(plan.score, {**step, "sections": [bad]}, diagnostic)

        # Planning a long but sparse score exercises the serialization limits without rendering audio.
        bars = 10000
        long_section = {**section, "bars": bars}
        frame_numerator = bars * 4 * 60 * 48000
        for frames in (1_800_000_000, 2_147_483_629):
            with self.subTest(frames=frames):
                result = plan.score({**step, "bpm": frame_numerator / frames, "sections": [long_section]})
                self.assertEqual(result["frames"], frames)
        diagnostic = "Score exceeds the MIDI delta or PCM WAV length limit"
        self.assert_rejected(plan.score, {
            **step, "bpm": frame_numerator / 2_147_483_630, "sections": [long_section],
        }, diagnostic)
        self.assert_rejected(plan.score, {
            **step, "bpm": frame_numerator / 2_147_483_629, "sections": [long_section, section],
        }, diagnostic)

    def test_midi_and_stems(self):
        step = registry.normalize(dict(kind="symbolic", synth="additive", bpm=137, meter=[5, 8],
            instruments={"a": {}, "b": {"program": 40}},
            sections=[dict(name="phrase", bars=1, repeat=2,
                           notes={"a": [[0, 2.5, 60, 96]]}),
                      dict(name="bridge", bars=1, notes={"b": [[0, 0.25, 69, 80]]})]))
        registry.validate(step)
        plugin = registry.run_module("symbolic")
        with tempfile.TemporaryDirectory() as tmp:
            path = plugin.run(step, Path(tmp), None, None)
            self.assertTrue(plugin.measure(step, path)["bar_grid"])
            data = BytesIO(path.read_bytes())
            self.assertEqual(data.read(14), bytes.fromhex("4d546864 00000006 0001 0003 03c0"))
            tracks = []
            for _ in range(3):
                self.assertEqual(data.read(4), b"MTrk")
                chunk = data.read(int.from_bytes(data.read(4), "big"))
                tracks.append(list(events(BytesIO(chunk))))
                self.assertEqual(tracks[-1][-1], (7200, 255, 47))
            self.assertEqual([t for t, s, k in tracks[0] if k == 6], [0, 2400, 4800])
            self.assertEqual(tracks[1][3:5], [(2400, 128, 60), (2400, 144, 60)])
            self.assertIn((4800, 145, 69), tracks[2])
            pcm, rate = read_wav16(path.parent / "stems/b.wav")
            self.assertEqual(len(pcm), round(7.5 * 60 * rate / 137))
            self.assertFalse(pcm[:round(5 * 60 * rate / 137)].any())
            self.assertTrue(pcm.any())
        step["sections"][0]["notes"]["a"][0][1] = 2.6
        with self.assertRaisesRegex(ValueError, "fit"):
            registry.validate(step)

    def test_meter_repeats_tempo_crossings_and_readback(self):
        from capabilities.symbolic.plan import score
        module = registry.run_module("symbolic")
        step = dict(kind="symbolic", synth="additive", bpm=120, meter=[3, 4], instruments={"bass": {}},
                    sections=[dict(name="é"*80, bars=1, repeat=2, notes={"bass": [[0, 2, 50, 90]]})],
                    events=[dict(bar=0, quarter=.5, bpm=60), dict(bar=1, meter=[5, 8], bpm=240)])
        song = score(step)
        self.assertEqual(song["meters"], [[0, [3, 4]], [2880, [5, 8]]])
        self.assertEqual(song["tempos"], [[0, 500000], [480, 1000000], [2880, 250000]])
        self.assertEqual(song["instruments"]["bass"]["note_frames"], [[0, 84000], [132000, 156000]])
        self.assertEqual(song["frames"], 162000)
        with tempfile.TemporaryDirectory() as tmp:
            path = module.run(step, Path(tmp), None, None)
            self.assertTrue(module.measure(step, path)["bar_grid"])
            self.assertTrue((path.parent / "score.json").read_bytes().endswith(b"\n"))
            self.assertEqual(module.readback(path, song)["max_frame_error"], 0)
            with wave.open(str(path.parent / "mix.wav"), "wb") as stream:
                stream.setparams((1, 2, 48000, 0, "NONE", ""))
                stream.writeframes(b"\x00\x00")
            self.assertEqual(module.measure(step, path), {"bar_grid": False})
            path.write_bytes(path.read_bytes().replace(b"\x90\x32", b"\x90\x31"))
            with self.assertRaisesRegex(ValueError, "note mismatch"):
                module.readback(path, song)
        for events in ([dict(bar=1, meter=[3, 8])], [dict(bar=1, quarter=1, meter=[2, 4])],
                       [dict(bar=2, bpm=60)], [dict(bar=1, bpm=60), dict(bar=0, bpm=70)],
                       [dict(bar=0, bpm=0)], [dict(bar=0, bpm=80, quarter=3)]):
            with self.assertRaises(ValueError):
                score(dict(step, events=events))

    def test_soundfont_default_five_instruments_drums_loop_wrap_and_additive_choice(self):
        import types
        from zipfile import ZipFile
        import numpy as np

        self.assertEqual(len(plan.weights({"synth": "soundfont"}, [])), 3)
        self.assertEqual(plan.weights({"synth": "additive"}, []), [])
        drum_tracks = plan.instruments({"kit": {"drums": True}, "marimba": {"program": 12}})
        self.assertEqual((drum_tracks["kit"]["channel"], drum_tracks["marimba"]["channel"]), (9, 0))
        self.assert_rejected(plan.instruments, {"a": {"drums": 1}}, "Expected boolean drums")
        self.assert_rejected(plan.instruments, {"a": {"drums": True}, "b": {"drums": True}},
                             "At most one instrument may set drums")

        # Marimba + four distinct GM instruments (Grand Piano, Nylon Guitar, Strings, Flute) + GM Drum kit.
        step = registry.normalize(dict(
            kind="symbolic", bpm=108, meter=[4, 4],
            instruments={
                "marimba": {"program": 12, "gain": 0.35},
                "piano": {"program": 0, "gain": 0.25},
                "guitar": {"program": 24, "gain": 0.25},
                "strings": {"program": 48, "gain": 0.22},
                "flute": {"program": 73, "gain": 0.22},
                "drums": {"drums": True, "gain": 0.25},
            },
            sections=[dict(name="loop", bars=1, notes={
                "marimba": [[0, 1, 69, 88], [1, 1, 72, 84], [2, 1, 76, 90], [3, 0.98, 67, 92]],
                "piano": [[0, 2, 60, 86], [2, 1.98, 64, 88]],
                "guitar": [[0, 1.5, 57, 90], [2, 1.95, 55, 88]],
                "strings": [[0, 3.98, 52, 82]],
                "flute": [[1, 1.5, 76, 84], [2.5, 1.48, 79, 86]],
                "drums": [[0, 0.5, 36, 100], [1, 0.5, 38, 96], [2, 0.5, 42, 84], [3, 0.5, 49, 96]],
            })],
        ))
        self.assertEqual(step["synth"], "soundfont")
        self.assertTrue(step["loop"])
        registry.validate(step)
        plugin = registry.run_module("symbolic")
        expected_frames = round(4 * 60 * 48000 / 108)

        class FakeSoundFont:
            def __init__(self, path):
                self.path = path
                self.rate = 48000
                self.bank = 0
                self.program = 0
                self.drums = False
                self.voices = []

            def set_output(self, mode, rate, gain):
                self.rate = rate

            def set_max_voices(self, n):
                pass

            def get_preset_index(self, bank, program):
                return (128 if bank == 128 else 0) + program

            def reset(self):
                self.voices.clear()

            def note_on(self, preset, key, vel):
                if vel > 1e-12:
                    self.voices.append([preset, key, float(vel), 0, None])

            def channel_set_bank(self, ch, bank):
                self.bank = bank

            def channel_set_preset_number(self, ch, program, is_drums):
                self.program = program
                self.drums = bool(is_drums)

            def channel_note_on(self, ch, key, vel):
                preset = (128 if self.drums else 0) + self.program
                self.voices.append([preset, key, float(vel), 0, None])

            def channel_note_off(self, ch, key):
                for v in self.voices:
                    if v[1] == key and v[4] is None:
                        v[4] = v[3]

            def render(self, buf_u8, mix=False):
                out = np.frombuffer(buf_u8, dtype=np.float32)
                if not mix:
                    out.fill(0.0)
                n = len(out)
                if not self.voices or n == 0:
                    return
                idx = np.arange(n, dtype=np.float64)
                kept = []
                for preset, key, vel, age, rel_at in self.voices:
                    t = (age + idx) / self.rate
                    freq = 110.0 + 7.0 * key if preset >= 128 else 440.0 * (2.0 ** ((key - 69) / 12.0))
                    scale = 0.04 + 0.004 * (preset % 31)
                    sig = scale * vel * (np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t))
                    sig *= np.exp(-t * (6.0 if preset >= 128 else 2.2))
                    if rel_at is not None:
                        rel_t = np.maximum(0.0, ((age + idx) - rel_at) / self.rate)
                        sig *= np.exp(-rel_t / 0.12)
                    out += sig.astype(np.float32)
                    new_age = age + n
                    if rel_at is None or (new_age - rel_at) / self.rate < 0.8:
                        kept.append([preset, key, vel, new_age, rel_at])
                self.voices = kept

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            import installation
            import model_registry

            models = model_registry.Registry()
            preflight = installation.Plan(root, models, [step], lambda _: [], kinds=["symbolic"])
            self.assertFalse(preflight.report()["ready"])
            self.assertEqual(preflight.install_command(), "./art install symbolic")
            with self.assertRaises(RuntimeError) as preflight_err:
                preflight.require()
            self.assertEqual(preflight_err.exception.code, "missing_dependencies")
            self.assertEqual(preflight_err.exception.fix_cmd, "./art install symbolic")

            additive_preflight = installation.Plan(root, models, [{**step, "synth": "additive"}],
                                                   lambda _: [], kinds=["symbolic"])
            self.assertTrue(additive_preflight.report()["ready"])
            self.assertIsNone(additive_preflight.install_command())

            import ways
            self.assertIn("synth=additive", ways.message(step, "it is not installed"))
            missing_dir = root / "missing"
            missing_dir.mkdir()
            with patch.object(run, "runtime_path", side_effect=lambda rel: root / rel):
                with self.assertRaisesRegex(RuntimeError, "Run ./art install symbolic") as run_err:
                    plugin.run(step, missing_dir, None, None)
                self.assertEqual(run_err.exception.code, "missing_dependencies")
                self.assertEqual(run_err.exception.fix_cmd, "./art install symbolic")
                self.assertEqual(list(missing_dir.iterdir()), [])

            pkg = root / "packages/symbolic"
            pkg.mkdir(parents=True)
            (pkg / "FluidR3Mono_GM.sf3").write_bytes(b"RIFFfakeSF3")
            wheel_path = pkg / Path(run.WHEEL).name
            with ZipFile(wheel_path, "w") as zf:
                zf.writestr("tinysoundfont/_tinysoundfont.cpython-312-x86_64-linux-gnu.so", b"stub")
            fake_mod = types.SimpleNamespace(SoundFont=FakeSoundFont, OutputMode=types.SimpleNamespace(Mono=2))

            self.addCleanup(run._preset_ref.cache_clear)
            self.addCleanup(run._soundfont.cache_clear)
            self.addCleanup(run._tsf_module.cache_clear)
            run._preset_ref.cache_clear()
            run._soundfont.cache_clear()
            run._tsf_module.cache_clear()

            with (patch.object(run, "runtime_path", side_effect=lambda rel: root / rel),
                  patch.object(run, "_tsf_module", return_value=fake_mod)):
                sf_dir = root / "sf"
                sf_dir.mkdir()
                sf_mid = plugin.run(step, sf_dir, None, None)
                self.assertTrue(plugin.measure(step, sf_mid)["bar_grid"])

                noloop_dir = root / "noloop"
                noloop_dir.mkdir()
                noloop_step = {**step, "loop": False}
                noloop_mid = plugin.run(noloop_step, noloop_dir, None, None)
                self.assertTrue(plugin.measure(noloop_step, noloop_mid)["bar_grid"])

                add_dir = root / "add"
                add_dir.mkdir()
                add_step = {**step, "synth": "additive"}
                add_mid = plugin.run(add_step, add_dir, None, None)
                self.assertTrue(plugin.measure(add_step, add_mid)["bar_grid"])
                self.assertEqual(sf_mid.read_bytes(), add_mid.read_bytes())

                for name in step["instruments"]:
                    sf_pcm, rate = read_wav16(sf_dir / f"stems/{name}.wav")
                    nl_pcm, _ = read_wav16(noloop_dir / f"stems/{name}.wav")
                    add_pcm, _ = read_wav16(add_dir / f"stems/{name}.wav")
                    self.assertEqual(rate, 48000)
                    self.assertEqual(len(sf_pcm), expected_frames)
                    self.assertEqual(len(nl_pcm), expected_frames)
                    self.assertEqual(len(add_pcm), expected_frames)
                    self.assertGreater(int(np.max(np.abs(sf_pcm))), 500, name)
                    self.assertFalse(np.array_equal(sf_pcm, add_pcm), name)

                # Notes released near the end of the loop wrap their ringing tail into frame 0..N.
                guitar_loop, _ = read_wav16(sf_dir / "stems/guitar.wav")
                guitar_dry, _ = read_wav16(noloop_dir / "stems/guitar.wav")
                wrapped_energy = float(np.mean((guitar_loop[:2400].astype(np.float64) - guitar_dry[:2400].astype(np.float64)) ** 2))
                self.assertGreater(wrapped_energy, 100.0)

                again_dir = root / "sf_again"
                again_dir.mkdir()
                plugin.run(step, again_dir, None, None)
                self.assertEqual((sf_dir / "mix.wav").read_bytes(), (again_dir / "mix.wav").read_bytes())

                # Verify score.json records synth & loop, audiopack inherits loop points, and missing preset raises.
                import json
                import audiopack
                import wavcheck

                score_doc = json.loads((sf_dir / "score.json").read_text())
                self.assertEqual((score_doc["synth"], score_doc["loop"]), ("soundfont", True))
                pack_dir = root / "pack"
                pack_dir.mkdir()
                audiopack.audiopack({"input": str(sf_dir / "mix.wav"), "formats": ["wav"]}, pack_dir, Path, None)
                self.assertEqual(wavcheck.embedded_loop(pack_dir / "master.wav"), [0, expected_frames])

                # Plucked guitar arpeggio (program 25) releases at the written note end and shapes body/quack when asked.
                pluck_step = registry.normalize(dict(
                    kind="symbolic", bpm=80, meter=[4, 4],
                    instruments={"pluck": {"program": 25, "gain": 0.3}},
                    sections=[dict(name="Am", bars=1, notes={
                        "pluck": [[0, 0.9, 57, 70], [1, 0.9, 60, 66], [2, 0.9, 64, 70], [3, 0.9, 69, 74]],
                    })],
                ))
                pluck_dir = root / "pluck"
                pluck_dir.mkdir()
                plugin.run(pluck_step, pluck_dir, None, None)
                pluck_pcm, _ = read_wav16(pluck_dir / "stems/pluck.wav")
                for option in ("guitar_body", "velocity_lowpass"):
                    asked = root / option
                    asked.mkdir()
                    plugin.run({**pluck_step, option: True}, asked, None, None)
                    self.assertTrue(json.loads((asked / "score.json").read_text())[option])
                    self.assertFalse(np.array_equal(read_wav16(asked / "stems/pluck.wav")[0], pluck_pcm), option)

                # One short plucked note (0.5 beat = 0.375 s at 80 BPM) must release at its written stop,
                # decaying solely by the SoundFont's release envelope instead of holding to the end of the bar.
                short_pluck = registry.normalize(dict(
                    kind="symbolic", bpm=80, meter=[4, 4], loop=False,
                    instruments={"pluck": {"program": 25, "gain": 0.3}},
                    sections=[dict(name="one", bars=1, notes={"pluck": [[0, 0.5, 57, 96]]})],
                ))
                short_dir = root / "short_pluck"
                short_dir.mkdir()
                plugin.run(short_pluck, short_dir, None, None)
                short_pcm, _ = read_wav16(short_dir / "stems/pluck.wav")
                self.assertGreater(int(np.max(np.abs(short_pcm[:18000]))), 1000)
                self.assertEqual(int(np.max(np.abs(short_pcm[72000:]))), 0)

                white = np.random.default_rng(7).standard_normal(48000).astype(np.float32)
                self.assertIs(run._shape_soundfont_timbre(white, 25, [[0, 960, 57, 70]]), white)    # only when asked
                shaped = run._shape_soundfont_timbre(white, 25, [[0, 960, 57, 70]], is_drums=False, loop=True,
                                                     body=True, lowpass=True)
                spec_in = np.abs(np.fft.rfft(white))
                spec_out = np.abs(np.fft.rfft(shaped))
                freqs = np.fft.rfftfreq(len(white), 1.0 / 48000)
                body_ratio = float(np.mean(spec_out[(freqs >= 170) & (freqs <= 260)] / spec_in[(freqs >= 170) & (freqs <= 260)]))
                quack_ratio = float(np.mean(spec_out[(freqs >= 1250) & (freqs <= 1650)] / spec_in[(freqs >= 1250) & (freqs <= 1650)]))
                self.assertGreater(body_ratio, 1.35)
                self.assertLess(quack_ratio, 0.65)

                with patch.object(FakeSoundFont, "get_preset_index", return_value=-1):
                    run._soundfont.cache_clear()
                    bad_dir = root / "bad_preset"
                    bad_dir.mkdir()
                    with self.assertRaisesRegex(ValueError, "SoundFont has no preset"):
                        plugin.run(pluck_step, bad_dir, None, None)
