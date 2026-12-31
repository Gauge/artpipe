from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.audio2midi.run import HOP, RATE, decode, midi, overtone, time_notes


def strip(length, runs, columns=1):
    """An activity grid holding one run per (column, first, last, level) entry."""
    import numpy as np
    grid = np.zeros((length, columns))
    for column, first, last, level in runs:
        grid[first:last, column] = level
    return grid


def attacks(length, peaks, level=1.0):
    """An onset grid with a single local maximum at each frame of `peaks`."""
    import numpy as np
    grid = np.zeros((length, 1))
    for frame in peaks:
        grid[frame - 1, 0] = .2
        grid[frame, 0] = level
        grid[frame + 1, 0] = .1
    return grid


def track_events(track):
    """The (tick, message) pairs of a MIDI file's single track."""
    events, position, tick = [], 22, 0
    while position < len(track):
        delta = 0
        while True:
            byte = track[position]
            position += 1
            delta = (delta << 7) | (byte & 127)
            if not byte & 0x80:
                break
        tick += delta
        if track[position] == 255:
            kind, length = track[position + 1], track[position + 2]
            position += 3
            events.append((tick, bytes([255, kind, length]) + bytes(track[position:position + length])))
            position += length
        else:
            events.append((tick, bytes(track[position:position + 3])))
            position += 3
    return events


class MidiTests(unittest.TestCase):
    def test_preserve_quiet_and_overlapping_notes(self):
        import numpy as np
        for length in (20, 35, 180):
            activity = np.zeros((length, 2))
            activity[1:, 0] = .27
            activity[4:15, 1] = .8
            step = dict(activation=.25, onset=.5, min_ms=30, bpm=120, bends=True, grid=4)
            notes = decode(step, 3, activity, activity, np.ones((length, 6)))
            tempo = time_notes(notes, step)
            self.assertEqual([n["key"] for n in notes], [21, 22])
            self.assertFalse(any(n["midi_bends"] for n in notes))
            track = midi(notes, tempo)
            self.assertEqual(track[:4], b"MThd")
            self.assertEqual(int.from_bytes(track[18:22], "big"), len(track)-22)
            self.assertTrue(all(n["stop"] > n["tick"] for n in notes))

    def test_faint_overtones_go_and_real_octaves_stay(self):
        def note(key, activation, onset, start=0., end=.5):
            return dict(key=key, activation=activation, onset=onset, start_s=start, end_s=end)

        played = note(60, .76, .96)
        for other, gone in ((note(72, .36, .48), True), (note(84, .5, .9), True),             # as measured
                            (note(72, .63, .85), False), (note(72, .7, .5), False),           # a played octave
                            (note(67, .3, .3), False), (note(48, .3, .3), False),             # a fifth, and below
                            (note(84, .4, .7, .2, .5), False), (note(84, .4, .7, .4, 1.), False)):  # an attack of its own
            with self.subTest(other):
                self.assertIs(overtone(other, [played, other]), gone)
        self.assertFalse(overtone(played, [played]))

    def test_run_leaves_overtones_out_unless_asked(self):
        import json
        import tempfile
        from unittest.mock import patch
        import numpy as np
        from capabilities.audio2midi import run
        rows = [dict(key=k, activation=a, onset=a, velocity=9, start_s=0., end_s=.5, bends=[0.]) for k, a in ((60, .8), (84, .3))]
        for keep, keys in ((False, [60]), (True, [60, 84])):
            with (tempfile.TemporaryDirectory() as folder, patch.object(run, "sample", return_value=np.zeros((RATE, 1))),
                  patch.object(run, "infer", return_value=()), patch.object(run, "weights", return_value=[{"path": "x"}]),
                  patch.object(run, "runtime_path"), patch.object(run, "decode", return_value=[dict(r) for r in rows])):
                run.run(dict(input="x", overtones=keep, bpm=120, bends=True, seed=1), Path(folder), Path, None)
                saved = json.loads((Path(folder) / "notes.json").read_text())
            self.assertEqual([n["key"] for n in saved["notes"]], keys)

    def test_activation_threshold_is_exclusive(self):
        import numpy as np
        grid = strip(20, [(0, 1, 20, .5), (1, 4, 15, .9)], columns=2)
        step = dict(activation=.5, onset=.5, min_ms=30, bpm=120, bends=True, grid=4)
        notes = decode(step, 3, grid, grid, np.ones((20, 6)))
        self.assertEqual([note["key"] for note in notes], [22])

    def test_onset_threshold_is_exclusive(self):
        import numpy as np
        activity = strip(20, [(0, 1, 19, .9)])
        step = dict(activation=.5, onset=.5, min_ms=30, bpm=120, bends=True)
        notes = decode(step, 3, activity, attacks(20, [8], level=.5), np.ones((20, 12)))
        self.assertEqual([(note["start_s"], note["end_s"]) for note in notes],
                         [(HOP / RATE, 19 * HOP / RATE)])

    def test_onset_peak_splits_a_sustained_note(self):
        import numpy as np
        activity = strip(40, [(0, 1, 39, .9)])
        step = dict(activation=.5, onset=.5, min_ms=30, bpm=120, bends=True)
        notes = decode(step, 3, activity, attacks(40, [20]), np.ones((40, 12)))
        self.assertEqual([(note["key"], note["start_s"], note["end_s"]) for note in notes],
                         [(21, HOP / RATE, 20 * HOP / RATE), (21, 20 * HOP / RATE, 39 * HOP / RATE)])

    def test_a_peak_close_to_a_note_edge_does_not_split_it(self):
        import numpy as np
        activity = strip(40, [(0, 2, 39, .9)])
        step = dict(activation=.5, onset=.5, min_ms=30, bpm=120, bends=True)
        notes = decode(step, 3, activity, attacks(40, [3, 37]), np.ones((40, 12)))
        self.assertEqual([(note["start_s"], note["end_s"]) for note in notes],
                         [(2 * HOP / RATE, 39 * HOP / RATE)])

    def test_a_peak_on_a_notes_last_frame_does_not_make_a_zero_length_note(self):
        import numpy as np
        activity = strip(20, [(0, 1, 18, .9)])
        step = dict(activation=.5, onset=.5, min_ms=0, bpm=120, bends=False)
        notes = decode(step, 3, activity, attacks(20, [18]), np.ones((20, 12)))
        self.assertEqual([(note["start_s"], note["end_s"]) for note in notes],
                         [(HOP / RATE, 18 * HOP / RATE)])

    def test_the_split_distance_is_measured_in_milliseconds(self):
        import numpy as np
        # a peak 87 frames from both edges sits 1010.07 ms out, just under a 1011 ms threshold
        activity = strip(180, [(0, 2, 176, .9)])
        step = dict(activation=.5, onset=.5, min_ms=1011, bpm=120, bends=False)
        notes = decode(step, 10, activity, attacks(180, [89]), np.ones((180, 12)))
        self.assertEqual([(note["start_s"], note["end_s"]) for note in notes],
                         [(2 * HOP / RATE, 176 * HOP / RATE)])

    def test_a_region_shorter_than_min_ms_is_dropped(self):
        import numpy as np
        activity = strip(20, [(0, 4, 6, .9)])
        step = dict(activation=.5, onset=.5, min_ms=30, bpm=120, bends=False)
        self.assertEqual(decode(step, 3, activity, activity, np.ones((20, 12))), [])

    def test_a_region_exactly_min_ms_long_is_kept(self):
        import numpy as np
        activity = strip(20, [(0, 3, 18, .9)])
        contour = np.ones((20, 12))
        step = dict(activation=.5, onset=.5, min_ms=1, bpm=120, bends=False)
        note = decode(step, 3, activity, activity, contour)[0]
        step["min_ms"] = (note["end_s"] - note["start_s"]) * 1000
        self.assertEqual(len(decode(step, 3, activity, activity, contour)), 1)

    def test_a_quiet_note_keeps_velocity_one(self):
        import numpy as np
        activity = strip(20, [(0, 1, 19, .008)])
        step = dict(activation=.001, onset=.5, min_ms=1, bpm=120, bends=False)
        notes = decode(step, 3, activity, activity, np.ones((20, 12)))
        self.assertEqual([note["velocity"] for note in notes], [1])

    def test_bends_follow_the_contour_peak_inside_the_keys_window(self):
        import numpy as np
        activity = strip(20, [(0, 2, 18, .9), (2, 2, 18, .9)], columns=3)
        contour = np.full((20, 18), .001)
        contour[:, 0] = 1.0
        contour[:, 8] = .004
        step = dict(activation=.5, onset=.5, min_ms=30, bpm=120, bends=False)
        notes = decode(step, 3, activity, activity, contour)
        self.assertEqual([note["key"] for note in notes], [21, 23])
        self.assertEqual([set(note["bends"]) for note in notes], [{0.0}, {2 / 3}])

    def test_tempo_is_microseconds_per_beat(self):
        note = dict(key=21, start_s=0.0, end_s=.1, bends=[0.0])
        self.assertEqual(time_notes([dict(note)], dict(bpm=120, bends=False)), 500000)
        self.assertEqual(time_notes([dict(note)], dict(bpm=11, bends=False)), 5454545)

    def test_grid_snaps_starts_to_the_division(self):
        notes = [dict(key=21, start_s=.15, end_s=.25, bends=[0.0])]
        time_notes(notes, dict(bpm=120, bends=False, grid=4))
        self.assertEqual((notes[0]["tick"], notes[0]["stop"]), (240, 432))
        notes = [dict(key=21, start_s=.15, end_s=.25, bends=[0.0])]
        time_notes(notes, dict(bpm=120, bends=False))
        self.assertEqual((notes[0]["tick"], notes[0]["stop"]), (288, 480))

    def test_repeated_notes_of_one_key_do_not_overlap(self):
        first = dict(key=21, start_s=0.0, end_s=1.0, bends=[0.0])
        second = dict(key=21, start_s=0.0, end_s=.5, bends=[0.0])
        time_notes([first, second], dict(bpm=120, bends=False))
        self.assertEqual((first["tick"], first["stop"], second["tick"]), (0, 1, 1))

    def test_notes_come_back_in_tick_order(self):
        import numpy as np
        # one key retriggers inside a single grid division, pushing its second note past the next key
        activity = strip(8, [(0, 1, 2, .9), (0, 3, 4, .9), (1, 4, 5, .9)], columns=2)
        step = dict(activation=.5, onset=.5, min_ms=10, bpm=120, bends=False, grid=1)
        notes = decode(step, 1, activity, activity, np.ones((8, 12)))
        time_notes(notes, step)
        self.assertEqual([(note["key"], note["tick"]) for note in notes], [(21, 0), (22, 0), (21, 1)])

    def test_note_lengths_are_converted_to_ticks(self):
        notes = [dict(key=21, start_s=0.0, end_s=HOP / RATE, bends=[0.0]),
                 dict(key=22, start_s=0.0, end_s=1e-4, bends=[0.0]),
                 dict(key=23, start_s=0.0, end_s=170 * HOP / RATE, bends=[0.0])]
        time_notes(notes, dict(bpm=120, bends=False))
        self.assertEqual([(note["tick"], note["stop"]) for note in notes], [(0, 22), (0, 1), (0, 3789)])

    def test_notes_that_do_not_overlap_keep_their_bends(self):
        first = dict(key=21, start_s=0.0, end_s=.1, bends=[0.0])
        second = dict(key=22, start_s=.2, end_s=.3, bends=[0.0])
        time_notes([first, second], dict(bpm=120, bends=True))
        self.assertEqual([note["midi_bends"] for note in (first, second)], [True, True])

    def test_pitch_bends_are_written_only_for_flagged_notes(self):
        notes = [dict(tick=0, stop=960, key=60, velocity=100, bends=[0.0, .25], midi_bends=True),
                 dict(tick=960, stop=1920, key=61, velocity=100, bends=[.5], midi_bends=False)]
        track = midi(notes, 500000)
        self.assertEqual([event for event in track_events(track) if event[1][0] == 224],
                         [(0, b"\xE0\x00\x40"), (22, b"\xE0\x00\x48"), (960, b"\xE0\x00\x40")])

    def test_track_opens_with_a_zero_delta_tempo_event(self):
        notes = [dict(tick=0, stop=960, key=60, velocity=100, bends=[], midi_bends=False)]
        self.assertEqual(track_events(midi(notes, 500000))[0], (0, b"\xFF\x51\x03\x07\xA1\x20"))


class Audio2MidiPlanTests(unittest.TestCase):
    def test_basic_pitch_install_pin_matches_the_cpu_backend(self):
        from capabilities.audio2midi import plan

        self.assertEqual(plan.weights({}, []), [{
            "group": "basic-pitch", "path": "packages/basic_pitch-0.4.0-py2.py3-none-any.whl", "bytes": 758279,
            "license": "Apache-2.0", "sha256": "738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0",
            "url": "https://files.pythonhosted.org/packages/99/0e/3a36d22562daeb0ae3c78ac78da3f8dba96543c5576ed57d4acb8ddbab5b/"
                      "basic_pitch-0.4.0-py2.py3-none-any.whl",
        }])