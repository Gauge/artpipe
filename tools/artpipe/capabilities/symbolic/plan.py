"""Validate and expand bar sections into MIDI events without renderer imports."""
from bisect import bisect_right
from fractions import Fraction
import re

from music_grid import Grid, RATE, number

PPQ = 960
CHANNELS = [i for i in range(16) if i != 9]  # Skip the General MIDI percussion channel.
LOCK = "tools/artpipe/capabilities/symbolic/install.lock.json"


def weights(step, locks):
    if step.get("synth", "soundfont") == "additive":
        return []
    from model_records import lock_rows
    return lock_rows(LOCK)


def outputs(step):
    return {f"stems/{name}.wav": {"type": "audio", "deliver": True}
            for name in step["instruments"]}


def integer(value, label, low, high):
    if type(value) != int or not low <= value <= high:
        raise ValueError(f"Expected integer {label} in {low}..{high}")
    return value


def instruments(settings):
    if not settings or len({k.lower() for k in settings}) != len(settings):
        raise ValueError("Use 1..15 unique instrument names")
    tracks, melodic = {}, iter(CHANNELS)
    drum_used = False
    for name in sorted(settings):
        patch = settings[name]
        if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,62}", name):
            raise ValueError(f"Use short alphanumeric instrument names: {name}")
        if not isinstance(patch, dict) or patch.keys() - {"program", "drums", "harmonics", "gain", "attack_ms", "release_ms"}:
            raise ValueError(f"Invalid instrument settings for {name}")
        drums = patch.get("drums", False)
        if type(drums) is not bool:
            raise ValueError("Expected boolean drums")
        if drums:
            if drum_used:
                raise ValueError("At most one instrument may set drums")
            drum_used, channel = True, 9
        else:
            channel = next(melodic, None)
            if channel is None:
                raise ValueError("Use 1..15 unique instrument names")
        harmonics = patch.get("harmonics", [1])
        if not isinstance(harmonics, list) or not any(harmonics):
            raise ValueError("Provide nonnegative harmonic amplitudes including a nonzero value")
        for value in harmonics:
            number(value, "harmonic")
        tracks[name] = dict(path=f"stems/{name}.wav", channel=channel,
                            program=integer(patch.get("program", 0), "program", 0, 127),
                            harmonics=harmonics, gain=number(patch.get("gain", 0.2), "gain"),
                            attack_ms=number(patch.get("attack_ms", 5), "attack_ms"),
                            release_ms=number(patch.get("release_ms", 20), "release_ms"), notes=[])
    return tracks


def phrase(rows, length):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of notes")
    notes = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("Use [quarter, duration, key, velocity] per note")
        at = Fraction(str(number(row[0], "quarter")))
        duration = Fraction(str(number(row[1], "duration")))
        start, stop = round(at * PPQ), round((at + duration) * PPQ)
        if not start < stop <= length:
            raise ValueError("Each note must span at least one tick and fit its section")
        notes.append((start, stop, integer(row[2], "key", 0, 127), integer(row[3], "velocity", 1, 127)))
    ends = {}
    for start, stop, key, velocity in sorted(notes):
        if ends.get(key, 0) > start:
            raise ValueError(f"Overlapping notes on key {key} in the same instrument")
        ends[key] = stop
        yield start, stop, key, velocity


class Timeline:
    """Piecewise linear bar-to-tick and tick-to-sample maps."""

    def __init__(self, step):
        self.bars, self.meters, self.tempos = [], [], []
        self._meter(0, 0, step["meter"])
        self._tempo(0, step["bpm"])
        prior = -1
        for event in step.get("events", []):
            if (not isinstance(event, dict) or event.keys() - {"bar", "quarter", "bpm", "meter"}
                    or not event.keys() & {"bpm", "meter"}):
                raise ValueError("Each event needs bar and bpm or meter")
            bar = integer(event.get("bar"), "bar", 0, 0x0fffffff)
            quarter = number(event.get("quarter", 0), "quarter")
            if "meter" in event:
                if quarter:
                    raise ValueError("Meter changes must start a bar")
                self._meter(bar, self.tick(bar), event["meter"])
            tick = self.tick(bar) + round(Fraction(str(quarter)) * PPQ)
            if tick <= prior or tick >= self.tick(bar + 1):
                raise ValueError("Events must increase in tick order and fall inside their bar")
            if "bpm" in event:
                self._tempo(tick, number(event["bpm"], "bpm", 4, 1000))
            prior = tick
        # Keep the original exact-BPM sample clock when no changes were requested.
        self.fixed = None if step.get("events") else Grid(step)

    def _meter(self, bar, tick, meter):
        if not isinstance(meter, list):
            raise ValueError("Expected meter [numerator, denominator]")
        length = int(Grid(dict(bpm=60, meter=meter)).quarters * PPQ)
        if self.bars and bar == self.bars[-1][0]:
            self.bars.pop()
            self.meters.pop()
        self.bars.append((bar, tick, length))
        self.meters.append([tick, meter])

    def tick(self, bar):
        i = bisect_right(self.bars, bar, key=lambda row: row[0]) - 1
        start, tick, length = self.bars[i]
        return tick + (bar - start) * length

    def _tempo(self, tick, bpm):
        if self.tempos and tick == 0:
            self.tempos.clear()
        elapsed = self._elapsed(tick) if self.tempos else 0
        self.tempos.append((tick, round(60000000 / bpm), elapsed))

    def _elapsed(self, tick):
        i = bisect_right(self.tempos, tick, key=lambda row: row[0]) - 1
        start, us, elapsed = self.tempos[i]
        return elapsed + (tick - start) * us

    def frame(self, tick):
        if self.fixed:
            return self.fixed.frame(Fraction(tick, PPQ))
        return round(Fraction(self._elapsed(tick) * RATE, PPQ * 1000000))


def score(step):
    grid = Timeline(step)
    tracks = instruments(step["instruments"])
    markers, bar = [], 0
    for section in step["sections"]:
        if not isinstance(section, dict) or section.keys() - {"name", "bars", "repeat", "notes"}:
            raise ValueError("Expected section name, bars, notes and optional repeat")
        name, notes = section.get("name"), section.get("notes")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a section name")
        if not isinstance(notes, dict) or notes.keys() - tracks.keys():
            raise ValueError("Map notes to declared instruments")
        bars = integer(section.get("bars"), "bars", 1, 0x0fffffff)
        repeat = integer(section.get("repeat", 1), "repeat", 1, 0x0fffffff)
        final = grid.tick(bar + bars * repeat)
        if final > 0x0fffffff or grid.frame(final) * 2 > 0xffffffff - 36:
            raise ValueError("Score exceeds the MIDI delta or PCM WAV length limit")
        for _ in range(repeat):
            tick = grid.tick(bar)
            length = grid.tick(bar + bars) - tick
            markers.append(dict(name=name, bar=bar, bars=bars, tick=tick, frame=grid.frame(tick)))
            for k, rows in notes.items():
                tracks[k]["notes"].extend([tick + a, tick + b, key, velocity]
                                          for a, b, key, velocity in phrase(rows, length))
            bar += bars
    if any(not track["notes"] for track in tracks.values()):
        raise ValueError("Write at least one note per instrument")
    ticks = grid.tick(bar)
    if grid.tempos[-1][0] >= ticks or grid.meters[-1][0] >= ticks:
        raise ValueError("Event falls beyond the score")
    for part in tracks.values():
        part["note_frames"] = [[grid.frame(a), grid.frame(b)] for a, b, _, _ in part["notes"]]
    synth_mode = step.get("synth", "soundfont")
    if synth_mode not in ("soundfont", "additive"):
        raise ValueError("Choose synth 'soundfont' or 'additive'")
    loop_flag = step.get("loop", True)
    if type(loop_flag) is not bool:
        raise ValueError("Expected boolean loop")
    return dict(version=1, synth=synth_mode, loop=loop_flag, guitar_body=step.get("guitar_body", False),
                velocity_lowpass=step.get("velocity_lowpass", False), bpm=step["bpm"], meter=step["meter"], sample_rate=RATE,
                tempo_us=grid.tempos[0][1], ppq=PPQ, ticks=ticks,
                tempos=[[t, us] for t, us, _ in grid.tempos], meters=grid.meters,
                frames=grid.frame(ticks), sections=markers, instruments=tracks)


def validate(step):
    score(step)
