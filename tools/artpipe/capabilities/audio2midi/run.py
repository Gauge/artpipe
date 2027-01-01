"""CPU inference on Spotify's Basic Pitch ICASSP model with a local note decoder."""
import json
import math
import struct
from zipfile import ZipFile

from paths import runtime_path
from sample_audio import sample
from .plan import weights

RATE, HOP, WINDOW, PPQ = 22050, 256, 43844, 960


def infer(audio, wheel):
    import numpy as np
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    with ZipFile(wheel) as archive:
        model = archive.read("basic_pitch/saved_models/icassp_2022/nmp.onnx")
    session = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
    # Keep the central 142 frames on an exact hop grid. Discard edge context.
    margin, stride = 15, 142
    padded = np.pad(audio, (margin * HOP, WINDOW))
    names = [f"StatefulPartitionedCall:{i}" for i in (1, 2, 0)]
    rows = []
    for start in range(0, len(audio), stride * HOP):
        window = padded[start:start + WINDOW].reshape(1, WINDOW, 1)
        outputs = session.run(names, {session.get_inputs()[0].name: window})
        rows.append([x[0, margin:margin+stride] for x in outputs])
    count = math.ceil(len(audio) / HOP)
    return [np.concatenate(blocks)[:count] for blocks in zip(*rows)]


def decode(step, seconds, activity, onset, contour):
    import numpy as np

    notes = []
    for col in range(activity.shape[1]):
        levels = activity[:, col]
        attacks = onset[:, col]
        changes = np.diff((levels > step["activation"]).astype(int), prepend=0, append=0)
        peaks = np.flatnonzero((attacks > step["onset"]) & (attacks > np.roll(attacks, 1)) &
                               (attacks >= np.roll(attacks, -1)))
        for begin, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            starts = [int(begin)]
            for peak in peaks[(peaks > begin) & (peaks < end)]:
                distance = min(peak - starts[-1], end - peak)
                if distance * HOP * 1000 / RATE >= step["min_ms"]:
                    starts.append(int(peak))
            for first, last in zip(starts, starts[1:] + [int(end)]):
                start, stop = first * HOP / RATE, min(seconds, last * HOP / RATE)
                if (stop - start) * 1000 < step["min_ms"]:
                    continue
                level = float(levels[first:last].mean())
                center = col * 3
                lo, hi = max(0, center - 5), min(contour.shape[1], center + 6)
                bins = np.arange(lo, hi) - center
                local = contour[first:last, lo:hi] * np.exp(-.5 * (bins / 2.5) ** 2)
                offsets = bins[local.argmax(axis=1)] / 3
                notes.append(dict(key=col + 21, start_s=start, end_s=stop, activation=level,
                                  onset=float(attacks[first:last].max()), velocity=max(1, round(127*level)),
                                  bends=offsets.tolist()))
    return sorted(notes, key=lambda n: (n["start_s"], n["key"]))


# Semitones from a tone up to its overtones 2, 3, 4, 5, 6, 7 and 8.
OVERTONES = (12, 19, 24, 28, 31, 34, 36)


def overtone(note, notes):
    """Is this the overtone of a louder note below, heard as a note of its own?

    Measured on 24 made melodies in four timbres: an overtone reaches about half the activation of its note and starts
    with it. Most real octaves reach 0.7 and more. A note with a clear attack of its own at another time always stays."""
    for low in notes:
        gap = note["key"] - low["key"]
        shared = min(note["end_s"], low["end_s"]) - max(note["start_s"], low["start_s"])
        if gap not in OVERTONES or shared <= .5 * (note["end_s"] - note["start_s"]):
            continue
        if note["onset"] > .5 and abs(note["start_s"] - low["start_s"]) > .06:
            continue
        level = note["activation"] / low["activation"]
        if level < .55 or level < .7 and (gap >= 24 or note["onset"] < .8 * low["onset"]):
            return True
    return False


def time_notes(notes, step):
    tempo = round(60000000 / step["bpm"])
    ticks = PPQ * 1000000 / tempo
    previous = {}
    for note in notes:
        start = note["start_s"] * ticks
        if grid := step.get("grid"):
            start = round(start * grid / PPQ) * PPQ / grid
        start = round(start)
        prior = previous.get(note["key"])
        if prior:
            start = max(start, prior["tick"] + 1)
            prior["stop"] = min(prior["stop"], start)
        length = round((note["end_s"] - note["start_s"]) * ticks)
        note.update(tick=start, stop=start + max(1, length))
        previous[note["key"]] = note
    notes.sort(key=lambda n: n["tick"])
    end = 0
    for i, note in enumerate(notes):
        isolated = end <= note["tick"] and (i + 1 == len(notes) or notes[i+1]["tick"] >= note["stop"])
        note["midi_bends"] = isolated and step["bends"]
        end = max(note["stop"], end)
    return tempo


def delta(value):
    if not 0 <= value <= 0x0fffffff:
        raise ValueError("invalid MIDI delta time")
    data = [value & 127]
    while value >= 128:
        value >>= 7
        data.append(128 | (value & 127))
    return bytes(reversed(data))


def midi(notes, tempo):
    events = [(0, bytes([255, 81, 3]) + tempo.to_bytes(3, "big"))]
    for note in notes:
        start, end, key = note["tick"], note["stop"], note["key"]
        if note["midi_bends"]:
            for frame, offset in enumerate(note["bends"]):
                tick = start + round(frame * HOP / RATE * PPQ * 1e6 / tempo)
                if tick >= end:
                    break
                wheel = 8192 + round(4096 * offset)
                events.append((tick, bytes([224, wheel & 127, wheel >> 7])))
        events.extend([(start, bytes([144, key, note["velocity"]])), (end, bytes([128, key, 0]))])
        if note["midi_bends"]:
            events.append((end, bytes([224, 0, 64])))
    body = bytearray()
    previous = 0
    for tick, message in sorted(events, key=lambda pair: pair[0]):
        body.extend(delta(tick - previous) + message)
        previous = tick
    body.extend([0, 255, 47, 0])
    return struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, PPQ, b"MTrk", len(body)) + body


def run(step, dest, resolve, render):
    audio = sample(resolve(step["input"]), RATE).mean(axis=1)
    wheel = runtime_path(weights(step, [])[0]["path"])
    notes = decode(step, len(audio) / RATE, *infer(audio, wheel))
    if not notes:
        raise ValueError("no notes detected. Check the stem, activation and min_ms")
    if not step["overtones"]:
        notes = [n for n in notes if not overtone(n, notes)]
    tempo = time_notes(notes, step)
    data = dict(ppq=PPQ, tempo_us=tempo, bend_interval_s=HOP / RATE, notes=notes)
    (dest / "notes.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    rows = [[n["tick"]/PPQ, (n["stop"]-n["tick"])/PPQ, n["key"], n["velocity"]] for n in notes]
    bars = math.ceil(max(n["stop"] for n in notes) / (4 * PPQ))
    job = dict(goal="symbolic", seed=step["seed"], bpm=step["bpm"], instruments={"stem": {}},
               sections=[dict(name="take", bars=bars, notes={"stem": rows})])
    (dest / "symbolic.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    path = dest / "notes.mid"
    path.write_bytes(midi(notes, tempo))
    return path


def measure(step, path):
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return {"note_track": bool(data["notes"]) and path.read_bytes() == midi(data["notes"], data["tempo_us"])}
