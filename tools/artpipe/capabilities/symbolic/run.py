"""Standard MIDI file type 1, General MIDI SoundFont synthesis and dry additive synthesis."""
import atexit
from fractions import Fraction
from functools import lru_cache
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from music_grid import RATE, aligned, write_pcm
from paths import runtime_path
from .plan import PPQ, score

SOUNDFONT = "packages/symbolic/FluidR3Mono_GM.sf3"
WHEEL = "packages/symbolic/tinysoundfont-0.3.7-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
_MAX_VOICES = 64
_TEMP_DIRS = []


def vlq(n):
    if not 0 <= n <= 0x0fffffff:
        raise ValueError("MIDI variable-length quantity must fit 28 bits")
    groups = [n & 127]
    n >>= 7
    while n:
        groups.append(128 | (n & 127))
        n >>= 7
    return bytes(reversed(groups))


def meta(kind, data):
    return bytes([255, kind]) + vlq(len(data)) + data


def track_chunk(events, ticks):
    data = bytearray()
    last = 0
    # Stable order at time zero keeps track settings ahead of notes.
    for at, event in sorted(events, key=lambda pair: pair[0]):
        data.extend(vlq(at - last))
        data.extend(event)
        last = at
    data.extend(vlq(ticks - last) + meta(47, b""))
    return b"MTrk" + struct.pack(">I", len(data)) + data


def midi(song):
    conductor = [(tick, meta(81, us.to_bytes(3, "big"))) for tick, us in song["tempos"]]
    conductor.extend((tick, meta(88, bytes([num, den.bit_length() - 1, 24, 8])))
                     for tick, (num, den) in song["meters"])
    conductor.extend((s["tick"], meta(6, s["name"].encode())) for s in song["sections"])
    tracks = [track_chunk(conductor, song["ticks"])]
    for name, part in song["instruments"].items():
        channel = part["channel"]
        events = [(0, meta(3, name.encode())), (0, bytes([0xC0 | channel, part["program"]]))]
        # Notes arrive in onset order, so a retrigger follows the prior note-off.
        for start, stop, key, velocity in part["notes"]:
            events.append((start, bytes([0x90 | channel, key, velocity])))
            events.append((stop, bytes([0x80 | channel, key, 0])))
        tracks.append(track_chunk(events, song["ticks"]))
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), PPQ) + b"".join(tracks)


def read_vlq(stream):
    value = 0
    for _ in range(4):
        byte, = stream.read(1)
        value = value * 128 + (byte & 127)
        if byte < 128:
            return value
    raise ValueError("Invalid MIDI delta or length")


def readback(path, song):
    """Reimport our explicit-status type 1 subset and time both edges of each note."""
    data = BytesIO(path.read_bytes())
    magic, size, form, tracks, ppq = struct.unpack(">4sIHHH", data.read(14))
    if (magic, size, form, tracks, ppq) != (b"MThd", 6, 1, len(song["instruments"]) + 1, PPQ):
        raise ValueError("MIDI header mismatch")
    tempos, meters, notes = [], [], []
    for _ in range(tracks):
        tag, size = struct.unpack(">4sI", data.read(8))
        if tag != b"MTrk":
            raise ValueError("Missing MIDI track")
        stream = BytesIO(data.read(size))
        tick = 0
        while stream.tell() < size:
            tick += read_vlq(stream)
            status, key = stream.read(2)
            if status == 255:
                payload = stream.read(read_vlq(stream))
                if key == 81:
                    tempos.append([tick, int.from_bytes(payload, "big")])
                elif key == 88:
                    meters.append([tick, [payload[0], 1 << payload[1]]])
            elif status >> 4 in (8, 9):
                velocity, = stream.read(1)
                notes.append((tick, status, key, velocity))
            elif status >> 4 != 12:
                raise ValueError("Unexpected MIDI event")
        if tick != song["ticks"]:
            raise ValueError("MIDI track length changed")
    if tempos != song["tempos"] or meters != song["meters"]:
        raise ValueError("MIDI conductor changed")
    expected = []
    for part in song["instruments"].values():
        ch = part["channel"]
        for (a, b, key, vel), (start, stop) in zip(part["notes"], part["note_frames"], strict=True):
            expected.extend([((a, 144 + ch, key, vel), start), ((b, 128 + ch, key, 0), stop)])
    # Sweep the imported conductor once in chronological order, independently
    # of the renderer's random-access bar/tick map.
    elapsed = last = index = worst = 0
    tempo = 500000
    for event, (wanted, frame) in zip(sorted(notes), sorted(expected), strict=True):
        if event != wanted:
            raise ValueError("MIDI note mismatch")
        while index < len(tempos) and tempos[index][0] <= event[0]:
            tick, us = tempos[index]
            elapsed += (tick - last) * tempo
            last, tempo = tick, us
            index += 1
        elapsed += (event[0] - last) * tempo
        last = event[0]
        actual = round(Fraction(elapsed * RATE, ppq * 1000000))
        worst = max(worst, abs(actual - frame))
    return dict(note_edges=len(notes), max_frame_error=worst,
                tempo_events=len(tempos), meter_events=len(meters))


def synth(part, frames):
    layer = np.zeros((frames, 1), dtype=np.float32)
    attack = part["attack_ms"] * RATE / 1000
    release = part["release_ms"] * RATE / 1000
    for (_, _, key, velocity), (start, stop) in zip(part["notes"], part["note_frames"], strict=True):
        freq = 440 * 2 ** ((key - 69) / 12)
        i = np.arange(stop - start, dtype=np.float64)
        phase = (2 * np.pi * freq / RATE) * i
        note = np.zeros_like(i)
        for h, amplitude in enumerate(part["harmonics"], 1):
            if h * freq >= RATE / 2:
                break
            if amplitude:
                note += amplitude * np.sin(h * phase)
        if attack:
            note *= np.minimum(1, i / attack)
        if release:
            note *= np.minimum(1, i[::-1] / release)
        layer[start:stop, 0] += note * (part["gain"] * velocity / (127 * sum(part["harmonics"])))
    return layer


@lru_cache(maxsize=1)
def _tsf_module(wheel_path):
    name = "tinysoundfont._tinysoundfont"
    if name in sys.modules:
        return sys.modules[name]
    with ZipFile(wheel_path) as archive:
        member = next((m for m in archive.namelist()
                       if m.startswith("tinysoundfont/_tinysoundfont") and m.endswith(".so")), None)
        if member is None:
            raise RuntimeError(f"TinySoundFont native extension not found in {wheel_path}")
        tmpdir = tempfile.TemporaryDirectory(prefix="artpipe-tsf-")
        _TEMP_DIRS.append(tmpdir)
        atexit.register(tmpdir.cleanup)
        so_path = Path(tmpdir.name) / Path(member).name
        so_path.write_bytes(archive.read(member))
    spec = importlib.util.spec_from_file_location(name, so_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


@lru_cache(maxsize=2)
def _soundfont(wheel_path, sf_path):
    module = _tsf_module(wheel_path)
    sf = module.SoundFont(sf_path)
    sf.set_output(module.OutputMode.Mono, RATE, 0.0)
    sf.set_max_voices(_MAX_VOICES)
    flush_preset = max(0, sf.get_preset_index(0, 12))
    return sf, flush_preset, np.empty(512, dtype=np.float32)


def _clean_reset(sf, flush_preset, flush_buf):
    """Stop active notes and flush biquad filter memory across all voice slots."""
    sf.reset()
    for i in range(_MAX_VOICES):
        sf.note_on(flush_preset, 36 + (i % 48), 1e-30)
    sf.render(flush_buf.view(np.uint8), False)
    sf.reset()


@lru_cache(maxsize=256)
def _preset_ref(wheel_path, sf_path, is_drums, program):
    sf, flush_preset, flush_buf = _soundfont(wheel_path, sf_path)
    probe = np.empty(round(0.15 * RATE), dtype=np.float32)
    peak = 0.0
    for key in ((36, 38, 42, 49) if is_drums else (48, 60, 72)):
        _clean_reset(sf, flush_preset, flush_buf)
        sf.channel_set_bank(0, 128 if is_drums else 0)
        sf.channel_set_preset_number(0, program, is_drums)
        sf.channel_note_on(0, key, 1.0)
        sf.render(probe.view(np.uint8), False)
        peak = max(peak, float(np.max(np.abs(probe))))
    return max(peak, 0.01)


def _require_soundfont():
    wheel = runtime_path(WHEEL)
    sf_file = runtime_path(SOUNDFONT)
    if not wheel.is_file() or not sf_file.is_file():
        exc = RuntimeError("Missing General MIDI SoundFont or TinySoundFont player. Run ./art install symbolic, "
                           "or set synth=additive for plain computed tones that ignore the instrument programs")
        exc.code = "missing_dependencies"
        exc.fix_cmd = "./art install symbolic"
        raise exc
    return str(wheel), str(sf_file)


def _shape_soundfont_timbre(out, program, notes, *, is_drums=False, loop=True, body=False, lowpass=False):
    """The two shapings a caller may ask for: soundboard body on the guitars, and softer notes sounding duller."""
    frames = len(out)
    if is_drums or frames < 64 or not notes:
        return out
    mean_vel = float(np.mean([n[3] for n in notes])) / 127.0
    need_body = body and program in (24, 25)
    need_lp = lowpass and mean_vel < 0.92
    if not need_body and not need_lp:
        return out

    pad = 0 if loop else min(frames, int(0.25 * RATE))
    n_fft = frames + pad
    freqs = np.fft.rfftfreq(n_fft, 1.0 / RATE)
    mag = np.ones_like(freqs, dtype=np.float64)
    if need_body:
        safe_f = np.maximum(freqs, 10.0)
        body_db = 4.5 * np.exp(-0.5 * (np.log2(safe_f / 210.0) / 0.65) ** 2)
        quack_db = -5.5 * np.exp(-0.5 * (np.log2(safe_f / 1450.0) / 0.75) ** 2)
        mag *= 10.0 ** ((body_db + quack_db) / 20.0)
    if need_lp:
        fc = min(18000.0, max(950.0, 18000.0 * (2.0 ** (-4.0 * (1.0 - mean_vel)))))
        mag /= np.sqrt(1.0 + (freqs / fc) ** 4)

    # Causal minimum-phase reconstruction preserves crisp transient onsets and exact loop wrap.
    log_mag = np.log(np.maximum(mag, 1e-5))
    cep = np.fft.irfft(log_mag, n=n_fft)
    cep[1 : (n_fft + 1) // 2] *= 2.0
    cep[n_fft // 2 + 1 :] = 0.0
    transfer = np.exp(np.fft.rfft(cep, n=n_fft))

    work = out if pad == 0 else np.pad(out, (0, pad))
    shaped = np.fft.irfft(np.fft.rfft(work.astype(np.float64), n=n_fft) * transfer, n=n_fft)
    return shaped[:frames].astype(np.float32)


def synth_soundfont(part, frames, *, loop=True, sections=(), body=False, lowpass=False):
    wheel_s, sf_s = _require_soundfont()
    sf, flush_preset, flush_buf = _soundfont(wheel_s, sf_s)
    is_drums = part["channel"] == 9
    program = part["program"]
    bank = 128 if is_drums else 0
    if sf.get_preset_index(bank, program) < 0:
        raise ValueError(f"SoundFont has no preset for bank {bank} program {program}")
    ref = _preset_ref(wheel_s, sf_s, is_drums, program)
    _clean_reset(sf, flush_preset, flush_buf)
    sf.channel_set_bank(0, bank)
    sf.channel_set_preset_number(0, program, is_drums)
    events = []
    for (_, _, key, velocity), (start, stop) in zip(part["notes"], part["note_frames"], strict=True):
        events.append((start, 1, key, velocity))
        events.append((stop, 0, key, 0))
    # Trigger note-offs ahead of note-ons at the same sample boundary.
    events.sort(key=lambda item: (item[0], item[1]))
    out = np.zeros(frames, dtype=np.float32)
    cursor = 0
    for frame, kind, key, velocity in events:
        if frame > cursor:
            sf.render(out[cursor:frame].view(np.uint8), False)
            cursor = frame
        if kind:
            sf.channel_note_on(0, key, velocity / 127.0)
        else:
            sf.channel_note_off(0, key)
    if frames > cursor:
        sf.render(out[cursor:frames].view(np.uint8), False)
    if loop and frames > 0:
        tail = np.empty(min(4096, frames), dtype=np.float32)
        limit = min(frames * 2, 4 * RATE)
        offset = 0
        while offset < limit:
            n = min(len(tail), limit - offset)
            buf = tail[:n]
            sf.render(buf.view(np.uint8), False)
            if float(np.max(np.abs(buf))) < 1e-5:
                break
            np.add.at(out, (np.arange(n) + offset) % frames, buf)
            offset += n
    out = _shape_soundfont_timbre(out, program, part["notes"], is_drums=is_drums, loop=loop,
                                  body=body, lowpass=lowpass)
    return (out * (part["gain"] / ref)).reshape(-1, 1)


def run(step, dest, resolve, render):
    use_sf = step.get("synth", "soundfont") == "soundfont"
    if use_sf:
        _require_soundfont()
    song = score(step)
    (dest / "score.mid").write_bytes(midi(song))
    song["midi_readback"] = readback(dest / "score.mid", song)
    if step.get("events") and song["midi_readback"]["max_frame_error"]:
        raise ValueError("Imported MIDI timestamps differ from stem timing")
    (dest / "score.json").write_text(json.dumps(song, indent=2) + "\n")
    (dest / "stems").mkdir()
    mix = np.zeros((song["frames"], 1), dtype=np.float32)
    loop = step.get("loop", True)
    sections = song.get("sections", ())
    for part in song["instruments"].values():
        layer = (synth_soundfont(part, song["frames"], loop=loop, sections=sections,
                                 body=song["guitar_body"], lowpass=song["velocity_lowpass"])
                 if use_sf else synth(part, song["frames"]))
        write_pcm(dest / part["path"], layer)
        mix += layer
    write_pcm(dest / "mix.wav", mix)
    return dest / "score.mid"


def measure(step, path):
    import registry
    song = score(registry.normalize(step))
    if path.read_bytes() != midi(song):
        return {"bar_grid": False}
    song["midi_readback"] = readback(path, song)
    wavs = ["mix.wav", *(part["path"] for part in song["instruments"].values())]
    return {"bar_grid": (json.loads((path.parent / "score.json").read_text()) == song
                         and all(aligned(path.parent / p, song["frames"], 1) for p in wavs))}
