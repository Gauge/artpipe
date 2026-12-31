"""Two-pass EBU R128 mastering and loop-aware engine delivery."""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
import re
import struct
import tempfile

import audio_timing
import wavcheck

FIELDS = "input reference target_lufs true_peak_dbtp sample_rate bits formats loop_samples class time_reference channel_map"
REQUIRED = "input"
DEFAULT_LUFS = -18
PRESETS = {"music": -16, "sfx": -18, "dialogue": -19}
DEFAULT_FORMATS = ("wav", "ogg", "opus")
FORMATS = (*DEFAULT_FORMATS, "flac", "mp3", "aac")
DEFAULT_RATE = 48000
OPUS_RATE = 48000


def encoders():
    """Fresh options per job, as _encode adds the loop and time tags."""
    return {"ogg": ["-c:a", "libvorbis", "-q:a", "8"],
           "opus": ["-c:a", "libopus", "-b:a", "192k"],
           "flac": ["-c:a", "flac"],
           "mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
           "aac": ["-c:a", "aac", "-b:a", "192k", "-movflags", "use_metadata_tags"]}


def validate(job: dict) -> None:
    if not isinstance(job, dict) or not isinstance(job.get("input"), str) or not job["input"].strip():
        raise ValueError("audiopack needs an input WAV")
    extras = set(job) - set(FIELDS.split()) - {"kind", "id", "seed"}
    if extras:
        raise ValueError(f"unsupported keys {sorted(extras)}")
    if "reference" in job and (not isinstance(job["reference"], str) or not job["reference"].strip()):
        raise ValueError("audiopack reference must be a non-empty WAV path or @step reference")
    if "channel_map" in job:
        import spatial_audio
        spatial_audio.layout(job["channel_map"])
        if (job.get("formats", ["wav"]) != ["wav"]
                or job.keys() & {"reference", "class", "target_lufs", "true_peak_dbtp", "sample_rate", "bits"}):
            raise ValueError("channel_map delivers WAV at source depth, rate and levels. Omit mastering options")
    if "class" in job and (not isinstance(job["class"], str) or job["class"] not in PRESETS):
        raise ValueError("class must be music, sfx or dialogue")
    for key, low, high in (("target_lufs", -70, -5), ("true_peak_dbtp", -9, 0)):
        value = job.get(key, high)
        if type(value) not in (float, int) or not low <= value <= high:
            raise ValueError(f"{key} must be in {low}..{high}")
    rate = job.get("sample_rate", DEFAULT_RATE)
    if type(rate) is not int or not 8000 <= rate <= 192000:
        raise ValueError("sample_rate must be an integer in 8000..192000 Hz")
    bits = job.get("bits", 16)
    if bits != "float32" and (type(bits) is not int or bits not in (16, 24)):
        raise ValueError("bits must be 16, 24 or float32")
    if "formats" in job:
        formats = job["formats"]
        if (not isinstance(formats, list) or not formats or any(f not in FORMATS for f in formats)
                or len(set(formats)) != len(formats)):
            raise ValueError("formats must be a nonempty list of unique wav, ogg, opus, flac, mp3 or aac entries")
    if "time_reference" in job:
        ref = job["time_reference"]
        if type(ref) != int or not 0 <= ref < 2**63 or "wav" not in files(job):
            raise ValueError("time_reference requires a WAV and a nonnegative 63-bit sample origin")
    if job.get("loop_samples") is not None:
        wavcheck.check_loop(job["loop_samples"], 2**32)


def files(job: dict) -> dict[str, str]:
    if "channel_map" in job:
        return {"wav": "master.wav", "downmix": "downmix.wav"}
    return {fmt: ("master.m4a" if fmt == "aac" else f"master.{fmt}")
            for fmt in FORMATS if fmt in job.get("formats", DEFAULT_FORMATS)}


def _loop(job, src, source, resolve):
    if "loop_samples" in job:
        points = job["loop_samples"]
    else:
        points = wavcheck.embedded_loop(src)
        sidecar = src.with_name("audio.json")
        if points is None and sidecar.is_file():
            # Resolve this implicit input too, for containment and manifest hashes.
            meta = json.loads(Path(resolve(sidecar)).read_text(encoding="utf-8-sig"))
            if not isinstance(meta, dict):
                raise ValueError("audio.json must be a JSON object")
            points = meta.get("loop_samples")
            if points is not None and any(meta.get(k, source[k]) != source[k] for k in ("sample_rate", "frames")):
                raise ValueError("audio.json loop metadata does not match the input WAV")
        score_sidecar = src.with_name("score.json")
        if points is None and score_sidecar.is_file():
            meta = json.loads(Path(resolve(score_sidecar)).read_text(encoding="utf-8-sig"))
            if (isinstance(meta, dict) and meta.get("loop", True)
                    and meta.get("sample_rate", source["sample_rate"]) == source["sample_rate"]
                    and meta.get("frames", source["frames"]) == source["frames"]):
                points = [0, source["frames"]]
    if points is not None:
        wavcheck.check_loop(points, source["frames"])
    return points


def _rescale(points, src_rate, rate, frames):
    if points is not None:
        points = [round(x * rate / src_rate) for x in points]
        wavcheck.check_loop(points, frames)
    return points


def _write_smpl(path: Path, points: list[int], rate: int) -> None:
    """Append a single forward, indefinitely repeating loop to the fresh PCM master."""
    start, end = points
    chunk = struct.pack("<4sI15I", b"smpl", 60,
                        0, 0, round(1e9 / rate), 60, 0, 0, 0, 1, 0,
                        0, 0, start, end - 1, 0, 0)
    with path.open("r+b") as stream:
        if stream.seek(0, 2) & 1:
            stream.write(b"\0")
        stream.write(chunk)
        size = stream.tell() - 8
        stream.seek(4)
        stream.write(struct.pack("<I", size))


def _normalization(src: Path, frames: int, rate: int, target: float, ceiling: float) -> str:
    # R128 needs a 400 ms block. Pad short effects only during normalization.
    filters = f"aresample={rate},apad=whole_len={round(0.4 * rate)}"
    filters += f",loudnorm=I={target}:TP={ceiling}:LRA=11"
    log = wavcheck.ffmpeg(src, "-af", filters + ":print_format=json", "-f", "null", "-")
    match = re.search(r'\{\s*"input_i".*?\}', log, re.S)
    if not match:
        raise RuntimeError("ffmpeg returned no loudnorm measurements")
    stats = json.loads(match[0])
    params = {"measured_I": "input_i", "measured_TP": "input_tp", "measured_LRA": "input_lra",
              "measured_thresh": "input_thresh", "offset": "target_offset"}
    for param, key in params.items():
        value = float(stats[key])
        if not math.isfinite(value):
            raise ValueError("cannot master silent audio or audio below the R128 gate")
        filters += f":{param}={value}"
    return filters + f":linear=true,aresample={rate},atrim=end_sample={frames}"


def _levels_at_rate(src: Path, info: dict, rate: int) -> dict:
    if info["sample_rate"] == rate:
        return {"integrated_lufs": info["integrated_lufs"], "true_peak_dbtp": info["true_peak_dbtp"]}
    log = wavcheck.ffmpeg(src, "-af", f"aresample={rate},ebur128=peak=true:framelog=verbose", "-f", "null", "-")
    summary = log.rpartition("Summary:")[2]
    loudness = re.search(r"\bI:\s+(\S+) LUFS", summary)
    peak = re.search(r"Peak:\s+(\S+) dBFS", summary)
    if not loudness or not peak:
        raise RuntimeError("ffmpeg returned no EBU R128 summary")
    lufs, dbtp = float(loudness[1]), float(peak[1])
    return {"integrated_lufs": lufs if math.isfinite(lufs) and lufs > -70 else None,
            "true_peak_dbtp": dbtp if math.isfinite(dbtp) else None}


def _common_pair_gain(
    src: Path, source: dict, ref_path: Path, ref_source: dict,
    rate: int, target: float, ceiling: float, codec: str, staging: Path
) -> tuple[float, dict, dict]:
    """Compute one deterministic linear gain for a paired state set without dynamic limiting."""
    src_lv = _levels_at_rate(src, source, rate)
    ref_lv = _levels_at_rate(ref_path, ref_source, rate)
    known_lufs = [v for v in (src_lv["integrated_lufs"], ref_lv["integrated_lufs"]) if v is not None]
    if not known_lufs:
        raise ValueError("cannot master silent audio or audio below the R128 gate")
    peaks = [v for v in (src_lv["true_peak_dbtp"], ref_lv["true_peak_dbtp"]) if v is not None]
    if not peaks:
        raise ValueError("cannot master silent audio")
    anchor_lufs = max(known_lufs)
    pair_tp = max(peaks)
    desired = target - anchor_lufs
    headroom = ceiling - pair_tp
    gain_db = round(desired if desired <= headroom - 0.05 else headroom - 0.05, 4)

    # Canonical path ordering guarantees identical quantization clamping regardless of step order.
    if pair_tp + gain_db > ceiling - 0.35:
        ref_frames = round(ref_source["frames"] * rate / ref_source["sample_rate"])
        src_frames = round(source["frames"] * rate / source["sample_rate"])
        members = sorted(
            [(str(src.resolve()), src, src_frames), (str(ref_path.resolve()), ref_path, ref_frames)],
            key=lambda item: item[0],
        )
        for attempt in range(3):
            max_tp = -math.inf
            for idx, (_, member_path, member_frames) in enumerate(members):
                probe = staging / f"_pair_probe_{attempt}_{idx}.wav"
                chain = f"aresample={rate},volume={gain_db:.4f}dB,atrim=end_sample={member_frames}"
                wavcheck.ffmpeg(member_path, "-af", chain, "-ar", str(rate), "-c:a", codec, str(probe))
                tp = wavcheck.levels(probe, rate)["true_peak_dbtp"]
                probe.unlink()
                if tp is not None and tp > max_tp:
                    max_tp = tp
            if max_tp <= ceiling:
                break
            gain_db = round(gain_db - (max_tp - ceiling + 0.05), 4)
    return gain_db, src_lv, ref_lv


def _encode(src, dest, filters, args, points, rate, target, ceiling, frames, origin=None, *, fixed_gain=False):
    """Correct from the original, limiting only when gain exceeds headroom."""
    if origin is not None:
        args += ["-write_bext", "1", "-metadata", f"time_reference={origin}"]
    if points and dest.suffix != ".wav":
        start, end = points
        tag = "-metadata:s:a:0" if dest.suffix in (".ogg", ".opus") else "-metadata"
        args += [tag, f"LOOPSTART={start}", tag, f"LOOPLENGTH={end-start}"]
    gain = 0.
    limit = None
    max_attempts = 1 if (fixed_gain and dest.suffix == ".wav") else 7
    for attempt in range(max_attempts):
        chain = filters
        if gain:
            chain += f",volume={gain:.3f}dB"
        if limit is not None:
            limit = max(-24., limit)
            chain += f",alimiter=limit={10**(limit/20)}:level=false:latency=true:attack=2:release=25"
        wavcheck.ffmpeg(src, "-af", chain, "-ar", str(rate), *args, str(dest))
        levels = wavcheck.levels(dest, rate)
        peak, lufs = levels["true_peak_dbtp"], levels["integrated_lufs"]
        if peak is None:
            raise ValueError(f"silent {dest.name} after mastering")
        if fixed_gain:
            if peak <= ceiling:
                break
            if attempt == max_attempts - 1:
                raise ValueError(f"{dest.name} exceeds the true peak ceiling ({peak} dBTP)")
            gain += ceiling - peak - .2
            dest.unlink()
            continue
        error = target - lufs if lufs is not None else 0
        if peak <= ceiling and (abs(error) <= .15 or dest.suffix == ".flac" or attempt >= 5):
            break
        if attempt == 6:
            raise ValueError(f"{dest.name} exceeds the true peak ceiling ({peak} dBTP)")
        if attempt == 5 or lufs is None:
            gain += ceiling - peak - .3
            if limit is not None:
                limit += ceiling - peak - .3
        else:
            gain += error
            if peak + error > ceiling:
                if limit is None:
                    limit = ceiling - .35
                elif peak > ceiling:
                    limit -= peak - ceiling + .2
        dest.unlink()

    if dest.suffix == ".wav" and points:
        _write_smpl(dest, points, rate)
    if dest.suffix == ".wav" and "pcm_f32le" not in args:
        pcm, hz, bits = wavcheck.read_pcm(dest)
        timing = dict(frames=len(pcm), sample_rate=hz, skip_samples=0, discard_padding=0,
                      loop_samples=wavcheck.embedded_loop(dest), time_reference=audio_timing.origin(dest))
    else:
        pcm, timing = audio_timing.decode(dest)
        hz, bits = timing["sample_rate"], "float32"
    if hz != rate:
        raise ValueError(f"unsupported sample rate {rate} for {dest.name}")
    checks = audio_timing.compare(timing, dict(frames=frames, loop_samples=points, time_reference=origin))
    qa = dict(sample_rate=hz, loop_samples=timing["loop_samples"], timing=timing, timing_warnings=checks,
              correction_db=round(gain, 3), limiter_db=round(limit, 3) if limit is not None else None, **levels)
    if dest.suffix == ".wav":
        qa.update(wavcheck.analyze_pcm(pcm, hz, bits=bits, loop_samples=timing["loop_samples"]))
        qa.update(wavcheck.pcm_health(pcm, bits))
    return qa


def _mapped(job, src, dest, resolve):
    """Package spatial PCM without processing individual channels."""
    import spatial_audio

    pcm, rate, bits = wavcheck.read_pcm(src, multichannel=True)
    spatial_audio.check_labels(src, job["channel_map"])
    frames = len(pcm)
    points = _loop(job, src, dict(frames=frames, sample_rate=rate), resolve)
    origin = job.get("time_reference", audio_timing.origin(src))
    result = dest / "audiopack.json"
    if any((dest / name).exists() for name in [result.name, *files(job).values()]):
        raise FileExistsError("audiopack destination already contains delivery files")
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        staging = Path(folder)
        master = staging / "master.wav"
        report = spatial_audio.deliver(master, pcm, rate, bits, job["channel_map"], origin)
        if points:
            _write_smpl(master, points, rate)
        timing = dict(sample_rate=rate, frames=report["qa"]["frames"],
                      loop_samples=wavcheck.embedded_loop(master), time_reference=audio_timing.origin(master))
        if audio_timing.compare(timing, dict(frames=frames, loop_samples=points, time_reference=origin)):
            raise ValueError("Spatial master lost timing metadata")
        report.update(master=dict(timing=timing), files=files(job), loop_samples=points, encoded={},
                      warnings=report["qa"]["warnings"] + report["downmix"]["warnings"])
        (staging / result.name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name in [*files(job).values(), result.name]:
            (staging / name).rename(dest / name)
    return result


def audiopack(job: dict, dest: Path, resolve, render) -> Path:
    del render
    validate(job)
    src = Path(resolve(job["input"]))
    if "channel_map" in job:
        return _mapped(job, src, dest, resolve)
    source = wavcheck.inspect_wav(src, loop=False)
    if source["silent"]:
        raise ValueError("cannot master silent audio")
    ref_path = Path(resolve(job["reference"])) if "reference" in job else None
    ref_source = None
    if ref_path is not None:
        ref_source = wavcheck.inspect_wav(ref_path, loop=False)
        if ref_source["silent"]:
            raise ValueError("cannot master with a silent reference")
    rate = job.get("sample_rate", DEFAULT_RATE)
    frames = round(source["frames"] * rate / source["sample_rate"])
    points = _rescale(_loop(job, src, source, resolve), source["sample_rate"], rate, frames)
    category = job.get("class")
    target = job.get("target_lufs", PRESETS.get(category, DEFAULT_LUFS))
    ceiling = job.get("true_peak_dbtp", -1.5)
    bits = job.get("bits", 16)
    outputs = files(job)
    result = dest / "audiopack.json"
    if result.exists() or any((dest / name).exists() for name in outputs.values()):
        raise FileExistsError("audiopack destination already contains delivery files")

    with tempfile.TemporaryDirectory(dir=dest) as folder:
        staging = Path(folder)
        master = staging / "master.wav"
        codec = "pcm_f32le" if bits == "float32" else f"pcm_s{bits}le"
        common_gain = None
        ref_lv = None
        expected_lufs = target
        if ref_path is not None:
            common_gain, src_lv, ref_lv = _common_pair_gain(
                src, source, ref_path, ref_source, rate, target, ceiling, codec, staging
            )
            filters = f"aresample={rate},volume={common_gain:.4f}dB,atrim=end_sample={frames}"
            expected_lufs = (src_lv["integrated_lufs"] + common_gain) if src_lv["integrated_lufs"] is not None else None
        else:
            filters = _normalization(src, frames, rate, target, ceiling)
        origin = job.get("time_reference")
        if origin is None and "wav" in outputs:
            inherited = audio_timing.origin(src)
            if inherited is not None:
                origin = round(Fraction(inherited * rate, source["sample_rate"]))
        qa = _encode(src, master, filters, ["-c:a", codec], points, rate, target, ceiling, frames, origin,
                     fixed_gain=common_gain is not None)
        if qa["frames"] != frames or qa["sample_rate"] != rate:
            raise ValueError("unexpected master sample rate or duration")
        encoded = {}
        for fmt, args in encoders().items():
            if fmt in outputs:
                # Ogg Opus playback positions always use a 48 kHz clock.
                hz = OPUS_RATE if fmt == "opus" else rate
                loop = _rescale(points, rate, hz, round(frames * hz / rate))
                encoded[fmt] = _encode(master, staging / outputs[fmt], "anull", args, loop, hz, target, ceiling,
                                       round(frames * hz / rate), fixed_gain=common_gain is not None)

        warnings = list(qa["warnings"])
        if source["hard_clipping"]:
            warnings.append("source has full-scale samples, check for clipping")
        for fmt, metrics in {"master": qa, **encoded}.items():
            warnings.extend(f"{fmt} {w}" for w in metrics["timing_warnings"])
            lufs = metrics["integrated_lufs"]
            if lufs is None:
                warnings.append(f"{fmt} has no measurable 400 ms R128 block")
            elif expected_lufs is not None and abs(lufs - expected_lufs) > 0.5:
                warnings.append(f"{fmt} measured {lufs} LUFS, outside {round(expected_lufs, 2)} ±0.5 LU")
        # Keep qa directly comparable to an independent wavcheck report.
        master_details = {key: qa.pop(key) for key in
                          ("timing", "timing_warnings", "loop_samples", "correction_db", "limiter_db")}
        report = {"master": master_details, "class": category, "target_lufs": target, "ceiling_dbtp": ceiling,
                  "loop_samples": points, "files": outputs, "qa": qa,
                  "source": {k: source[k] for k in ("integrated_lufs", "true_peak_dbtp", "clipped_samples")},
                  "encoded": encoded, "warnings": warnings}
        if common_gain is not None:
            report["common_gain_db"] = common_gain
            report["reference"] = ref_lv
        (staging / result.name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in [*outputs.values(), result.name]:
            (staging / name).rename(dest / name)
    return result
