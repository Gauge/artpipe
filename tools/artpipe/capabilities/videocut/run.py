"""Trim, join, crossfade, speed-scale and reverse clips or PNG sequences."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageOps

import capacity
import depth_map
import film_colour
import film_encode
import vid2sheet

AUDIO_RATE = 48000


def _probe_video(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=index,codec_type,width,height,r_frame_rate,avg_frame_rate,start_time,channels:stream_disposition=default,attached_pic",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(proc.stdout)
    picture = (stream for stream in info.get("streams", []) if stream.get("codec_type") == "video"
               and not stream.get("disposition", {}).get("attached_pic"))
    vstream = max(picture, key=lambda stream: (stream.get("disposition", {}).get("default", 0),
                                               stream.get("width", 0) * stream.get("height", 0)), default=None)
    if vstream is None:
        raise ValueError(f"{path.name} has no video stream")
    sound = (stream for stream in info.get("streams", []) if stream.get("codec_type") == "audio")
    astream = max(sound, key=lambda stream: (stream.get("disposition", {}).get("default", 0),
                                            stream.get("channels", 0)), default=None)
    late = float(astream.get("start_time") or 0) - float(vstream.get("start_time") or 0) if astream else 0.0
    rates = []
    for key in ("avg_frame_rate", "r_frame_rate"):
        num, _, den = (vstream.get(key) or "").partition("/")
        if den and float(den) > 0 and float(num) > 0:
            rates.append(float(num) / float(den))
    fps = rates[0] if rates else 24.0
    return {
        "fps": fps,
        "size": (int(vstream["width"]), int(vstream["height"])),
        "video_index": vstream["index"],
        "audio_index": astream["index"] if astream else None,
        "audio_late_s": late,
        # Phones film with a changing rate: the frames then need their own times, not one step each.
        "steady": len(rates) < 2 or abs(rates[0] - rates[1]) < .005 * rates[1],
    }


def _on_picture_time(samples: np.ndarray, late_s: float) -> np.ndarray:
    """A sound track may start after or before the picture. Give it silence, or cut it, so that both start together."""
    shift = int(round(late_s * AUDIO_RATE))
    if shift < 0:
        return samples[-shift:].copy()
    return np.concatenate([np.zeros((shift, 2), np.float32), samples])


def _load_source(path: Path, staging: Path, idx: int, keep_audio: bool) -> dict:
    if path.is_dir():
        files = vid2sheet.png_sequence(path)
        if not files:
            raise ValueError(f"{path} contains no PNG frames")
        meta = vid2sheet.directory_playback(path, len(files))
        with Image.open(files[0]) as im:
            size = im.size
        return {"paths": files, "fps": float(meta.get("fps", 24.0)), "size": size, "audio": None}

    if path.suffix.lower() == ".json":
        defaults, rels = vid2sheet.read_sequence(path)
        files = [(path.parent / p).resolve() if not Path(p).is_absolute() else Path(p) for p in rels]
        if not files:
            raise ValueError(f"{path} lists no PNG frames")
        with Image.open(files[0]) as im:
            size = im.size
        return {"paths": files, "fps": float(defaults.get("fps", 24.0)), "size": size, "audio": None}

    probe = _probe_video(path)
    fdir = staging / f"src_{idx:03d}"
    fdir.mkdir(parents=True, exist_ok=True)
    threads = str(capacity.threads(4))
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", threads, "-i", str(path), "-map", f"0:{probe['video_index']}",
         *(["-fps_mode", "passthrough"] if probe["steady"] else ["-vf", f"fps={film_encode.frame_rate(probe['fps'])}:start_time=0"]),
         *film_colour.READ, str(fdir / "%06d.png")],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed on {path.name}: {proc.stderr.strip()[-400:]}")
    files = vid2sheet.png_sequence(fdir)
    if not files:
        raise ValueError(f"{path.name} decoded zero video frames")
    audio = None
    if keep_audio and probe["audio_index"] is not None:
        aproc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-threads", threads, "-i", str(path),
             "-map", f"0:{probe['audio_index']}", "-ar", str(AUDIO_RATE), "-ac", "2", "-f", "f32le", "pipe:1"],
            capture_output=True,
        )
        # One bad packet leaves a short gap and an empty track holds no sound. FFmpeg fails when nothing of a track decodes.
        if aproc.returncode:
            problem = aproc.stderr.decode(errors="replace").strip()[-400:]
            raise RuntimeError(f"audio decode failed on {path.name}: {problem}. To go on without its sound, set keep_audio: false "
                               "(videocut) or keep_source_audio: false (videoexport)")
        if len(aproc.stdout) >= 8:
            audio = _on_picture_time(np.frombuffer(aproc.stdout, dtype="<f4").reshape(-1, 2), probe["audio_late_s"])
    with Image.open(files[0]) as im:  # the decoder has applied the rotation of a phone clip
        size = im.size
    return {"paths": files, "fps": probe["fps"], "size": size, "audio": audio}


def fit(rgba: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Bring a frame to the canvas. Shapes within 5% fill it and lose a little at two sides, where black bars would only be
    thin lines that appear at a cut. Other shapes keep the whole picture between bars."""
    if rgba.size == size:
        return rgba.copy()
    ratio = rgba.width * size[1] / (rgba.height * size[0])
    if .95 <= ratio <= 1 / .95:
        return ImageOps.fit(rgba, size, method=Image.Resampling.LANCZOS)
    return ImageOps.pad(rgba, size, method=Image.Resampling.LANCZOS, color=(0, 0, 0, 255))


def _fit_rgba(path: Path, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as im:
        rgba = depth_map.eight_bit(im).convert("RGBA")
        return fit(rgba, size)


def _pixels(item, size: tuple[int, int]) -> np.ndarray:
    """RGBA pixels of a frame: a file, or (frame, frame, share of the second) inside a dissolve."""
    if isinstance(item, tuple):
        a, b, alpha = item
        first, second = _pixels(a, size), _pixels(b, size)
        weight_a = (1.0 - alpha) * first[..., 3:]
        weight_b = alpha * second[..., 3:]
        opacity = weight_a + weight_b
        premultiplied = weight_a * first[..., :3] + weight_b * second[..., :3]
        colour = np.divide(premultiplied, opacity, out=premultiplied, where=opacity > 0)
        mixed = np.concatenate([colour, opacity], axis=-1)
        return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    return np.asarray(_fit_rgba(item, size), dtype=np.uint8)


def _atempo_chain(speed: float) -> str:
    factors = []
    rem = float(speed)
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def _stretch_audio(samples: np.ndarray, speed: float, target_samples: int) -> np.ndarray:
    if len(samples) == 0 or target_samples <= 0:
        return np.zeros((max(0, target_samples), 2), dtype=np.float32)
    if abs(speed - 1.0) > 1e-3:
        # atempo gives nothing back for less than one of its windows. The silence behind the cut is trimmed below.
        padding = np.zeros((int(8192 * max(1.0, speed)), 2), dtype=np.float32)
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-f", "f32le", "-ar", str(AUDIO_RATE), "-ac", "2",
             "-i", "pipe:0", "-af", _atempo_chain(speed), "-f", "f32le", "pipe:1"],
            input=np.concatenate([samples, padding]).astype("<f4").tobytes(), capture_output=True,
        )
        if proc.returncode or len(proc.stdout) < 8:
            problem = proc.stderr.decode(errors="replace").strip()[-400:]
            raise RuntimeError(f"Audio stretch failed at {speed:g}×: {problem}")
        samples = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).copy()
    if len(samples) >= target_samples:
        return samples[:target_samples].copy()
    out = np.zeros((target_samples, 2), dtype=np.float32)
    out[:len(samples)] = samples
    return out


def _write_wav16(path: Path, audio: np.ndarray) -> None:
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.999:
        audio = audio * (0.999 / peak)
    pcm = np.clip(np.rint(audio * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(AUDIO_RATE)
        wav.writeframes(pcm.tobytes())


def run(step: dict, dest: Path, resolve, render) -> Path:
    del render
    clip_paths = [Path(resolve(ref)) for ref in step["clips"]]
    keep_audio = bool(step.get("keep_audio", True))

    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)
        sources = [_load_source(p, staging, i, keep_audio) for i, p in enumerate(clip_paths)]
        out_fps = float(step["fps"]) if step.get("fps") is not None else float(sources[0]["fps"])
        rate_arg = film_encode.frame_rate(out_fps)
        w0, h0 = sources[0]["size"]
        out_w = int(step["width"]) if step.get("width") is not None else (w0 + (w0 % 2))
        out_h = int(step["height"]) if step.get("height") is not None else (h0 + (h0 % 2))
        canvas_size = (out_w, out_h)

        raw_cuts = step.get("cuts")
        if raw_cuts is None:
            raw_cuts = [
                {
                    "clip": i,
                    "start": step.get("start", 0.0),
                    "end": step.get("end"),
                    "speed": step.get("speed", 1.0),
                    "reverse": step.get("reverse", False),
                }
                for i in range(len(sources))
            ]

        any_audio = keep_audio and any(s["audio"] is not None for s in sources)
        seg_frames: list[list] = []  # only names: a minute of HD pictures would fill the memory
        seg_audios: list[np.ndarray] = []
        seg_records: list[dict] = []
        notes: list[str] = []

        for seg_idx, spec in enumerate(raw_cuts):
            c_idx = int(spec.get("clip", min(seg_idx, len(sources) - 1)))
            src = sources[c_idx]
            src_fps = src["fps"]
            src_n = len(src["paths"])
            src_dur = src_n / src_fps
            s_time = float(spec.get("start", 0.0))
            e_time = float(spec["end"]) if spec.get("end") is not None else src_dur
            if s_time >= src_dur:
                raise ValueError(f"Segment {seg_idx} start ({s_time:.3f}s) reaches or exceeds clip duration ({src_dur:.3f}s)")
            e_time = min(src_dur, e_time)
            if e_time <= s_time:
                raise ValueError(f"Segment {seg_idx} has empty range [{s_time:.3f}, {e_time:.3f}]")

            speed = float(spec.get("speed", 1.0))
            rev = bool(spec.get("reverse", False))
            seg_out_dur = (e_time - s_time) / speed
            out_count = max(1, int(round(seg_out_dur * out_fps)))

            frames_arr = []
            for k in range(out_count):
                rel_out = (k + 0.5) / out_fps if out_count > 1 else seg_out_dur / 2
                if rev:
                    src_t = e_time - rel_out * speed
                else:
                    src_t = s_time + rel_out * speed
                f_i = max(0, min(src_n - 1, int(math.floor(src_t * src_fps))))
                frames_arr.append(src["paths"][f_i])
            seg_frames.append(frames_arr)

            target_a_len = int(round(out_count * AUDIO_RATE / out_fps))
            if any_audio:
                if src["audio"] is not None:
                    a0 = max(0, min(len(src["audio"]), int(round(s_time * AUDIO_RATE))))
                    a1 = max(a0, min(len(src["audio"]), int(round(e_time * AUDIO_RATE))))
                    # Sound the caller asked for beyond the last picture. An end inside the clip is a cut on purpose.
                    asked = len(src["audio"]) if spec.get("end") is None else min(
                        len(src["audio"]), int(round(float(spec["end"]) * AUDIO_RATE)))
                    cut_n = asked - a1
                    if cut_n >= AUDIO_RATE / out_fps - 1e-6:
                        tail = src["audio"][a1:asked]
                        what = "trailing silence" if float(np.max(np.abs(tail))) < 1e-3 else "sound"
                        notes.append(
                            f"Segment {seg_idx} cut off {cut_n / AUDIO_RATE:.2f} s of overhanging {what} after clip end ({src_dur:.2f} s)."
                        )
                    chunk = src["audio"][a0:a1].copy()
                    if rev:
                        chunk = chunk[::-1].copy()
                    seg_audios.append(_stretch_audio(chunk, speed, target_a_len))
                else:
                    seg_audios.append(np.zeros((target_a_len, 2), dtype=np.float32))

            seg_records.append({
                "segment": seg_idx,
                "clip": c_idx,
                "source_start_s": round(s_time, 4),
                "source_end_s": round(e_time, 4),
                "speed": speed,
                "reverse": rev,
                "frames": out_count,
            })

        xfade_req = int(round(float(step.get("crossfade_s", 0.0)) * out_fps))
        merged_frames = list(seg_frames[0])
        merged_audio = seg_audios[0] if any_audio else None
        actual_xfades: list[int] = []

        for nxt_idx in range(1, len(seg_frames)):
            nxt_f = seg_frames[nxt_idx]
            xf = min(xfade_req, len(merged_frames) - 1, len(nxt_f) - 1) if xfade_req > 0 else 0
            xf = max(0, xf)
            actual_xfades.append(xf)
            if xf > 0:
                blended = []
                for j in range(xf):
                    alpha = (j + 1) / (xf + 1)
                    blended.append((merged_frames[len(merged_frames) - xf + j], nxt_f[j], alpha))
                merged_frames = merged_frames[: len(merged_frames) - xf] + blended + nxt_f[xf:]
            else:
                merged_frames.extend(nxt_f)

            if any_audio and merged_audio is not None:
                nxt_a = seg_audios[nxt_idx]
                axf = int(round(xf * AUDIO_RATE / out_fps))
                axf = max(0, min(axf, len(merged_audio), len(nxt_a)))
                if axf > 1:
                    phase = np.linspace(0.0, 0.5 * math.pi, axf, dtype=np.float32)[:, None]
                    overlap = merged_audio[-axf:] * np.cos(phase) + nxt_a[:axf] * np.sin(phase)
                    merged_audio = np.concatenate([merged_audio[:-axf], overlap, nxt_a[axf:]], axis=0)
                else:
                    merged_audio = np.concatenate([merged_audio, nxt_a], axis=0)

        frames_dir = dest / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        mp4_rgb_dir = staging / "mp4_rgb"
        mp4_rgb_dir.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(merged_frames):
            arr = _pixels(item, canvas_size)
            im = Image.fromarray(arr, mode="RGBA")
            im.save(frames_dir / f"{i:04d}.png", compress_level=2)
            # YUV420p has no alpha
            if arr[..., 3].min() < 255:
                bg = Image.new("RGBA", canvas_size, step.get("background") or "#000000")
                rgb = Image.alpha_composite(bg, im).convert("RGB")
            else:
                rgb = im.convert("RGB")
            rgb.save(mp4_rgb_dir / f"{i:06d}.png", compress_level=1)

        total_frames = len(merged_frames)
        loop = bool(step.get("loop", False))
        vid2sheet.write_sequence(
            dest, total_frames, out_fps, [out_w, out_h], [out_w // 2, out_h // 2], "center", loop, "normal"
        )

        audio_wav = None
        if any_audio and merged_audio is not None and len(merged_audio) > 0:
            expected_a = int(round(total_frames * AUDIO_RATE / out_fps))
            if len(merged_audio) > expected_a:
                merged_audio = merged_audio[:expected_a]
            elif len(merged_audio) < expected_a:
                pad = np.zeros((expected_a - len(merged_audio), 2), dtype=np.float32)
                merged_audio = np.concatenate([merged_audio, pad], axis=0)
            audio_wav = dest / "audio.wav"
            _write_wav16(audio_wav, merged_audio)

        vcodec, vflags = film_encode.mp4(canvas_size)
        threads = str(capacity.threads(4))
        target_mp4 = dest / "video.mp4"
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-threads", threads, "-filter_threads", threads,
            "-framerate", rate_arg, "-start_number", "0",
            "-i", str(mp4_rgb_dir / "%06d.png"),
        ]
        if audio_wav is not None:
            cmd.extend(["-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.extend([
            "-c:v", vcodec, *vflags, "-threads", threads,
            "-vf", film_colour.WRITE, "-movflags", "+faststart",
            str(target_mp4),
        ])
        enc = subprocess.run(cmd, capture_output=True, text=True)
        if enc.returncode != 0:
            raise RuntimeError(f"ffmpeg MP4 encode failed: {enc.stderr.strip()[-500:]}")

    report = {
        "schema": "artpipe.videocut.v1",
        "clips_count": len(clip_paths),
        "segments": seg_records,
        "crossfade_frames": actual_xfades,
        "frames": total_frames,
        "fps": round(out_fps, 4),
        "duration_s": round(total_frames / out_fps, 4),
        "size": [out_w, out_h],
        "video_codec": vcodec,
        "has_audio": audio_wav is not None,
        "audio_file": "audio.wav" if audio_wav is not None else None,
        "warnings": notes,
    }
    (dest / "videocut.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return target_mp4


def warnings(step: dict, dest: Path) -> list[str]:
    del step
    return json.loads((dest / "videocut.json").read_text(encoding="utf-8")).get("warnings", [])


def measure(step: dict, path: Path) -> dict:
    del step
    report = json.loads((path.parent / "videocut.json").read_text(encoding="utf-8"))
    return {
        "nonempty_clip": path.is_file() and path.stat().st_size > 0 and report.get("frames", 0) >= 1,
    }
