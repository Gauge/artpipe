"""Encode MP4/WebM containers with muxed audio/subtitles and verify A/V stream sync."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image

import capacity
import depth_map
import film_colour
from capabilities.videocut.run import AUDIO_RATE, _load_source, _write_wav16, fit
import film_encode
import wavcheck

STRUCTURAL_MAX_DRIFT_MS = 100.0
STRUCTURAL_MAX_START_PTS_MS = 60.0
_CUT_SILENCE_PEAK = 1e-3


def _decode_wav_f32(path: Path) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
         "-vn", "-ar", str(AUDIO_RATE), "-ac", "2", "-f", "f32le", "pipe:1"],
        capture_output=True, check=True,
    )
    if len(proc.stdout) < 8:
        raise ValueError(f"{path.name} decoded zero audio samples")
    return np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).copy()


def _apply_offset(audio: np.ndarray, offset_ms: float) -> np.ndarray:
    shift = int(round(offset_ms * AUDIO_RATE / 1000.0))
    if shift > 0:
        pad = np.zeros((shift, 2), dtype=np.float32)
        return np.concatenate([pad, audio], axis=0)
    if shift < 0:
        cut = min(len(audio), -shift)
        rem = audio[cut:].copy()
        return rem if len(rem) > 0 else np.zeros((64, 2), dtype=np.float32)
    return audio


def _loop_fill(audio: np.ndarray, target_samples: int) -> np.ndarray:
    if len(audio) == 0 or target_samples <= 0:
        return np.zeros((max(0, target_samples), 2), dtype=np.float32)
    if len(audio) >= target_samples:
        return audio[:target_samples].copy()
    xf = min(int(round(0.010 * AUDIO_RATE)), len(audio) // 4)
    out = audio.copy()
    while len(out) < target_samples:
        chunk = audio.copy()
        if xf > 1 and len(out) >= xf and len(chunk) >= xf:
            phase = np.linspace(0.0, 0.5 * math.pi, xf, dtype=np.float32)[:, None]
            seam = out[-xf:] * np.cos(phase) + chunk[:xf] * np.sin(phase)
            out = np.concatenate([out[:-xf], seam, chunk[xf:]], axis=0)
        else:
            out = np.concatenate([out, chunk], axis=0)
    return out[:target_samples].copy()


def _normalize_lufs(wav_in: Path, wav_out: Path, target_lufs: float) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(wav_in),
         "-af", f"apad=whole_len={int(0.4 * AUDIO_RATE)},loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
         "-ar", str(AUDIO_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(wav_out)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"loudnorm failed: {proc.stderr.strip()[-400:]}")


def _probe_container(path: Path, expect_audio: bool, expect_subs: bool) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "stream=index,codec_type,codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,start_time,duration,nb_frames,sample_rate,channels",
         "-show_entries", "format=format_name,duration,size,bit_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    doc = json.loads(proc.stdout)
    streams = doc.get("streams", [])
    fmt = doc.get("format", {})
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    sstream = next((s for s in streams if s.get("codec_type") == "subtitle"), None)
    if vstream is None:
        raise ValueError(f"{path.name} missing video stream")
    if expect_audio and astream is None:
        raise ValueError(f"{path.name} missing expected audio stream")
    if expect_subs and sstream is None:
        raise ValueError(f"{path.name} missing expected subtitle stream")

    fmt_dur = float(fmt.get("duration") or 0.0)
    v_dur = float(vstream.get("duration") or fmt_dur)
    v_start = float(vstream.get("start_time") or 0.0)
    fps = 0.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = vstream.get(key) or ""
        if "/" in raw:
            n, d = raw.split("/", 1)
            if float(d) > 0 and float(n) > 0:
                fps = float(n) / float(d)
                break

    a_dur = None
    a_start = None
    av_drift_ms = 0.0
    start_pts_drift_ms = 0.0
    loudness = None
    if astream is not None:
        # Decode audio stream length accurately because WebM/Opus omits per-stream duration metadata
        aproc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
             "-vn", "-ar", str(AUDIO_RATE), "-ac", "2", "-f", "f32le", "pipe:1"],
            capture_output=True,
        )
        decoded_samples = len(aproc.stdout) // 8 if aproc.returncode == 0 else 0
        a_dur = decoded_samples / AUDIO_RATE if decoded_samples > 0 else float(astream.get("duration") or fmt_dur)
        a_start = float(astream.get("start_time") or 0.0)
        # Decode exact video frame count to compute true video duration
        vproc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
            capture_output=True, text=True,
        )
        if vproc.returncode == 0 and fps > 0:
            vdoc = json.loads(vproc.stdout)
            v_frames = int((vdoc.get("streams") or [{}])[0].get("nb_read_frames") or 0)
            if v_frames > 0:
                v_dur = v_frames / fps
        av_drift_ms = round(abs(v_dur - a_dur) * 1000.0, 3)
        start_pts_drift_ms = round(abs(v_start - a_start) * 1000.0, 3)
        try:
            loudness = wavcheck.levels(path, AUDIO_RATE)
        except Exception:
            loudness = None

    sync_ok = (
        v_dur > 0
        and (not expect_audio or (
            astream is not None
            and av_drift_ms <= STRUCTURAL_MAX_DRIFT_MS
            and start_pts_drift_ms <= STRUCTURAL_MAX_START_PTS_MS
        ))
    )
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "video_codec": vstream.get("codec_name"),
        "pix_fmt": vstream.get("pix_fmt"),
        "size": [int(vstream["width"]), int(vstream["height"])],
        "fps": round(fps, 4),
        "video_duration_s": round(v_dur, 4),
        "audio_codec": astream.get("codec_name") if astream else None,
        "audio_duration_s": round(a_dur, 4) if a_dur is not None else None,
        "subtitle_codec": sstream.get("codec_name") if sstream else None,
        "av_drift_ms": av_drift_ms,
        "start_pts_drift_ms": start_pts_drift_ms,
        "loudness": loudness,
        "av_sync_ok": sync_ok,
    }


def run(step: dict, dest: Path, resolve, render) -> Path:
    del render
    src_path = Path(resolve(step["input"]))
    audio_path = Path(resolve(step["audio"])) if "audio" in step else None
    sub_path = Path(resolve(step["subtitles"])) if "subtitles" in step else None
    if sub_path is not None and sub_path.suffix.lower() not in (".vtt", ".srt"):
        raise ValueError("videoexport subtitles must be .vtt or .srt (convert TTML or cues.json to vtt/srt)")

    keep_src_audio = bool(step.get("keep_source_audio", True)) and audio_path is None

    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)
        src = _load_source(src_path, staging, 0, keep_src_audio)
        out_fps = float(step["fps"]) if step.get("fps") is not None else float(src["fps"])
        rate_arg = film_encode.frame_rate(out_fps)
        w0, h0 = src["size"]
        out_w = int(step["width"]) if step.get("width") is not None else (w0 + (w0 % 2))
        out_h = int(step["height"]) if step.get("height") is not None else (h0 + (h0 % 2))
        canvas = (out_w, out_h)

        frame_paths = list(src["paths"])
        raw_audio = None
        if audio_path is not None:
            raw_audio = _decode_wav_f32(audio_path)
        elif src["audio"] is not None:
            raw_audio = src["audio"]

        align = step.get("align", "pad_audio")
        audio_wav = None
        notes: list[str] = []
        audio_cut_s = 0.0
        audio_cut_silent: bool | None = None
        if raw_audio is not None:
            raw_audio = _apply_offset(raw_audio, float(step.get("audio_offset_ms", 0.0)))
            orig_audio = raw_audio
            vid_dur = len(frame_paths) / out_fps
            aud_dur = len(orig_audio) / AUDIO_RATE

            if align == "trim":
                keep_frames = max(1, round(len(orig_audio) * out_fps / AUDIO_RATE))
                if keep_frames > 1 and round(keep_frames * AUDIO_RATE / out_fps) > len(orig_audio):
                    keep_frames -= 1
                frame_paths = frame_paths[:keep_frames]
                target_samples = int(round(len(frame_paths) * AUDIO_RATE / out_fps))
                raw_audio = orig_audio[:target_samples]
                if len(raw_audio) < target_samples:  # even one picture outlasts the sound
                    raw_audio = np.pad(raw_audio, ((0, target_samples - len(raw_audio)), (0, 0)))
            elif align == "hold_frame":
                if aud_dur > vid_dur:
                    total_frames = max(len(frame_paths), int(round(aud_dur * out_fps)))
                    if round(total_frames * AUDIO_RATE / out_fps) < len(orig_audio):
                        total_frames += 1
                    frame_paths.extend([frame_paths[-1]] * (total_frames - len(frame_paths)))
                target_samples = int(round(len(frame_paths) * AUDIO_RATE / out_fps))
                if len(orig_audio) < target_samples:
                    pad = np.zeros((target_samples - len(orig_audio), 2), dtype=np.float32)
                    raw_audio = np.concatenate([orig_audio, pad], axis=0)
                else:
                    raw_audio = orig_audio[:target_samples]
            elif align == "loop_audio":
                target_samples = int(round(len(frame_paths) * AUDIO_RATE / out_fps))
                raw_audio = _loop_fill(orig_audio, target_samples)
            else:  # pad_audio
                target_samples = int(round(len(frame_paths) * AUDIO_RATE / out_fps))
                if len(orig_audio) < target_samples:
                    pad = np.zeros((target_samples - len(orig_audio), 2), dtype=np.float32)
                    raw_audio = np.concatenate([orig_audio, pad], axis=0)
                else:
                    raw_audio = orig_audio[:target_samples]

            if align in ("pad_audio", "trim", "loop_audio"):
                cut_samples = len(orig_audio) - target_samples
                frame_samples = AUDIO_RATE / out_fps
                if cut_samples >= frame_samples - 1e-6:
                    audio_cut_s = round(cut_samples / AUDIO_RATE, 4)
                    kept_s = target_samples / AUDIO_RATE
                    tail = orig_audio[target_samples:]
                    audio_cut_silent = bool(float(np.max(np.abs(tail))) < _CUT_SILENCE_PEAK)
                    what = "trailing silence" if audio_cut_silent else "sound"
                    keep_what = "audio length" if audio_cut_silent else "sound"
                    notes.append(
                        f"align={align} cut off {audio_cut_s:.2f} s of {what} after {kept_s:.2f} s; "
                        f"use align=hold_frame to keep the full {keep_what}."
                    )

            raw_wav = staging / "audio_raw.wav"
            _write_wav16(raw_wav, raw_audio)
            if step.get("target_lufs") is not None:
                norm_wav = staging / "audio_norm.wav"
                _normalize_lufs(raw_wav, norm_wav, float(step["target_lufs"]))
                # Re-trim exact sample count after loudnorm apad
                norm_f32 = _decode_wav_f32(norm_wav)
                target_samples = int(round(len(frame_paths) * AUDIO_RATE / out_fps))
                if len(norm_f32) >= target_samples:
                    norm_f32 = norm_f32[:target_samples]
                else:
                    norm_f32 = np.concatenate([norm_f32, np.zeros((target_samples - len(norm_f32), 2), np.float32)], axis=0)
                audio_wav = staging / "audio_final.wav"
                _write_wav16(audio_wav, norm_f32)
            else:
                audio_wav = raw_wav

        rgb_dir = staging / "rgb"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        for i, fp in enumerate(frame_paths):
            with Image.open(fp) as im:
                rgba = fit(depth_map.eight_bit(im).convert("RGBA"), canvas)
                arr = np.asarray(rgba)
                if arr[..., 3].min() < 255:
                    bg = Image.new("RGBA", canvas, (0, 0, 0, 255))
                    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb = rgba.convert("RGB")
                rgb.save(rgb_dir / f"{i:06d}.png", compress_level=1)

        threads = str(capacity.threads(4))
        vcodec, vflags = film_encode.mp4(canvas)
        mp4_path = dest / "video.mp4"
        mp4_cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-threads", threads,
            "-filter_threads", threads,
            "-framerate", rate_arg, "-start_number", "0",
            "-i", str(rgb_dir / "%06d.png"),
        ]
        if audio_wav is not None:
            mp4_cmd.extend(["-i", str(audio_wav)])
        if sub_path is not None:
            mp4_cmd.extend(["-i", str(sub_path)])
        mp4_cmd.extend(["-map", "0:v:0"])
        next_in = 1
        if audio_wav is not None:
            mp4_cmd.extend(["-map", f"{next_in}:a:0", "-c:a", "aac", "-b:a", "192k"])
            next_in += 1
        else:
            mp4_cmd.append("-an")
        if sub_path is not None:
            mp4_cmd.extend(["-map", f"{next_in}:s:0", "-c:s", "mov_text"])
        mp4_cmd.extend(["-c:v", vcodec, *vflags, "-threads", threads,
                        "-vf", film_colour.WRITE, "-movflags", "+faststart", str(mp4_path)])
        res_mp4 = subprocess.run(mp4_cmd, capture_output=True, text=True)
        if res_mp4.returncode != 0:
            raise RuntimeError(f"MP4 export failed: {res_mp4.stderr.strip()[-500:]}")

        containers = {
            "mp4": _probe_container(mp4_path, expect_audio=audio_wav is not None, expect_subs=sub_path is not None)
        }

        if step.get("webm"):
            webm_path = dest / "video.webm"
            webm_sub = None
            if sub_path is not None:
                if sub_path.suffix.lower() == ".vtt":
                    webm_sub = sub_path
                else:
                    webm_sub = staging / "subs.vtt"
                    subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(sub_path), str(webm_sub)], check=True)
            webm_cmd = [
                "ffmpeg", "-y", "-nostdin", "-v", "error", "-threads", threads,
                "-filter_threads", threads,
                "-framerate", rate_arg, "-start_number", "0",
                "-i", str(rgb_dir / "%06d.png"),
            ]
            if audio_wav is not None:
                webm_cmd.extend(["-i", str(audio_wav)])
            if webm_sub is not None:
                webm_cmd.extend(["-i", str(webm_sub)])
            webm_cmd.extend(["-map", "0:v:0"])
            next_in = 1
            if audio_wav is not None:
                webm_cmd.extend(["-map", f"{next_in}:a:0", "-c:a", "libopus", "-b:a", "160k"])
                next_in += 1
            else:
                webm_cmd.append("-an")
            if webm_sub is not None:
                webm_cmd.extend(["-map", f"{next_in}:s:0", "-c:s", "webvtt"])
            webm_cmd.extend([*film_encode.VP9, "-threads", threads, "-vf", film_colour.WRITE, str(webm_path)])
            res_webm = subprocess.run(webm_cmd, capture_output=True, text=True)
            if res_webm.returncode != 0:
                raise RuntimeError(f"WebM export failed: {res_webm.stderr.strip()[-500:]}")
            containers["webm"] = _probe_container(
                webm_path, expect_audio=audio_wav is not None, expect_subs=webm_sub is not None
            )

    worst_drift = max(c["av_drift_ms"] for c in containers.values())
    all_sync = all(c["av_sync_ok"] for c in containers.values())
    report = {
        "schema": "artpipe.videoexport.v1",
        "frames": len(frame_paths),
        "fps": round(out_fps, 4),
        "duration_s": round(len(frame_paths) / out_fps, 4),
        "size": [out_w, out_h],
        "align": align,
        "audio_offset_ms": float(step.get("audio_offset_ms", 0.0)),
        "has_audio": audio_wav is not None,
        "has_subtitles": sub_path is not None,
        "audio_cut_s": audio_cut_s,
        "audio_cut_silent": audio_cut_silent,
        "av_drift_ms": worst_drift,
        "av_sync_ok": all_sync,
        "warnings": notes,
        "containers": containers,
    }
    (dest / "videoexport.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return mp4_path


def warnings(step: dict, dest: Path) -> list[str]:
    del step
    return json.loads((dest / "videoexport.json").read_text(encoding="utf-8")).get("warnings", [])


def measure(step: dict, path: Path) -> dict:
    del step
    report = json.loads((path.parent / "videoexport.json").read_text(encoding="utf-8"))
    return {
        "av_sync": bool(report.get("av_sync_ok")),
        "av_drift_ms": float(report.get("av_drift_ms", 0.0)),
    }
