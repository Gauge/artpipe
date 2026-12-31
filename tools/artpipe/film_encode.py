"""Choose a software encoder for an Artpipe MP4, and the VP9 quality of finished WebM."""
from functools import lru_cache
import subprocess
import sys

PROBE_TIMEOUT = 10.0
# Measured on soft gradients and moving edges at delivery resolution.
VP9 = ("-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "14", "-deadline", "good", "-cpu-used", "3")


def frame_rate(fps):
    rate = f"{fps:.6f}"
    if rate == "0.000000":
        raise ValueError(f"fps {fps} rounds to zero for FFmpeg. Supply a higher frame rate.")
    return rate


@lru_cache(maxsize=1)
def _encoders():
    try:
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-encoders"], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return set()
    return {line.split()[1] for line in proc.stdout.splitlines() if line.startswith(" V")} if proc.returncode == 0 else set()


@lru_cache(maxsize=2)
def _works(codec):
    """An FFmpeg build can list an encoder whose linked library will not open."""
    black = bytes([16]) * (16 * 16) + bytes([128]) * (16 * 16 // 2)
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-f", "rawvideo", "-pixel_format", "yuv420p",
             "-video_size", "16x16", "-framerate", "24", "-i", "pipe:0", "-frames:v", "1", "-an",
             "-c:v", codec, "-threads", "1", "-f", "h264", "pipe:1"],
            input=black, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=PROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0 and bool(result.stdout)


@lru_cache(maxsize=1)
def _warn_mpeg4():
    print("H.264 is unavailable for this clip. Browsers may not play the MPEG-4 Part 2 video.", file=sys.stderr)


def mp4(size, *, fallback_quality=2):
    encoders = _encoders()
    if "libx264" in encoders and _works("libx264"):
        # CRF 18 left a one-frame mark in a smooth shaded area of a saved preview.
        return "libx264", ("-preset", "fast", "-crf", "12")
    if "libopenh264" in encoders and min(size) >= 16 and _works("libopenh264"):
        # Frequent keyframes clear the specks this encoder can leave by moving edges.
        return "libopenh264", ("-b:v", "8M", "-g", "6")
    _warn_mpeg4()
    return "mpeg4", ("-q:v", str(fallback_quality))


def _has_audio(value, home):
    """Only a confirmed audio stream warrants refusing an otherwise silent job."""
    import paths

    if not isinstance(value, str) or value.startswith(("@", "$")):
        return False
    try:
        path = paths.Store(paths.code_root, home or paths.runtime_home).local(value)
        if path.suffix.lower() == ".json" or not path.is_file():
            return False
        probe = paths.find_command("ffprobe", home=home)
        if not probe:
            return False
        result = subprocess.run(
            [probe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type",
             "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=PROBE_TIMEOUT)
        return result.returncode == 0 and "audio" in result.stdout.splitlines()
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def required_encoders(step, home=None):
    """Fixed encoders only. A silent export must not require an audio codec."""
    kind = step["kind"]
    if kind == "videoexport":
        audio = step.get("audio") or (step.get("keep_source_audio", True) and _has_audio(step.get("input"), home))
        if step.get("webm"):
            yield "libvpx-vp9"
            if audio:
                yield "libopus"
            if step.get("subtitles"):
                yield "webvtt"
        if audio:
            yield "aac"
        if step.get("subtitles"):
            yield "mov_text"
    elif kind == "videocut" and step.get("keep_audio", True):
        if any(_has_audio(clip, home) for clip in step.get("clips", [])):
            yield "aac"
    elif kind == "lipsync" and step.get("preview"):
        yield "libvpx-vp9"
        yield "libopus"
    elif kind == "audiopack" and "channel_map" not in step:
        import audiopack
        for fmt in step.get("formats", audiopack.DEFAULT_FORMATS):
            if fmt != "wav":
                yield audiopack.encoders()[fmt][1]


def opens_encoder(executable, codec):
    try:
        return _opens_encoder(executable, codec)
    except (OSError, subprocess.TimeoutExpired):
        return None


@lru_cache(maxsize=16)
def _opens_encoder(executable, codec):
    """Try a raw frame, silence or a single subtitle cue with the actual encoder."""
    if codec == "libvpx-vp9":
        source = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "16x16"]
        data, flag = bytes(384), "-c:v"
    elif codec in ("mov_text", "webvtt"):
        source = ["-f", "srt"]
        data, flag = b"1\n00:00:00,000 --> 00:00:00,100\nHi\n\n", "-c:s"
    else:
        source = ["-f", "s16le", "-ar", "48000", "-ac", "2"]
        data, flag = bytes(4096 * 4), "-c:a"

    result = subprocess.run(
        [executable, "-nostdin", "-v", "error", "-xerror", *source, "-i", "pipe:0",
         "-map", "0:0", flag, codec, "-threads", "1", "-f", "null", "-"],
        input=data, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=PROBE_TIMEOUT)
    return result.returncode == 0
