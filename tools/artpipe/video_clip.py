"""Registered PNG input and MP4 output for video editing blocks."""
from fractions import Fraction
import json
import subprocess

import capacity
import film_colour
import film_encode
import vid2sheet


def _ffmpeg(args):
    process = subprocess.run(args, capture_output=True)
    if process.returncode:
        raise ValueError(process.stderr.decode(errors="replace").strip()[-1000:] or "Video command failed")
    return process.stdout


def read(source, scratch, fps, limit):
    """Return naturally ordered paths and the constant playback rate."""
    playback = {}
    if source.is_dir():
        paths = vid2sheet.png_sequence(source)
        playback = vid2sheet.directory_playback(source, len(paths))
    elif source.name == "frames.json":
        playback, paths = vid2sheet.read_sequence(source)
    else:
        if source.suffix.lower() not in vid2sheet.VIDEO_FORMATS:
            raise ValueError("Use MP4, WebM, frames.json or a PNG directory")
        if fps is None:
            data = json.loads(_ffmpeg([
                "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
                "-show_entries", "stream=avg_frame_rate", "-of", "json", str(source),
            ]))
            try:
                fps = float(Fraction(data["streams"][0]["avg_frame_rate"]))
            except (KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
                raise ValueError("No usable video frame rate. Supply fps explicitly.") from exc
        paths = vid2sheet._extract(source, scratch, {"max_frames": limit + 1}, fps)
    if not 1 <= len(paths) <= limit:
        raise ValueError(f"Expected 1–{limit} frames, got {len(paths)}. Trim longer input before running.")
    return paths, fps if fps is not None else playback.get("fps", 24), playback.get("loop", False)


def write(dest, count, fps, size, loop, source):
    """Announce the RGBA sequence and encode an opaque, even-sized preview."""
    vid2sheet.write_sequence(dest, count, fps, size, [n // 2 for n in size], "center", loop, "normal")
    target = dest / "video.mp4"
    temporary = dest / ".video.tmp.mp4"
    threads = str(capacity.threads(4))
    encoded_size = tuple(side + side % 2 for side in size)
    codec, quality = film_encode.mp4(encoded_size)
    source_format = vid2sheet.VIDEO_FORMATS.get(source.suffix.lower()) if source.is_file() else None
    audio = (["-protocol_whitelist", "file", "-f", source_format, "-i", str(source),
              "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"] if source_format else ["-an"])
    try:
        _ffmpeg([
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-xerror", "-threads", threads,
            "-filter_threads", threads, "-framerate", str(fps), "-start_number", "0",
            "-i", str(dest / "frames/%04d.png"), *audio, "-vf",
            # In 8 bits this filter takes a level off opaque pixels too.
            f"format=gbrap16le,premultiply=inplace=1,pad=ceil(iw/2)*2:ceil(ih/2)*2,{film_colour.WRITE}",
            "-c:v", codec, *quality,
            # Track delays are stored in this unit. The default of 1 ms moves a late audio track.
            "-movie_timescale", "192000", "-movflags", "+faststart", "-threads", threads, str(temporary),
        ])
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def accept_sequence(role, path):
    """Disambiguate frames.json from a video container during preflight."""
    if role == "input" and path.name == "frames.json":
        from contract import _image_header

        vid2sheet.read_sequence(path, image_header=_image_header)
        return True
    return False
