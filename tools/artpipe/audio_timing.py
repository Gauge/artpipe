"""Read the delivered samples and metadata back independently of the encoder."""
import json
import struct
import subprocess

import wavcheck


def origin(path):
    with path.open("rb") as f:
        f.seek(12)
        while len(header := f.read(8)) == 8:
            tag, size = struct.unpack("<4sI", header)
            if tag == b"bext" and size >= 346:
                f.seek(338, 1)
                return int.from_bytes(f.read(8), "little")
            f.seek(size + size % 2, 1)


def decode(path):
    import numpy as np
    # Packet side data gives decoder skip/discard instructions, independent
    # of any uncompensated length error in the actual decoded stream.
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=sample_rate,channels,codec_name:stream_tags:format_tags:packet_side_data=skip_samples,discard_padding",
        "-of", "json", str(path.resolve())], capture_output=True)
    if probe.returncode:
        raise ValueError(f"cannot probe audio: {path.name}")
    info = json.loads(probe.stdout)
    if not info.get("streams") or info["streams"][0]["channels"] not in (1, 2):
        raise ValueError("expected mono/stereo audio")
    stream = info["streams"][0]
    tags = {k.upper(): v for obj in (info["format"], stream) for k, v in obj.get("tags", {}).items()}
    side = [s for packet in info.get("packets", []) for s in packet.get("side_data_list", [])]
    points = None
    if path.suffix.lower() == ".wav":
        points = wavcheck.embedded_loop(path)
    elif "LOOPSTART" in tags and "LOOPLENGTH" in tags:
        start = int(tags["LOOPSTART"])
        points = [start, start + int(tags["LOOPLENGTH"])]
    result = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(path.resolve()),
                             "-map", "0:a:0", "-f", "f32le", "-"], capture_output=True)
    samples = np.frombuffer(result.stdout, "<f4").reshape(-1, stream["channels"])
    if result.returncode or not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"invalid decoded audio: {path.name}")
    return samples, dict(codec=stream["codec_name"], frames=len(samples), sample_rate=int(stream["sample_rate"]),
                         skip_samples=sum(s.get("skip_samples", 0) for s in side),
                         discard_padding=sum(s.get("discard_padding", 0) for s in side),
                         loop_samples=points, time_reference=origin(path) if path.suffix.lower() == ".wav" else None)


def compare(actual, expected):
    warnings = []
    for key in ("frames", "loop_samples", "time_reference"):
        if key not in expected:
            continue
        value = expected[key]
        actual["expected_" + key] = value
        if key == "frames":
            actual["frame_delta"] = actual[key] - value
        if actual[key] != value:
            warnings.append(f"decoded {key} {actual[key]} differs from expected {value}")
    return warnings
