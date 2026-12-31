"""Compact renderer-independent evidence. Renderer imports stay out of discovery."""
import base64
import hashlib
import json
import math
from pathlib import Path


def image_signal(frame):
    """Hash decoded pixels. Use a low-pass, premultiplied sRGB + alpha image for distance."""
    from PIL import Image
    rgba = frame.convert("RGBA")
    pixels = frame if frame.mode.startswith(("I", "F")) else rgba
    thumb = rgba.convert("RGBa").resize((32, 32), Image.Resampling.BOX)
    return {"type": "image", "shape": [*frame.size, pixels.mode],
            "sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "thumb": base64.b64encode(thumb.tobytes()).decode("ascii")}


def audio_signal(path):
    """Compare PCM exactly, or RMS and the distribution of power per channel and frequency."""
    import numpy as np
    from wavcheck import read_wav16
    pcm, rate = read_wav16(path)
    power = np.zeros((1025, pcm.shape[1]))
    total = 0.0
    # Bounded memory even for a full score. Overlap windows to cover transients.
    width = 2048
    window = np.hanning(width)[:, None]
    for start in range(-width // 2, len(pcm), width // 2):
        block = pcm[max(0, start):start + width].astype(float) / 32768
        if start >= 0:
            total += np.square(block[:width // 2]).sum()
        offset = max(0, -start)
        spectrum = np.fft.rfft(block * window[offset:offset + len(block)], n=width, axis=0)
        power += np.abs(spectrum) ** 2
    bands = np.add.reduceat(power, np.arange(0, len(power), 4), axis=0).ravel()
    return {"type": "audio", "shape": [rate, *pcm.shape],
            "sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
            "rms_db": 10 * math.log10(max(total / pcm.size, 1e-16)),
            "power": (bands / max(bands.sum(), 1e-16)).round(10).tolist()}


def glb_result(data):
    # Paths, JSON padding and exporter version are not geometric properties.
    return {k: v for k, v in data.items() if k not in ("path", "asset", "container")}


from health_media import video_source


def video_signals(path, key, fixed, media):
    """Decode the original frame sequence without converting variable-rate video to CFR."""
    import subprocess
    from PIL import Image
    source = video_source(path)
    metadata = json.loads(subprocess.check_output([
        "ffprobe", *source, "-select_streams", "v:0", "-show_entries",
        "stream=width,height,time_base,avg_frame_rate:frame=best_effort_timestamp,duration,pkt_duration",
        "-of", "json"], timeout=180))
    stream = metadata["streams"][0]
    size = stream["width"], stream["height"]
    timing = [[f["best_effort_timestamp"], f.get("duration", f.get("pkt_duration"))]
              for f in metadata["frames"]]
    if not timing:
        raise ValueError(f"No video frames in {key}")
    fixed[key + "/timing"] = [stream["time_base"], stream["avg_frame_rate"], timing]
    cmd = ["ffmpeg", "-nostdin", "-xerror", *source, "-map", "0:v:0", "-fps_mode", "passthrough",
           "-pix_fmt", "rgba", "-f", "rawvideo", "-threads", "2", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in range(len(timing)):
            data = proc.stdout.read(size[0] * size[1] * 4)
            if len(data) != size[0] * size[1] * 4:
                raise ValueError(f"Missing or truncated decoded frame {i} in {key}")
            media[key + f"#{i}"] = image_signal(Image.frombytes("RGBA", size, data))
        if proc.stdout.read(1) or proc.wait(timeout=30):
            raise ValueError(f"Video decode or frame count mismatch in {key}")


def sidecar(path, primary):
    data = json.loads(path.read_text(encoding="utf-8"))
    if path.name == "glbcheck.json":
        return glb_result(data)
    if path.name in ("wavcheck.json", "audio.json"):
        # Continuous sound metrics are covered by the PCM comparison.
        return {k: data[k] for k in ("ok", "integrity_ok", "sample_rate", "frames", "channels",
                "silent", "hard_clipping", "clipped_samples", "loop_samples", "crossfade_samples",
                "warnings", "tempo_grid") if k in data}
    if path.name in ("cues.json", "mesh.json", "layout.json"):
        return data
    if isinstance(data, dict):
        if primary or path.name in ("atlas.json", "frames.json", "25d.json", "flipbook.json",
                                     "dirsprite.json", "stack.json", "scene.json", "tile3d.json"):
            return {k: v for k, v in data.items()
                    if k not in ("provenance", "path", "source", "input", "elapsed", "elapsed_ms",
                                 "preview_threads", "templates", "engine_templates", "shaders")}
        return {k: data[k] for k in ("checks", "ok", "warnings", "fps", "durations_ms", "clips")
                if k in data}
    return data if primary else None


def measure(run):
    """Inspect the manifest's inventory, including registered frames and companion checks."""
    from glbcheck import inspect_glb

    if run.state["state"] != "ok" or not run.done:
        raise ValueError("Expected a complete successful run")
    fixed, media = {}, {}
    for name, row in run.done.items():
        checks = row.get("checks", [])
        if any(not check["ok"] for check in checks):
            raise ValueError(f"Failed acceptance checks in {name}")
        fixed[name + "/checks"] = checks
        fixed[name + "/warnings"] = row["result"].get("warnings", [])
        primary = Path(row["result"]["path"]).relative_to(Path(run.manifest).parent / name)
        for leaf, sha in sorted(row["files"].items()):
            path = run.verified(name, leaf)
            key = name + "/" + leaf
            ext = path.suffix.lower()
            if ext in (".png", ".webp", ".jpg", ".jpeg", ".gif", ".tiff"):
                from PIL import Image, ImageSequence
                with Image.open(path) as image:
                    durations = []
                    for i, frame in enumerate(ImageSequence.Iterator(image)):
                        media[key + f"#{i}"] = image_signal(frame)
                        durations.append(frame.info.get("duration"))
                    fixed[key + "/timing"] = [image.info.get("loop"), durations]
            elif ext == ".wav":
                media[key] = audio_signal(path)
            elif ext == ".ora":
                # A repack changes ZIP timestamps even when all layers are identical.
                import zipfile
                from PIL import Image
                with zipfile.ZipFile(path) as archive:
                    fixed[key + "/stack.xml"] = archive.read("stack.xml").decode("utf-8")
                    for entry in archive.namelist():
                        if entry.endswith(".png"):
                            with archive.open(entry) as raw, Image.open(raw) as image:
                                media[key + "/" + entry] = image_signal(image)
            elif ext in (".mp4", ".webm"):
                video_signals(path, key, fixed, media)
            elif ext == ".glb":
                fixed[key + "/glbcheck"] = glb_result(inspect_glb(path))
                media[key] = {"type": "mesh", "sha256": sha}
            elif ext == ".json" and not leaf.endswith(".api.json"):
                record = sidecar(path, Path(leaf) == primary)
                if record is not None and record != {}:
                    fixed[key] = record
            elif Path(leaf) == primary or ext in (".vtt", ".srt", ".vox"):
                fixed[key] = sha
    if not media and not any(not k.endswith(("/checks", "/warnings")) for k in fixed):
        raise ValueError("No comparable outputs")
    # Normalize tuples before comparing directly against a JSON baseline.
    return {"fixed": json.loads(json.dumps(fixed, allow_nan=False)), "media": media}


def distances(old, new):
    if old["type"] == "image":
        a, b = (base64.b64decode(x["thumb"], validate=True) for x in (old, new))
        # Weight channels by perceived brightness, keeping alpha separately visible.
        weights = (0.2126, 0.7152, 0.0722, 1)
        error = sum(weights[i % 4] * (x - y)**2 for i, (x, y) in enumerate(zip(a, b, strict=True)))
        return {"image_rmse": math.sqrt(error / (len(a) / 2)) / 255}
    if old["type"] == "audio":
        return {"rms_db": abs(old["rms_db"] - new["rms_db"]),
                "spectral_tv": sum(abs(x - y) for x, y in zip(old["power"], new["power"], strict=True)) / 2}
    # Binary GLB variation is allowed only when the entire structural report matches.
    return {}


def compare(old, new, thresholds, tolerant=None):
    """Calibrate on a pair (tolerant=None). Subsequently use only the accepted exceptions."""
    failures, varying, metrics = [], [], {}
    for key in sorted(old["fixed"].keys() | new["fixed"].keys()):
        if key not in old["fixed"] or key not in new["fixed"] or old["fixed"][key] != new["fixed"][key]:
            failures.append(key)
    for key in sorted(old["media"].keys() | new["media"].keys()):
        a, b = old["media"].get(key), new["media"].get(key)
        if not a or not b or a["type"] != b["type"] or a.get("shape") != b.get("shape"):
            failures.append(key + " missing or changed format")
            continue
        if a["sha256"] == b["sha256"]:
            continue
        varying.append(key)
        metrics[key] = distances(a, b)
        if tolerant is not None and key not in tolerant:
            failures.append(key + " differs from exact baseline")
            continue
        for metric, value in metrics[key].items():
            if metric not in thresholds:
                if tolerant is not None:
                    failures.append(f"{key} missing accepted limit for {metric}")
            elif not math.isfinite(value) or value > thresholds[metric]:
                failures.append(f"{key} {metric} {value:.6g} > {thresholds[metric]}")
    return {"bit_exact": not (failures or varying), "varying": varying,
            "failures": failures, "distances": metrics}
