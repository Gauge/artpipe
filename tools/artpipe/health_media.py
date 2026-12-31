"""CPU probes for time-based media and text. No model loading or network access."""
from fractions import Fraction
import json
import math
import re
from pathlib import Path
from statistics import median
import subprocess

from paths import contained


def video_source(path):
    from vid2sheet import VIDEO_FORMATS
    return ["-v", "error", "-protocol_whitelist", "file", "-threads", "2",
            "-f", VIDEO_FORMATS[path.suffix.lower()], "-i", str(path)]


def video_metrics(path, values, requested):
    source = video_source(path)
    info = json.loads(subprocess.check_output([
        "ffprobe", *source, "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,avg_frame_rate:format=duration", "-of", "json"],
        stderr=subprocess.PIPE, timeout=30))
    stream = info["streams"][0]
    duration = stream.get("duration") or info["format"].get("duration")
    if duration:
        values["seconds"] = float(duration)
    if stream["avg_frame_rate"] != "0/0":
        values["fps"] = float(Fraction(stream["avg_frame_rate"]))
    if not requested.intersection(("black_frames", "frozen_frames", "flicker")):
        return
    cmd = ["ffmpeg", "-nostdin", "-xerror", "-noautorotate", *source, "-map", "0:v:0",
           "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "2", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            result = scan_video(proc.stdout, (stream["width"], stream["height"]))
            if proc.wait(timeout=30):
                raise ValueError("video decode failed")
            values.update(result)
        finally:
            if proc.poll() is None:
                proc.kill()


def scan_video(stream, size):
    """Exact black/repeated RGB frames and mean absolute luma second difference."""
    import numpy as np
    from PIL import Image
    length = math.prod(size) * 3
    previous = last_luma = last_change = None
    count = black = frozen = 0
    flicker = 0.
    while data := stream.read(length):
        if len(data) != length:
            raise ValueError("short video frame")
        count += 1
        frozen += data == previous
        black += not np.frombuffer(data, dtype=np.uint8).any()
        luma = np.asarray(Image.frombytes("RGB", size, data).convert("L"), dtype=np.int16)
        if last_luma is not None:
            change = luma - last_luma
            if last_change is not None:
                flicker += float(np.abs(change - last_change).mean()) / 510
            last_change = change
        previous, last_luma = data, luma
    if not count:
        raise ValueError("no frames")
    return dict(black_frames=black, frozen_frames=frozen,
                flicker=flicker / (count - 2) if count > 2 else None)


def _drift(points):
    if points:
        center = tuple(map(median, zip(*points)))
        return max(math.dist(center, p) for p in points)


def _clip(images, values, requested):
    from animqa_metrics import frame_delta, _jitter
    from qacheck import _anchor
    import numpy as np
    centers = []
    first = last = None
    # Bound storage independently of clip length and the number of unique colors.
    colors = np.zeros(1 << 24, dtype=bool) if "palette_count" in requested else None
    for image in images:
        pixels = np.asarray(image.convert("RGBA"))
        alpha = pixels[:, :, 3]
        centers.append(_anchor(alpha, alpha > 0, "centroid"))
        if colors is not None:
            # Count distinct visible RGB values, ignoring alpha and hidden colors.
            rgb = pixels.view("<u4").reshape(alpha.shape)[alpha > 0] & 0xffffff
            colors[rgb] = True
        if first is None:
            first = np.asarray(image.convert("RGBA").convert("RGBa"))
        last = image
    if not centers:
        return
    values["frames"] = len(centers)
    jitter = (_jitter(centers, i, False) for i in range(len(centers)))
    values["jitter_px"] = max((x for x in jitter if x is not None), default=None)
    if len(centers) > 1:
        end = np.asarray(last.convert("RGBA").convert("RGBa"))
        if first.shape == end.shape:
            values["loop_seam"] = frame_delta(first, end)
    if colors is not None:
        values["palette_count"] = int(np.count_nonzero(colors))


def _atlas_images(folder, pages, frames, sheet, page_paths=None):
    from PIL import Image
    from animqa import _check_budget
    # Stream in playback order. Keep at most one decoded page.
    current_page = None
    for f in frames:
        page = pages[f["page"]]
        if f["page"] != current_page:
            current_page = f["page"]
            current = page["image"]
            if page_paths is not None:
                with Image.open(page_paths[f["page"]]) as src:
                    image = src.convert("RGBA")
            elif sheet is not None and current == Path(sheet.filename).name:
                image = sheet
            else:
                with Image.open(contained(folder, current)) as src:
                    image = src.convert("RGBA")
        x, y, w, h = (f[k] for k in ("x", "y", "tw", "th"))
        if f["rotated"]:
            w, h = h, w
        if x+w > image.width or y+h > image.height:
            raise ValueError("atlas rectangle exceeds page")
        crop = image.crop((x, y, x+w, y+h))
        if f["rotated"]:
            crop = crop.transpose(Image.Transpose.ROTATE_90)
        size = f.get("sw", crop.width), f.get("sh", crop.height)
        offset = f.get("ox", 0), f.get("oy", 0)
        if f["trimmed"] or offset != (0, 0) or size != crop.size:
            _check_budget(size, 1)
            canvas = Image.new("RGBA", size)
            canvas.paste(crop, offset)
            crop = canvas
        yield crop


def animation_metrics(path, doc, sheet, values, requested, input_path):
    import animqa
    import webformats
    from contract import _image_header
    scan = requested.intersection(("jitter_px", "loop_seam", "palette_count"))
    if path.name == "dircheck.json":
        values["frames"] = sum(d["frame_count"] for d in doc["directions"].values())
        values["pivot_drift_px"] = doc["metrics"]["silhouette"]["max_pivot_drift_px"]
        return
    if path.name == "qa.json":
        clips = doc["directions"]
        frames = [f for clip in clips for f in clip["frames"]]
        values.update(frames=len(frames), jitter_px=max((f["pivot_jitter_px"] for f in frames
                      if f["pivot_jitter_px"] is not None), default=None),
                      pivot_drift_px=_drift([f["pivot_px"] for f in frames if f["pivot_px"]]),
                      loop_seam=max((c["seam"]["delta"] for c in clips if c["seam"]), default=None))
        return
    if path.name in ("frames.json", "frames"):
        # Unpacked PNG frames are full canvases with no atlas trimming.
        values["trim_ratio"] = 0.
        if doc:
            values.update(frames=doc.get("count"), pivot_drift_px=0. if "anchor" in doc else None)
        if scan or not doc:
            source = animqa.read_source(path, {}, lambda p: contained(path.parent, p), _image_header)
            values["frames"] = source.count
            if scan:
                _clip(source.images(), values, requested)
        return
    if path.name == "flipbook.json" and input_path:
        # Flipbooks reference their source atlas pages, including packed frames.
        path = input_path
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if path.name == "pixels.png":
        motion = json.loads(contained(path.parent, "motion.json").read_text(encoding="utf-8-sig"))
        doc = dict(motion, schema="artpipe.25d.v1", pages=[dict(image=path.name, size=motion["size"])])
    elif sheet is not None:
        doc = json.loads(contained(path.parent, "atlas.json").read_text(encoding="utf-8-sig"))
    pages, frames, clips, _ = webformats._extract_source_pages(doc)
    pivots = [(f["pivot"][0] * f["sw"], f["pivot"][1] * f["sh"]) for f in frames]
    values.update(frames=len(frames), pivot_drift_px=_drift(pivots),
                  trim_ratio=sum(f["trimmed"] for f in frames) / len(frames))
    if scan:
        by_name = {f["filename"]: f for f in frames}
        # Never measure the wrap from one direction to a different one.
        for names in clips.values():
            sequence = [by_name[n] for n in names]
            metrics = {}
            _clip(_atlas_images(path.parent, pages, sequence, sheet), metrics, requested)
            for key in ("jitter_px", "loop_seam", "palette_count"):
                if metrics.get(key) is not None:
                    values[key] = max(metrics[key], values[key] or 0)


# Lightweight evidence from function words and distinctive scripts. Avoid
# treating a requested locale as language detection, especially on short lines.
_WORDS = {
    "en": "the and to of a is in for you your this that it from with on at are will an",
    "es": "el los las la de del que y para en un una por es con al tu se a",
    "fr": "le les la une du de des et pour est en que un avec dans sur vous aux au",
    "de": "der die das ein eine und von zu in ist den für mit dem auf des im",
    "it": "il gli lo la e che per in un una di del con della al da",
    "pt": "o os as que e de do um uma da para em por com no na",
}


def _language(text):
    import unicodedata
    from collections import Counter
    scripts = Counter(unicodedata.name(c, "").split(" ")[0] for c in text if c.isalpha())
    for script, language in (("HIRAGANA", "ja"), ("KATAKANA", "ja"), ("HANGUL", "ko"),
                             ("CJK", "zh"), ("GREEK", "el"), ("THAI", "th")):
        if scripts[script]:
            return language
    words = Counter(re.findall(r"[^\W\d_]+", text.casefold()))
    scores = Counter({lang: sum(words[w] for w in group.split()) for lang, group in _WORDS.items()})
    (lang, best), (_, second) = scores.most_common(2)
    return lang if best > second else None


def _strings(data):
    if isinstance(data, str):
        yield data
    elif isinstance(data, list):
        for value in data:
            yield from _strings(value)
    elif isinstance(data, dict):
        for key, value in data.items():
            if key not in ("id", "start", "to", "speaker"):
                yield from _strings(value)


def text_metrics(path, step, data, values, input_path):
    if path.name == "alignment.json":
        text = data["transcribed_text"]
        values["language"] = data.get("language_detected")
    elif path.name == "bank.json":
        text = "\n".join(row["text"] for row in data["lines"])
    elif path.suffix in (".srt", ".vtt", ".ttml"):
        if path.suffix == ".ttml":
            import xml.etree.ElementTree as ET
            text = "\n".join("".join(p.itertext()) for p in ET.fromstring(data).iter("{http://www.w3.org/ns/ttml}p"))
        else:
            text = "\n".join(b.partition(" --> ")[2].partition("\n")[2] for b in data.strip().split("\n\n")
                             if " --> " in b)
    else:
        text = path.read_text(encoding="utf-8-sig")
    values["length"] = len(text)
    values["language"] = values["language"] or _language(text)
