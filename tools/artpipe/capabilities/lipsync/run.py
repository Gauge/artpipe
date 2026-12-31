"""Rhubarb cues in seconds with optional sheet and synced playback."""
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import capacity
import depth_map
from film_encode import VP9
from subtitles import _parse_cues
from wavcheck import read_wav16
from .plan import needs

MOUTH_SEEN = 40         # pixels across the mouth in the film for which it is enlarged beyond 512
MOUTH_LOST = 16         # below this no shape can be told from another
MOVING_INSIDE = .6      # share of the moving pixels that must lie in the face; hatching and the chin line move at its edge too: 0.88 to 1 seen


def tile(shape):
    from PIL import Image, ImageDraw

    frame = Image.new("RGB", (100, 80), "#f8fafc")
    draw = ImageDraw.Draw(frame)
    x, y = 50, 32
    w, h = dict(A=(20, 1), B=(23, 5), C=(22, 10), D=(20, 17), E=(14, 11),
                F=(8, 6), G=(20, 6), H=(21, 10), X=(14, 1))[shape]
    draw.ellipse((x-w, y-h, x+w, y+h), fill="#292338")
    if shape in "BGH":
        draw.rectangle((x-14, y-h+2, x+14, y-h+6), fill="white")
    if shape == "H":
        draw.ellipse((x-7, y-2, x+7, y+8), fill="#da726d")
    draw.text((x, 60), shape, anchor="mt", fill="#243b54")
    return frame


def reject_mouth_obstruction(face, box):
    """Reject a card-like shape occupying the mouth or the skin immediately below it."""
    import cv2
    import numpy as np
    from PIL import Image

    with Image.open(face) as source:
        portrait = depth_map.eight_bit(source).convert("RGB")
    portrait.thumbnail((512, 512), Image.Resampling.LANCZOS)
    w, h = portrait.size
    x, y, width, height = box
    points = [(w * (x + width / 2), h * (y + height * offset)) for offset in (0.5, 1.05)]
    smooth = cv2.GaussianBlur(np.asarray(portrait), (3, 3), 0.7)
    edges = np.bitwise_or.reduce([cv2.Canny(channel, 18, 48) for channel in cv2.split(smooth)])
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 0.7 * w * h * width * height <= area <= 0.36 * w * h:
            continue
        poly = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        polygon_area = cv2.contourArea(poly)
        if abs(polygon_area - area) > 0.1 * area or poly[..., 1].min() < h * (y - 1.25 * height):
            continue
        _, (rect_width, rect_height), _ = cv2.minAreaRect(poly)
        if (min(rect_width, rect_height) < 0.7 * min(w * width, h * height)
                or polygon_area < 0.88 * rect_width * rect_height):
            continue
        if any(cv2.pointPolygonTest(poly, point, False) >= 0 for point in points):
            raise ValueError("A card-like rectangle covers the mouth or chin. Use an unobstructed portrait and check mouth_box placement.")


def find_mouth(path, box=None, *, find=None):
    """The face that speaks, in pixels of the picture (`face_find`), and how it was found.

    `box` is the caller's mouth, [left, top, width, height] in canvas fractions. It sets the place and the width, and the
    face around it gives the tilt. Without a face around it the mouth is drawn level."""
    import face_find
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    near = None if box is None else [(box[0] + box[2] / 2) * w, (box[1] + box[3] / 2) * h]
    found = (find or face_find.find)(path, near=near)
    faces = found["faces"]
    if box is None:
        if not faces:
            why = "".join(f" {text}" for text in found.get("missing", {}).values())
            raise face_find.NoFace("No face was found in the picture. Use a larger or more frontal face, or give mouth_box "
                                   "[left, top, width, height] in canvas fractions." + why)
        return faces[0]
    face = faces[0] if faces else None
    given = {"mouth": near, "width": box[2] * w, "mouth_by": "mouth_box"}
    if face is None:
        return {"kind": None, "found_by": None, "outline": None, "angle": 0., "eyes_apart": 1.8 * box[2] * w, **given}
    if face_find.holds(face, near):
        return {**{k: v for k, v in face.items() if k != "open"}, **given}
    # The box lies outside the face: drawn as asked, and the check says so.
    return {"kind": face["kind"], "found_by": face["found_by"], "outline": face["outline"], "angle": 0.,
            "eyes_apart": 1.8 * box[2] * w, "outside": True, **given}


def mouth_fractions(place, size):
    """The mouth's upright box [left, top, width, height] in canvas fractions; its height is that of the closed lips."""
    w, h = size
    wide, tall = place["width"], max(.35 * place["width"], place.get("open", 0))
    t = math.radians(place["angle"])
    bw, bh = abs(wide * math.cos(t)) + abs(tall * math.sin(t)), abs(wide * math.sin(t)) + abs(tall * math.cos(t))
    x0, y0 = max(0, place["mouth"][0] - bw / 2), max(0, place["mouth"][1] - bh / 2)
    x1, y1 = min(w, place["mouth"][0] + bw / 2), min(h, place["mouth"][1] + bh / 2)
    return [round(x0 / w, 4), round(y0 / h, 4), round((x1 - x0) / w, 4), round((y1 - y0) / h, 4)]


def preview_edge(size, width):
    """Longest side of the film: 512, larger when the mouth would be narrower than 40 pixels, up to 1536 or the picture's own size."""
    longest = max(size)
    return min(longest, max(512, min(1536, math.ceil(MOUTH_SEEN * longest / max(width, .1)))))


def face_frames(face, place, max_edge=512, clear_mouth=False):
    """({shape: portrait with that mouth}, what was read of the picture's own mouth, share of the moving pixels inside the face)."""
    from PIL import Image
    from . import mouth

    with Image.open(face) as source:
        base = depth_map.eight_bit(source).convert("RGBA")
    full = base.size
    base.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    w, h = base.size
    k = w / full[0], h / full[1]
    scaled = lambda p: [p[0] * k[0], p[1] * k[1]]  # noqa: E731
    small = {key: value for key, value in place.items() if key not in ("mouth", "nose", "chin", "outline", "outside")}
    small.update({key: scaled(place[key]) for key in ("mouth", "nose", "chin") if place.get(key) and not place.get("outside")})
    small["mouth"] = scaled(place["mouth"])
    if place.get("outline") and not place.get("outside"):
        small["outline"] = [scaled(p) for p in place["outline"]]
    small.update({key: place[key] * k[0] for key in ("width", "eyes_apart", "open") if key in place})
    drawn, seen = mouth.frames(base, small, clean=clear_mouth)
    share = moving_share(drawn, [scaled(p) for p in place["outline"]]) if place.get("outline") else None
    frames = {}
    for shape, image in drawn.items():
        frame = Image.new("RGBA", (w + w % 2, h + h % 2), "#f8fafc")
        frame.alpha_composite(image)
        frames[shape] = frame.convert("RGB")
    return frames, seen, share


def moving_share(frames, outline):
    """Share of the clearly moving pixels, widest against closed, that lie inside the outline of the face."""
    import cv2
    import numpy as np

    wide, closed = (np.asarray(frames[s].convert("RGB")).astype(int) for s in "DX")
    moves = np.abs(wide - closed).max(2) > 40
    inside = np.zeros(moves.shape, np.uint8)
    cv2.fillPoly(inside, [np.rint(np.asarray(outline)).astype(np.int32)], 1)
    return round(float((moves & (inside > 0)).sum() / moves.sum()), 3) if moves.any() else 0.


def close_up(frame, place, size, tile_size=(100, 80)):
    """The speaking part of a frame, for the sheet. `size` is the picture `place` was measured in."""
    from PIL import Image, ImageOps

    k = min(frame.size[0] / size[0], frame.size[1] / size[1])
    x, y = place["mouth"][0] * k, place["mouth"][1] * k
    half = max(8., 1.25 * max(place["width"], .8 * place["eyes_apart"]) * k)
    tall = half * tile_size[1] / tile_size[0]
    y += .1 * half
    crop = frame.crop(tuple(round(v) for v in (x - half, y - tall, x + half, y + tall)))
    return ImageOps.fit(crop, tile_size, Image.Resampling.LANCZOS)


def preview(cues, dest, source, frames=None, tiles=None):
    from PIL import Image, ImageDraw

    fps = 100 if frames is None else 24
    tiles = tiles or {shape: tile(shape) for shape in "ABCDEFGHX"}
    frames = frames or tiles
    w, h = frames["X"].size
    image = Image.new("RGB", (800, 80 * ((len(cues) + 7) // 8)), "#f8fafc")
    draw = ImageDraw.Draw(image)
    # Round absolute endpoints so the difference does not accumulate over the utterance.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-i", str(source),
           "-map", "0:v", "-map", "1:a", *VP9, "-threads", str(capacity.threads(2)),
           "-pix_fmt", "yuv420p", "-c:a", "libopus", str(dest / "preview.webm")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, cue in enumerate(cues):
            x, y = 100 * (i % 8), 80 * (i // 8)
            frame = tiles[cue["value"]]
            image.paste(frame, (x, y))
            draw.text((x+4, y+4), f"{cue['start']:.2f}s", fill="#243b54", **({} if fps == 100 else {"stroke_width": 2, "stroke_fill": "white"}))
            raw = frames[cue["value"]].tobytes()
            for _ in range(round(cue["start"] * fps), round(cue["end"] * fps)):
                proc.stdin.write(raw)
    if proc.returncode:
        raise ValueError("ffmpeg mouth preview failed")
    image.save(dest / "preview.png")


def recognize(step, source, seconds, dest, transcript=None):
    command = [needs(step)["commands"][0], "-f", "json", "-r", step["recognizer"], "--quiet"]
    with TemporaryDirectory(dir=dest) as tmp:
        if transcript:
            text = Path(tmp) / "dialogue.txt"
            text.write_text(transcript, encoding="utf-8")
            command.extend(["-d", str(text)])
        result = subprocess.run([*command, str(source)], capture_output=True, text=True)
    if result.returncode:
        raise ValueError("Rhubarb failed: " + result.stderr[-1000:])
    data = json.loads(result.stdout)
    if abs(data["metadata"]["duration"] - seconds) > 0.010001:
        raise ValueError("Rhubarb duration differs from the WAV")
    return data


def sentences(step, samples, rate, transcript, dest):
    """Place local recognizer times on the original clock. Keep gaps and trailing silence."""
    duration = round(len(samples) / rate, 6)
    cues = []

    def rest(until):
        start = cues[-1]["end"] if cues else 0
        if until > start:
            cues.append({"start": start, "end": until, "value": "X"})

    for a, b, text in _parse_cues(transcript, "vtt", 0):
        start, stop = a / 1000, min(b / 1000, duration)
        if b > round(duration * 1000) or (cues and start < cues[-1]["end"]) or b-a < 10:
            raise ValueError("Use non-overlapping sentence cues of at least 10 ms within the WAV")
        rest(start)
        segment = samples[round(rate * start):round(rate * stop)]
        with TemporaryDirectory(dir=dest) as tmp:
            path = Path(tmp) / "segment.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((samples.shape[1], 2, rate, 0, "NONE", ""))
                wav.writeframes(segment.tobytes())
            data = recognize(step, path, len(segment) / rate, dest, text)
        for cue in data["mouthCues"]:
            cues.append(dict(start=round(start + cue["start"], 6),
                             end=min(stop, round(start + cue["end"], 6)), value=cue["value"]))
        rest(stop)
    rest(duration)
    return {"metadata": {"duration": duration}, "mouthCues": cues}


def close_tail(data, samples, rate, speech_end=None):
    """Ignore weak trailing noise after speech, allowing a final consonant."""
    import numpy as np

    hop = max(1, round(rate * .02))
    power = np.mean(samples.astype(float)**2, axis=1)
    rms = np.sqrt(np.add.reduceat(power, np.arange(0, len(power), hop)) / hop)
    floor = max(1., np.percentile(rms, 95) * .1)
    active = np.flatnonzero(rms >= floor)
    duration = data["metadata"]["duration"]
    stop = min(duration, round((int(active[-1]) + 1) * hop / rate + .10, 2)) if len(active) else 0
    if speech_end is not None:
        if speech_end > len(samples) / rate:
            raise ValueError("speech_end exceeds WAV duration")
        stop = min(duration, speech_end)
    data["metadata"]["speechEnd"] = stop
    if stop >= duration:
        return
    cues = [c for c in data["mouthCues"] if c["start"] < stop]
    if cues:
        cues[-1]["end"] = stop
        if cues[-1]["value"] == "X":
            stop = cues.pop()["start"]
    cues.append(dict(start=stop, end=duration, value="X"))
    data["mouthCues"] = cues


def rest_in_pauses(data, samples, rate, shortest=.2):
    """Close the mouth where the voice is silent inside a sentence. The recognizer often stretches the last vowel over a comma."""
    import numpy as np

    hop = max(1, round(rate * .01))
    power = np.mean(samples.astype(float)**2, axis=1)
    rms = np.sqrt(np.add.reduceat(power, np.arange(0, len(power), hop)) / hop)
    quiet = np.r_[False, rms < .03 * np.percentile(rms, 95), False]
    turns = np.flatnonzero(quiet[1:] != quiet[:-1])
    for first, last in zip(turns[::2], turns[1::2]):
        # The lips need a moment to close, and part just before the next sound is heard.
        start, stop = round(float(first) * hop / rate + .04, 2), round(float(last) * hop / rate - .02, 2)
        if stop - start < shortest - .06 or stop >= data["metadata"]["duration"]:
            continue
        cues = []
        for cue in data["mouthCues"]:
            if cue["value"] in "AX" or cue["end"] <= start or cue["start"] >= stop:
                cues.append(cue)
                continue
            for a, b, value in ((cue["start"], start, cue["value"]), (max(cue["start"], start), min(cue["end"], stop), "X"), (stop, cue["end"], cue["value"])):
                if b - a >= .005:
                    cues.append(dict(start=a, end=b, value=value))
        # No flicker: a shape shorter than a film frame goes to its neighbour. Rests that touch become one.
        joined = []
        for cue in cues:
            if joined and (cue["end"] - cue["start"] < .04 and cue["value"] not in "AX" or cue["value"] == joined[-1]["value"] == "X"):
                joined[-1]["end"] = cue["end"]
            else:
                joined.append(dict(cue, start=joined[-1]["end"] if joined else 0))
        joined[-1]["end"] = data["metadata"]["duration"]
        data["mouthCues"] = joined


def portrait(step, path, dest):
    """Find the mouth, draw its shapes, and save the closed and two open mouths for review: (frames, sheet tiles, report)."""
    from PIL import Image

    place = find_mouth(path, step.get("mouth_box"))
    with Image.open(path) as im:
        size = im.size
    box = step.get("mouth_box") or mouth_fractions(place, size)
    if step.get("reject_mouth_obstruction"):
        reject_mouth_obstruction(path, box)
    edge = step.get("preview_max_edge") or preview_edge(size, place["width"])
    frames, seen, share = face_frames(path, place, edge, step.get("clear_drawn_mouth", False))
    w, h = frames["X"].size
    row = Image.new("RGB", (3 * w, h))
    for i, shape in enumerate("XBD"):
        row.paste(frames[shape], (i * w, 0))
    row.save(dest / "mouths.png")
    outline = place.get("outline")
    report = {"mouth_box": box, "mouth_by": place["mouth_by"], "face": place["kind"], "found_by": place["found_by"], "angle": round(place["angle"], 1),
              "own_mouth": seen["was"], "moving_inside_face": share,
              "outline": [[round(x / size[0], 4), round(y / size[1], 4)] for x, y in outline] if outline else None}
    if seen["was"] == "open" and not seen["flat_colours"]:
        report["note"] = "The open mouth of a shaded or realistic face was closed: the area around it may look painted. A picture with a closed mouth gives a better result."
    across = place["width"] * min(1, edge / max(size))
    if across < MOUTH_LOST:
        small = (f"The mouth is only {across:.0f} pixels wide in the film, too small to read its shapes. Animate an enlarged "
                 "cut of the head, or use a picture in which the head is larger.")
        report["note"] = " ".join(filter(None, [report.get("note"), small]))
    return frames, {shape: close_up(frame, place, size) for shape, frame in frames.items()}, report


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    face = resolve(step["face"]) if "face" in step else None
    if face is not None:
        frames, tiles, report = portrait(step, face, dest)
    samples, rate = read_wav16(source)
    seconds = len(samples) / rate
    if seconds < 0.01:
        raise ValueError("Rhubarb needs at least 10 ms of audio")
    if "cues" in step:
        transcript = json.loads(resolve(step["cues"]).read_text(encoding="utf-8-sig"))
        data = sentences(step, samples, rate, transcript, dest)
    else:
        data = recognize(step, source, seconds, dest, step.get("transcript"))
    close_tail(data, samples, rate, step.get("speech_end"))
    rest_in_pauses(data, samples, rate)
    data["metadata"].update(soundFile=source.name, recognizer=step["recognizer"])
    if face is not None:
        data["metadata"]["face"] = report
    path = dest / "mouth.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if step["preview"]:
        preview(data["mouthCues"], dest, source, *((frames, tiles) if face is not None else ()))
    return path


def mouth_in_face(face):
    """Whether the mouth lies in the face and moves there. None when no face was found to compare with."""
    import cv2
    import numpy as np

    if not face["outline"]:
        return None
    x, y, w, h = face["mouth_box"]
    # Fractions of the canvas are no square units: 1000 steps along each side are enough for a yes or no.
    outline = np.rint(np.asarray(face["outline"]) * 1000).astype(np.int32).reshape(-1, 1, 2)
    centre = 1000 * (x + w / 2), 1000 * (y + h / 2)
    return cv2.pointPolygonTest(outline, centre, False) >= 0 and face["moving_inside_face"] >= MOVING_INSIDE


def measure(step, path):
    data = json.loads(path.read_text(encoding="utf-8"))
    # Every declared check needs an answer. Without a picture, or without a face found in it, nothing speaks against the mouth.
    face = data["metadata"].get("face")
    inside = mouth_in_face(face) if face else None
    return {"timeline": timeline(data), "mouth_in_face": inside is None or bool(inside)}


def timeline(data):
    end = 0
    for cue in data["mouthCues"]:
        if cue["start"] != end or cue["end"] <= end or cue["value"] not in set("ABCDEFGHX"):
            return False
        end = cue["end"]
    return end > 0 and end == data["metadata"]["duration"]
