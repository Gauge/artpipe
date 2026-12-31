"""CPU makers of the sample report: each writes one new file into `out` and returns its path."""
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageOps

from paths import runtime_home
import film_encode
import samples_inputs
import samples_models

RATE = 44100


def _wav(path, sound, rate=RATE):
    pcm = np.rint(np.clip(sound, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())
    return path


def _loudness(sound, options):
    sound = sound / max(np.abs(sound).max(), 1e-6) * .7
    return sound * {"quiet": .012, "clipped": 5}.get(options.get("awkward"), 1)


def _colour(r, family="any"):
    return samples_inputs.colour(r, family)


def _draw_shape(d, r, w, h, box=None):
    """A solid with holes, thin spokes and a soft-coloured body: enough structure to judge an edge."""
    x0, y0, x1, y1 = box or (w * .18, h * .14, w * .82, h * .86)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    n, phase, bumps = r.randint(3, 11), r.uniform(0, 6.28), r.uniform(.1, .45)
    points = [(cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)) for a, k in (
        (i * math.tau / 180, 1 - bumps * (.5 + .5 * math.cos(n * i * math.tau / 180 + phase))) for i in range(180))]
    thin = max(1, round(min(w, h) / 200))
    for i in range(r.randint(2, 6)):
        a = r.uniform(0, math.tau)
        d.line((cx, cy, cx + rx * math.cos(a), cy + ry * math.sin(a)), _colour(r), thin)
    d.polygon(points, _colour(r))
    for _ in range(r.randint(2, 6)):
        a, k, s = r.uniform(0, math.tau), r.uniform(0, .45), r.uniform(.06, .2)
        x, y = cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)
        d.ellipse((x - rx * s, y - ry * s, x + rx * s, y + ry * s), _colour(r))


def shape(options, r, out):
    w, h = options.get("size", [r.randint(300, 1100), r.randint(300, 1100)])
    case = options.get("awkward")
    clear = options.get("background", "none") == "none" or case == "transparent"
    image = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0) if clear else (*_colour(r, "backdrop"), 255))
    d = ImageDraw.Draw(image)
    if case == "busy":
        for _ in range(40):
            x, y, s = r.uniform(0, 2 * w), r.uniform(0, 2 * h), r.uniform(.03, .15) * min(w, h)
            _draw_shape(d, r, w, h, (x - s, y - s, x + s, y + s))
    box = {"tiny": (w, h, w * 1.08, h * 1.08), "large": (-w * .1, -h * .1, w * 2.1, h * 2.1)}.get(case)
    _draw_shape(d, r, w * 2, h * 2, box)
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    return finish(image, options, out / "shape.png")


def _place(image, art, box, flip=False, lean=0., stretch=1., sway=0.):
    """Draw a cutout standing in `box`, as large as it fits. `lean` and `sway` bend it from the feet up, `stretch` squashes it."""
    x0, y0, x1, y1 = box
    k = min((x1 - x0) / art.width, (y1 - y0) / art.height)
    w, h = max(1, round(art.width * k / math.sqrt(stretch))), max(1, round(art.height * k * stretch))
    art = art.convert("RGBa").resize((w, h), Image.Resampling.LANCZOS)
    if flip:
        art = art.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if lean or sway:
        pad = math.ceil((abs(lean) + abs(sway)) * h) + 2
        wide = Image.new("RGBa", (w + 2 * pad, h), (0, 0, 0, 0))
        wide.paste(art, (pad, 0))
        rows = []
        for i in range(n := min(h, 32)):
            top, end = h * i // n, h * (i + 1) // n
            left, right = (h * (lean * (1 - y / h) + sway * (1 - y / h) ** 2) for y in (top, end))
            rows.append(((0, top, wide.width, end), (-left, top, -right, end, wide.width - right, end, wide.width - left, top)))
        art, w = wide.transform(wide.size, Image.Transform.MESH, rows, Image.Resampling.BICUBIC), wide.width
    layer = Image.new("RGBa", image.size, (0, 0, 0, 0))
    layer.paste(art, (round((x0 + x1 - w) / 2), round(y1 - h)))
    image.alpha_composite(layer.convert("RGBA"))


def _cover(path, w, h):
    with Image.open(path) as image:
        return ImageOps.fit(image.convert("RGBA"), (w, h), Image.Resampling.LANCZOS)


def subject(options, r, out):
    """A subject of the report's pool. The pool is new for each report, so the same one may serve several blocks."""
    case = options.get("awkward")
    if options["file"].get("group") == "room":
        w, h = options.get("size", [960, 640])
        return finish(_cover(options["file"]["file"], w, h), options, out / "room.png")
    with Image.open(options["file"]["file"]) as image:
        art = image.convert("RGBA")
    tall = art.height / art.width
    w, h = options.get("size") or [round((e := r.randint(420, 1000)) / max(tall, 1)) + 40, round(e / max(1 / tall, 1)) + 40]
    ground = options.get("background", "none")
    if ground == "room" and options.get("behind"):
        image = _cover(options["behind"]["file"], w, h)
    else:
        image = Image.new("RGBA", (w, h), (0, 0, 0, 0) if ground == "none" or case == "transparent" else (*_colour(r, "backdrop"), 255))
    if case == "busy":
        for _ in range(7):
            x, y, s = r.uniform(0, w), r.uniform(.2 * h, h), r.uniform(.15, .4) * min(w, h)
            _place(image, art, (x - s, y - s, x + s, y + s), r.random() < .5)
    edge = {"tiny": .44, "large": -.25}.get(case, .04)
    _place(image, art, (w * edge, h * edge, w * (1 - edge), h * (1 - edge)), r.random() < .5)
    return finish(image, options, out / f"{options['file']['group']}.png")


def panel(options, r, out):
    """A framed interface panel: even middle, border, corner studs and a light edge, for blocks that stretch it."""
    w, h = options.get("size", [240, 140])
    k, edge, body, trim = 4, r.uniform(.03, .08) * min(w, h) * 4, _colour(r, "ui_dark"), _colour(r, "ui_accent")
    image = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
    d, box, corner = ImageDraw.Draw(image), (k, k, w * k - k, h * k - k), r.uniform(.05, .22) * min(w, h) * k
    d.rounded_rectangle(box, corner, trim)
    d.rounded_rectangle([v + (edge if i < 2 else -edge) for i, v in enumerate(box)], max(corner - edge, 1), body, tuple(v // 2 for v in body), k * 2)
    d.line((corner, 2 * k, w * k - corner, 2 * k), tuple(min(255, v + 60) for v in trim), k * 2)
    stud = edge * r.uniform(.5, .9)
    for x in (edge * 1.6, w * k - edge * 1.6):
        for y in (edge * 1.6, h * k - edge * 1.6):
            d.ellipse((x - stud, y - stud, x + stud, y + stud), tuple(min(255, v + 45) for v in trim), tuple(v // 2 for v in trim), k)
    path = out / "panel.png"
    image.resize((w, h), Image.Resampling.LANCZOS).save(path)
    return path


def finish(image, options, path):
    """The awkward cases a drawing can only get afterwards: exact odd size, darkness, a clear backdrop."""
    case = options.get("awkward")
    if case == "odd_size":
        w, h = options["size"]
        k = max(w / image.width, h / image.height)
        image = image.resize((max(w, round(image.width * k)), max(h, round(image.height * k))), Image.Resampling.LANCZOS)
        x, y = (image.width - w) // 2, (image.height - h) // 2
        image = image.crop((x, y, x + w, y + h))
    if case == "dark":
        rgba = np.asarray(image.convert("RGBA")).copy()
        rgba[..., :3] = (rgba[..., :3] * .22).astype(np.uint8)
        image = Image.fromarray(rgba)
    if case == "transparent" and image.mode != "RGBA":
        rgb = np.asarray(image.convert("RGB")).astype(float)
        edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        far = np.abs(rgb - np.median(edge, axis=0)).max(axis=2)
        alpha = Image.fromarray((np.clip((far - 14) / 30, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.6))
        image = image.convert("RGB")
        image.putalpha(alpha)
    image.save(path)
    return path


def spoken(text, r):
    """(sound, rate) of a natural voice. espeak-ng, which sounds like a robot, only where the voice model is missing."""
    with tempfile.TemporaryDirectory() as room:
        if (runtime_home / "models/voice/kokoro/model.onnx").is_file():
            import sound as voices
            voice = r.choice(("af_heart", "af_bella", "af_sarah", "am_michael", "am_fenrir", "bm_george", "bf_emma"))
            sound, rate = voices._dialogue({"text": text, "voice": voice, "speed": r.uniform(.96, 1.06)}, Path(room))[:, 0].astype(float), voices.RATE
        else:
            voice, raw = r.choice(("en-us", "en-gb")) + r.choice(("+m3", "+f2", "")), Path(room) / "raw.wav"
            subprocess.run(["espeak-ng", "-v", voice, "-s", str(r.randint(145, 175)), "-p", str(r.randint(35, 65)), "-w", str(raw), text],
                           check=True, capture_output=True, timeout=60)
            with wave.open(str(raw)) as f:
                sound, rate = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768, f.getframerate()
    return sound * (.72 / max(np.abs(sound).max(), 1e-6)), rate


def speech(options, r, out):
    sound, rate = spoken(options["text"], r)
    return _wav(out / "speech.wav", _loudness(sound, options), rate)


def tone(options, r, out):
    seconds, of = options.get("seconds", r.uniform(2, 6)), options.get("of", r.choice(["hits", "melody", "noise"]))
    n = int(seconds * RATE)
    t, noise = np.arange(n) / RATE, np.random.default_rng(r.randrange(2 ** 32))
    sound = np.zeros(n)
    if of == "noise":
        sound = np.convolve(noise.normal(size=n), np.ones(k := r.randint(3, 60)) / k, "same")
        sound *= 1 + .5 * np.sin(math.tau * r.uniform(.2, 2) * t)
    else:
        base, step = r.uniform(110, 440), r.uniform(.18, .5)
        for start in np.arange(.05, seconds - .1, step):
            at = t[t >= start] - start
            if of == "melody":
                f = base * 2 ** (r.choice([0, 2, 3, 5, 7, 9, 10, 12]) / 12)
                body = sum(np.sin(math.tau * f * k * at) / k ** 2 for k in range(1, 5)) * np.minimum(at / .008, 1)
                body = body * np.exp(-at / r.uniform(.15, .6))
            else:
                body = (noise.normal(size=len(at)) * .5 + np.sin(math.tau * r.uniform(60, 900) * at)) * np.exp(-at / r.uniform(.02, .12))
            sound[-len(at):] += body
    return _wav(out / f"{of}.wav", _loudness(sound, options))


def pooled(options):
    """The model that was picked for this input, times `size`: a few percent make it a new file in each report."""
    doc, blob = samples_models.read(samples_models.one(runtime_home, options["id"]).read_bytes())
    k, top = options.get("size", 1), next(n for n in doc["nodes"] if n.get("name") == "Model")
    top["scale"], top["translation"] = ([v * k for v in top[key]] for key in ("scale", "translation"))
    if options.get("clip") and doc.get("animations"):  # only this movement, under a plain name
        want = options["clip"]
        kept = [a for a in doc["animations"] if want in re.split(r"[^a-z]+", a["name"].lower())] or doc["animations"]
        doc["animations"] = [dict(kept[0], name=want)]
    return samples_models.write(doc, blob)


def model(options, r, out):
    """A real model of the pool (models.lock.json)."""
    path = out / f"{options['id']}.glb"
    path.write_bytes(pooled(options))
    return path


model.models = {}  # a maker with `models` gets options["id"], picked from the pool by these and the recipe's own wishes


def _moves(r, count, move=None):
    """One pose per frame: (x, y) of the feet as a share of the frame, lean, stretch, sway. Walks cross the frame, the rest loop."""
    kind, turns = move or r.choice(["walk", "hop", "sway", "breathe"]), max(1, round(count / r.choice([8, 12])))
    lean, side = r.uniform(.02, .07), r.choice([-1, 1])
    for i in range(count):
        a = math.tau * turns * i / count
        if kind == "walk":
            yield side * (.16 - .32 * i / max(count - 1, 1)), -.03 * abs(math.sin(a)), side * -lean, 1 + .02 * math.cos(2 * a), .03 * math.sin(a)
        elif kind == "hop":
            up = max(0, math.cos(a))  # the first frame is in the air: the floor is still empty
            yield 0, -.14 * up, 0, 1 + .12 * up - .1 * max(0, -math.cos(a)), 0
        elif kind == "sway":
            yield 0, 0, lean * math.sin(a), 1, 2 * lean * math.sin(a - .8)
        else:
            yield 0, 0, 0, 1 + .035 * math.sin(a), .02 * math.sin(a)


def frames(options, r, out):
    """A subject of the pool that walks, hops, sways or breathes. `fault`: `jump` moves one frame away, `shake` moves them all a little."""
    count, (w, h) = options.get("count", r.randint(8, 16)), options.get("size", [320, 320])
    folder = out / "frames"
    folder.mkdir()
    ground, clear = _colour(r, "backdrop"), options.get("background", "none") == "none"
    ground = ImageColor.getrgb(options["ground"]) if "ground" in options else ground
    with Image.open(options["file"]["file"]) as image:
        art = image.convert("RGBA")
    side, top = {"tiny": (.42, .8), "large": (0, -.1)}.get(options.get("awkward"), (.2, .24))
    poses, flip = list(_moves(r, count, options.get("move"))), options.get("flip", r.random() < .5)
    fault, odd = options.get("fault"), r.randrange(count // 3, max(count // 3 + 1, 2 * count // 3))
    room = _cover(options["behind"]["file"], round(w * 1.1), h) if options.get("behind") else None
    for i in range(count):
        image = Image.new("RGBA", (w, h), (0, 0, 0, 0) if clear else (*ground, 255))
        if room:  # the camera pans along it
            image = room.crop((x := round((room.width - w) * i / max(count - 1, 1)), 0, x + w, h))
        x, y, lean, stretch, sway = poses[i]
        if fault == "jump" and i == odd:
            x, y = x + .1, y - .1 * (y > -.05)
        elif fault == "shake":
            x, y = x + r.uniform(-.05, .05), y + r.uniform(-.05, .02)
        _place(image, art, (w * (side + x), h * (top + y), w * (1 - side + x), h * (.96 + y)), flip, lean, stretch, sway)
        image.save(folder / f"{i + 1:04d}.png")
    return folder


def clip(options, r, out):
    fps, seconds = options.get("fps", r.choice([12, 24, 25, 30])), options.get("seconds", r.uniform(1.5, 4))
    size = [v // 2 * 2 for v in options.get("size", [512, 384])]
    folder = frames(dict(options, count=max(2, round(fps * seconds)), size=size, background=options.get("background", "plain")), r, out)
    return encode(sorted(folder.iterdir()), fps, out / "clip.mp4")


def encode(pictures, fps, path):
    """Numbered pictures as an MP4 with even sides."""
    first = pictures[0]
    if not pictures or [p.name for p in pictures] != [f"{int(first.stem) + i:0{len(first.stem)}d}.png" for i in range(len(pictures))]:
        raise ValueError("a film needs numbered pictures without a gap")
    with Image.open(first) as frame:
        codec, quality = film_encode.mp4(tuple(side - side % 2 for side in frame.size))
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(int(first.stem)),
                    "-i", str(first.parent / f"%0{len(first.stem)}d.png"), "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", codec, *quality, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True, timeout=120)
    return path


def film(options, r, out):
    """A piece of a real moving scene of the pool, cut to `size`. With `count` a folder of that many frames, three times as far apart."""
    source, (w, h) = options["file"]["file"], [v // 2 * 2 for v in options.get("size", [640, 352])]
    count, fps = options.get("count"), options.get("fps", 16)
    with_size = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    call = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(source)]
    if count:
        (folder := out / "frames").mkdir()
        subprocess.run([*call, "-vf", f"select=not(mod(n\\,3)),{with_size}", "-fps_mode", "passthrough", "-frames:v", str(count), str(folder / "%04d.png")], check=True, timeout=120)
        return folder
    codec, quality = film_encode.mp4((w, h))
    subprocess.run([*call, "-t", str(options.get("seconds", 2)), "-vf", f"fps={fps},{with_size}",
                    "-c:v", codec, *quality, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "clip.mp4")],
                   check=True, timeout=120)
    return out / "clip.mp4"


def drop(options, r, out):
    """A thing that falls into the picture of a room from above, hits the floor and bounces. The floor line is at 0.93 of the height, the thing in the middle."""
    fps, (w, h) = options.get("fps", 24), [v // 2 * 2 for v in options.get("size", [640, 448])]
    count = max(2, round(options.get("seconds", 2) * fps))
    (folder := out / "frames").mkdir()
    room = _cover(options["behind"]["file"], w, h)
    with Image.open(options["file"]["file"]) as image:
        art = image.convert("RGBA")
    solid = np.asarray(art)[..., 3] > 128  # it must stand out from its floor, for the eye and for the block
    thing, ground = np.asarray(art.convert("L"))[solid].mean(), np.asarray(room.convert("L"))[int(h * .75):, w // 3:w * 2 // 3].mean()
    goal = thing + 85 if thing < 128 else thing - 85
    if abs(thing - ground) < 85:
        to = 255 if goal > ground else 0
        room = Image.blend(room, Image.new("RGBA", room.size, (to, to, to, 255)), min(.75, (goal - ground) / (to - ground)))
    floor, high, wide, flip = .93, .42, .34, r.random() < .5
    up, speed, wait, bounce = floor + .02, 0., r.uniform(.1, .3), r.uniform(.48, .55)
    for i in range(count):
        image, near = room.copy(), 1 - up / .5
        shade = Image.new("L", (w, h), 0)
        ImageDraw.Draw(shade).ellipse((w * (.5 - wide * .45), h * (floor - .02), w * (.5 + wide * .45), h * (floor + .03)), fill=round(30 + 130 * max(near, 0)))
        image.paste((12, 10, 14, 255), (0, 0), shade.filter(ImageFilter.GaussianBlur(h * (.008 + .02 * up))))
        _place(image, art, (w * (.5 - wide / 2), h * (floor - up - high), w * (.5 + wide / 2), h * (floor - up)), flip)
        image.save(folder / f"{i + 1:04d}.png")
        for _ in range(10):
            if i / fps >= wait:
                speed += 3.4 / fps / 10  # heights of the picture per second
                up -= speed / fps / 10
                if up < 0:
                    up, speed = 0., -speed * bounce if speed > .25 else 0.
    return encode(sorted(folder.iterdir()), fps, out / "clip.mp4")


def text(options, r, out):
    body = options["body"]
    path = out / options.get("name", "input.json")
    path.write_text(body if isinstance(body, str) else json.dumps(body, indent=1), encoding="utf8")
    return path
