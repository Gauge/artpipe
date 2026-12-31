"""The lead picture of a sample: what the block does, at a glance (docs/dev/SAMPLE_RECIPES.md, "Lead picture")."""
from fnmatch import fnmatch
import json
from pathlib import Path
import subprocess
import tempfile

from paths import code_root

PICTURES, FILMS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".svg"}, {".mp4", ".webm"}
SOUNDS, MODELS = {".wav", ".ogg", ".mp3", ".flac"}, {".glb"}
SHOWN = PICTURES | FILMS | SOUNDS | MODELS
FIELDS = {"file": str, "say": str, "all": int, "play": int, "by": str, "over": str, "crop": list, "tile": int, "trim": bool,
          "on": str, "wire": bool, "bones": bool, "clip": str, "turn": bool, "yaw": int, "pitch": int, "material": bool, "sky": bool, "sound": bool, "with": str, "apart": bool, "at": float, "maybe": bool}
GROUND = {"light": (233, 236, 233), "dark": (30, 33, 38), "grey": (128, 130, 134)}
TINTS = [(230, 74, 60), (52, 132, 228), (246, 178, 36), (58, 170, 96), (160, 92, 210), (32, 184, 188), (236, 116, 172), (140, 120, 60)]
HIGH, WIDE, FPS, FRAMES, GAP = 480, 1560, 12, 48, 14
INK = (32, 41, 40)


def check(parts):
    """Raise ValueError when a recipe's `lead` does not follow the format."""
    if not isinstance(parts, list) or not parts:
        raise ValueError("lead is a list of parts")
    for part in parts:
        part = {"file": part} if isinstance(part, str) else part
        if not isinstance(part, dict) or "file" not in part or part.keys() - FIELDS.keys():
            raise ValueError(f"a part of lead has file and any of {', '.join(sorted(FIELDS.keys() - {'file'}))}")
        for key, value in part.items():
            if type(value) is not FIELDS[key]:
                raise ValueError(f"lead: {key} must be {FIELDS[key].__name__}")
        if part.get("on", "light") not in GROUND or "by" in part and not ("play" in part or "material" in part):
            raise ValueError(f"lead: on is one of {', '.join(GROUND)}, and by needs play or material")


def usual(files, best):
    """Parts for a recipe without `lead`: what went in and what came out."""
    given = next((f for f in files if f.startswith("in/") and Path(f).suffix.lower() in SHOWN), None)
    made = next((f for f in best if Path(f).suffix.lower() in SHOWN), None)
    if not made:
        return [{"file": given, "say": "checked"}] if given else []
    return [{"file": given, "say": "input"}, {"file": made.removeprefix("out/"), "say": "result"}] if given else [{"file": made.removeprefix("out/")}]


def matches(pattern, files):
    """`in/...` names an input, anything else an output of the block or, by its step id, of a preparing step."""
    return [f for f in files if (pattern.startswith("in/") or not f.startswith("in/")) and fnmatch(f.removeprefix("out/"), pattern) and Path(f).suffix.lower() in SHOWN]


def rects(doc, size):
    """Frame boxes of a sheet, from the atlas, flipbook or TexturePacker file that describes it."""
    if doc.get("uvs"):
        boxes = [[r[0] * size[0], r[1] * size[1], r[2] * size[0], r[3] * size[1]] if isinstance(r, list) else r for r in doc["uvs"]]
        flip = str(doc.get("origin", "")).startswith("bottom")
        return [[b[0], size[1] - b[3], b[2], size[1] - b[1]] if flip else b for b in boxes]
    rows = doc.get("frames") or doc.get("keys") or []
    boxes = []
    for row in rows.values() if isinstance(rows, dict) else rows:
        box = row.get("frame", row.get("rect", row))
        x, y, w, h = [box[k] for k in "xywh"] if isinstance(box, dict) else box
        boxes.append([x, y, x + w, y + h])
    return boxes


def film(path):
    import numpy as np
    from PIL import Image
    size = f"scale=-2:{HIGH},fps={FPS}"
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf", size, "-frames:v", str(FRAMES), "-f", "image2pipe",
                          "-c:v", "ppm", "-"], capture_output=True, timeout=180, check=True).stdout
    frames, at = [], 0
    while at < len(raw):  # P6\nW H\n255\n
        _, dims, _, _ = raw[at:at + 40].split(b"\n", 3)
        w, h = map(int, dims.split())
        at += len(b"P6\n") + len(dims) + len(b"\n255\n")
        frames.append(Image.fromarray(np.frombuffer(raw, np.uint8, w * h * 3, at).reshape(h, w, 3)).convert("RGBA"))
        at += w * h * 3
    return frames


def sound(path):
    """The loudness over time. The page puts a player beside it."""
    from io import BytesIO
    from PIL import Image
    graph = f"[0:a]aformat=channel_layouts=mono,showwavespic=s=720x{HIGH}:colors=#2f7d62:scale=sqrt"
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-filter_complex", graph, "-frames:v", "1", "-f", "image2pipe",
                          "-c:v", "png", "-"], capture_output=True, timeout=120, check=True).stdout
    return Image.open(BytesIO(raw)).convert("RGBA")


def pictures(path):
    """All frames of a picture file, at most FRAMES of them, spread evenly."""
    from PIL import Image
    if path.suffix == ".svg":
        import vectorise
        root = vectorise.validate_svg_safe(path.read_text(encoding="utf8"))
        w, h = map(float, (root.get("viewBox") or f"0 0 {root.get('width', 512)} {root.get('height', 512)}").replace(",", " ").split()[2:])
        k = 900 / max(w, h)
        return [Image.fromarray(vectorise.rasterise_svg(path, round(w * k), round(h * k)))]
    with Image.open(path) as image:
        count = getattr(image, "n_frames", 1)
        pace = (image.info.get("duration") or 1000 / FPS) * FPS / 1000  # frames of ours for one of theirs
        total = min(FRAMES, max(1, round(count * pace))) if count > 1 else 1
        found, last, now = [], -1, None
        for i in range(total):
            at = min(count - 1, int(i / pace)) if count > 1 else 0
            if at != last:
                image.seek(at)
                now, last = image.convert("RGBA"), at
            found.append(now)
    return found


def tint(source, masks):
    """Coloured masks over the picture they belong to. A map with several greys or colours is laid over as it is."""
    import numpy as np
    from PIL import Image
    grey = source.convert("L").convert("RGB")
    base = np.asarray(Image.blend(source.convert("RGB"), grey, .55)).astype(float) * .8 + 36
    for i, mask in enumerate(masks):
        mask = mask.resize(source.size, Image.Resampling.NEAREST)
        a = np.asarray(mask).astype(float)
        inside = a[..., :3].max(axis=2) * a[..., 3] / 255
        plain = np.abs(a[..., :3] - a[..., :1]).max() < 8
        if plain:
            weight = (inside / max(inside.max(), 1))[..., None]
            base = base * (1 - .6 * weight) + np.array(TINTS[i % len(TINTS)]) * .6 * weight
        else:
            weight = .6 * (inside > 8)[..., None]
            base = base * (1 - weight) + a[..., :3] * weight
    return Image.fromarray(base.clip(0, 255).astype(np.uint8)).convert("RGBA")


def trimmed(frames):
    """Cut away the empty border that all frames share."""
    from PIL import ImageChops
    seen = None
    for f in frames:
        alpha = f.getchannel("A").point(lambda v: 255 * (v > 8))
        seen = alpha if seen is None or seen.size != alpha.size else ImageChops.lighter(seen, alpha)
    box = seen.getbbox()
    if not box:
        return frames
    edge = max(1, round(.04 * max(box[2] - box[0], box[3] - box[1])))
    box = (max(0, box[0] - edge), max(0, box[1] - edge), min(seen.width, box[2] + edge), min(seen.height, box[3] + edge))
    return [f.crop(box) for f in frames]


def fitted(frames, high, on):
    """Frames at the height of the row on an even ground. Small pictures grow in whole steps without smoothing."""
    from PIL import Image
    w, h = frames[0].size
    scale = min(high / h, WIDE / w)
    if scale > 1.4:  # whole steps keep pixel art square; the row may end up a little lower
        scale = max(1, round(scale)) if scale * h >= high * .8 else scale
        scale = min(scale, WIDE / w)
    size, out, done = (max(1, round(w * scale)), max(1, round(h * scale))), [], {}
    for f in frames:
        if id(f) not in done:
            ground = Image.new("RGBA", size, (*GROUND[on], 255))
            ground.alpha_composite(f.resize(size, Image.Resampling.LANCZOS if scale < 1.4 else Image.Resampling.NEAREST))
            done[id(f)] = ground.convert("RGB")
        out.append(done[id(f)])
    return out


def grid(images, high, on):
    from PIL import Image
    columns = 1 if len(images) == 1 else 2 if len(images) <= 4 else 3 if len(images) <= 9 else 4
    rows = -(-len(images) // columns)
    tall = (high - GAP * (rows - 1)) // rows
    ratio = max(i.width / i.height for i in images)
    wide = max(16, round(tall * min(ratio, 2)))
    sheet = Image.new("RGBA", (columns * wide + GAP * (columns - 1), high), (0, 0, 0, 0))
    for n, image in enumerate(images):
        cell = Image.new("RGBA", (wide, tall), (*GROUND[on], 255))
        scale = min(wide / image.width, tall / image.height)
        small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.Resampling.LANCZOS if scale < 1.4 else Image.Resampling.NEAREST)
        cell.alpha_composite(small, ((wide - small.width) // 2, (tall - small.height) // 2))
        sheet.paste(cell, (n % columns * (wide + GAP), n // columns * (tall + GAP)))
    return sheet


def view_job(part, paths, out, high, relief=None):
    size = [round(high * 4 / 3), high]
    if part.get("material"):
        maps = {n: str(p) for n in ("normal", "roughness", "metallic") if (p := paths[0].with_name(n + ".png")).is_file()}
        if relief:
            maps["normal"] = str(relief)
        return dict(material=dict(maps, albedo=str(paths[0])), out=str(out), size=size, pitch=part.get("pitch", 20))
    job = dict(models=[str(p) for p in paths], out=str(out), size=size, wire=part.get("wire", False), bones=part.get("bones", False), yaw=part.get("yaw", 32), pitch=part.get("pitch", 18))
    if part.get("apart"):
        job["apart"] = .4
    if "at" in part:
        return dict(job, at=part["at"], **({"clip": part["clip"]} if "clip" in part else {}))
    if part.get("sky"):
        return dict(job, models=[], sky=str(paths[0]), pitch=part.get("pitch", 8))
    if "clip" in part or part.get("turn"):
        job.update(frames=24, samples=8, size=[560, 420], **({"clip": part["clip"]} if "clip" in part else {}))
    return job


def plain(path, room, name):
    """The model as Blender can read it: a file packed with meshopt is unpacked first."""
    import glbcheck
    import webformats
    if "EXT_meshopt_compression" not in glbcheck._parse_glb_container(path)[0].get("extensionsUsed", []):
        return path
    out = room / f"{name}.glb"
    done = subprocess.run([webformats._gltfpack_binary(), "-noq", "-kn", "-km", "-i", str(path), "-o", str(out)], capture_output=True, text=True, timeout=120)
    if done.returncode:
        raise ValueError(f"cannot unpack {path.name}: {(done.stderr or done.stdout).strip()[:200]}")
    return out


def render(jobs, room, threads=4):
    """Draw models with Blender, on the processor."""
    import spatial
    (room / "spec.json").write_text(json.dumps(dict(threads=threads, jobs=jobs)), encoding="utf8")
    spatial.run_blender(room, code_root / "tools/dev/samples_view.py", room / "spec.json")
    log = (room / "blender.log").read_text(encoding="utf8", errors="replace")
    if bad := [line for line in log.splitlines() if line.startswith("VIEW FAIL")]:
        raise ValueError(bad[0][:300])


def part_frames(part, files, folder, room, high, jobs):
    """Frames of one part, or None for a part that waits for Blender. ValueError when nothing matches."""
    found = matches(part["file"], files)
    if not found:
        raise ValueError(f"no file matches {part['file']}")
    ext = Path(found[0]).suffix.lower()
    found = [f for f in found if Path(f).suffix.lower() == ext]
    many = found[:part.get("all", 1)]
    if ext == ".png" and 1 < part.get("all", 1) < len(found):  # the largest ones, still in their order
        many = sorted(sorted(found, key=lambda f: -covered(folder / f))[:part["all"]], key=found.index)
    if ext in MODELS or part.get("material") or part.get("sky"):
        relief = folder / matches(part["by"], files)[0] if "by" in part else None
        job = view_job(part, [folder / f for f in many], room / f"{len(jobs)}.png", high, relief)
        for key in ("over", "with"):  # other models at their own places
            if key in part:
                others = [str(folder / f) for f in matches(part[key], files)]
                if not others:
                    raise ValueError(f"no file matches {part[key]}")
                job[key] = others
        jobs.append(job)
        return None
    if ext in SOUNDS:
        return [sound(folder / found[0])]
    if ext in FILMS:
        return film(folder / found[0])
    if "play" in part:
        if "by" in part:
            sheet = pictures(folder / found[0])[0]
            by = next(f for f in files if fnmatch(f.removeprefix("out/"), part["by"]))
            doc = json.loads((folder / by).read_text(encoding="utf8"))
            frames = [sheet.crop(tuple(round(v) for v in box)) for box in rects(doc, sheet.size)]
            for track in (doc.get("sockets") or {}).values():  # points that follow the figure
                frames = [marked(f, at) for f, at in zip(frames, track)]
        else:
            frames = [pictures(folder / f)[0] for f in found]
        first = int(part.get("at", 0) * len(frames))
        frames = frames[first:] + frames[:first]
        pace = FPS / max(1, part["play"])
        return [frames[int(i / pace)] for i in range(min(FRAMES, max(1, round(len(frames) * pace))))]
    if "over" in part:
        under = matches(part["over"], files)
        if not under:
            raise ValueError(f"no file matches {part['over']}")
        return [tint(pictures(folder / under[0])[0], [pictures(folder / f)[0] for f in many])]
    if part.get("all", 1) > 1:
        images = [pictures(folder / f)[0] for f in many]
        return [grid(trimmed_each(images) if part.get("trim") else images, high, part.get("on", "light"))]
    return pictures(folder / found[0])


def covered(path):
    """How much of a layer or mask is there."""
    from PIL import Image, ImageStat
    with Image.open(path) as image:
        image.thumbnail((96, 96))
        return ImageStat.Stat(image.getchannel("A") if "A" in image.getbands() else image.convert("L")).mean[0]


def marked(frame, at):
    """A red ring at a tracked point, on a frame large enough to show it."""
    from PIL import Image, ImageDraw
    k = max(1, round(HIGH / frame.height))
    frame = frame.resize((frame.width * k, frame.height * k), Image.Resampling.NEAREST)
    if at and at.get("visible", True):
        x, y, r = at["x"] * frame.width, at["y"] * frame.height, frame.height / 28
        for grow, tone in ((2, "white"), (0, (220, 40, 30))):
            ImageDraw.Draw(frame).ellipse((x - r - grow, y - r - grow, x + r + grow, y + r + grow), outline=tone, width=max(2, round(r / 3)) + grow)
    return frame


def trimmed_each(images):
    return [trimmed([i])[0] for i in images]


def shaped(frames, part):
    from PIL import Image
    if "crop" in part:  # the same part of every picture, in fractions: small differences become visible
        x, y, w, h = part["crop"]
        if x + w > 1:  # past the right edge it goes on at the left one: the join of a view all around
            from PIL import ImageChops
            frames, x = [ImageChops.offset(f, -round(x * f.width), 0) for f in frames], 0
        frames = [f.crop((round(x * f.width), round(y * f.height), max(1, round((x + w) * f.width)), max(1, round((y + h) * f.height)))) for f in frames]
    if part.get("trim") and part.get("all", 1) == 1:
        frames = trimmed(frames)
    if n := part.get("tile"):
        out = []
        for f in frames:
            sheet = Image.new("RGBA", (f.width * n, f.height * n))
            for i in range(n * n):
                sheet.paste(f, (i % n * f.width, i // n * f.height))
            out.append(sheet)
        frames = out
    return frames


def caption(text, wide, font):
    lines, line = [], ""
    for word in text.split():
        if line and font.getlength(f"{line} {word}") > wide:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return [*lines, line] if line else lines


def compose(cells, out):
    """Rows of captioned parts. One moving part makes a moving picture. Returns its size and the box of each part."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(20)
    rows, row = [], []
    for frames, text in cells:
        if row and sum(f[0].width + GAP for f, _ in row) + frames[0].width > WIDE:
            rows.append(row)
            row = []
        row.append((frames, caption(text, frames[0].width, font) if text else []))
    rows.append(row)
    wide = max(sum(f[0].width for f, _ in r) + GAP * (len(r) - 1) for r in rows)
    heights = [max(f[0].height for f, _ in r) + 27 * max(len(t) for _, t in r) for r in rows]
    count = max(len(f) for f, _ in cells)
    sheets, boxes = [], []
    for i in range(count):
        sheet, y = Image.new("RGB", (wide, sum(heights) + GAP * (len(rows) - 1)), "white"), 0
        pen = ImageDraw.Draw(sheet)
        for r, high in zip(rows, heights):
            x = 0
            for frames, lines in r:
                sheet.paste(frames[i % len(frames)], (x, y))
                if not i:
                    boxes.append((x, y, *frames[0].size))
                for n, line in enumerate(lines):
                    pen.text((x, y + frames[0].height + 2 + 27 * n), line, fill=INK, font=font)
                x += frames[0].width + GAP
            y += high + GAP
        sheets.append(sheet)
    out.parent.mkdir(parents=True, exist_ok=True)
    more = dict(save_all=True, append_images=sheets[1:], duration=round(1000 / FPS), loop=0) if count > 1 else {}
    sheets[0].save(out, quality=84, method=2 if count > 1 else 4, **more)
    return sheets[0].size, boxes


def make(folder, parts, files, say=lambda text: text, threads=4):
    """Draw `folder/lead.webp`. Returns what the page needs, or None when there is nothing to draw."""
    parts = [{"file": p} if isinstance(p, str) else p for p in parts]
    if not parts:
        return None
    heard = [(i, next(iter(matches(p["file"], files)), "")) for i, p in enumerate(parts)]
    heard = {i: dict(file=f, say=say(parts[i].get("say", ""))) for i, f in heard if Path(f).suffix.lower() in SOUNDS or parts[i].get("sound")}
    high = HIGH // 2 if len(heard) == len(parts) else 640 if len(parts) == 1 else HIGH
    scratch = code_root / "data/artpipe/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="lead-") as room:
        room, jobs, found = Path(room), [], []
        for part in parts:
            found.append(part_frames(part, files, folder, room, high, jobs))
        for n, job in enumerate(jobs):
            for key in {"models", "over", "with"} & set(job):
                job[key] = [str(plain(Path(m), room, f"{n}-{key}-{i}")) if m.endswith(".glb") else m for i, m in enumerate(job[key])]
        if jobs:
            render(jobs, room, threads)
        drawn, cells = iter(jobs), []
        for part, frames in zip(parts, found):
            if frames is None:
                out = Path(next(drawn)["out"])
                names = sorted(room.glob(f"{out.stem}-*.png")) or [out]
                frames = [pictures(p)[0].resize((round(high * 4 / 3), high)) for p in names]
                frames = [f for f in frames for _ in range(2 if part.get("turn") and len(frames) > 1 else 1)]
            cells.append((fitted(shaped(frames, part), high, part.get("on", "light")), say(part.get("say", ""))))
        size, boxes = compose(cells, folder / "lead.webp")
    sounds = [dict(row, box=list(boxes[i])) for i, row in heard.items()]  # the page puts a play button on each waveform
    return dict(file="lead.webp", size=list(size), **({"sounds": sounds} if sounds else {}))


def sheet(folder, samples, out, columns=5, wide=460, high=300):
    """One lead picture of every kind on one page."""
    from PIL import Image, ImageDraw, ImageFont
    font, first = ImageFont.load_default(17), {}
    for s in samples:
        if (folder / "samples" / s["id"] / "lead.webp").is_file():
            first.setdefault(s["kind"], s)
    rows = sorted(first.values(), key=lambda s: (s["category"], s["kind"]))
    page = Image.new("RGB", (columns * (wide + 12), -(-len(rows) // columns) * (high + 34)), "white")
    pen = ImageDraw.Draw(page)
    for i, s in enumerate(rows):
        x, y = i % columns * (wide + 12), i // columns * (high + 34)
        with Image.open(folder / "samples" / s["id"] / "lead.webp") as image:
            image = image.convert("RGB")
        image.thumbnail((wide, high))
        page.paste(image, (x, y + 24))
        pen.text((x, y + 1), f"{s['category']}: {s['kind']}", fill=INK, font=font)
    page.save(out)
