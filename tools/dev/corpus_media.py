"""Rebuild the pinned validation inputs on CPU, without modifying existing cases."""
import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import wave
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from paths import runtime_path

KAY = ("https://raw.githubusercontent.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0/"
       "672074b73ba276876a19e8816ecdc5241817ab47/addons/kaykit_character_pack_adventures/Characters/gltf/")
HDR = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/"
SOURCES = {
    "Mage.glb": (KAY+"Mage.glb", 3589240, "cf898585da33fab50c724d31605fb931eb2912e6d2280092141e98ca81ad507d"),
    "Knight.glb": (KAY+"Knight.glb", 3659532, "60428e3abc09ba83e595d256e3af8c5c976b46cdae599f0802fc82b4a3445168"),
    "venice_sunset.hdr": (HDR+"venice_sunset_1k.hdr", 1440400,
                          "92fe2b29b1957828fb8925a57633540bbba5bf380d9285ed553443e834249352"),
    "kiara_1_dawn.hdr": (HDR+"kiara_1_dawn_1k.hdr", 1475077,
                         "ee70fb8c8fb3e34566802191d83b299e179ecc392b97639e6c750f66e161c8e2"),
}


def source(name, download):
    import corpus
    from urllib.request import urlopen

    url, size, sha = SOURCES[name]
    path = corpus.root() / "sources" / name
    if path.resolve() != path:
        raise ValueError(f"Unexpected source link {path}")

    def check(item):
        if corpus.digest(item) != {"bytes": size, "sha256": sha}:
            raise ValueError(f"Unexpected size or SHA-256 for {item}")

    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        local = runtime_path("models/motions/kaykit-1.glb")
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / name
            if name == "Mage.glb" and local.is_file():
                shutil.copyfile(local, tmp)
            elif download:
                with urlopen(url, timeout=60) as response:
                    tmp.write_bytes(response.read(size+1))
            else:
                raise FileNotFoundError(f"Missing {path}. Run tools/dev/art-dev corpus build --download")
            check(tmp)
            tmp.rename(path)
    check(path)
    return path


def _raster(c, download):
    w, h = c["size"]
    tags = c["tags"]
    rng = np.random.default_rng(c["seed"])
    if c["source"] in SOURCES:
        import cv2
        bgr = cv2.imread(str(source(c["source"], download)), cv2.IMREAD_UNCHANGED)
        rgb = bgr[:, :, ::-1] / np.maximum(np.median(bgr), 1e-6) * c["exposure"]
        pixels = np.rint(255 * (rgb/(1+rgb))**(1/2.2)).astype(np.uint8)
        return ImageOps.fit(Image.fromarray(pixels), (w, h), centering=(c["crop"], .5))
    base = Image.new("RGBA", (w, h))
    d = ImageDraw.Draw(base)
    if "pixel" in tags:
        for i in range(4):
            for x in (1, 29):
                d.line((x, 13+i*3, 14, 15+i), "#c23833", 2)
        d.rectangle((7, 10, 24, 22), "#f45734")
        for x in (9, 19):
            d.rectangle((x, 7, x+3, 12), "#fff0aa")
            d.point((x+2, 9), "#152332")
    elif "wires" in tags:
        for i in range(7):
            d.line([(x, h*(i+1)/9 + 11*math.sin(x/47+i)) for x in range(w)], "#142236", 1)
        for x in (w//8, w*7//8):
            d.rectangle((x, 0, x+4, h), "#101523")
    elif "hair" in tags:
        d.ellipse((w*.24, h*.1, w*.74, h*.68), "#d48048")
        for i in range(170):
            x = rng.uniform(.22, .77)
            y = rng.integers(h//2, h)
            d.line([(x*w+15*math.sin(j/29+x*13), j) for j in range(h//4, y)],
                   (83+i%70, 21+i%65, 53, 50+i), width=1+i%2)
    elif "foliage" in tags:
        for i in range(80):
            x, y = rng.integers([5, 8], [w-5, h-8])
            d.line((w//2, h-2, x, y), "#286438", 1)
            d.ellipse((x-4, y-7, x+4, y+7), (32, 81+2*i, 75, 85+2*i))
    elif "line" in tags:
        for i in range(1, 14):
            d.arc((i*2, i*2, w-i*2, h-i*2), i*11, 290+i, "#091223", i%3+1)
    elif "empty" not in tags:
        y, x = np.indices((h, w), dtype=np.float32)
        if "texture" in tags:
            field = np.sin(x/9+np.sin(y/25)*3)*10 + rng.normal(0, 4, x.shape)
            return Image.fromarray(np.clip(122+field, 0, 255).astype(np.uint8))
        if "gradient" in tags:
            field = (x/w+y/h)/2
            return Image.fromarray(np.rint(c["base"]+c["span"]*field).astype(np.uint8))
        d.polygon([(w*.1,h*.8), (w*.35,h*.15), (w*.6,h*.8)], "#ff2f88")
        d.ellipse((w*.43, h*.3, w*.91, h*.9), "#14dcca")
        d.rectangle((w*.70, h*.18, w*.87, h*.37), "#ffbf12")
    if "opaque" in tags:
        background = Image.new("RGB", (w, h), "#fff7df")
        background.paste(base, mask=base.getchannel("A"))
        return background
    return base


def _frames(c, right=False):
    """An articulated walker, a bouncing ball and streaks. Pixel offsets are intentional."""
    w, h = c["size"]
    n = c["columns"]
    tags = c["tags"]
    for i in range(n):
        phase = 2*math.pi*i/n
        x, ground = w//2, int(h*.86)
        if "fast" in tags:
            x += round(w*.31*math.sin(phase))
        if "jump" in tags:
            ground -= round(h*.24*math.sin(phase/2))
        if (i == n-1 and "pop" in tags) or (i == 2 and "jitter" in tags):
            x += w//3
        if right and "drift" in tags:
            x += w//9
        if right and "asymmetric" in tags:
            ground -= h//7
        scale = .75 if right and "short" in tags else 1.
        body = int(h*.32*scale)
        width = max(2, int(w*.11))
        color = "#c62852" if right and "tint" in tags else c["color"]
        if "flicker" in tags and i%2:
            color = "#b99355"
        im = Image.new("RGBA", (w, h))
        draw = ImageDraw.Draw(im)
        if "ball" in tags:
            r = width + int(abs(math.cos(phase))*width*.35)
            draw.ellipse((x-r, ground-2*r, x+r, ground), color)
        elif "streak" in tags:
            draw.line((x, ground, x+w*.21, h*.28), color, max(1, w//32))
        else:
            y = ground-body
            stride = round(width*math.sin(phase)) if "walk" in tags else 0
            for side in (-1, 1):
                foot = x+side*(width+stride)
                draw.line((x+side*width//2, y, foot, ground), "#5cb595", max(1, width//2))
                draw.line((x, y-body*.5, x+2*side*width, y+side*stride), color, max(1, width//2))
            y -= round(2*math.sin(phase))
            draw.rectangle((x-width, y-body*.8, x+width, y), color)
            draw.ellipse((x-width, y-body*1.25, x+width, y-body*.6), "#f4bc74")
            draw.point((x-width//2, y-body*.92), "#082135")
        if "soft" in tags:
            im.putalpha(im.getchannel("A").point(lambda v: min(v, 138)))
        if "vanish" in tags and i == 3:
            im = Image.new("RGBA", im.size)
        yield ImageOps.mirror(im) if right else im


def _animation(c, target):
    import sprites
    import vid2sheet

    tags = c["tags"]
    w, h = c["size"]
    n, fps = c["columns"], c["fps"]
    dest = target.parent
    if "video" in tags:
        cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgba",
               "-video_size", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-threads", "1",
               "-c:v", "mpeg4", "-fflags", "+bitexact", "-flags:v", "+bitexact", str(target)]
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in _frames(c)), check=True)
    elif "sequence" in tags:
        folder = dest / "frames"
        folder.mkdir()
        for i, frame in enumerate(_frames(c)):
            frame.save(folder / f"{i:04d}.png")
        target.write_text(json.dumps(dict(schema=vid2sheet.SCHEMA, size=[w,h], anchor=[w//2, h],
                                          count=n, fps=fps, loop=c["loop"], blend="normal")))
    else:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            paths, durations = [], []
            for right in (False, True):
                for i, frame in enumerate(_frames(c, right)):
                    paths.append(Path(tmp)/f"{len(paths):04d}.png")
                    frame.save(paths[-1])
                    durations.append(round(1000/fps) + (16 if right and i == 1 and "timing" in tags else 0))
            sprites._pack(dict(fps=fps, loop=c["loop"], columns=n, preview=False, padding=0,
                               durations_ms=durations), dest, paths)
        normals = Image.new("RGB", (w*n, 2*h), (128,128,255))
        if "bad-normal" in tags:
            normals.paste((128,128,127), (0, 0, w*n//4, h))
        normals.save(dest / "normals.png")


def _audio(c, path):
    tags = c["tags"]
    if "speech" in tags:
        subprocess.run(["espeak-ng", "-v", c["voice"], "-s", str(c["speed"]),
                        "-a", "65", "-w", str(path), "--", c["transcript"]], check=True)
        return
    rng = np.random.default_rng(c["seed"])
    rate = c["rate"]
    t = np.arange(round(rate*c["seconds"]))/rate
    wave1 = np.sin(2*np.pi*220*t)
    if "music" in tags:
        beat = t*c["bpm"]/60
        index = np.floor(beat*2).astype(int)
        pitches = np.array(c["notes"])
        freq = 220 * 2**(pitches[index % len(pitches)]/12)
        note = 2*np.pi*freq*(beat*2-index)*30/c["bpm"]
        wave1 = np.sin(note) + .26*np.sin(3*note)
        if "synth" in tags:
            wave1 = np.tanh(3*wave1)
        if "drums" in tags:
            wave1 += np.sin(2*np.pi*64*t)*np.exp(-14*(beat%1))
            wave1 += rng.normal(0, .16, len(t))*np.exp(-22*((beat*4)%1))
        wave1 *= np.exp(-c["decay"]*(beat*2-index))
    elif "ambience" in tags:
        wave1 = np.convolve(rng.normal(0, 1, len(t)), np.ones(60)/8, mode="same")
    elif "bell" in tags:
        wave1 = (np.sin(2*np.pi*870*t)+.45*np.sin(2*np.pi*1760*t))*np.exp(-9*t)
    elif "impact" in tags:
        wave1 = rng.uniform(-1, 1, len(t))*np.exp(-72*t)
    elif "impulse" in tags:
        wave1 = np.zeros_like(t)
        wave1[3] = 1.
    signal = wave1*c["gain"] + c.get("bias", 0)
    if "click" in tags:
        signal[-1] += .48
    if "stereo" in tags:
        signal = np.column_stack((signal, -signal if "antiphase" in tags else np.roll(signal, 5)))
    pcm = np.clip(np.rint(signal*32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2 if signal.ndim == 2 else 1, 2, rate, len(t), "NONE", ""))
        stream.writeframes(pcm.tobytes())


def _companion(c, path):
    if "vox" in c["tags"]:
        w, h, d = c["size"]
        points = bytearray()
        for z in range(d):
            for y in range(h):
                for x in range(w):
                    if "hollow" in c["tags"] and 0 < z < d-1 and 0 < y < h-1 and 0 < x < w-1:
                        continue
                    if "stairs" in c["tags"] and z > x:
                        continue
                    points.extend((x, y, z, 1+(z*7+y)%254))
        chunks = (struct.pack("<4s5I", b"SIZE", 12, 0, w, h, d)
                  + struct.pack("<4s3I", b"XYZI", len(points)+4, 0, len(points)//4) + points)
        path.write_bytes(struct.pack("<4sI4sII", b"VOX ", 150, b"MAIN", 0, len(chunks)) + chunks)
    elif "layers" in c["tags"]:
        fg = Image.new("RGBA", (64,64))
        ImageDraw.Draw(fg).ellipse((9,19,42,49), fill="#ef7253")
        bg = Image.new("RGBA", (64,64), "#344b77")
        if path.suffix == ".ora":
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(zipfile.ZipInfo("mimetype"), "image/openraster")
                archive.writestr(zipfile.ZipInfo("stack.xml"), '<image w="64" h="64"><stack>'
                                 '<layer src="fg.png"/><layer src="bg.png"/></stack></image>')
                for name, image in (("bg.png",bg), ("fg.png",fg), ("mergedimage.png",Image.alpha_composite(bg,fg))):
                    buffer = io.BytesIO()
                    image.save(buffer, "PNG")
                    archive.writestr(zipfile.ZipInfo(name), buffer.getvalue())
        else:
            fg.save(path.parent/"fg.png")
            bg.save(path.parent/"bg.png")
            path.write_text(json.dumps({"size":[64,64], "layers":["bg.png","fg.png"]}))
    else:
        path.write_bytes(c["content"].encode("utf-8"))


def generate(c, target, download=False):
    if c["type"] == "image":
        im = _raster(c, download)
        im.save(target)
        if "masked" in c["tags"]:
            mask = Image.new("L", im.size)
            ImageDraw.Draw(mask).ellipse((0, 0, im.width//2, im.height//2), fill=255)
            mask.save(target.parent / "mask.png")
    elif c["type"] == "mesh":
        import corpus_geometry
        target.write_bytes(corpus_geometry.scene(c))
    elif "skin" in c["tags"]:
        import corpus_geometry
        target.write_bytes(corpus_geometry.clip(source(c["source"], download), c["clip"]))
    elif c["type"] == "animation":
        _animation(c, target)
    elif c["type"] == "audio":
        _audio(c, target)
    else:
        _companion(c, target)
