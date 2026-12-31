"""Procedural known-answer cases for the block bench (CPU, deterministic, project licence).

Sets written under the validation root:
- synth/: edge cases by input property: 1 px lines, soft strand alpha with hidden colour under transparent
  pixels, transparent gradients, palette (with and without transparency), 16-bit grey and RGBA, LA, odd
  and tiny sizes, a huge image, a long strip, EXIF orientation and an embedded ICC profile.
- pixel/: pixel-art sprites drawn at native size, then enlarged by known integer cells with a known
  offset (files.truth is the native sprite); two copies carry resampling blur as a robustness row.
- tiles/: textures that are exactly periodic (known answer: already seamless) and ones that are not.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = "project (procedural, eval/artpipe/blocks/corpus/synth.py)"


def _rng(seed):
    return np.random.default_rng(seed)


def _smooth_noise(h, w, seed, scale=32, channels=3):
    """Smooth value noise by bicubic upsampling of a coarse random grid."""
    g = _rng(seed).random((max(2, h // scale + 2), max(2, w // scale + 2), channels)).astype(np.float32)
    chans = [np.asarray(Image.fromarray(g[..., c], "F").resize((w, h), Image.Resampling.BICUBIC)) for c in range(channels)]
    return np.clip(np.stack(chans, -1), 0, 1)


def _periodic_noise(n, seed, channels=3, max_freq=12):
    """Exactly periodic texture: a sum of integer-frequency sinusoids over the tile."""
    rng = _rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float64) / n
    out = np.zeros((n, n, channels))
    for c in range(channels):
        for _ in range(24):
            fx, fy = rng.integers(-max_freq, max_freq + 1, 2)
            amp = rng.random() / (1 + abs(fx) + abs(fy))
            out[..., c] += amp * np.cos(2 * np.pi * (fx * x + fy * y) + rng.random() * 6.283)
    out -= out.min((0, 1))
    out /= out.max((0, 1))
    return out


def _disc_alpha(h, w, cx, cy, r, soft):
    y, x = np.mgrid[0:h, 0:w] + 0.5
    d = np.hypot(x - cx, y - cy)
    return np.clip((r - d) / max(soft, 1e-6) + 0.5, 0, 1)


def _save(path, arr, mode, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode).save(path, **kw)
    return path


def _strands(h, w, seed, n=160):
    """Soft hair-like strands: fractional alpha along smooth curves (anti-aliased by supersampling)."""
    s = 4
    big = Image.new("L", (w * s, h * s), 0)
    from PIL import ImageDraw
    d = ImageDraw.Draw(big)
    rng = _rng(seed)
    for _ in range(n):
        x0 = rng.uniform(0.2, 0.8) * w * s
        pts = []
        amp, ph, top = rng.uniform(5, 30) * s, rng.uniform(0, 6.28), rng.uniform(0.05, 0.3) * h * s
        for t in np.linspace(0, 1, 40):
            pts.append((x0 + amp * np.sin(ph + t * 4) + t * rng.uniform(-1, 1) * 10 * s, top + t * 0.65 * h * s))
        d.line(pts, fill=int(rng.uniform(60, 200)), width=max(1, int(rng.uniform(0.4, 1.4) * s)))
    return np.asarray(big.resize((w, h), Image.Resampling.BOX), np.uint8)


def synth_cases(root):
    folder = root / "synth" / "cases"
    cases = []

    def add(cid, path, style, props, tags, **extra):
        cases.append({"id": cid, "style": style, "subject": "synthetic", "image": str(path.relative_to(root / "synth")),
                      "props": props, "tags": tags, "source": {"kind": "procedural", "builder": "synth.py"},
                      "licence": PROJECT, **extra})

    # 1 px lines on transparency (anti-aliased diagonals), odd size.
    h, w = 193, 255
    from PIL import ImageDraw
    big = Image.new("RGBA", (w * 4, h * 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    for k in range(0, w * 4, 37):
        d.line([(k, 0), (k + 200, h * 4)], fill=(20, 30, 200, 255), width=4)
    for k in range(0, h * 4, 29):
        d.line([(0, k), (w * 4, k)], fill=(200, 40, 20, 255), width=4)
    img = big.resize((w, h), Image.Resampling.BOX)
    add("thin_lines_rgba", _save(folder / "thin_lines_rgba.png", np.asarray(img), "RGBA"), "line_art",
        {"alpha": "soft", "size": [w, h]}, ["thin_lines", "alpha", "odd_size"])
    # 1 px black lines on white (opaque line art), exact pixel lines.
    a = np.full((256, 256), 255, np.uint8)
    a[::7] = 0
    a[:, ::11] = 0
    add("thin_lines_opaque", _save(folder / "thin_lines_opaque.png", a, "L"), "line_art",
        {"alpha": "none", "mode": "L"}, ["thin_lines", "grey"])
    # Soft strands; transparent pixels hide a loud colour so straight-alpha resampling shows it.
    h, w = 241, 199
    alpha = _strands(h, w, 7)
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[...] = (120, 72, 40)
    rgb[alpha == 0] = (0, 255, 0)
    add("soft_strands_hidden_rgb", _save(folder / "soft_strands_hidden_rgb.png", np.dstack([rgb, alpha]), "RGBA"),
        "painterly", {"alpha": "soft", "hidden_rgb": [0, 255, 0]}, ["soft_edge", "hair", "alpha", "hidden_rgb", "odd_size"])
    # Transparent gradient: alpha ramps 0..255 across, colour ramps down.
    h, w = 200, 300
    ax = np.linspace(0, 255, w)[None].repeat(h, 0)
    cy = np.linspace(0, 1, h)[:, None].repeat(w, 1)
    rgba = np.dstack([cy * 255, (1 - cy) * 200 + 30, np.full((h, w), 90), ax]).round().astype(np.uint8)
    add("transparent_gradient", _save(folder / "transparent_gradient.png", rgba, "RGBA"), "synthetic",
        {"alpha": "soft"}, ["gradient", "alpha"])
    # Palette images.
    rng = _rng(3)
    idx = np.zeros((48, 64), np.uint8)
    for k in range(1, 16):
        y0, x0 = rng.integers(0, 40), rng.integers(0, 56)
        idx[y0:y0 + rng.integers(3, 12), x0:x0 + rng.integers(3, 12)] = k
    pal = list(rng.integers(0, 256, 48).astype(int)) + [0] * (768 - 48)
    im = Image.fromarray(idx, "P")
    im.putpalette(pal)
    path = folder / "palette_sprite.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, transparency=0)
    add("palette_sprite", path, "pixel_art", {"alpha": "binary", "palette": True, "mode": "P"},
        ["palette", "alpha", "pixel"])
    im2 = Image.fromarray((np.arange(33 * 17).reshape(17, 33) % 7).astype(np.uint8), "P")
    im2.putpalette(pal)
    p2 = folder / "palette_opaque_odd.png"
    im2.save(p2)
    add("palette_opaque_odd", p2, "pixel_art", {"alpha": "none", "palette": True, "mode": "P"},
        ["palette", "odd_size"])
    # 16-bit grey and 16-bit RGBA.
    g = (_smooth_noise(65, 129, 5, 16, 1)[..., 0] * 65535).round().astype(np.uint16)
    pg = folder / "grey16.png"
    Image.fromarray(g.astype("<u2")).save(pg)
    add("grey16", pg, "synthetic", {"alpha": "none", "bit_depth": 16, "mode": "L"}, ["bit16", "grey", "odd_size"])
    import cv2
    h, w = 101, 97
    a16 = (_disc_alpha(h, w, 48.3, 50.7, 40, 6) * 65535).round().astype(np.uint16)
    col = (_smooth_noise(h, w, 9, 12) * 65535).round().astype(np.uint16)
    bgra = np.dstack([col[..., 2], col[..., 1], col[..., 0], a16])
    p16 = folder / "rgba16_disc.png"
    cv2.imwrite(str(p16), bgra)
    add("rgba16_disc", p16, "synthetic", {"alpha": "soft", "bit_depth": 16, "mode": "RGBA"}, ["bit16", "alpha", "odd_size"])
    # LA (grey + alpha).
    la = np.dstack([(_smooth_noise(64, 80, 11, 8, 1)[..., 0] * 255).astype(np.uint8),
                    (_disc_alpha(64, 80, 40, 32, 26, 3) * 255).round().astype(np.uint8)])
    add("grey_alpha_disc", _save(folder / "grey_alpha_disc.png", la, "LA"), "synthetic", {"alpha": "soft", "mode": "LA"},
        ["grey", "alpha"])
    # Tiny and odd sizes.
    for cid, (h, w) in (("tiny_1x1", (1, 1)), ("tiny_7x1", (1, 7)), ("tiny_2x3", (3, 2))):
        px = _rng(len(cid)).integers(0, 256, (h, w, 4)).astype(np.uint8)
        add(cid, _save(folder / f"{cid}.png", px, "RGBA"), "synthetic", {"alpha": "soft"}, ["tiny", "odd_size", "alpha"])
    # Long strip and huge opaque image.
    strip = (_smooth_noise(9, 4097, 13, 64) * 255).astype(np.uint8)
    add("strip_4097x9", _save(folder / "strip_4097x9.png", strip, "RGB"), "synthetic", {"alpha": "none"},
        ["odd_size", "extreme_aspect"])
    huge = (_smooth_noise(4096, 6144, 17, 256) * 255).astype(np.uint8)
    y, x = np.mgrid[0:4096, 0:6144]
    huge[(x // 64 + y // 64) % 2 == 0] //= 2
    add("huge_6144x4096", _save(folder / "huge_6144x4096.png", huge, "RGB"), "synthetic", {"alpha": "none"},
        ["huge"])
    # EXIF orientation 6 (rotate 90 clockwise to display) and an embedded sRGB ICC profile.
    base = (_smooth_noise(40, 60, 19, 8) * 255).astype(np.uint8)
    base[:5, :5] = (255, 0, 0)  # marker at the stored top-left
    exif = Image.Exif()
    exif[0x0112] = 6
    pe = folder / "exif_orient6.png"
    Image.fromarray(base, "RGB").save(pe, exif=exif.tobytes())
    add("exif_orient6", pe, "synthetic", {"alpha": "none", "exif_orientation": 6, "stored_size": [60, 40]}, ["exif"])
    try:
        from PIL import ImageCms
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        pi = folder / "icc_srgb.png"
        Image.fromarray(base, "RGB").save(pi, icc_profile=icc)
        add("icc_srgb", pi, "synthetic", {"alpha": "none", "icc": True}, ["icc"])
    except Exception:
        pass
    return cases


SPRITES = {
    "character": ["..aaaa..", ".abbbba.", ".abcbca.", ".abbbba.", "..adda..", ".eeeeee.", "ee.ee.ee", "e.eeee.e",
                  "..e..e..", "..f..f..", ".ff..ff."],
    "object": ["...gg...", "..gccg..", ".gccccg.", "ghhhhhhg", "gheeeehg", "ghhhhhhg", "gheeeehg", "ghhhhhhg", ".gggggg."],
    "scene": ["iiiiiiiiiiiiiiii", "iiijiiiiiiijjiii", "iiiiiiiiiiiiiiii", "kkkkiiiiiiiikkkk", "kllkkkiiiikkkllk",
              "lllllkkkkkklllll", "mmmmmmmmmmmmmmmm", "mnmmnmmmnmmmnmmn"],
}
COLOURS = {".": None, "a": (60, 40, 30), "b": (240, 200, 160), "c": (30, 30, 60), "d": (200, 80, 90),
           "e": (40, 90, 170), "f": (50, 50, 50), "g": (90, 60, 30), "h": (170, 120, 60), "i": (120, 190, 240),
           "j": (250, 250, 250), "k": (60, 140, 70), "l": (40, 100, 50), "m": (140, 110, 80), "n": (110, 85, 60)}


def _sprite(rows, opaque_bg=None):
    h, w = len(rows), len(rows[0])
    out = np.zeros((h, w, 4), np.uint8)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            c = COLOURS[ch]
            if c is not None:
                out[y, x] = (*c, 255)
            elif opaque_bg is not None:
                out[y, x] = (*opaque_bg, 255)
    return out


def pixel_cases(root):
    folder = root / "pixel" / "cases"
    cases = []
    plan = [("character", 4, (0, 0), False, False), ("character", 7, (3, 5), False, False),
            ("object", 5, (2, 1), False, False), ("object", 8, (0, 0), True, False),
            ("scene", 3, (0, 0), True, False), ("scene", 6, (4, 2), True, False),
            ("character", 6, (1, 1), False, True), ("object", 4, (0, 0), True, True)]
    for k, (subject, cell, (ox, oy), opaque, blur) in enumerate(plan):
        native = _sprite(SPRITES[subject], (210, 205, 190) if opaque else None)
        big = np.repeat(np.repeat(native, cell, 0), cell, 1)
        if ox or oy:  # whole-cell margin plus a partial offset, so the grid origin is not 0
            pad = ((oy + cell, cell), (ox + cell, cell), (0, 0))
            fill = (210, 205, 190, 255) if opaque else (0, 0, 0, 0)
            canvas = np.zeros((big.shape[0] + sum(pad[0]), big.shape[1] + sum(pad[1]), 4), np.uint8)
            canvas[:] = fill
            canvas[pad[0][0]:pad[0][0] + big.shape[0], pad[1][0]:pad[1][0] + big.shape[1]] = big
            big = canvas
        tags = ["pixel", "grid", "opaque" if opaque else "alpha"]
        if blur:
            im = Image.fromarray(big, "RGBA").resize((big.shape[1] * 2, big.shape[0] * 2), Image.Resampling.BILINEAR)
            big = np.asarray(im.resize((big.shape[1], big.shape[0]), Image.Resampling.BILINEAR))
            tags.append("blurred")
        cid = f"{subject}_cell{cell}" + (f"_off{ox}{oy}" if ox or oy else "") + ("_blur" if blur else "") + (
            "_opaque" if opaque else "")
        img = _save(folder / cid / "image.png", big.copy(), "RGBA")
        truth = _save(folder / cid / "truth.png", native, "RGBA")
        cases.append({"id": cid, "style": "pixel_art", "subject": subject, "image": str(img.relative_to(root / "pixel")),
                      "files": {"truth": str(truth.relative_to(root / "pixel"))},
                      "props": {"alpha": "none" if opaque else "binary", "grid": cell,
                                "grid_origin": [(ox + cell) if (ox or oy) else 0, (oy + cell) if (ox or oy) else 0],
                                "native_size": [native.shape[1], native.shape[0]], "blurred": blur},
                      "tags": tags, "source": {"kind": "procedural", "builder": "synth.py"}, "licence": PROJECT})
    return cases


def random_sprite(rng, cells_w, cells_h, colours, opaque):
    """A random symmetric-ish sprite: smoothed noise thresholded into a few palette regions."""
    g = rng.random((cells_h // 2 + 2, cells_w // 2 + 2))
    g = np.asarray(Image.fromarray(g.astype(np.float32), "F").resize((cells_w, cells_h), Image.Resampling.BILINEAR))
    if rng.random() < 0.5:
        g = (g + g[:, ::-1]) / 2  # mirror symmetry, common in sprites
    pal = rng.integers(0, 256, (colours, 3))
    levels = np.quantile(g, np.linspace(0, 1, colours + 2)[1:-1])
    idx = np.digitize(g, levels)
    out = np.zeros((cells_h, cells_w, 4), np.uint8)
    out[..., :3] = np.vstack([pal, pal[:1]])[np.clip(idx - 1, 0, colours - 1)]
    out[..., 3] = 255
    if not opaque:
        out[idx == 0] = 0
    else:
        out[idx == 0, :3] = (205, 200, 190)
    return out


def pixel_random_cases(root, n=48):
    folder = root / "pixelgen" / "cases"
    cases = []
    rng = _rng(4242)
    for k in range(n):
        cell = int(rng.integers(2, 10))
        cw, ch = int(rng.integers(8, 25)), int(rng.integers(8, 25))
        opaque = bool(k % 2)
        native = random_sprite(rng, cw, ch, int(rng.integers(3, 12)), opaque)
        big = np.repeat(np.repeat(native, cell, 0), cell, 1)
        ox, oy = int(rng.integers(0, cell)), int(rng.integers(0, cell))
        mx, my = int(rng.integers(0, 3)) * cell + ox, int(rng.integers(0, 3)) * cell + oy
        fill = (205, 200, 190, 255) if opaque else (0, 0, 0, 0)
        canvas = np.zeros((big.shape[0] + my + cell, big.shape[1] + mx + cell, 4), np.uint8)
        canvas[:] = fill
        canvas[my:my + big.shape[0], mx:mx + big.shape[1]] = big
        cid = f"sprite{k:02d}_cell{cell}"
        img = _save(folder / cid / "image.png", canvas, "RGBA")
        truth = _save(folder / cid / "truth.png", native, "RGBA")
        cases.append({"id": cid, "style": "pixel_art", "subject": "object", "image": str(img.relative_to(root / "pixelgen")),
                      "files": {"truth": str(truth.relative_to(root / "pixelgen"))},
                      "props": {"alpha": "none" if opaque else "binary", "grid": cell, "grid_origin": [mx % cell, my % cell],
                                "native_size": [cw, ch], "blurred": False},
                      "tags": ["pixel", "grid", "random", "opaque" if opaque else "alpha"],
                      "source": {"kind": "procedural", "builder": "synth.py", "seed": 4242, "index": k}, "licence": PROJECT})
    return cases


def tile_cases(root):
    folder = root / "tiles" / "cases"
    cases = []
    for k, (n, periodic) in enumerate(((256, True), (192, True), (255, True), (128, True),
                                       (256, False), (200, False), (257, False), (96, False))):
        if periodic:
            arr = (_periodic_noise(n, 100 + k) * 255).round().astype(np.uint8)
        else:
            arr = _smooth_noise(n, n, 200 + k, 24)
            arr = (np.clip(arr * 0.7 + np.linspace(0, 0.3, n)[:, None, None], 0, 1) * 255).round().astype(np.uint8)
        cid = f"{'periodic' if periodic else 'open'}_{n}_{k}"
        img = _save(folder / f"{cid}.png", arr, "RGB")
        cases.append({"id": cid, "style": "synthetic", "subject": "texture", "image": str(img.relative_to(root / "tiles")),
                      "props": {"alpha": "none", "periodic": periodic, "size": [n, n]},
                      "tags": ["texture", "periodic" if periodic else "open"] + (["odd_size"] if n % 2 else []),
                      "source": {"kind": "procedural", "builder": "synth.py"}, "licence": PROJECT})
    return cases


def build(root):
    import build as b
    root = Path(root)
    out = {}
    for name, fn in (("synth", synth_cases), ("pixel", pixel_cases), ("tiles", tile_cases),
                     ("pixelgen", pixel_random_cases)):
        cases = fn(root)
        b._write_set(root, name, cases)
        out[name] = len(cases)
    print(json.dumps({"ok": True, "sets": out, "root": str(root)}))
