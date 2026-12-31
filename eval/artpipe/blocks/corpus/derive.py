"""Derived bench cases: each style's generated sources turned into one regime with a known answer, so
every regime (bit depth, mode, metadata, size class, grid state, periodic tiles) is exercised across
styles rather than on synthetic images only.

    python eval/artpipe/blocks/corpus/build.py derive

Sources are the generated `objects`, `scenes` and `textures` sets (one per style). Every derivation is
a CPU operation with a stated parameter; `props` records the known answer and `families` limits a case
to the item families it exists for (see eval/artpipe/blocks/transform/suite.py).
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PROJECT = "derived on the CPU from {src} (eval/artpipe/blocks/corpus/derive.py); source licence: {lic}"
STYLES = ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "pixel_art", "toon_3d")
BACKDROP = (205, 200, 190, 255)


def _rng(seed):
    return np.random.default_rng(seed)


def _manifest(root, name):
    return {c["id"]: c for c in json.loads((root / name / "manifest.json").read_text())["cases"]}


def _open(root, name, case, key="image"):
    with Image.open(root / name / case[key]) as im:
        return im.convert("RGBA" if key == "cutout" else "RGB")


def _fit(im, longest):
    im = im.copy()
    im.thumbnail((longest, longest), Image.Resampling.LANCZOS)
    return im


def _save(path, im, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, **kw)
    return path


def _case(root, cid, style, subject, image, src, lic, props, families=None, cutout=None, files=None, tags=()):
    folder = root / "derived"
    c = {"id": cid, "style": style, "subject": subject, "image": str(image.relative_to(folder)),
         "props": {**props, **({"families": list(families)} if families else {})},
         "tags": ["derived", *tags], "source": {"kind": "derived", "from": src, "builder": "derive.py"},
         "licence": PROJECT.format(src=src, lic=lic)}
    if cutout is not None:
        c["cutout"] = str(cutout.relative_to(folder))
    if files:
        c["files"] = {k: str(v.relative_to(folder)) for k, v in files.items()}
    return c


# ---------------------------------------------------------------- grids

def native_sprite(cut, height=40, colours=16):
    """A known native pixel sprite from any cutout: box-reduced content, binary alpha, a small palette."""
    bb = cut.getchannel("A").getbbox()
    im = cut.crop(bb)
    w = max(8, round(im.width * height / im.height))
    small = im.resize((w, height), Image.Resampling.BOX)
    a = np.asarray(small)[..., 3] >= 128
    q = small.convert("RGB").quantize(colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = np.zeros((height, w, 4), np.uint8)
    out[..., :3] = np.asarray(q.convert("RGB"))
    out[..., 3] = a * 255
    out[~a] = 0
    return out


def grid_canvas(native, cell, offset, opaque):
    big = np.repeat(np.repeat(native, cell, 0), cell, 1)
    if opaque:
        a = big[..., 3:] / 255.0
        big = (big * a + np.array(BACKDROP) * (1 - a)).round().astype(np.uint8)
        big[..., 3] = 255
    h, w = big.shape[:2]
    canvas = np.zeros((h + 2 * cell + offset[1], w + 2 * cell + offset[0], 4), np.uint8)
    if opaque:
        canvas[:] = BACKDROP
    canvas[cell + offset[1]:cell + offset[1] + h, cell + offset[0]:cell + offset[0] + w] = big
    return canvas


def grid_cases(root, objects):
    out = []
    folder = root / "derived" / "cases"
    for i, style in enumerate(STYLES):
        src = objects[f"{style}_{'lantern' if i % 2 == 0 else 'fern'}"]
        native = native_sprite(_open(root, "objects", src, "cutout"))
        cell = 3 + i % 4  # 3, 4, 5, 6
        opaque = bool(i % 2)
        truth = native.copy()
        if opaque:
            a = truth[..., 3:] / 255.0
            truth = (truth * a + np.array(BACKDROP) * (1 - a)).round().astype(np.uint8)
            truth[..., 3] = 255
        # clean at two integer cells per style (3-6 and 7-10 px) so the clean regime spans both ranges
        variants = [("clean", (0, 0), None, None, cell), ("clean_wide", (0, 0), None, None, cell + 4),
                    ("offset", (1 + i % cell, 2 % cell), None, None, cell)]
        variants += [(f"blur{int(s * 100)}", (1, 1), "blur", s, cell) for s in (0.15, 0.25, 0.35)]
        variants += [(f"res{int(f * 100)}", (1, 1), "resample", f, cell) for f in (0.8, 1.25, 1.5)]
        for name, off, kind, par, cell in variants:
            canvas = Image.fromarray(grid_canvas(native, cell, off, opaque), "RGBA")
            step = float(cell)
            if kind == "blur":
                canvas = canvas.filter(ImageFilter.GaussianBlur(par * cell))
            elif kind == "resample":
                canvas = canvas.resize((round(canvas.width * par), round(canvas.height * par)), Image.Resampling.LANCZOS)
                step = cell * par
            cid = f"grid_{style}_{name}"
            img = _save(folder / cid / "image.png", canvas if not opaque else canvas.convert("RGB"))
            tp = _save(folder / cid / "truth.png", Image.fromarray(truth, "RGBA"))
            origin = [(cell + off[0]) % cell, (cell + off[1]) % cell]
            props = {"grid": cell, "grid_step": round(step, 4), "grid_origin": origin if kind is None else None,
                     "native_size": [native.shape[1], native.shape[0]], "blurred": kind == "blur",
                     "grid_degraded": kind, "grid_sigma_cells": par if kind == "blur" else None,
                     "grid_factor": par if kind == "resample" else None, "alpha": "none" if opaque else "binary"}
            out.append(_case(root, cid, style, "object", img, f"objects/{src['id']}", src.get("licence", ""),
                             props, families=["grid", "fit"], files={"truth": tp}, tags=["grid", kind or name]))
    return out


# ---------------------------------------------------------------- periodic tiles

def mirror_tile(im, n):
    """An exactly periodic tile: a crop and its three mirrors (opposite edges match by construction),
    then rolled so the mirror axes sit off the centre."""
    w, h = im.size
    s = min(w, h, n // 2)
    crop = np.asarray(im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)))
    top = np.concatenate([crop, crop[:, ::-1]], 1)
    tile = np.concatenate([top, top[::-1]], 0)
    return np.roll(tile, (s // 3, s // 5), axis=(0, 1))


def periodic_cases(root, scenes, textures):
    out = []
    folder = root / "derived" / "cases"
    srcs = [("textures", c) for c in textures.values()] + [("scenes", scenes[f"{s}_street"]) for s in STYLES]
    for k, (set_name, src) in enumerate(srcs):
        im = _fit(_open(root, set_name, src), 384)
        tile = mirror_tile(im, 256)
        cid = f"periodic_{src['id']}"
        img = _save(folder / cid / "image.png", Image.fromarray(tile, "RGB"))
        out.append(_case(root, cid, src["style"], "texture", img, f"{set_name}/{src['id']}", src.get("licence", ""),
                         {"periodic": True, "construction": "mirror tile, rolled", "size": list(tile.shape[1::-1]),
                          "alpha": "none"}, families=["wrap", "chain", "fill"], tags=["periodic"]))
    return out


# ---------------------------------------------------------------- formats, metadata and sizes

def _srgb_icc():
    from PIL import ImageCms
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def format_cases(root, objects, scenes):
    out = []
    folder = root / "derived" / "cases"
    icc = _srgb_icc()
    for i, style in enumerate(STYLES):
        src = objects[f"{style}_{'fern' if i % 2 == 0 else 'lantern'}"]
        lic = src.get("licence", "")
        rgb = _fit(_open(root, "objects", src), 256)
        cut = _fit(_open(root, "objects", src, "cutout"), 256)
        rng = _rng(100 + i)
        # 16-bit: 8-bit values spread to 16 bits with independent low bits (not multiples of 257).
        def deep(im):
            a = np.asarray(im).astype(np.uint32) * 257
            a = np.clip(a + rng.integers(-128, 129, a.shape), 0, 65535).astype(np.uint16)
            return a
        d = folder / f"bits16_{style}"
        img = d / "image.png"
        cutp = d / "cutout.png"
        d.mkdir(parents=True, exist_ok=True)
        _write16(img, deep(rgb))
        c16 = deep(cut)
        c16[np.asarray(cut)[..., 3] == 0, 3] = 0
        _write16(cutp, c16)
        out.append(_case(root, f"bits16_{style}", style, "object", img, f"objects/{src['id']}", lic,
                         {"bit_depth": 16, "alpha": "soft"}, cutout=cutp, tags=["bits16"]))
        # Grey: L image and LA cutout.
        img = _save(folder / f"grey_{style}" / "image.png", rgb.convert("L"))
        cutp = _save(folder / f"grey_{style}" / "cutout.png", cut.convert("LA"))
        out.append(_case(root, f"grey_{style}", style, "object", img, f"objects/{src['id']}", lic,
                         {"mode": "L", "alpha": "soft"}, cutout=cutp, tags=["grey"]))
        # Palette: 48-colour P image, and a P cutout with a transparent index (alpha < 128).
        img = _save(folder / f"palette_{style}" / "image.png",
                    rgb.quantize(48, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        q = cut.convert("RGB").quantize(47, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        idx = np.asarray(q).copy()
        idx[np.asarray(cut)[..., 3] < 128] = 47
        pal = q.getpalette()[:47 * 3] + [0, 0, 0]
        p = Image.fromarray(idx, "P")
        p.putpalette(pal)
        cutp = _save(folder / f"palette_{style}" / "cutout.png", p, transparency=47)
        out.append(_case(root, f"palette_{style}", style, "object", img, f"objects/{src['id']}", lic,
                         {"mode": "P", "palette": True, "alpha": "binary"}, cutout=cutp, tags=["palette"]))
        # Metadata: EXIF orientation (stored pixels pre-transposed so the oriented image is the source)
        # for half the styles, an sRGB ICC profile for the other half.
        if i % 2 == 0:
            o = (6, 8, 3, 2)[(i // 2) % 4]
            # Stored pixels: the display image turned back (EXIF 6 displays after a clockwise quarter turn).
            inverse = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                       6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270}[o]
            stored = rgb.transpose(inverse)
            exif = Image.Exif()
            exif[0x0112] = o
            img = _save(folder / f"exif_{style}" / "image.png", stored, exif=exif.tobytes())
            ref = _save(folder / f"exif_{style}" / "reference.png", rgb)
            out.append(_case(root, f"exif_{style}", style, "object", img, f"objects/{src['id']}", lic,
                             {"exif_orientation": o, "oriented_size": list(rgb.size), "alpha": "none"},
                             files={"reference": ref}, tags=["exif"]))
        else:
            img = _save(folder / f"icc_{style}" / "image.png", rgb, icc_profile=icc)
            out.append(_case(root, f"icc_{style}", style, "object", img, f"objects/{src['id']}", lic,
                             {"icc": "sRGB", "alpha": "none"}, tags=["icc"]))
        # Tiny and extreme-aspect crops of the style's scene.
        scene = _open(root, "scenes", scenes[f"{style}_street"])
        tw, th = ((1, 1), (2, 3), (3, 2), (1, 5), (3, 3), (2, 2), (3, 1), (2, 7))[i]
        x0, y0 = scene.width // 3, scene.height // 3
        img = _save(folder / f"tiny_{style}" / "image.png", scene.crop((x0, y0, x0 + tw, y0 + th)))
        out.append(_case(root, f"tiny_{style}", style, "scene", img, f"scenes/{style}_street", lic,
                         {"size": [tw, th], "alpha": "none"}, tags=["tiny"]))
        strip = (scene.width - 1, 37 + i) if i % 2 == 0 else (29 + i, scene.height - 1)
        img = _save(folder / f"strip_{style}" / "image.png",
                    scene.crop((0, y0, strip[0], y0 + strip[1])) if i % 2 == 0 else
                    scene.crop((x0, 0, x0 + strip[0], strip[1])))
        out.append(_case(root, f"strip_{style}", style, "scene", img, f"scenes/{style}_street", lic,
                         {"size": list(strip), "alpha": "none"}, tags=["extreme_aspect"]))
        # Huge: three styles' scenes enlarged past 16 MP (odd width).
        if style in ("painterly", "flat_vector", "toon_3d"):
            big = scene.resize((4097, 4001), Image.Resampling.BICUBIC)
            img = _save(folder / f"huge_{style}" / "image.png", big, compress_level=1)
            out.append(_case(root, f"huge_{style}", style, "scene", img, f"scenes/{style}_street", lic,
                             {"size": [4097, 4001], "alpha": "none"}, tags=["huge"]))
    return out


def _write16(path, arr):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.shape[2] == 3:
        bgr = arr[..., ::-1]
    else:
        bgr = arr[..., [2, 1, 0, 3]]
    if not cv2.imwrite(str(path), np.ascontiguousarray(bgr)):
        raise RuntimeError(f"could not write {path}")


def build(root):
    import build as b
    root = Path(root)
    objects, scenes, textures = _manifest(root, "objects"), _manifest(root, "scenes"), _manifest(root, "textures")
    cases = grid_cases(root, objects) + periodic_cases(root, scenes, textures) + format_cases(root, objects, scenes)
    b._write_set(root, "derived", cases)
    print(json.dumps({"ok": True, "set": "derived", "cases": len(cases), "root": str(root)}))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import harness
    build(sys.argv[1] if len(sys.argv) > 1 else harness.validation_root())
