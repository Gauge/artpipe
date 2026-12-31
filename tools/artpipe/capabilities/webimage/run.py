"""Encode lossless WebP and/or optional AVIF via Pillow."""

import json
from pathlib import Path

import webformats


def run(step, dest, resolve, render):
    del render
    src = Path(resolve(step["input"]))
    dest_dir = Path(dest)
    if src.is_dir() != ("animation" in step):
        raise ValueError("Use animation with a PNG directory and still options with an image")
    if "animation" in step or "derivatives" in step:
        from .variants import animation, derivatives
        encode = animation if "animation" in step else derivatives
        return webformats.write_json(dest_dir / "webimage.json", encode(step, src, dest_dir))
    formats = step.get("formats", ["webp"])
    results = {}
    for fmt in formats:
        out = dest_dir / f"image.{fmt}"
        lossless = step.get("lossless", True) if fmt == "webp" else step.get("avif_lossless", False)
        results[fmt] = webformats.encode_web_image(
            src,
            out,
            fmt=fmt,
            lossless=lossless,
            quality=step.get("quality", 80),
            method=step.get("method", 4),
            speed=step.get("speed", 6),
        )
    report = {"files": {fmt: f"image.{fmt}" for fmt in formats}, "encoded": results}
    return webformats.write_json(dest_dir / "webimage.json", report)


def measure(step, path):
    from PIL import Image

    report = json.loads(Path(path).read_text(encoding="utf-8"))
    for fmt, rel in report.get("files", {}).items():
        img_path = Path(path).parent / rel
        with Image.open(img_path) as im:
            im.load()
            expected = img_path.suffix[1:].upper()
            if "derivatives" in step and list(im.size) != report["encoded"][fmt]["size"]:
                return {"decoded_ok": False}
            if im.format != expected:
                return {"decoded_ok": False}
            if report.get("encoded", {}).get(fmt, {}).get("alpha") and "A" not in im.getbands():
                return {"decoded_ok": False}
    return {"decoded_ok": bool(report.get("files"))}
