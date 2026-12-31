from model_records import lock_rows


def validate(step):
    text = step["engine"] == "nyx"
    if ("input" in step) == text or ("prompt" in step) != text:
        raise ValueError("Use only input for pixelize or only prompt for nyx")


def needs(step):
    if step["engine"] == "nyx":
        return {"packages": ["PIL", "numpy", "onnxruntime", "torch", "transformers", "sentencepiece"]}
    return {"packages": ["PIL", "numpy", "cv2"]}


def weights(step, locks):
    if step["engine"] == "nyx":
        return lock_rows("tools/artpipe/capabilities/pixelicon/nyx.lock.json")
    return []


def licence(step):
    if step.get("engine") == "nyx":
        return {"nyx": {"engine": "nyx", "license": "Apache-2.0", "commercial_use": "unknown",
                        "commercial_outputs": "unknown",
                        "notes": "Training data provenance and output rights need separate review."}}
    return {}


def plan_notes(step):
    name = step.get("input")
    if step.get("engine", "pixelize") != "pixelize" or not name or name.startswith("@"):
        return []
    from paths import Store, code_root, runtime_home
    try:
        from PIL import Image, ImageOps
        from depth_map import eight_bit
        from capabilities.pixelicon.run import backdrop_remains
    except ImportError:
        return []
    resolved = Store(code_root, runtime_home).local(name)
    if not resolved.is_file():
        return []
    try:
        with Image.open(resolved) as image:
            preview = eight_bit(ImageOps.exif_transpose(image)).convert("RGBA")
            if preview.getchannel("A").getextrema()[0] < 255:
                return []
            preview.thumbnail((1024, 1024), Image.Resampling.NEAREST)
            if not backdrop_remains(preview):
                return []
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unreadable input image {name!r}: {exc}") from exc
    return [f"{step['id']}: pixelicon may keep the background or loose patches on this opaque picture. "
            "Use cutout first and pass its transparent image to pixelicon."]
