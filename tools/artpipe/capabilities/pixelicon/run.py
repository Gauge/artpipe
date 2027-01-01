"""Native RGBA flow sampling or the existing palette reducer."""
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageOps

from paths import runtime_path


DEFAULT_PROMPT_PREFIX = "pixel art icon of "


def wording(prompt, *, prompt_prefix=DEFAULT_PROMPT_PREFIX):
    """Prepend caller-configurable `prompt_prefix` unless empty or already present at the start."""
    text = prompt.strip()
    prefix = "" if prompt_prefix is None else str(prompt_prefix)
    if not prefix.strip():
        return text
    if text.lower().startswith(prefix.strip().lower()):
        return text
    return f"{prefix.strip()} {text}"


def condition(prompt):
    import torch
    from transformers import SiglipTextModel, SiglipTokenizer

    root = runtime_path("models/siglip-base-patch16-224")
    tokenizer = SiglipTokenizer.from_pretrained(root, local_files_only=True)
    encoder = SiglipTextModel.from_pretrained(root, local_files_only=True).eval()
    inputs = tokenizer([prompt, ""], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        features = encoder(**inputs)
    mask = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[:, :32].bool()
    mask[:, 0] = True
    return {"text_pool": features.pooler_output.numpy(),
            "text_tokens": features.last_hidden_state[:, :32].numpy(), "text_mask": mask.numpy()}


def integrate(x, velocity, iterations):
    dt = -1 / iterations
    for i in range(iterations):
        t = 1 - i / iterations
        v = velocity(x, t)
        if i + 1 < iterations:
            v = (v + velocity(x + dt * v, t + dt)) * 0.5
        x = x + dt * v
    return x


def rgba(channels):
    if not np.isfinite(channels).all():
        raise ValueError("Non-finite Nyx output")
    pixels = channels.transpose(1, 2, 0)
    result = np.rint((np.clip(pixels, -1, 1) + 1) * 127.5).astype(np.uint8)
    result[..., 3] = 255
    result[pixels[..., 3] < 0] = 0
    return result


def flat_backdrop(image):
    """Remove a flat, edge-connected backdrop, enclosed paper pockets and an inner sheet using shared checks.figure helpers."""
    from checks.figure import _border_flood, _border_ring, _inner_sheet, _remove_enclosed_backdrop

    if image.getextrema()[-1][0] < 255:
        return image
    pixels = np.asarray(image)[..., :3]
    border = _border_ring(pixels, width=None).astype(np.float32)
    colour = np.median(border, axis=0)
    spread = float(np.percentile(np.linalg.norm(border - colour, axis=1), 90))
    if spread > 8:
        return image
    near = np.linalg.norm(pixels.astype(np.float32) - colour, axis=2) <= max(1, spread)
    if near.all() and spread == 0:
        # Even a one-level difference can be the whole subject on a flat ground.
        near = (pixels == colour).all(axis=2)
    ground = _border_flood(near)
    if not ground.any() or ground.all():
        return image
    fg = _remove_enclosed_backdrop(pixels, ~ground, ground, spread=spread * 0.5)
    # A closed ring has nothing left inside its own colour: then there was no sheet, and it stays.
    if (inner := _inner_sheet(pixels, fg)) is not None and inner[0].any():
        fg = fg & inner[0]
    rgba = np.array(image)
    rgba[~fg] = 0
    return Image.fromarray(rgba)


def backdrop_remains(image):
    """Preview whether opaque paper or loose paper-coloured patches survive at icon size."""
    import cv2
    from checks.figure import _border_ring

    subject = flat_backdrop(image)
    if subject is image:
        return True
    scale = 32 / max(image.size)
    size = tuple(max(1, round(side * scale)) for side in image.size)
    icon = np.asarray(subject.resize(size, Image.Resampling.BOX))
    solid = (icon[..., 3] >= 128).astype(np.uint8)
    if solid.mean() > 0.75 or _border_ring(solid[..., None]).mean() > 0.5:
        return True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    if count <= 2:
        return False
    main = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    paper = np.median(_border_ring(np.asarray(image)[..., :3]), axis=0)
    loose = (labels != 0) & (labels != main)
    return bool((np.linalg.norm(icon[loose, :3] - paper, axis=1) <= 16).sum() >= 2)


def square(path, folder):
    """Prepare the alpha before padding and reducing the image to a 32x32 icon."""
    from depth_map import eight_bit

    with Image.open(path) as source:
        image = eight_bit(ImageOps.exif_transpose(source)).convert("RGBA")
    subject = flat_backdrop(image)
    if image.width == image.height and subject is image:
        return path
    side = max(image.size)
    canvas = Image.new("RGBA", (side, side))
    canvas.paste(subject, ((side - image.width) // 2, (side - image.height) // 2))
    target = Path(folder) / "square.png"
    canvas.save(target)
    return target


def run(step, dest, resolve, render):
    if step["engine"] == "pixelize":
        import pixelize

        with tempfile.TemporaryDirectory(dir=dest) as folder:
            source = square(resolve(step["input"]), folder)
            return pixelize.pixelize(dict(kind="pixelize", input=step["input"], seed=step["seed"],
                                          size=[32, 32]), dest, lambda _: source, render)
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()

    features = condition(wording(step["prompt"], prompt_prefix=step.get("prompt_prefix", DEFAULT_PROMPT_PREFIX)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    path = runtime_path("models/nyx-image-36m/nyx-image-36m.onnx")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def velocity(x, t):
        count = 2 if t <= .75 and step["cfg"] != 1 else 1
        data = {k: v[:count] for k, v in features.items()}
        data.update(x=np.repeat(x[None], count, axis=0), t=np.full(count, t, dtype=np.float32))
        v, = session.run(None, data)
        return v[0] if count == 1 else v[1] + step["cfg"] * (v[0] - v[1])

    from checks.figure import clear_enclosed_paper_pockets

    noise = np.random.default_rng(step["seed"]).standard_normal((4, 32, 32), dtype=np.float32)
    result = integrate(noise, velocity, step["iterations"])
    target = dest / "pixel.png"
    Image.fromarray(clear_enclosed_paper_pockets(rgba(result))).save(target)
    return target
