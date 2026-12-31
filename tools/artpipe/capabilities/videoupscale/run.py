"""Upscale each frame and stabilise learned detail in motion-aligned areas."""
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import capacity
import depth_map
import model_profiles
from soft_matte import _motion, _warp
import upscale
import video
import video_clip
from visual import Graph


def enhance(sources, scratch, size, render):
    graph = Graph()
    rgb = [upscale.bleed(np.asarray(source)) for source in sources]
    inputs = graph.load_all([Image.fromarray(frame) for frame in rgb], scratch, "model")
    image = inputs[0]
    for more in inputs[1:]:
        image = graph("ImageBatch", image1=image, image2=more)
    model = model_profiles.loader({"kind": "upscale", "method": "esrgan"}, graph)("upscaler")
    scaled = graph("ImageUpscaleWithModel", upscale_model=model, image=image)
    if size != tuple(4 * n for n in sources[0].size):
        scaled = graph("ImageScale", image=scaled, width=size[0], height=size[1],
                       upscale_method="lanczos", crop="disabled")
    if len(sources) == 1:
        paths = [render(graph.save(scaled))]
    else:
        graph("SaveAnimatedPNG", images=scaled, filename_prefix="artpipe/videoupscale", fps=10, compress_level=1)
        decoded = scratch / "scaled"
        video._frames(render(graph.data), decoded, {"width": size[0], "height": size[1], "frames": len(sources), "fps": 10})
        paths = [decoded / f"{index:04d}.png" for index in range(len(sources))]
    for source, path, frame in zip(sources, paths, rgb, strict=True):
        with Image.open(path) as scaled_image:
            if scaled_image.size not in (tuple(size), tuple(4 * n for n in source.size)):
                raise ValueError(f"Unexpected video upscale dimensions {scaled_image.size}")
            if not scaled_image.convert("RGB").getbbox() and frame.max() > 16:  # a fade may round to black
                raise ValueError("Video upscale returned a black frame for a non-black source")
            yield upscale.finish_model(scaled_image, source.getchannel("A"), size, source), frame


def stabilise(current, source, previous, amount):
    """Blend only high-resolution residual, gated by round-trip and colour agreement."""
    image = np.array(current, dtype=np.float32)
    size = current.size
    baseline = np.asarray(Image.fromarray(source).resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    detail = image[..., :3] - baseline
    if previous is not None and amount:
        prev_source, prev_detail, prev_alpha = previous
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        prev_gray = cv2.cvtColor(prev_source, cv2.COLOR_RGB2GRAY)
        backward = _motion(gray, prev_gray)
        forward = _motion(prev_gray, gray)
        grid = np.stack(np.meshgrid(np.arange(gray.shape[1]), np.arange(gray.shape[0])), axis=-1)
        error = np.linalg.norm(_warp(forward, backward) - grid, axis=-1)
        delta = np.abs(source.astype(np.float32) - _warp(prev_source, backward)).max(axis=-1)
        confidence = np.clip(1 - error / 1.5, 0, 1) * np.clip(1 - delta / 24, 0, 1)
        h, w = gray.shape
        confidence *= ((backward[..., 0] >= 0) & (backward[..., 0] <= w - 1)
                       & (backward[..., 1] >= 0) & (backward[..., 1] <= h - 1))
        factors = np.array([size[0] / w, size[1] / h], np.float32)
        motion = cv2.resize(backward - grid.astype(np.float32), size) * factors
        motion[..., 0] += np.arange(size[0], dtype=np.float32)
        motion[..., 1] += np.arange(size[1], dtype=np.float32)[:, None]
        weight = amount * cv2.resize(confidence, size)
        weight *= np.minimum(_warp(prev_alpha, motion), image[..., 3]) / 255
        detail += np.clip(_warp(prev_detail, motion) - detail, -18, 18) * weight[..., None]
    image[..., :3] = baseline + detail
    output = Image.fromarray(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    return output, (source, detail, image[..., 3].copy())


def run(step, dest, resolve, render):
    cv2.setNumThreads(capacity.threads(4))
    clip = resolve(step["input"])
    with TemporaryDirectory(dir=dest) as folder:
        scratch = Path(folder)
        paths, fps, loop = video_clip.read(clip, scratch, step.get("fps"), 240)
        with Image.open(paths[0]) as first:
            native = first.size
        size = tuple(n * step["scale"] for n in native)
        if min(native) < 8 or max(native) > 2048 or max(size) > 4096 or size[0] * size[1] > 4096 * 2160:
            raise ValueError("Use source sides 8–2048 px and an output at most 4096 px per side and 8.85 MP")
        frames = dest / "frames"
        frames.mkdir()
        previous = None
        batch_size = step.get("frame_batch", 1)
        for offset in range(0, len(paths), batch_size):
            sources = []
            for path in paths[offset:offset + batch_size]:
                with Image.open(path) as image:
                    if image.size != native:
                        raise ValueError("Video upscale needs equal-size frames")
                    sources.append(depth_map.eight_bit(image).convert("RGBA"))
            with TemporaryDirectory(dir=scratch) as batch_folder:
                batch = enhance(sources, Path(batch_folder), size, render)
                for i, (current, rgb) in enumerate(batch, start=offset):
                    output, previous = stabilise(current, rgb, previous, step["stability"])
                    output.save(frames / f"{i:04d}.png", compress_level=2)
    return video_clip.write(dest, len(paths), fps, size, loop, clip)
