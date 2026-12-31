"""Optional source-space alpha corrections shared by stills, parts and clips."""

import json
import re


def enabled(job):
    return any(job.get(k) for k in ("correction", "corrections", "spill", "edge_radius"))


def validate(job):
    if "spill" in job and (not isinstance(job["spill"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", job["spill"])):
        raise ValueError("spill needs the background color #rrggbb")
    radius = job.get("edge_radius", 0)
    if type(radius) != int or radius < 0:
        raise ValueError("edge_radius must be a nonnegative integer")
    if not {"corrections", "correction_frames", "correction_parts"} & job.keys():
        return
    images = job.get("corrections")
    if not isinstance(images, list) or not images:
        raise ValueError("corrections needs a nonempty list of grayscale or RGBA images")
    indices = job.get("correction_frames", [0])
    if (not isinstance(indices, list) or len(indices) != len(images) or
            any(type(i) != int or i < 0 for i in indices)):
        raise ValueError("provide one zero-based correction_frames index per correction")
    names = job.get("parts", {})
    if len(names) > 1 and "correction_parts" not in job:
        raise ValueError("provide correction_parts for multiple parts")
    if "correction_parts" in job:
        parts = job["correction_parts"]
        if (not isinstance(parts, list) or len(parts) != len(images)
                or any(not isinstance(p, str) or p not in names for p in parts)):
            raise ValueError("provide one known part name per correction")
    if len(set(zip(job.get("correction_parts", [None] * len(images)), indices))) != len(images):
        raise ValueError("supply a single correction image per frame and part")


def outputs(job):
    if not enabled(job):
        return {}
    return {"matte-preview": {"type": "directory", "deliver": False},
            "matte.json": {"type": "json", "deliver": False}}


def _read(path, size):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        if image.size != size:
            raise ValueError("correction must match the source dimensions")
        opacity = np.asarray(image.convert("RGBA").getchannel("A"), dtype=np.float32) / 255
        target = np.asarray(image.convert("L"), dtype=np.float32) / 255
    if not opacity.any():
        raise ValueError("empty correction, paint white foreground or black background")
    # Transport premultiplied coverage and support together, including black strokes.
    return np.stack((target * opacity, opacity), axis=2)


def _gray(path, size):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        if image.size != size:
            raise ValueError("matte propagation needs equal-size frames")
        return np.asarray(image.convert("L"))


def _motion(current, other):
    import cv2
    import numpy as np

    # Backward sampling avoids pinholes. Keep source dimensions for the final remap.
    h, w = current.shape
    scale = min(1., 1024 / max(w, h))
    if scale < 1:
        small = (max(1, round(w * scale)), max(1, round(h * scale)))
        current, other = (cv2.resize(a, small, interpolation=cv2.INTER_AREA) for a in (current, other))
    flow = cv2.calcOpticalFlowFarneback(current, other, None, .5, 4, 19, 4, 5, 1.2, 0)
    if scale < 1:
        flow = cv2.resize(flow, (w, h)) * np.array([w / small[0], h / small[1]], np.float32)
    flow[:, :, 0] += np.arange(w, dtype=np.float32)
    flow[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
    return flow


def _warp(field, flow):
    import cv2

    return cv2.remap(field, flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _edge(rgb, alpha, radius):
    """Estimate opacity by projecting edge colors onto the local background–foreground line."""
    import cv2
    import numpy as np

    side = 2 * min(radius, max(alpha.shape)) + 1

    def mean(a):
        return cv2.boxFilter(a, -1, (side, side), borderType=cv2.BORDER_REPLICATE)

    amount = mean(alpha)[:, :, None]
    part = mean(rgb * alpha[:, :, None])
    fg = part / np.maximum(amount, 1e-6)
    bg = (mean(rgb) - part) / np.maximum(1 - amount, 1e-6)
    axis = fg - bg
    distance = np.sum(axis * axis, axis=2)
    projection = np.sum((rgb - bg) * axis, axis=2)
    estimate = np.clip(projection / np.maximum(distance, 1e-6), 0, 1)
    # Weight by local alpha variance (at most 1/4 for coverage in 0..1).
    # A tiny fluctuation inside a solid face must not cut a hole in the eye.
    contrast = np.clip(4 * (mean(alpha ** 2) - amount[:, :, 0] ** 2), 0, 1)
    confidence = contrast * distance / (distance + 1 / 255)
    return alpha + confidence * (estimate - alpha)


def _chatter(a, b):
    import numpy as np

    visible = (a > 0) | (b > 0)
    return float(np.abs(a - b)[visible].mean()) if visible.any() else 0.


class Matte:
    """One track. Spool future corrections, keeping memory independent of clip duration."""

    def __init__(self, job, paths, size, resolve, scratch, name=None):
        import numpy as np

        self.job, self.size = job, size
        self.keys = {}
        if "correction" in job:
            self.keys[0] = resolve(job["correction"])
        for n, p in enumerate(job.get("corrections", [])):
            if "correction_parts" not in job or job["correction_parts"][n] == name:
                self.keys[job.get("correction_frames", [0])[n]] = resolve(p)
        if self.keys and max(self.keys) >= len(paths):
            raise ValueError("correction frame outside selected interval")
        self.future = {}
        self.prev = self.past = self.last = None
        self.rows = []
        # Stop the backward sweep at each key. Independently supplied strokes
        # replace previous strokes at the key, never a union of stale masks.
        for i in range(max(self.keys, default=-1), -1, -1):
            current = _gray(paths[i], size)
            if i in self.keys:
                key = i
                field = _read(self.keys[i], size)
            else:
                field = _warp(field, _motion(current, following))
                path = scratch / f"future-{name}-{i}.npy"
                np.save(path, field)
                self.future[i] = (key, path)
            following = current

    def apply(self, i, source, mask, *, additive=False):
        import numpy as np
        from PIL import Image, ImageColor

        if source.size != self.size or mask.size != self.size:
            raise ValueError("expected source-sized matte and equal-size frames")
        current = np.asarray(source.convert("L"))
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255
        raw = np.asarray(mask, dtype=np.float32) / 255
        flow = _motion(current, self.prev) if i else None
        alpha = _edge(rgb, raw, self.job["edge_radius"]) if self.job.get("edge_radius") else raw
        if i in self.keys:
            self.past = _read(self.keys[i], self.size)
            self.last = i
        elif self.past is not None:
            self.past = _warp(self.past, flow)
        paint = self.past
        if i in self.future:
            key, path = self.future[i]
            future = np.load(path, allow_pickle=False)
            if paint is None:
                paint = future
            else:
                t = (i - self.last) / (key - self.last)
                paint = paint * (1 - t) + future * t
        if paint is not None:
            alpha = paint[:, :, 0] + (1 - paint[:, :, 1]) * alpha
        alpha = np.rint(np.clip(alpha, 0, 1) * 255) / 255
        if "spill" in self.job or additive:
            bg = np.array(ImageColor.getrgb(self.job.get("spill", "#000000")), np.float32) / 255
            if additive and "A" in source.getbands():
                rgb = rgb * (np.asarray(source.getchannel("A"), dtype=np.float32)[:, :, None] / 255)
            a = alpha[:, :, None]
            rgb = np.clip((rgb - (1 - a) * bg) / np.maximum(a, 1 / 255), 0, 1)
            rgb[a[:, :, 0] == 0] = 0
        row = {"frame": i, "correction": i in self.keys,
               "fractional_pixels": int(((alpha > 0) & (alpha < 1)).sum())}
        if i:
            row.update(before=_chatter(raw, _warp(self.raw, flow)),
                       after=_chatter(alpha, _warp(self.alpha, flow)))
        self.rows.append(row)
        self.raw, self.alpha, self.prev = raw, alpha, current
        return Image.fromarray(np.rint(np.dstack((rgb, alpha)) * 255).astype(np.uint8))


def preview(dest, image, index, name=""):
    from PIL import Image

    directory = dest / "matte-preview"
    directory.mkdir(exist_ok=True)
    proof = Image.new("RGB", (2 * image.width, image.height))
    proof.paste("white", (image.width, 0, proof.width, image.height))
    for x in (0, image.width):
        proof.paste(image, (x, 0), image.getchannel("A"))
    proof.save(directory / f"{name}{index:04d}.png")


def report(dest, tracks):
    info = {"metric": "mean absolute alpha difference over visible union after optical flow, 0..1",
            "tracks": {name: track.rows for name, track in tracks.items()}}
    (dest / "matte.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
