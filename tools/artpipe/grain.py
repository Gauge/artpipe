"""Seeded luminance grain from approved, registered patches of the source plate."""
import json
import math

WINDOW = 16
BANDS = (0.125, 0.25, 0.375, 0.71)  # cycles/pixel through the diagonal Nyquist limit


def validate(job, size=None):
    if "grain_patches" not in job:
        if "grain_correlation" in job:
            raise ValueError("grain_correlation requires grain_patches")
        return
    patches = job["grain_patches"]
    if not isinstance(patches, list) or not patches:
        raise ValueError("Supply at least one grain_patches rectangle")
    for box in patches:
        if (not isinstance(box, list) or len(box) != 4 or any(type(v) != int for v in box)
                or min(box[:2]) < 0 or min(box[2:]) < WINDOW):
            raise ValueError("grain_patches needs [x,y,width,height] rectangles at least 16x16")
        x, y, w, h = box
        if size and (x + w > size[0] or y + h > size[1]):
            raise ValueError(f"grain_patches rectangle {box} is outside the fitted source {size}")


def _bands():
    import numpy as np
    f = np.fft.fftfreq(WINDOW)
    radius = np.hypot(f[:, None], f)
    return [(radius >= lo) & (radius < hi) for lo, hi in zip(BANDS, BANDS[1:])]


def _windows(array):
    import numpy as np
    step = WINDOW // 2
    return np.lib.stride_tricks.sliding_window_view(array, (WINDOW, WINDOW))[::step, ::step]


def _spectrum(blocks):
    """Median band power in squared 8-bit levels, normalized by window energy."""
    import numpy as np
    # Remove a fitted plane before tapering to keep smooth gradients out of the estimate.
    axis = np.arange(WINDOW) - (WINDOW - 1) / 2
    taper = np.outer(np.hanning(WINDOW), np.hanning(WINDOW))
    norm = (taper * taper).sum() * WINDOW**2
    data = blocks.astype(np.float64)
    data -= data.mean(axis=(1, 2), keepdims=True)
    for coord in (axis[:, None], axis):
        slope = (data * coord).sum(axis=(1, 2), keepdims=True) / (WINDOW * (axis @ axis))
        data -= slope * coord
    power = np.abs(np.fft.fft2(data * taper))**2 / norm
    return np.median([power[:, band].sum(axis=1) for band in _bands()], axis=1)


def _sample(grid, valid=None):
    """Bound FFT work on large plates while sampling across the entire region."""
    import numpy as np
    rows, cols = grid.shape[:2]
    indices = np.arange(rows * cols) if valid is None else np.flatnonzero(valid)
    if len(indices) > 1024:
        indices = indices[np.linspace(0, len(indices) - 1, 1024, dtype=int)]
    return grid[indices // cols, indices % cols]


def _regions(mask, image):
    """Select windows wholly inside or outside the 50% contour, near a join."""
    import cv2
    import numpy as np
    inside = (np.asarray(mask) >= 128).astype(np.uint8)
    windows = _windows(inside)
    interior = windows.min(axis=(-2, -1)) == 1
    exterior = windows.max(axis=(-2, -1)) == 0
    if "A" in image.getbands():
        visible = _windows(np.asarray(image.getchannel("A"))).min(axis=(-2, -1)) > 0
        interior &= visible
        exterior &= visible
    # Each sampled window has a one-window halo. Dilation is on the half-window grid.
    kernel = np.ones((5, 5), np.uint8)
    def near(region):
        return cv2.dilate((~region).astype(np.uint8), kernel) != 0

    return interior, interior & near(interior), exterior & near(exterior)


def _measure(image, valid):
    import numpy as np
    if not valid.any():
        return None
    return _spectrum(_sample(_windows(np.asarray(image.convert("L"))), valid))


def _rms(power):
    return None if power is None else [round(math.sqrt(p), 5) for p in power]


def _join(before, result, inside, outside):
    """Compare final pixels with the same mask composite before adding grain."""
    exterior = _rms(_measure(before, outside))
    report = {"outside_rms": exterior, "outside_windows": int(outside.sum()),
              "inside_windows": int(inside.sum())}
    for name, image in (("before", before), ("after", result)):
        levels = _rms(_measure(image, inside))
        error = None
        if levels is not None and exterior is not None:
            error = [round(abs(a - b), 5) for a, b in zip(levels, exterior)]
        report[name] = {"inside_rms": levels, "absolute_difference": error}
    return report


class Matcher:
    """One grain profile per still or shot. Locked keys never enter the AR process."""

    def __init__(self, job, source):
        import numpy as np
        validate(job, source.size)
        powers = []
        for x, y, w, h in job["grain_patches"]:
            crop = source.crop((x, y, x + w, y + h))
            if "A" in crop.getbands() and crop.getchannel("A").getextrema()[0] != 255:
                raise ValueError("Use opaque grain_patches")
            powers.append(_spectrum(_sample(_windows(np.asarray(crop.convert("L"))))))
        self.target = np.median(powers, axis=0)
        self.rho = job.get("grain_correlation", 0)
        self.rng = np.random.default_rng(job["seed"])
        self.kernel = None
        self.previous = None
        self.report = dict(patches=job["grain_patches"], seed=job["seed"], correlation=self.rho,
                           band_edges_cycles_per_pixel=BANDS, patch_rms=[_rms(p) for p in powers],
                           target_rms=_rms(self.target), window_px=WINDOW, frames=[])

    def _filter(self, existing):
        import numpy as np
        # Only supply missing power. Don't synthesize sub-quantization noise on clean renders.
        missing = np.maximum(0, self.target - (0 if existing is None else existing))
        if self.target.sum() <= 0.5**2:
            missing.fill(0)
        gain = np.zeros((WINDOW, WINDOW))
        for band, power in zip(_bands(), missing):
            gain[band] = math.sqrt(power * gain.size / band.sum())
        self.kernel = np.fft.fftshift(np.fft.ifft2(gain).real).astype(np.float32)
        self.report.update(existing_rms=_rms(existing), added_band_rms=_rms(missing))

    def apply(self, composite, mask):
        import cv2
        import numpy as np
        from PIL import Image
        record = {}
        self.report["frames"].append(record)
        box = mask.getbbox()
        if not box:
            record["skipped"] = "empty mask"
            return composite
        interior, inside, outside = _regions(mask, composite)
        if self.kernel is None:
            # Hold gain through the shot to avoid pumping when detail crosses the mask.
            self._filter(_measure(composite, interior))
        result = composite
        record["added_rms"] = 0
        if self.kernel.any():
            crop = composite.crop(box)
            h, w = crop.height, crop.width
            noise = self.rng.standard_normal((h + WINDOW, w + WINDOW), dtype=np.float32)
            if self.previous is not None and self.rho:
                noise *= math.sqrt(1 - self.rho**2)
                noise += self.rho * self.previous
            if self.rho:
                self.previous = noise
            pad = WINDOW // 2
            field = cv2.filter2D(noise, -1, self.kernel)[pad:pad+h, pad:pad+w]
            weights = np.asarray(mask.crop(box), dtype=np.float32) / 255
            pixels = np.array(crop)
            if "A" in crop.getbands():
                weights[pixels[:, :, 3] == 0] = 0
            delta = np.rint(field * weights)
            rgb = pixels[:, :, :3]
            adjusted = np.clip(rgb + delta[:, :, None], 0, 255)
            if (weights > 0).any():
                record["added_rms"] = round(float(np.sqrt(np.mean((adjusted - rgb)[weights > 0]**2))), 5)
            rgb[:] = adjusted
            result = composite.copy()
            result.paste(Image.fromarray(pixels), box)
        record["join"] = _join(composite, result, inside, outside)
        return result

    def write(self, dest):
        (dest / "grain.json").write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n")
