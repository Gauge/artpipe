"""Draw a part of a picture anew so that it joins what lies around it.

The part is painted over in one loud colour and the whole picture goes to the edit model, which is told what the colour
hides. With the plain picture under a mask instead, the first steps see only noise all around: they settle outlines that
do not meet the kept ones, and the later steps can only blur over the difference."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

GREY, LOUD = (128, 128, 128), (255, 0, 255)
STEPS = 8
MOST_PIXELS = 2 ** 21   # a larger picture is drawn smaller, and only the gap comes from there
RIM = 1 / 96            # width over which the two are blended along the cut, share of the shorter side
REACH = 1 / 24          # over which the drift in colour is read and led on, share of the shorter side
ZONE = 1 / 8            # how far the cut may leave the gap to run where drawing and picture agree, share of the shorter side
SHIFT = 1 / 40          # most that a drawn piece is moved to meet the kept one, share of the shorter side
DRIFT = 10.0            # levels beside the drift from which the model drew another thing


def _kept_near(values, kept, sigma, mode):
    """`values`, weighted by `kept`, spread smoothly over the whole picture."""
    height, width = kept.shape
    by = max(1, int(sigma // 5))                        # so smooth a thing needs no full size
    rows, columns = max(1, round(height / by)), max(1, round(width / by))
    if by > 1:
        import cv2
        small = [cv2.resize(a, (columns, rows), interpolation=cv2.INTER_AREA) for a in (values * kept[..., None], kept)]
        values, kept = small[0] / np.maximum(small[1], 1e-6)[..., None], small[1]
        sigma = sigma * rows / height
    out, trust = np.zeros(values.shape, np.float32), np.zeros(kept.shape, np.float32)
    for s in (sigma, sigma * 3, sigma * 9):
        share = ndimage.gaussian_filter(kept, s, mode=mode)
        mean = np.dstack([ndimage.gaussian_filter(values[..., c] * kept, s, mode=mode) for c in range(values.shape[2])])
        rest = (1 - trust) * np.clip(share * 4, 0, 1)
        out += mean / np.maximum(share, 1e-6)[..., None] * rest[..., None]
        trust += rest
    out /= np.maximum(trust, 1e-6)[..., None]
    if by == 1:
        return out
    at = np.meshgrid((np.arange(height) + .5) * rows / height - .5, (np.arange(width) + .5) * columns / width - .5, indexing="ij")
    return np.dstack([ndimage.map_coordinates(out[..., c], at, order=1, mode="grid-wrap" if mode == "wrap" else "nearest")
                      for c in range(out.shape[2])])


def _level(before, after, kept, side, mode):
    """`after` in the colours of `before`: one straight curve per channel, then what is left as a slow drift."""
    soft = [ndimage.gaussian_filter(a, (side / 128, side / 128, 0), mode=mode) for a in (before, after)]
    after = after.copy()
    for c in range(3):
        x, y = soft[1][..., c][kept][::7], soft[0][..., c][kept][::7]
        gain, lift = 1.0, float(np.median(y - x))
        for _ in range(8):
            trust = np.exp(-((gain * x + lift - y) / DRIFT) ** 2) + 1e-3
            mx, my = np.average(x, weights=trust), np.average(y, weights=trust)
            spread = np.average((x - mx) ** 2, weights=trust)
            gain = float(np.clip((np.average((x - mx) * (y - my), weights=trust) + 25) / (spread + 25), .7, 1.4))
            lift = float(my - gain * mx)
        after[..., c] = gain * after[..., c] + lift
        soft[1][..., c] = gain * soft[1][..., c] + lift
    off = soft[0] - soft[1]
    trust = kept * np.exp(-(np.abs(off).max(axis=2) / DRIFT) ** 2)
    return after + _kept_near(off, trust.astype(np.float32), max(1, side * REACH), mode)


def _meet(before, after, kept, side, mode):
    """`after`, moved smoothly by the few pixels by which its kept part lies beside that of `before`."""
    import cv2

    grey = [np.where(kept, a.mean(axis=2), after.mean(axis=2)).clip(0, 255).astype(np.uint8) for a in (before, after)]
    pad = side // 8
    grey = [np.pad(g, pad, mode="wrap" if mode == "wrap" else "edge") for g in grey]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(*grey, None)[pad:-pad, pad:-pad]
    y, x = np.mgrid[:before.shape[0], :before.shape[1]].astype(np.float32)

    def moved(by):
        return np.dstack([ndimage.map_coordinates(after[..., c], (y + by[..., 1], x + by[..., 0]), order=1,
                                                  mode="grid-wrap" if mode == "wrap" else "nearest") for c in range(3)])

    wrong = [ndimage.gaussian_filter(np.abs(before - a).mean(axis=2), side / 128, mode=mode) for a in (after, moved(flow))]
    far = np.hypot(flow[..., 0], flow[..., 1])
    trust = kept * (far < side * SHIFT) * np.exp(-(wrong[1] / DRIFT / 2) ** 2)
    out = moved(_kept_near(flow, trust.astype(np.float32), max(1, side / 48), mode))
    return out if np.abs(before - out)[kept].mean() < np.abs(before - after)[kept].mean() else after


def _cut(before, after, gap, side, wrap):
    """The gap, widened to where a cut through both pictures shows least."""
    zone = max(2, round(side * ZONE))
    pad = zone + 2
    how = "wrap" if wrap else "edge"
    wide = np.pad(gap, pad, mode=how)
    away = ndimage.distance_transform_edt(~wide)
    off = ndimage.gaussian_filter(np.abs(before - after).max(axis=2), 1)
    # Flooded from both sides, the two meet on the ridge: there the pictures agree.
    height = 255 - np.pad(np.clip(off * 3, 0, 255), pad, mode=how)
    marks = np.zeros(wide.shape, np.int16)
    marks[wide], marks[away > zone] = 1, 2
    if not (marks == 2).any():
        return gap
    return ndimage.watershed_ift(height.astype(np.uint8), marks)[pad:-pad, pad:-pad] == 1


def join(picture, drawn, gap, wrap=False):
    """`drawn` inside `gap`, `picture` elsewhere, and how badly the two agree along the cut.

    The model draws the kept part as well. What it gets wrong there in colour and place, it also gets wrong in the gap."""
    side, mode = min(gap.shape), "wrap" if wrap else "nearest"
    before, after = picture.astype(np.float32), drawn.astype(np.float32)
    kept = ~gap
    after = _level(before, after, kept, side, mode)
    after = _meet(before, after, kept, side, mode)
    area = _cut(before, after, gap, side, wrap)
    rim = max(1.0, side * RIM)
    wide, tight = (ndimage.gaussian_filter(area.astype(np.float32), s, mode=mode) for s in (rim / 2, .7))
    # Blended broadly where the two agree. Two different things would show through each other.
    apart = ndimage.maximum_filter(np.abs(before - after).max(axis=2), max(3, round(rim)), mode=mode)
    apart = ndimage.gaussian_filter(np.clip(apart / 30 - .3, 0, 1), rim / 3, mode=mode)
    # Inside the gap the picture is what has to go, so the blend lies outside it.
    share = np.maximum(wide * (1 - apart) + tight * apart, gap)[..., None]
    out = before * (1 - share) + after * share
    line = area ^ ndimage.binary_erosion(area, iterations=2, border_value=1)
    soft = [ndimage.gaussian_filter(a, (1.5, 1.5, 0), mode=mode) for a in (before, after)]
    contrast = max(4.0, float(before[kept].std(axis=0).mean()))
    miss = float(np.abs(soft[0] - soft[1])[line].mean() / contrast) if line.any() else 0.0
    return out.clip(0, 255).round().astype(np.uint8), miss


def detail(picture, gap):
    """How much there is to see inside the gap compared with around it. Near 0 the model left it blank."""
    light = picture.astype(np.float32).mean(axis=2)
    size = max(8, min(gap.shape) // 12)
    fine = np.sqrt(np.maximum(ndimage.uniform_filter(light ** 2, size) - ndimage.uniform_filter(light, size) ** 2, 0))
    inside = ndimage.binary_erosion(gap, iterations=size // 2) if min(gap.shape) >= 64 else gap
    around = ~ndimage.binary_dilation(gap, iterations=size // 2)
    if not inside.any() or not around.any():
        return 1.0
    return float(np.median(fine[inside]) / max(1.0, float(np.median(fine[around]))))


def left_over(drawn, gap, cover):
    """Share of the gap that still shows the flat cover colour."""
    light = drawn.astype(np.float32)
    flat = np.max([ndimage.maximum_filter(light[..., c], 7) - ndimage.minimum_filter(light[..., c], 7) for c in range(3)], axis=0) < 14
    near = np.abs(light - cover).max(axis=2) < 60
    # The model may brighten or dim it, but it stays one even colour.
    return float((flat & near)[gap].mean())


def step(size, prompt, seed, picture, model=None, wrap=False, *, engine="klein", steps=STEPS, sampler=None, scheduler=None, cfg=None):
    """The drawing step. With `wrap` the model takes opposite edges of the picture for neighbours."""
    width, height = size
    grow = min(max(1.0, (2 ** 20 / (width * height)) ** .5), (MOST_PIXELS / (width * height)) ** .5)
    extra = {k: v for k, v in (("sampler", sampler), ("scheduler", scheduler), ("cfg", cfg)) if v is not None}
    return {"kind": "texture", "engine": engine, "references": [str(picture)], "_in_place": True, "prompt": prompt, "seed": seed,
            "steps": steps, "width": round(width * grow / 16) * 16, "height": round(height * grow / 16) * 16,
            **({"model": model} if model else {}), **({"tileable": "raw"} if wrap else {}), **extra}


def fill(picture, gap, prompt, seed, dest, resolve, render, *, model=None, wrap=False, cover=LOUD,
         engine="klein", steps=STEPS, sampler=None, scheduler=None, cfg=None):
    """The picture with `gap` drawn anew, and {"miss", "detail", "left"}. The files of the try are left in `dest`."""
    import visual

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rim = max(2, round(min(gap.shape) * RIM))
    wide = np.pad(gap, rim, mode="wrap" if wrap else "edge")
    hidden = ndimage.binary_erosion(wide, iterations=rim, border_value=1)[rim:-rim, rim:-rim]
    shown = picture.copy()
    shown[hidden] = cover
    Image.fromarray(shown).save(dest / "gap.png")
    height, width = gap.shape
    path = visual.visual(step((width, height), prompt, seed, dest / "gap.png", model, wrap,
                              engine=engine, steps=steps, sampler=sampler, scheduler=scheduler, cfg=cfg), dest,
                         lambda name: Path(name) if Path(name).is_absolute() else resolve(name), render)
    with Image.open(path) as image:
        drawn = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
    out, miss = join(picture, drawn, gap, wrap)
    seen = {"miss": round(miss, 3), "detail": round(detail(out, gap), 3), "left": round(left_over(drawn, hidden, cover), 3)}
    Image.fromarray(out).save(dest / "filled.png")
    (dest / "filled.json").write_text(json.dumps(seen))
    return out, seen
