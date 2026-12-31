"""Extend a transparent layer, or loop any layer, on top of `repaint`'s opaque extend and mask modes.

`run_repaint` hands a `pad` step here when it sets `alpha: "extend"` or `loop`. Every generated pixel still
comes from ordinary `repaint` sub-steps, which this module sets up and cleans up:

- Alpha: the layer is flattened on a backdrop colour far from its own colours (`pick_backdrop`), repainted,
  and the new area is keyed against that backdrop (`key_alpha`), so the silhouette continues too. A side the
  layer does not reach gets transparent padding and no generation.
- Loop: the two pads of the looped axis form one hole with source pixels on both sides (`ring`). The hole is
  painted once, so the wrap falls inside continuous content. Zero pads repaint `overlap` pixels at each end.
  `xy` loops x, then y, then repaints where the y band meets its own x wrap.

Source pixels, hidden colour and alpha included, are copied back byte for byte outside `overlap`.
`paste.json` records the sub-steps, the backdrop and the measures of `facts`.
"""

from __future__ import annotations

import json
from pathlib import Path

ALPHA_MODES = ("opaque", "extend")
LOOPS = ("x", "y", "xy")
BACKDROPS = {"light grey": (232, 232, 232), "mid grey": (128, 128, 128), "dark grey": (40, 40, 40),
             "green": (0, 190, 80), "magenta": (220, 40, 200), "blue": (40, 80, 230)}
NEUTRAL_BONUS = 1.3       # models hold a neutral backdrop flatter, so a coloured one must be clearly farther
TOUCH = 8                 # alpha above this on the frame edge means the layer runs off that side
KEY_LO, KEY_HI = 6.0, 22.0  # CIELAB distance to the backdrop: at or below is empty, at or above is solid
EDGE = 2                  # px of a keyed edge that may be partly backdrop
INNER_DROP = ("alpha", "loop", "pad", "mask", "box", "element", "check_paste", "paste_limits", "overlap", "cutout_engine")


def wanted(step) -> bool:
    return bool(step.get("loop")) or step.get("alpha") == "extend"


def validate(step) -> None:
    """Plan-time checks (standard library only)."""
    alpha, loop = step.get("alpha"), step.get("loop")
    if alpha is not None and alpha not in ALPHA_MODES:
        raise ValueError(f"alpha must be one of {ALPHA_MODES}")
    if loop is not None and loop not in LOOPS:
        raise ValueError(f"loop must be one of {LOOPS}")
    if step.get("cutout_engine") is not None:
        import cutout

        cutout.resolve_engine({"engine": step["cutout_engine"]})
        if not wanted(step):
            raise ValueError("cutout_engine applies to alpha extension or loop")
    if not wanted(step):
        return
    pad = step.get("pad")
    if not (isinstance(pad, (list, tuple)) and len(pad) == 4 and all(type(v) is int and v >= 0 for v in pad)):
        raise ValueError("alpha and loop need pad: [left, top, right, bottom] nonnegative integers")
    overlap = int(step.get("overlap") or 0)
    for axis, gap in (("x", pad[0] + pad[2]), ("y", pad[1] + pad[3])):
        if axis in (loop or "") and not gap and not overlap:
            raise ValueError(f"loop {loop} needs {axis} padding, or overlap pixels to repaint at each end")
    if not loop and not any(pad):
        raise ValueError("pad needs at least one positive side unless loop is set")
    if step.get("control"):
        raise ValueError("control guides a fixed canvas; it does not apply to alpha or loop extension")


# -- backdrop and key ------------------------------------------------------------------------------
def _lab(rgb):
    from checks import colour

    return colour.srgb_to_lab(rgb, scale="byte")


def pick_backdrop(rgba):
    """(name, rgb) of the backdrop farthest from the layer's colours (5th percentile CIELAB distance)."""
    import numpy as np

    px = rgba[rgba[..., 3] >= 128][:, :3]
    if not len(px):
        return "mid grey", BACKDROPS["mid grey"]
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    lab = _lab(px[None])[0]
    best = None
    for name, rgb in BACKDROPS.items():
        d = float(np.percentile(np.linalg.norm(lab - _lab(np.array([[rgb]], np.uint8))[0, 0], axis=1), 5))
        d *= NEUTRAL_BONUS if "grey" in name else 1.0
        if best is None or d > best[0]:
            best = (d, name, rgb)
    return best[1], best[2]


def flatten(rgba, rgb):
    import numpy as np

    a = rgba[..., 3:4].astype(np.float64) / 255.0
    return np.rint(rgba[..., :3] * a + np.array(rgb) * (1 - a)).astype(np.uint8)


def unstain(rgba, backdrop, new, source):
    """New paint with no more of the backdrop's hue than the layer itself has: a model carries a coloured backdrop
    into what it paints (pink leaves on magenta). Only the CIELAB component along that hue is lowered."""
    import numpy as np
    from checks import colour

    k = _lab(np.array([[backdrop]], np.uint8))[0, 0].astype(np.float64)
    chroma = np.hypot(k[1], k[2])
    seen = source[source[..., 3] > 127][:, :3]
    if chroma < 20 or not len(seen):
        return rgba
    hue = k[1:] / chroma
    most = max(0.0, float(np.percentile(_lab(seen[None])[0][:, 1:] @ hue, 99)))
    lab = _lab(rgba[..., :3]).astype(np.float64)
    over = np.where(new & (rgba[..., 3] > 0), np.maximum(lab[..., 1:] @ hue - most, 0), 0)
    if not over.any():
        return rgba
    lab[..., 1:] -= over[..., None] * hue
    out = rgba.copy()
    out[..., :3] = np.where(over[..., None] > 0, colour.lab_to_srgb(lab), rgba[..., :3])
    return out


MATTE_AGREES = 0.97       # overlap with the source's own silhouette at which the matting model is believed


def model_matte(path, engine=None):
    """Return `(coverage_0_1, warning_or_None)` from `cutout` using caller's engine (default `cutout.DEFAULT_ENGINE`)."""
    import numpy as np
    import cutout
    from PIL import Image

    eng = cutout.resolve_engine({"engine": engine})
    out = Path(path).with_name("matte.png")
    try:
        if eng not in cutout.CPU_ENGINES:
            cutout.find_weights(eng)
        cutout.extract_batch([{"input": str(path), "out_mask": str(out), "despill": False}], engine=eng)
    except FileNotFoundError as exc:
        return None, f"Cutout engine {eng} unavailable ({exc}); fell back to flat-colour chroma key."
    with Image.open(out) as im:
        return np.asarray(im.convert("L")) / 255.0, None


def matte_agreement(matte, new, solid):
    """Overlap (IoU) of the matte with the known silhouette outside `new`."""
    a, b = (matte > 0.5) & ~new, (solid > 0.5) & ~new
    return float((a & b).sum() / max(int((a | b).sum()), 1))


def key_alpha(rgb, backdrop, new, solid, matte=None):
    """RGBA of a repainted flat-backdrop picture. `new`: bool area to key; `solid`: alpha of the source (0..1)
    outside it. `matte`: a trusted subject coverage that also removes floors and shadows, which a flat key keeps.
    Returns (rgba, facts). New pieces that touch neither the source nor each other are dropped."""
    import numpy as np
    import cutout
    from scipy import ndimage

    from checks import scale

    lab = _lab(rgb).astype(np.float64)
    target = _lab(np.array([[backdrop]], np.uint8))[0, 0]
    dist = np.linalg.norm(lab - target, axis=-1)
    # The model may shift the backdrop slightly: measure it locally where it is clearly backdrop.
    clear = new & (dist < KEY_HI)
    blur_sigma = scale.sigma(24.0, rgb.shape, floor=3.0)
    if clear.sum() > scale.area(200, rgb.shape, floor=16):
        w = ndimage.gaussian_filter(clear.astype(np.float64), blur_sigma) + 1e-6
        local = np.stack([ndimage.gaussian_filter(np.where(clear, lab[..., c], 0), blur_sigma) / w for c in range(3)], -1)
        mix = np.clip(w / 0.05, 0, 1)[..., None]
        dist = np.linalg.norm(lab - (local * mix + target * (1 - mix)), axis=-1)
    a = np.clip((dist - KEY_LO) / (KEY_HI - KEY_LO), 0, 1)
    # An edge pixel is part layer, part backdrop: its share is how far it lies from the backdrop toward the
    # nearest colour well inside the layer. Without this a half-covered pixel keys as solid and keeps a fringe.
    edge_px = scale.px(EDGE, rgb.shape, floor=1)
    solid_core = ndimage.binary_erosion(a >= 1, iterations=edge_px, border_value=1)
    band = (a > 0) & ~solid_core & ndimage.binary_dilation(a <= 0, iterations=edge_px + 1)
    if solid_core.any() and band.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~solid_core, return_indices=True)
        c, k = rgb.astype(np.float64)[band], np.array(backdrop, np.float64)
        f = rgb.astype(np.float64)[iy[band], ix[band]]
        a[band] = np.clip(((c - k) * (f - k)).sum(-1) / np.maximum(((f - k) ** 2).sum(-1), 1.0), 0, 1)
    if matte is not None:
        a = np.minimum(a, ndimage.grey_dilation(matte, size=(3, 3)))
    alpha = np.where(new, a, solid)
    labels, n = ndimage.label(alpha > 0.1, structure=np.ones((3, 3), bool))
    dropped = 0
    if n:
        keep = np.unique(labels[~new & (alpha > 0.1)])
        stray = new & (labels > 0) & ~np.isin(labels, keep)
        dropped = int(stray.sum())
        alpha = np.where(stray, 0.0, alpha)
    out = cutout.unmix_foreground(rgb, alpha, bg_rgb=backdrop)
    rgba = np.dstack([out, np.rint(alpha * 255).astype(np.uint8)])
    return rgba, {"stray_pixels_dropped": dropped}


# -- geometry --------------------------------------------------------------------------------------
def touches(alpha):
    """[left, top, right, bottom]: does the layer reach that frame edge?"""
    return [bool((e > TOUCH).any()) for e in (alpha[:, 0], alpha[0], alpha[:, -1], alpha[-1])]


def ring(rgba, axis, gap):
    """Roll the canvas so `gap` new pixels sit in the middle, between the layer's end and its start.

    Returns (canvas, start): the gap spans [start, start + gap) on `axis` (1 = x, 0 = y). The gap holds a
    cross-fade of the two mirrored ends, a neutral starting point for the repaint."""
    import numpy as np

    a = np.moveaxis(rgba, axis, 0)
    n = a.shape[0]
    half = n // 2
    end, start = a[half:], a[:half]                   # content before the gap, content after it
    out = np.zeros((n + gap,) + a.shape[1:], a.dtype)
    out[: n - half] = end
    out[n - half + gap:] = start
    if gap:
        i = np.arange(gap)
        left = a[n - 1 - np.minimum(i, n - 1)].astype(np.float64)
        right = a[np.minimum(gap - 1 - i, n - 1)].astype(np.float64)
        t = ((i + 0.5) / gap).reshape((-1,) + (1,) * (a.ndim - 1))
        out[n - half: n - half + gap] = np.rint(left * (1 - t) + right * t).astype(a.dtype)
    return np.moveaxis(out, 0, axis), n - half


def unring(canvas, axis, start, gap, lead):
    """Undo `ring`: the layer's first pixel lands at `lead` on `axis`."""
    import numpy as np

    return np.roll(canvas, lead - (start + gap), axis=axis)


# -- measures --------------------------------------------------------------------------------------
def _premultiplied(rgba):
    import numpy as np

    a = rgba[..., 3:4].astype(np.float64) / 255.0
    return np.concatenate([rgba[..., :3] * a, rgba[..., 3:4].astype(np.float64)], -1)


def step_ratio(rgba, axis, at, *, near=48, depth=3, segment=16):
    """How far the step across the line `at` (between at-1 and at, wrapping) stands out from its surroundings.

    Two views of each line, for colour and for alpha:
    - raw: the mean absolute difference of the two touching pixel rows (a cut edge);
    - tone: the median over `segment`-px pieces of the signed difference between `depth`-px averages on each
      side (a lasting offset; texture and separate details cancel).
    The result is the largest over its allowance: 1.35 x the mean or 1.15 x the 95th percentile of the same
    view on the lines within `near`, or 2 levels."""
    import numpy as np

    p = np.moveaxis(_premultiplied(rgba), axis, 0)
    n, m = p.shape[:2]
    raw = np.abs(p - np.roll(p, 1, axis=0))
    raw = np.stack([raw[..., :3].max(-1).mean(-1), raw[..., 3].mean(-1)], 1)
    cuts = np.arange(0, m, segment)
    q = np.add.reduceat(p, cuts, axis=1) / np.diff(np.append(cuts, m)).reshape(1, -1, 1)
    before = sum(np.roll(q, k, axis=0) for k in range(1, depth + 1)) / depth
    after = sum(np.roll(q, -k, axis=0) for k in range(depth)) / depth
    diff = np.where((np.maximum(after[..., 3:], before[..., 3:]) > 2), after - before, np.nan)
    at %= n
    offs = [(at + o) % n for o in range(-near, near + 1) if abs(o) > depth]

    def tone(i):
        d = diff[i][~np.isnan(diff[i][:, 0])]
        d = np.abs(np.median(d, axis=0)) if len(d) else np.zeros(4)
        return d[:3].max(), d[3]

    worst = 0.0
    for here, ref in ((raw[at], raw[offs]), (np.array(tone(at)), np.array([tone(i) for i in offs]))):
        allow = np.maximum(np.maximum(1.35 * ref.mean(0), 1.15 * np.percentile(ref, 95, axis=0)), 2.0)
        worst = max(worst, float((here / allow).max()))
    return round(worst, 4)


def facts(out, source, offset, overlap, *, loop=None, backdrop=None, active=(), pad=(0, 0, 0, 0)):
    """Measures of a finished extension. `offset`: where the source's top-left landed, (x, y)."""
    import numpy as np

    h, w = source.shape[:2]
    H, W = out.shape[:2]
    x, y = offset
    keep = np.ones((h, w), bool)
    ends = {"x": (keep[:, :overlap], keep[:, w - overlap:]), "y": (keep[:overlap], keep[h - overlap:])}
    if overlap:
        left, top, right, bottom = pad
        for axis, sides in (("x", (left, right)), ("y", (top, bottom))):
            for view, padded in zip(ends[axis], sides):
                if padded or axis in (loop or ""):
                    view[...] = False
    core = out[y:y + h, x:x + w]
    diff = np.abs(core.astype(np.int16) - source.astype(np.int16)).max(-1)[keep]
    new = np.ones((H, W), bool)
    new[y:y + h, x:x + w] = ~keep
    doc = {"outside_changed": int((diff > 0).sum()), "outside_max": int(diff.max()) if diff.size else 0,
           "joins": {}, "wrap": {}}
    lines = {"left": (1, x + overlap), "right": (1, x + w - overlap), "top": (0, y + overlap),
             "bottom": (0, y + h - overlap)}
    for side in active:
        axis, at = lines[side]
        doc["joins"][side] = step_ratio(out, axis, at)
    for axis in loop or "":
        doc["wrap"][axis] = step_ratio(out, 1 if axis == "x" else 0, 0)
    if backdrop is not None:
        seen = new & (out[..., 3] > 127)
        near = np.linalg.norm(_lab(out[..., :3]) - _lab(np.array([[backdrop]], np.uint8))[0, 0], axis=-1) < KEY_HI
        doc["backdrop_share"] = round(float((seen & near).sum() / max(int(seen.sum()), 1)), 4)
    doc["new_alpha_share"] = round(float((out[..., 3][new] > 127).mean()), 4) if new.any() else 0.0
    return doc


# -- driver ----------------------------------------------------------------------------------------
class _Painter:
    """Runs opaque repaint sub-steps on RGBA arrays and keys the result when the layer has alpha."""

    def __init__(self, step, dest, resolve, render, inner, rgba, matte=model_matte):
        self.step, self.dest, self.resolve, self.render, self.inner = step, dest, resolve, render, inner
        self.keyed = bool((rgba[..., 3] < 255).any())
        self.name, self.backdrop = pick_backdrop(rgba) if self.keyed else (None, None)
        self.source = rgba
        self.steps, self.dropped, self.matte, self.warnings = [], 0, matte, []

    def prompt(self):
        base = self.step["prompt"]
        return f"{base}, isolated on a plain flat {self.name} background" if self.keyed else base

    def _paint(self, rgba, **selection):
        import numpy as np
        from PIL import Image

        sub = self.dest / f"extend_{len(self.steps) + 1}"
        sub.mkdir(parents=True, exist_ok=True)
        inp = sub / "layer.png"
        Image.fromarray(flatten(rgba, self.backdrop) if self.keyed else rgba[..., :3]).save(inp)
        job = {k: v for k, v in self.step.items() if k not in INNER_DROP and v is not None}
        if "pad" not in selection:
            job.pop("prefill", None)
        job.update(input=str(inp.resolve()), prompt=self.prompt(), **selection)
        if self.step.get("feather") is None and not self.step.get("ramp"):
            # A feather blends the paint with what was there before: real pixels inside `overlap`, but only the
            # mirrored prefill past the frame, which shows as a ghost beside a cut silhouette.
            job["feather"] = min(24, int(self.step.get("overlap") or 0))

        def resolve(ref):
            path = Path(ref)
            return path if path.is_absolute() else self.resolve(ref)

        out = self.inner(job, sub, resolve, self.render)
        self.steps.append({"folder": sub.name, "pad": selection.get("pad"), "prompt": job["prompt"],
                           "feather": job.get("feather")})
        with Image.open(out) as im:
            return np.asarray(im.convert("RGB"))

    def pad(self, rgba, pad, overlap):
        """Outpaint `pad`; returns the wider RGBA."""
        import numpy as np

        left, top, right, bottom = pad
        h, w = rgba.shape[:2]
        rgb = self._paint(rgba, pad=list(pad), **({"overlap": overlap} if overlap else {}))
        new = np.ones(rgb.shape[:2], bool)
        new[top + (overlap if top else 0): top + h - (overlap if bottom else 0),
            left + (overlap if left else 0): left + w - (overlap if right else 0)] = False
        base = np.zeros(rgb.shape[:2] + (4,), np.uint8)
        base[top:top + h, left:left + w] = rgba
        return self._finish(rgb, base, new)

    def hole(self, canvas, hole):
        """Repaint the bool `hole` of an RGBA canvas."""
        import numpy as np
        from PIL import Image

        path = self.dest / f"hole_{len(self.steps) + 1}.png"
        Image.fromarray(hole.astype(np.uint8) * 255).save(path)
        return self._finish(self._paint(canvas, mask=str(path.resolve())), canvas, hole)

    def _finish(self, rgb, base, new):
        import numpy as np

        if self.keyed:
            import layerset

            solid, matte, agree, warn = base[..., 3] / 255.0, None, None, None
            if self.matte:
                res = (self.matte(self.dest / self.steps[-1]["folder"] / "retouched.png", self.step.get("cutout_engine"))
                       if self.matte is model_matte else self.matte(self.dest / self.steps[-1]["folder"] / "retouched.png"))
                matte, warn = res if isinstance(res, tuple) else (res, None)
            if warn:
                self.warnings.append(warn)
            if matte is not None:
                agree = matte_agreement(matte, new, solid)
                matte = matte if agree >= MATTE_AGREES else None
            self.steps[-1].update(matte_agreement=None if agree is None else round(agree, 4), matte_used=matte is not None,
                                  **({"matte_warning": warn} if warn else {}))
            rgba, info = key_alpha(rgb, self.backdrop, new, solid, matte)
            self.dropped += info["stray_pixels_dropped"]
            rgba = unstain(rgba, self.backdrop, new, self.source)
            rgba = layerset.bleed_colour(rgba, 2)
        else:
            rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
        return np.where(new[..., None], rgba, base)


def _loop(painter, rgba, axis, lead, tail, overlap):
    """Loop one axis; returns (rgba, generated)."""
    import numpy as np

    gap = lead + tail
    canvas, start = ring(rgba, axis, gap)
    hole = np.zeros(canvas.shape[:2], bool)
    np.moveaxis(hole, axis, 0)[max(0, start - overlap): start + gap + overlap] = True
    edge = touches(rgba[..., 3])
    ends = (edge[0], edge[2]) if axis == 1 else (edge[1], edge[3])
    made = any(ends)
    if made:
        canvas = painter.hole(canvas, hole)
    else:                                                     # nothing reaches the wrap: the gap stays empty
        canvas = canvas.copy()
        np.moveaxis(canvas, axis, 0)[start: start + gap] = 0
    return unring(canvas, axis, start, gap, lead), made


def run(step, dest, resolve, render, inner, matte=model_matte):
    """Write `retouched.png`, `mask.png` (white = new or repainted) and `paste.json`; returns the image path."""
    import numpy as np
    from PIL import Image

    validate(step)
    dest = Path(dest)
    with Image.open(resolve(step["input"])) as im:
        source = np.asarray(im.convert("RGBA"))
    pad = [int(v) for v in step["pad"]]
    overlap, loop = int(step.get("overlap") or 0), step.get("loop") or ""
    keep_alpha = step.get("alpha") == "extend" or bool((source[..., 3] < 255).any())
    h, w = source.shape[:2]
    if 2 * overlap >= min(w, h):
        raise ValueError("overlap leaves no source pixels")
    painter = _Painter(step, dest, resolve, render, inner, source, matte)
    out, active = source, []

    # 1. Sides that do not loop: outpaint where the layer reaches the frame, pad with nothing elsewhere.
    plain = [0 if ("x" if i % 2 == 0 else "y") in loop else v for i, v in enumerate(pad)]
    reach = touches(source[..., 3]) if keep_alpha else [True] * 4
    grow = [v if reach[i] else 0 for i, v in enumerate(plain)]
    if any(grow):
        out = painter.pad(out, grow, overlap)
        active += [n for n, v in zip(("left", "top", "right", "bottom"), grow) if v]
    rest = [a - b for a, b in zip(plain, grow)]
    if any(rest):
        out = np.pad(out, ((rest[1], rest[3]), (rest[0], rest[2]), (0, 0)))

    # 2. Looped axes.
    if "x" in loop:
        out, made = _loop(painter, out, 1, pad[0], pad[2], overlap)
        active += ["left", "right"] if made else []
    if "y" in loop:
        out, made = _loop(painter, out, 0, pad[1], pad[3], overlap)
        active += ["top", "bottom"] if made else []
        if made and "x" in loop:
            # The y band was painted without knowing its left and right ends meet: repaint that join.
            band = np.zeros(out.shape[:2], bool)
            band[: pad[1] + overlap] = True
            band[out.shape[0] - pad[3] - overlap:] = True
            shift = out.shape[1] // 2
            span = min(out.shape[1] // 4, max(32, (pad[1] + pad[3] + 2 * overlap) // 2))
            strip = np.zeros_like(band)
            strip[:, shift - span: shift + span] = True
            hole = np.roll(band, shift, axis=1) & strip
            # Centre the band vertically too, so the crop sees both sides of it.
            down = out.shape[0] // 2
            rolled = painter.hole(np.roll(out, (down, shift), axis=(0, 1)), np.roll(hole, down, axis=0))
            out = np.roll(rolled, (-down, -shift), axis=(0, 1))

    out = np.ascontiguousarray(out)
    path = dest / "retouched.png"
    Image.fromarray(out, "RGBA").save(path)
    x, y = pad[0], pad[1]
    doc = facts(out, source, (x, y), overlap, loop=loop, backdrop=painter.backdrop, active=active, pad=pad)
    mask = np.full(out.shape[:2], 255, np.uint8)
    same = (out[y:y + h, x:x + w] == source).all(-1)
    mask[y:y + h, x:x + w][same] = 0
    Image.fromarray(mask).save(dest / "mask.png")
    doc = {"schema": "artpipe.paste/1", "mode": "extend", "engine": step.get("engine"), "pad": pad,
           "overlap": overlap, "loop": loop or None, "alpha": "extend" if keep_alpha else "opaque",
           "backdrop": painter.name, "output_size": [out.shape[1], out.shape[0]], "offset": [x, y],
           "generated_sides": active, "steps": painter.steps, "stray_pixels_dropped": painter.dropped,
           **({"warnings": painter.warnings} if painter.warnings else {}),
           "alpha_max": 0, **doc}
    (dest / "paste.json").write_text(json.dumps(doc, indent=2) + "\n")
    return path
