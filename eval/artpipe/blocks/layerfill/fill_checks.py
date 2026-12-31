"""Fill faults seen on real pictures, as measures against the answer key (hidden pixels of each layer).

- `invented_share`: the largest connected region (closed by 2 px) of the fill far from the answer key (ΔE > 25) with
  edges inside it the answer key lacks (mean gradient over twice the key's): a new object or face drawn into
  the hidden part, as a share of the layer's hidden pixels. Worst layer.
- `surround_de`: median ΔE from the fill to a smooth fill of the layer's own visible pixels around it (push-pull),
  less the answer key's own median ΔE to it, so hidden content that truly differs (skin under clothing) is not
  counted: a fill off the surrounding colours. Worst layer.
- `occluder_leak`: of the hidden pixels whose true colour differs clearly from the occluder in front (ΔE > 20),
  the share filled with the occluder's colour (ΔE < 10 to it). Worst layer.
- `box_edges`: pixels on straight horizontal or vertical edges at least 20 px long in the filled layer (over grey,
  so alpha borders count), within the hidden region's bounding box, that the answer key does not have within 2 px,
  over the perimeter of that box (a solid box drawn there scores about 1). Worst layer.
"""

from __future__ import annotations

LIMITS = {"invented_share": ("<=", 0.02), "surround_de": ("<=", 6.0), "occluder_leak": ("<=", 0.05),
          "box_edges": ("<=", 0.10)}
FAR_DE = 25.0
LEAK_DE = 10.0
DIFFERENT_DE = 20.0
RUN = 20
STEP_DE = 12.0
MIN_HIDDEN = 64


def _grad(rgb):
    import numpy as np
    from scipy import ndimage

    grey = rgb.astype(np.float64).mean(axis=-1)
    return np.hypot(ndimage.sobel(grey, 0), ndimage.sobel(grey, 1))


def _runs(edge, length):
    """Pixels of `edge` on horizontal or vertical runs of at least `length`."""
    import numpy as np

    out = np.zeros_like(edge)
    for arr, res, axis in ((edge, out, 1), (edge.T, out.T, 1)):
        for i, row in enumerate(arr):
            if row.sum() < length:
                continue
            d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
            starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            for s, e in zip(starts, ends):
                if e - s >= length:
                    res[i, s:e] = True
    return out


def _straight(rgba, de):
    """Straight axis-aligned colour steps of the layer drawn over mid grey."""
    import numpy as np

    a = rgba[..., 3:4] / 255.0
    flat = rgba[..., :3] * a + 128 * (1 - a)
    lab = de.lab(np.clip(np.rint(flat), 0, 255).astype(np.uint8))
    horiz = np.zeros(lab.shape[:2], bool)
    vert = np.zeros(lab.shape[:2], bool)
    horiz[:-1] = de.delta(lab[:-1], lab[1:]) > STEP_DE        # a step to the row below: a horizontal edge
    vert[:, :-1] = de.delta(lab[:, :-1], lab[:, 1:]) > STEP_DE
    return _runs(horiz, RUN) | _runs(vert.T, RUN).T


class _DE:
    def __init__(self):
        from checks import colour as col       # layer_scoring's CIEDE2000 helpers
        self.col = col

    def lab(self, rgb):
        return self.col.srgb_to_lab(rgb, scale="byte")

    def delta(self, a, b):
        return self.col.delta_e(a, b)


def faults(truth, pred):
    import numpy as np
    from scipy import ndimage
    import layer_fill

    de = _DE()
    hid = truth.hidden_masks()
    comp = truth.composite()[..., :3]
    vis = truth.visible_masks()
    names = {la.name for la in pred.layers}
    per = {}
    for t in truth.ordered():
        h = hid[t.name]
        if t.blend != "normal" or h.sum() < MIN_HIDDEN or t.name not in names:
            continue
        p = pred.get(t.name).rgba
        filled = h & (p[..., 3] > 0)
        lab_p, lab_t, lab_o = de.lab(p[..., :3]), de.lab(t.rgba[..., :3]), de.lab(comp)
        d_pt = de.delta(lab_p, lab_t)
        far = ndimage.binary_opening(filled & (d_pt > FAR_DE), iterations=1)
        far = ndimage.binary_closing(far, iterations=2) & filled    # a striped object is one region
        g_p, g_t = _grad(p[..., :3]), _grad(t.rgba[..., :3])
        labels, n = ndimage.label(far)
        invented = 0
        for k in range(1, n + 1):
            blob = labels == k
            core = ndimage.binary_erosion(blob, iterations=2)
            if core.sum() < 16:
                continue
            if g_p[core].mean() > 2 * g_t[core].mean() + 4:
                invented = max(invented, int(blob.sum()))
        known = (vis[t.name] > 0.5) & ~h
        surround = 0.0
        if known.any() and filled.any():
            guess, _ = layer_fill.fill_pixels(t.rgba[..., :3].copy(), known, h, "pushpull")
            lab_g = de.lab(guess)
            surround = max(0.0, float(np.median(de.delta(lab_p[filled], lab_g[filled])))
                           - float(np.median(de.delta(lab_t[filled], lab_g[filled]))))
        differ = filled & (de.delta(lab_t, lab_o) > DIFFERENT_DE)
        leak = float((differ & (de.delta(lab_p, lab_o) < LEAK_DE)).sum()) / max(1, int(differ.sum()))
        near_truth = ndimage.binary_dilation(_straight(t.rgba, de), iterations=2)
        ys, xs = np.nonzero(h)
        zone = np.zeros_like(h)                 # a fill can draw anywhere in the hidden region's box
        zone[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5] = True
        box = int((_straight(p, de) & zone & ~near_truth).sum())
        perimeter = 2.0 * (ys.max() - ys.min() + xs.max() - xs.min() + 2)
        per[t.name] = {"invented_share": round(float(invented) / float(h.sum()), 4),   # plain floats for JSON
                       "surround_de": round(float(surround), 3), "occluder_leak": round(float(leak), 4),
                       "box_edges": round(float(box) / float(perimeter), 4)}
    out = {k: max((v[k] for v in per.values()), default=0.0) for k in LIMITS}
    out["fault_layers"] = per
    return out


def checks(metrics):
    return [{"name": k, "value": metrics[k], "op": op, "limit": lim} for k, (op, lim) in LIMITS.items()]


def plant(truth, kind):
    """The answer key with one fill fault in the layer with the largest hidden region."""
    import numpy as np

    pred = truth.copy()
    hid = truth.hidden_masks()
    pool = [la for la in truth.layers if la.blend == "normal"]
    if kind == "box":                            # a box in an opaque flat backdrop would not show
        pool = [la for la in pool if la.role != "background" and hid[la.name].sum() >= MIN_HIDDEN] or pool
    t = max(pool, key=lambda la: hid[la.name].sum())
    h = hid[t.name]
    layer = pred.get(t.name)
    ys, xs = np.nonzero(h)
    if kind == "invented":                       # a striped object drawn into the hidden part, at its deepest pixel
        from scipy import ndimage
        cy, cx = np.unravel_index(int(np.argmax(ndimage.distance_transform_edt(h))), h.shape)
        r = max(6, int(np.sqrt(h.sum()) * 0.25))
        yy, xx = np.mgrid[0:truth.height, 0:truth.width]
        disc = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r) & h
        stripes = ((xx // 3) % 2).astype(bool)
        layer.rgba[disc & stripes, :3] = (20, 20, 20)
        layer.rgba[disc & ~stripes, :3] = (240, 230, 40)
    elif kind == "off_palette":                  # the hidden part in the candidate colour farthest from the layer's
        de = _DE()
        seen = de.lab(t.rgba[(t.alpha > 0) & ~h, :3][::7])
        cands = np.array([(c1, c2, c3) for c1 in (0, 128, 255) for c2 in (0, 128, 255) for c3 in (0, 128, 255)],
                         np.uint8)
        far = [float(de.delta(de.lab(c[None]), seen).min()) for c in cands]
        shade = cands[int(np.argmax(far))].astype(np.float64)
        light = t.rgba[h, :3].astype(np.float64).mean(-1, keepdims=True) / 255.0 - 0.5   # keep the texture
        layer.rgba[h, :3] = np.clip(np.rint(shade + 60 * light), 0, 255).astype(np.uint8)
    elif kind == "leak":                         # the occluder's colour copied into the hidden part
        layer.rgba[h, :3] = truth.composite()[..., :3][h]
    elif kind == "box":                          # the hidden part's bounding box, solid
        box = np.zeros_like(h)
        box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
        mean = np.median(t.rgba[(t.alpha > 0) & ~h, :3], axis=0)
        layer.rgba[box, :3] = np.rint(mean).astype(np.uint8)
        layer.rgba[box, 3] = 255
    return pred


PLANTS = {"invented": "invented_share", "off_palette": "surround_de", "leak": "occluder_leak", "box": "box_edges"}
