"""Score a predicted layer set against an answer-key case (CPU, exact arithmetic).

`score(truth, pred)` returns one number per measure; `checks(metrics)` turns them into harness checks
against `LIMITS`. Measures:

- recomposite_max: largest channel difference between the predicted composite and the source.
- visible_iou_min / visible_iou_mean: soft IoU of each layer's visible share of the composite.
- boundary_f_min: contour F1 (2 px) of each visible mask.
- halo_de: worst mean CIEDE2000 in the band one pixel either side of a visible edge, the layer's visible contribution
  over black and over white, predicted against true (fringe of a neighbour's colour shows here).
- z_order: overlap-weighted share of overlapping layer pairs drawn in the true order.
- hidden_coverage_min: worst share of a layer's true hidden pixels that the prediction completes.
- hidden_de: mean CIEDE2000 of completed pixels against the true hidden pixels.
- seam_de: move each occluding layer sideways and compare the recomposite with the truth moved alike,
  worst mean CIEDE2000 over the pixels the move reveals, per revealed layer (bad fills and cut edges show here).
- recolour_de: hue-rotate one large layer through `recolour`; 99.5th percentile CIEDE2000 between the
  recoloured composites (masks that leak into a neighbour show here).
- structure: count of `validate` problems plus `lint` findings.

Layers are matched by name when the prediction carries every true name, else by the best one-to-one IoU.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from checks import colour  # noqa: E402
import recolour as recolour_mod  # noqa: E402
import segment  # noqa: E402

LIMITS = {
    "recomposite_max": ("<=", 3),
    "visible_iou_min": (">=", 0.90),
    "boundary_f_min": (">=", 0.90),
    "halo_de": ("<=", 2.0),
    "z_order": (">=", 0.95),
    "hidden_coverage_min": (">=", 0.95),
    "hidden_de": ("<=", 8.0),
    "seam_de": ("<=", 4.0),
    "recolour_de": ("<=", 3.0),
    "structure": ("<=", 0),
}
MIN_VISIBLE = 24      # px of visible share below which a layer is not scored for IoU and edges
MIN_HIDDEN = 16       # px of hidden region below which a layer's coverage is not scored
MIN_OVERLAP = 12      # px of shared alpha for a pair to count toward z_order
MAX_MOVED = 12        # occluding layers moved for seam_de, largest hidden area first


def _lab(rgb):
    return colour.srgb_to_lab(np.asarray(rgb, dtype=np.uint8), scale="byte")


def _de(a, b):
    return colour.delta_e(_lab(a), _lab(b))


def match(truth, pred) -> dict:
    """truth layer name -> predicted layer name (or None)."""
    tnames = [layer.name for layer in truth.layers]
    pnames = {layer.name for layer in pred.layers}
    if set(tnames) <= pnames:
        return {n: n for n in tnames}
    from scipy.optimize import linear_sum_assignment

    tv, pv = truth.visible_masks(), pred.visible_masks()
    plist = [layer.name for layer in pred.layers]
    cost = np.zeros((len(tnames), len(plist)))
    for i, t in enumerate(tnames):
        for j, p in enumerate(plist):
            cost[i, j] = -segment.mask_iou(pv[p], tv[t])
    rows, cols = linear_sum_assignment(cost)
    out = {n: None for n in tnames}
    for i, j in zip(rows, cols):
        if cost[i, j] < 0:
            out[tnames[i]] = plist[j]
    return out


def merge_to_truth(truth, pred):
    """Merge predicted layers into the truth's granularity: each predicted layer joins the truth layer its
    visible share overlaps most (finer splits such as a building cut out of the backdrop, or a figure cut
    into parts, are allowed), and each group is flattened in draw order. Truth layers nobody joins are
    absent from the result, so they score as missing."""
    import layerset

    tv, pv = truth.visible_masks(), pred.visible_masks()
    groups = {}
    for layer in pred.ordered():
        best, share = None, 0.0
        for t in truth.layers:
            if (t.blend == "multiply") != (layer.blend == "multiply"):
                continue
            ov = float(np.minimum(pv[layer.name], tv[t.name]).sum())
            if ov > share:
                best, share = t.name, ov
        if best is None:
            # A layer that overlaps nothing of its kind joins the same-kind truth layer nearest in draw order.
            same = [t for t in truth.ordered() if (t.blend == "multiply") == (layer.blend == "multiply")]
            best = same[0].name if same else None
        if best is not None:
            groups.setdefault(best, []).append(layer)
    out = layerset.LayerSet(pred.width, pred.height, profile=pred.profile, space=pred.space,
                            background=pred.background, source=pred.source)
    for t in truth.ordered():
        members = groups.get(t.name)
        if not members:
            continue
        if len(members) == 1:
            m = members[0]
            out.add(t.name, m.rgba.copy(), z=m.z, blend=m.blend, opacity=m.opacity, role=t.role,
                    completed=None if m.completed is None else m.completed.copy())
            continue
        rgb, acc = fast_composite([(m.rgba, "normal", m.opacity) for m in members])
        rgba = np.concatenate([np.clip(np.rint(rgb), 0, 255), np.rint(acc * 255)[..., None]], -1).astype(np.uint8)
        rgba = layerset.bleed_colour(rgba, 2)
        done = np.zeros((pred.height, pred.width), bool)
        for m in members:
            if m.completed is not None:
                done |= m.completed
        # Pixels one member hides inside the group are not hidden in the merged layer.
        out.add(t.name, rgba, z=min(m.z for m in members), blend=members[0].blend, role=t.role,
                completed=done & (rgba[..., 3] > 0))
    out.renumber()
    hidden = out.hidden_masks()
    for layer in out.layers:
        if layer.completed is not None:
            layer.completed &= hidden[layer.name]
    return out


def fast_composite(layers):
    """Straight-alpha composite of (rgba, blend, opacity) back to front over transparent, float RGB + alpha."""
    h, w = layers[0][0].shape[:2]
    rgb = np.zeros((h, w, 3))
    acc = np.zeros((h, w))
    for rgba, blend, opacity in layers:
        a = rgba[:, :, 3:4] / 255.0 * opacity
        c = rgba[:, :, :3].astype(np.float64)
        if blend == "multiply":
            c = c * rgb / 255.0 * acc[..., None] + c * (1 - acc[..., None])
        elif blend == "add":
            c = np.minimum(255.0, c + rgb)
        elif blend == "screen":
            c = 255.0 - (255.0 - c) * (255.0 - rgb) / 255.0
        out_a = a[..., 0] + acc * (1 - a[..., 0])
        num = c * a + rgb * acc[..., None] * (1 - a)
        rgb = np.where(out_a[..., None] > 0, num / np.maximum(out_a[..., None], 1e-12), 0.0)
        acc = out_a
    return rgb, acc


def _stack(ls, moved=None, dx=0, *, points=None):
    rows = []
    for layer in ls.ordered():
        if not layer.visible:
            continue
        rgba = layer.rgba
        if points is not None:
            y, x = points
            if layer.name == moved:
                sx = x - dx
                valid = (sx >= 0) & (sx < ls.width)
                rgba = np.zeros((len(x), 1, 4), layer.rgba.dtype)
                rgba[valid, 0] = layer.rgba[y[valid], sx[valid]]
            else:
                rgba = rgba[y, x][:, None]
        elif layer.name == moved:
            rgba = np.zeros_like(rgba)
            if dx > 0:
                rgba[:, dx:] = layer.rgba[:, :-dx]
            else:
                rgba[:, :dx] = layer.rgba[:, -dx:]
        rows.append((rgba, layer.blend, layer.opacity))
    return rows


def _flat(rgb, acc, bg=(128, 128, 128)):
    return np.clip(np.rint(rgb * acc[..., None] + np.asarray(bg, float) * (1 - acc[..., None])), 0, 255).astype(np.uint8)


def _shift_layer(ls, name: str, *, mode: str = "shift", hue: float = 90.0):
    out = ls.copy()
    layer = out.get(name)
    layer.rgba, _ = recolour_mod.recolour_array(layer.rgba, mode=mode, hue=hue)
    return out


def recolour_edit(truth) -> dict:
    """The bench's recolour edit: hue-rotate the largest non-background normal layer by 90 degrees."""
    cands = [layer for layer in truth.layers if layer.role != "background" and layer.blend == "normal"]
    target = max(cands, key=lambda layer: int((layer.alpha > 0).sum()))
    return {"layers": [target.name], "mode": "shift", "hue": 90.0}


def score(truth, pred, *, recolour=True, seams=True) -> dict:
    m = match(truth, pred)
    tvis, pvis = truth.visible_masks(), pred.visible_masks()
    thid = truth.hidden_masks()
    source = truth.composite()
    comp = pred.composite() if pred.layers else np.zeros_like(source)
    both = (source[:, :, 3] > 0) & (comp[:, :, 3] > 0)
    diff = np.abs(comp.astype(np.int16) - source.astype(np.int16))
    rec_max = int(max(diff[:, :, 3].max(), diff[both][:, :3].max() if both.any() else 0))

    ious, bfs, halos = {}, {}, {}
    for t in truth.ordered():
        tv = tvis[t.name]
        if tv.sum() < MIN_VISIBLE:
            continue
        p = m.get(t.name)
        if p is None:
            ious[t.name], bfs[t.name], halos[t.name] = 0.0, 0.0, 100.0
            continue
        pv = pvis[p]
        ious[t.name] = segment.mask_iou(pv, tv)
        bfs[t.name] = segment.boundary_f_score(pv >= 0.5, tv >= 0.5, tol=2)
        if t.blend != "normal":
            continue
        tb = tv >= 0.5
        edge = tb ^ ndimage.binary_erosion(tb, border_value=0)
        band = ndimage.binary_dilation(edge, iterations=1) & ((tv > 0) | (pv > 0))
        if not band.any():
            continue
        # Only the edge band contributes to the measure.
        prgb = pred.get(p).rgba[band, :3].astype(np.float64)
        trgb = t.rgba[band, :3].astype(np.float64)
        pa, ta = pv[band, None], tv[band, None]
        worst = 0.0
        for bg in (0.0, 255.0):
            pc = np.clip(np.rint(prgb * pa + bg * (1 - pa)), 0, 255).astype(np.uint8)
            tc = np.clip(np.rint(trgb * ta + bg * (1 - ta)), 0, 255).astype(np.uint8)
            worst = max(worst, float(_de(pc, tc).mean()))
        halos[t.name] = worst

    # z order on overlapping pairs, weighted by shared alpha
    order = {layer.name: i for i, layer in enumerate(pred.ordered())}
    tl = [layer for layer in truth.ordered() if layer.blend == "normal"]
    good = total = 0.0
    for i, lo in enumerate(tl):
        for hi in tl[i + 1:]:
            shared = float(np.minimum(lo.alpha, hi.alpha).sum()) / 255.0
            if shared < MIN_OVERLAP:
                continue
            total += shared
            plo, phi = m.get(lo.name), m.get(hi.name)
            if plo is not None and phi is not None and order[plo] < order[phi]:
                good += shared
    z_order = good / total if total else 1.0

    covs, des, counts = {}, [], 0
    for t in truth.ordered():
        hid = thid[t.name]
        n = int(hid.sum())
        if n < MIN_HIDDEN or t.blend != "normal":
            continue
        p = m.get(t.name)
        if p is None:
            covs[t.name] = 0.0
            continue
        pl = pred.get(p)
        filled = hid & (pl.alpha.astype(np.int32) * 2 >= t.alpha.astype(np.int32))
        covs[t.name] = float(filled.sum()) / n
        sel = hid & (pl.alpha > 0)
        if sel.any():
            des.append(_de(pl.rgba[sel, :3], t.rgba[sel, :3]))
            counts += int(sel.sum())
    hidden_de = float(np.concatenate(des).mean()) if des else 0.0

    seam = 0.0
    if seams:
        dx = max(2, int(round(truth.width * 0.03)))
        movers = sorted((layer for layer in truth.layers if layer.role != "background" and layer.blend == "normal"),
                        key=lambda layer: -int(sum(int(thid[o.name].sum()) for o in truth.layers if o.z < layer.z
                                                   and np.any((o.alpha > 0) & (layer.alpha > 0)))))[:MAX_MOVED]
        for layer in movers:
            p = m.get(layer.name)
            if p is None:
                continue
            alpha = layer.alpha.astype(np.int16)
            for d in (dx, -dx):
                moved = np.zeros_like(alpha)
                if d > 0:
                    moved[:, d:] = alpha[:, :-d]
                else:
                    moved[:, :d] = alpha[:, -d:]
                # Blending is pixel-local. Only evaluate pixels the move uncovers.
                y, x = np.nonzero(alpha - moved >= 128)
                if len(x) < MIN_HIDDEN:
                    continue
                points = (y, x)
                base = _flat(*fast_composite(_stack(truth, points=points)))[:, 0]
                tt = _flat(*fast_composite(_stack(truth, layer.name, d, points=points)))[:, 0]
                changed = np.any(np.abs(tt.astype(np.int16) - base.astype(np.int16)) > 2, axis=-1)
                if changed.sum() < MIN_HIDDEN:
                    continue
                points = (y[changed], x[changed])
                pp = _flat(*fast_composite(_stack(pred, p, d, points=points)))[:, 0]
                # Score each revealed layer separately so small fills still count.
                own = np.full(len(pp), -1)
                for k, other in enumerate(truth.ordered()):
                    if other.name != layer.name and other.blend == "normal":
                        own[other.alpha[points] >= 128] = k
                de = _de(pp, tt[changed])
                for k in np.unique(own):
                    part = own == k
                    if part.sum() >= MIN_HIDDEN:
                        seam = max(seam, float(de[part].mean()))

    rec_de = 0.0
    if recolour:
        edit = recolour_edit(truth)
        target = edit["layers"][0]
        if m.get(target) is None:
            rec_de = 100.0
        else:
            t_new = _shift_layer(truth, target, mode=edit["mode"], hue=edit["hue"])
            p_new = _shift_layer(pred, m[target], mode=edit["mode"], hue=edit["hue"])
            a, b = _flat(*fast_composite(_stack(t_new))), _flat(*fast_composite(_stack(p_new)))
            rec_de = float(np.percentile(_de(a.reshape(-1, 3), b.reshape(-1, 3)), 99.5))

    structure = len(pred.validate()) + len(pred.lint())
    return {
        "recomposite_max": rec_max,
        "visible_iou_min": round(min(ious.values()), 4) if ious else 1.0,
        "visible_iou_mean": round(float(np.mean(list(ious.values()))), 4) if ious else 1.0,
        "boundary_f_min": round(min(bfs.values()), 4) if bfs else 1.0,
        "halo_de": round(max(halos.values()), 3) if halos else 0.0,
        "z_order": round(z_order, 4),
        "hidden_coverage_min": round(min(covs.values()), 4) if covs else 1.0,
        "hidden_de": round(hidden_de, 3),
        "seam_de": round(seam, 3),
        "recolour_de": round(rec_de, 3),
        "structure": structure,
        "worst": {
            "visible_iou": min(ious, key=ious.get) if ious else None,
            "halo": max(halos, key=halos.get) if halos else None,
            "hidden_coverage": min(covs, key=covs.get) if covs else None,
        },
        "matched": sum(1 for v in m.values() if v is not None), "truth_layers": len(m), "hidden_pixels": counts,
        "per_layer": {name: {"iou": round(ious[name], 4), "boundary_f": round(bfs.get(name, 0.0), 4),
                             "halo_de": round(halos.get(name, 0.0), 3),
                             **({"hidden_coverage": round(covs[name], 4)} if name in covs else {})}
                      for name in ious},
    }


def checks(metrics: dict) -> list[dict]:
    return [{"name": name, "value": metrics[name], "op": op, "limit": limit} for name, (op, limit) in LIMITS.items()]


# -- planted defects -----------------------------------------------------------------------------
def _largest(truth, *, key, roles=("part", "element", "figure")):
    cands = [layer for layer in truth.layers if layer.role in roles and layer.blend == "normal"]
    return max(cands, key=key)


def plant(truth, kind: str):
    """A copy of the truth with one realistic defect; returns (LayerSet, targeted check)."""
    from scipy.ndimage import binary_dilation

    pred = truth.copy()
    hid = truth.hidden_masks()
    if kind == "halo":
        layer = pred.get(_largest(truth, key=lambda l: int(((l.alpha > 0) & (l.alpha < 255)).sum()) + int((l.alpha > 0).sum()) // 50).name)
        ring = binary_dilation(layer.alpha > 0, iterations=1) & (layer.alpha == 0)
        src = truth.composite()
        edge = ((layer.alpha > 0) & (layer.alpha < 255)) | ring
        # The neighbour's colour baked into the edge: contaminated fringe, alpha grown by the ring.
        layer.rgba[edge, :3] = src[edge, :3]
        layer.rgba[ring, 3] = 160
        layer.completed = layer.completed & ~ring if layer.completed is not None else None
        return pred, "halo_de"
    if kind == "z_swap":
        best, pair = -1.0, None
        tl = [l for l in truth.ordered() if l.blend == "normal"]
        vis = truth.visible_masks()
        for i, lo in enumerate(tl):
            for hi in tl[i + 1:]:
                shared = float((np.minimum(lo.alpha, hi.alpha) / 255.0 * (vis[hi.name] > 0.5)).sum())
                if shared > best:
                    best, pair = shared, (lo.name, hi.name)
        a, b = pred.get(pair[0]), pred.get(pair[1])
        a.z, b.z = b.z, a.z
        for layer in (a, b):
            layer.completed = None
        return pred, "z_order"
    if kind == "missing_fill":
        layer = pred.get(max((l for l in truth.layers if l.blend == "normal"), key=lambda l: int(hid[l.name].sum())).name)
        layer.rgba[hid[layer.name]] = 0
        layer.completed = np.zeros_like(hid[layer.name])
        return pred, "hidden_coverage_min"
    if kind == "occluder_fill":
        # The removed subject copied into the hole: fill takes the covering colours.
        src = truth.composite()
        for layer in pred.layers:
            h = hid[layer.name]
            if layer.blend == "normal" and h.any():
                layer.rgba[h, :3] = src[h, :3]
        return pred, "hidden_de"
    if kind == "shift":
        layer = pred.get(_largest(truth, key=lambda l: int((l.alpha > 0).sum()) if l.role != "background" else 0).name)
        layer.rgba = np.roll(layer.rgba, 3, axis=1)
        layer.completed = None
        return pred, "recomposite_max"
    if kind == "merge":
        vis = truth.visible_masks()
        cands = [l for l in truth.layers if l.role != "background" and l.blend == "normal" and vis[l.name].sum() >= MIN_VISIBLE * 4]
        victim = min(cands, key=lambda l: float(vis[l.name].sum()))
        below = [l for l in truth.ordered() if l.z < victim.z and l.blend == "normal"
                 and np.any((l.alpha > 0) & (victim.alpha > 0))]
        host = below[-1] if below else [l for l in truth.ordered() if l.z < victim.z][-1]
        h, v = pred.get(host.name), pred.get(victim.name)
        a = v.alpha.astype(np.float64)[..., None] / 255.0
        ha = h.alpha.astype(np.float64)[..., None] / 255.0
        out_a = a + ha * (1 - a)
        rgb = (v.rgba[:, :, :3] * a + h.rgba[:, :, :3] * ha * (1 - a)) / np.maximum(out_a, 1e-9)
        h.rgba = np.dstack([np.clip(np.rint(rgb), 0, 255), np.clip(np.rint(out_a[..., 0] * 255), 0, 255)]).astype(np.uint8)
        h.completed = None
        pred.layers.remove(v)
        return pred, "visible_iou_min"
    if kind == "erode":
        # The largest visible layer: a mostly hidden layer's visible outline is its occluders' edges.
        vis = truth.visible_masks()
        layer = pred.get(_largest(truth, key=lambda l: int((vis[l.name] > 0.5).sum()) if l.role != "background" else 0).name)
        keep = ndimage.binary_erosion(layer.alpha > 0, iterations=3, border_value=1)
        layer.rgba[~keep, 3] = 0
        layer.completed = None
        return pred, "boundary_f_min"
    if kind == "fill_offset":
        # A completion that does not continue the surroundings: right shape, shifted tone.
        layer = pred.get(max((l for l in truth.layers if l.blend == "normal" and l.role != "background"),
                             key=lambda l: int(hid[l.name].sum())).name)
        h = hid[layer.name]
        tone = layer.rgba[h, :3].astype(np.int16)
        step = np.where(tone.mean(axis=-1, keepdims=True) > 128, -28, 28)  # never clipped away at white or black
        layer.rgba[h, :3] = np.clip(tone + step, 0, 255).astype(np.uint8)
        return pred, "seam_de"
    if kind == "recolour_leak":
        edit = recolour_edit(truth)
        layer = pred.get(edit["layers"][0])
        src = truth.composite()
        grow = binary_dilation(layer.alpha > 0, iterations=3) & (layer.alpha == 0) & (src[:, :, 3] == 255)
        # Neighbour pixels pulled into the layer with their exact colours: invisible until recoloured.
        layer.rgba[grow, :3] = src[grow, :3]
        layer.rgba[grow, 3] = 255
        above = [l for l in truth.ordered() if l.z > layer.z and l.blend == "normal"]
        cover = np.zeros(grow.shape, bool)
        for l in above:
            cover |= l.alpha > 0
        layer.rgba[grow & cover, 3] = 0
        layer.completed = None
        return pred, "recolour_de"
    if kind == "island":
        layer = pred.get(_largest(truth, key=lambda l: int((l.alpha > 0).sum()) if l.role != "background" else 0).name)
        far = ndimage.distance_transform_edt(layer.alpha == 0)
        y, x = np.unravel_index(int(np.argmax(far)), far.shape)
        src = truth.composite()
        y0, x0 = max(0, y - 1), max(0, x - 1)
        layer.rgba[y0:y + 2, x0:x + 2, :3] = src[y0:y + 2, x0:x + 2, :3]
        layer.rgba[y0:y + 2, x0:x + 2, 3] = 255
        return pred, "structure"
    raise ValueError(f"unknown plant {kind!r}")


def naive_cut(truth):
    """What cutting layers out of the flat picture with exact soft masks gives: every visible edge pixel
    carries the picture's colour, which already holds what was behind it (the input `layer_cleanup` fixes)."""
    pred = truth.copy()
    src = truth.composite()
    vis = truth.visible_masks()
    hidden = truth.hidden_masks()     # hidden pixels have no picture colour to take: they are the fill's
    for layer in pred.layers:
        edge = (layer.alpha > 0) & (layer.alpha < 255) & (vis[layer.name] > 0) & ~hidden[layer.name]
        if layer.blend == "normal" and layer.role != "background":
            layer.rgba[edge, :3] = src[edge, :3]
    return pred


PLANTS = {"halo": "halo_de", "z_swap": "z_order", "missing_fill": "hidden_coverage_min",
          "occluder_fill": "hidden_de", "shift": "recomposite_max", "merge": "visible_iou_min",
          "erode": "boundary_f_min", "fill_offset": "seam_de", "recolour_leak": "recolour_de", "island": "structure"}
