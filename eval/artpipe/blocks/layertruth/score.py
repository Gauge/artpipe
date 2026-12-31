"""Score a split picture against a scene whose layers are known.

Every true part is met by the layers that show mostly it. Then per part: wrong owner (seen pixels held by a layer of another
part), edge error, hidden shape error, hidden colour error, wrong order. Colour counts only outside the span between the
part with the shadows of others on it and the part without them, because either is a right answer.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

LIMITS = {"owner": .05, "edge": .12, "shape": .15, "colour": .06, "order": .02}


def full(s, n, k=None):
    out = np.zeros((s.h, s.w, 4), np.float32)
    x0, y0, x1, y1 = s.box[n]
    out[y0:y1, x0:x1] = s.pix[n]
    return out if k is None else out[..., k]


def seen(s, n):
    out = np.zeros((s.h, s.w), np.float32)
    x0, y0, x1, y1 = s.box[n]
    out[y0:y1, x0:x1] = s.seen(n)
    return out


def shadows(got, root):
    """A joint turned and its shadows against a render of the same: [{part, value, overlap, still}]. overlap is the common
    share of the changed shadow, `still` what one would get by leaving every shadow where it was."""
    out = []
    for f in sorted((Path(root) / "truth/moved").glob("*.npz")):
        r = np.load(f)
        if f.stem not in got.rows or not got.rows[f.stem].get("motion"):
            continue
        lo, hi = got.rows[f.stem]["motion"]["range"]
        v = float(r["value"])
        if not lo <= v <= hi:
            continue
        want, seen = r["dark"].astype(np.float32), r["seen"]
        h, w = want.shape

        def dark(values):
            k = np.ones((got.h, got.w), np.float32)
            for n in got.names:
                if got.rows[n].get("role") != "shadow" or got.blend[n] != "multiply":
                    continue
                p, b = got.moved(n, values)
                x0, y0, x1, y1 = max(b[0], 0), max(b[1], 0), min(b[2], got.w), min(b[3], got.h)
                if x0 < x1 and y0 < y1:
                    q = p[y0 - b[1]:y1 - b[1], x0 - b[0]:x1 - b[0]]
                    k[y0:y1, x0:x1] *= 1 - q[..., 3] + q[..., :3].mean(-1)
            return 1 - k[:2 * h:2, :2 * w:2]
        rest, now = dark({}), dark({f.stem: v})
        want, was = ndimage.median_filter(want, 3), ndimage.median_filter(r["rest"].astype(np.float32), 3)
        where = seen & ndimage.binary_opening(np.maximum(np.abs(now - rest), np.abs(want - was)) > .15)
        if where.sum() < 60:
            continue
        iou = lambda a: round(float(np.minimum(a, want)[where].sum() / max(np.maximum(a, want)[where].sum(), 1e-6)), 3)
        out.append({"part": f.stem, "value": v, "pixels": int(where.sum()) * 4, "overlap": iou(now), "still": iou(rest)})
    return out


def _owners(masks, shape):
    """Largest visible share and its index, or -1 when nothing shows."""
    best = np.zeros(shape, np.float32)
    owner = np.full(shape, -1, np.int32)
    for i, mask in enumerate(masks):
        more = mask > best
        best[more] = mask[more]
        owner[more] = i
    return owner, best


def compare(got, true, root):
    root = Path(root)
    if (got.w, got.h) != (true.w, true.h):
        raise ValueError("submission and truth must have the same canvas size")
    names = [n for n in true.names if true.blend[n] == "normal"]
    T = {n: seen(true, n) for n in names}
    G = {n: seen(got, n) for n in got.names if got.blend[n] == "normal"}
    tl, gl = list(T), list(G)
    share = np.array([[float((T[t] * G[g]).sum()) for g in gl] for t in tl])
    area_t = np.array([float(T[t].sum()) for t in tl])
    of = {}  # layer -> true part it shows most; a layer may hold several whole parts
    for j, g in enumerate(gl):
        if tl and share[:, j].max() > 0:
            of[g] = tl[int(share[:, j].argmax())]
    merged = {g: [t for i, t in enumerate(tl) if area_t[i] > 60 and share[i, j] > .5 * area_t[i]] for j, g in enumerate(gl)}
    owner_t, lead_t = _owners(T.values(), (true.h, true.w))
    owner_g, _ = _owners(G.values(), (got.h, got.w))
    ids = np.array([tl.index(of[g]) if g in of else -1 for g in gl] + [-1])
    said = ids[owner_g]
    clear = lead_t > .9
    rows = {}
    pos = {n: i for i, n in enumerate(got.names)}
    for i, t in enumerate(tl):
        mine = [g for g in gl if of.get(g) == t]
        me = clear & (owner_t == i)
        r = {"seen_px": int(me.sum()), "layers": mine}
        rows[t] = r
        if me.sum() >= 30:
            r["owner"] = round(float((said[me] != i).mean()), 4)
        if not mine:
            r["found"] = False
            continue
        r["found"] = True
        a = np.zeros((got.h, got.w), np.float32)
        c = np.zeros((got.h, got.w, 3), np.float32)
        for g in sorted(mine, key=pos.get):
            f = full(got, g)
            c = c * (1 - f[..., 3:]) + f[..., :3]
            a = a * (1 - f[..., 3]) + f[..., 3]
        c = c / np.maximum(a, 1e-3)[..., None]
        ta = full(true, t, 3)
        clean = full(true, t)[..., :3] / np.maximum(ta, 1e-3)[..., None]
        with Image.open(root / f"truth/lit/{t}.png") as im:
            lit = np.asarray(im).astype(np.float32)[..., :3] / 255
        solid = ta > .5
        line = ndimage.binary_dilation(solid, iterations=2) & ~ndimage.binary_erosion(solid, iterations=2, border_value=1)
        above = np.zeros_like(ta)
        for n in names[names.index(t) + 1:]:
            x0, y0, x1, y1 = true.box[n]
            above[y0:y1, x0:x1] = np.maximum(above[y0:y1, x0:x1], true.pix[n][..., 3])
        open_edge = line & (above < .05)
        if open_edge.sum() >= 30:
            r["edge"] = round(float(np.abs(a - ta)[open_edge].mean()), 4)
        hid = above > .95
        want = solid & hid
        if want.sum() >= 60:
            have = (a > .5) & hid
            # paint beyond the true form counts only near it: a free guess far away is no use either
            r["hidden_px"] = int(want.sum())
            r["shape"] = round(float((want ^ have).sum() / (want | have).sum()), 4)
            both = want & have
            if both.sum() >= 30:
                lo, hi = np.minimum(lit, clean), np.maximum(lit, clean)
                e = np.maximum(np.maximum(lo - c, c - hi), 0).max(-1)
                r["colour"] = round(float(e[both].mean()), 4)
                r["missing"] = round(float((want & ~have).sum() / want.sum()), 4)
    bad = tot = 0
    wrong = []
    for o in true.tree.get("orders", []):
        f = [g for g in gl if of.get(g) == o["front"]]
        b = [g for g in gl if of.get(g) == o["behind"]]
        if not f or not b:
            continue
        x, y, u1, v1 = o["at"]
        for p in f:
            for q in b:
                u = full(got, p, 3)[y:v1, x:u1] > .5
                v = full(got, q, 3)[y:v1, x:u1] > .5
                tf, tb = full(true, o["front"], 3)[y:v1, x:u1] > .5, full(true, o["behind"], 3)[y:v1, x:u1] > .5
                k = int((u & v & tf & tb).sum())
                if k < 30:
                    continue
                tot += k
                other = [z for z in true.tree["orders"] if z["front"] == o["behind"] and z["behind"] == o["front"]]
                if pos[p] < pos[q] and not other:
                    bad += k
                    wrong.append({"front": o["front"], "behind": o["behind"], "pixels": k})
    vals = lambda k: [(r[k], r.get("hidden_px" if k in ("shape", "colour") else "seen_px", 1)) for r in rows.values() if k in r]
    mean = lambda k: round(sum(v * w for v, w in vals(k)) / sum(w for _, w in vals(k)), 4) if vals(k) else None
    big = [r for r in rows.values() if r["seen_px"] >= 60]
    out = {"parts": len(big), "found": sum(bool(r["found"]) for r in big),
           "held_together": {g: m for g, m in merged.items() if len(m) > 1},
           "owner": round(float((said[clear] != owner_t[clear]).mean()), 4) if clear.any() else None, "edge": mean("edge"), "shape": mean("shape"),
           "colour": mean("colour"), "order": round(bad / tot, 4) if tot else None}
    return {"all": out, "parts": rows, "wrong_order": wrong, "limits": LIMITS}
