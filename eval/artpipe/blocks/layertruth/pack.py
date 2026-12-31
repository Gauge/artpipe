"""Turn raw renders into a layer set with known answers.  pack.py WORKDIR OUTDIR

Writes picture.png, layerset.json with layers/ (each part whole, in its place, in the light of the scene), tree.json
(`artpipe.parttree/1`: roles, carriers, joints, motions, orders), depth/ (16 bit, near is white), and truth/:
lit/ (the part as the picture has it, shadows baked in), depth/ in metres, owner.png, axes.json, facts.json.
A layer shows its part as it looks once everything that can be lifted is gone. What a thing takes from the light of
another is a Multiply layer of its own: role shadow, `of` the caster, `parent` and `over` the part it falls on.
The layers laid over each other are the picture, exactly.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(Path(__file__).resolve().parent)]
import layer_motion  # noqa: E402
import layer_tree  # noqa: E402
import layerset  # noqa: E402
import look  # noqa: E402

FAR = 1e6


def tree_row(p, depth):
    """One row in the words of the layer format."""
    r = {"name": p["name"], "say": p["title"], "role": p["role"], "of": next((g for g in p["group"][::-1] if g != p["name"]), None),
         "parent": p["parent"], "over": p.get("over") or [], "depth": depth}
    if p["role"] in ("character", "clothing") and p["name"][-2:] in ("_l", "_r"):  # our own modelling kit names them so
        r["side"] = p["name"][-1]
    j = p.get("joint")
    if j:
        if j["kind"] == "slide":
            far = float(np.hypot(*(np.subtract(j["to"], j["place"]))))
            j = {**j, "range": [v * far for v in j["range"]]}
        r2 = lambda v: [r2(x) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 2)
        x, y = r2(j["place"])
        r["joint"] = {"x": x, "y": y, "half": r2(j.get("half", 0)), "by": "caller", "sure": 1.0}
        r["motion"] = {"kind": j["kind"], "range": r2(j["range"]),
                       **{k: r2(j[k]) for k in ("plane", "size", "line", "to") if j.get(k) is not None}}
    return r


def order(parts, near=.0012):
    """Back to front from the depth maps; returns names, the meeting places, and those that lie the other way round."""
    names = [p["name"] for p in parts]
    before, meet = {n: set() for n in names}, []
    for i, p in enumerate(parts):
        for q in parts[:i]:
            x0, y0 = max(p["box"][0], q["box"][0]), max(p["box"][1], q["box"][1])
            x1, y1 = min(p["box"][2], q["box"][2]), min(p["box"][3], q["box"][3])
            if x0 >= x1 or y0 >= y1:
                continue
            cut = lambda r, k: r[k][y0 - r["box"][1]:y1 - r["box"][1], x0 - r["box"][0]:x1 - r["box"][0]]
            both = (cut(p, "a") > .5) & (cut(q, "a") > .5)
            if not both.any():
                continue
            zp, zq = cut(p, "z"), cut(q, "z")
            d = np.where(both, zq - zp, 0)
            tol = near * np.minimum(zp, zq)
            pm, qm = d > tol, d < -tol
            if not (pm.any() or qm.any()):
                pm, qm = d > 0, d < 0
            pf, qf = int(pm.sum()), int(qm.sum())
            for f, k, m, c in ((p, q, pm, pf), (q, p, qm, qf)):
                if c:
                    ys, xs = np.nonzero(m)
                    meet.append({"front": f["name"], "behind": k["name"], "pixels": c, "by": "caller", "sure": 1.0,
                                 "at": [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max()) + 1, int(y0 + ys.max()) + 1]})
            a, b = (q["name"], p["name"]) if pf >= qf else (p["name"], q["name"])
            before[b].add((a, abs(pf - qf)))
    out, left = [], list(names)
    while left:
        # The part that covers the least of what is still to be laid down goes next.
        cost = {n: sum(w for a, w in before[n] if a in left) for n in left}
        n = min(left, key=lambda k: (cost[k], names.index(k)))
        out.append(n)
        left.remove(n)
    pos = {n: i for i, n in enumerate(out)}
    wrong = sorted((m for m in meet if pos[m["front"]] < pos[m["behind"]]), key=lambda r: -r["pixels"])
    return out, meet, wrong


def bury(parts, names, near=.0002):
    """A part that stands in another or runs through it (a post in the ground, hay between slats) shows only what comes
    out: where a layer laid lower is truly nearer, the upper one is cut. Returns the pixels cut per part."""
    by, cut = {p["name"]: p for p in parts}, {}
    for i, n in enumerate(names):
        p = by[n]
        keep = np.ones_like(p["a"])
        for m in names[:i]:
            q = by[m]
            x0, y0 = max(p["box"][0], q["box"][0]), max(p["box"][1], q["box"][1])
            x1, y1 = min(p["box"][2], q["box"][2]), min(p["box"][3], q["box"][3])
            if x0 >= x1 or y0 >= y1:
                continue
            sp = (slice(y0 - p["box"][1], y1 - p["box"][1]), slice(x0 - p["box"][0], x1 - p["box"][0]))
            sq = (slice(y0 - q["box"][1], y1 - q["box"][1]), slice(x0 - q["box"][0], x1 - q["box"][0]))
            zp, zq, aq = p["z"][sp], q["z"][sq], q["a"][sq]
            hit = (zp - zq > near * np.minimum(zp, zq)) & (aq > .02) & (p["a"][sp] > .02)
            keep[sp] = np.where(hit, np.minimum(keep[sp], 1 - aq), keep[sp])
        c = int(((keep < .5) & (p["a"] > .5)).sum())
        if c:
            cut[n] = c
            old = p["a"]
            p["a"] = (old * keep).astype(old.dtype)
            p["r"]["full_a"], p["r"]["lit_a"] = old, p["a"]
    return cut


def dress(style, grade, r, mode, box, fields, focal, ink):
    """One layer's display colour without grain, and coverage. `mode` says in which light."""
    a = r["lit_a"].astype(np.float32)
    a = np.where(a > .996, 1, np.where(a < .004, 0, a)).astype(np.float32)
    whole = r.get("full_a", r["lit_a"]).astype(np.float32)
    c = look.tone(look.straight(r[f"{mode}_rgb"].astype(np.float32), whole), **grade)
    sl = (slice(box[1], box[3]), slice(box[0], box[2]))
    if style == "flat":
        z, nor = r["lit_z"], r["lit_nor"].astype(np.float32)
        alb = look.straight(r.get(f"{mode}_alb", r["lit_alb"]).astype(np.float32), whole)
        c = look.flat(c, alb, a, z, nor * whole[..., None], focal, 1, **ink)
    elif style == "painted":
        c = look.paint(c, a, fields["relief"][sl], fields["ang"][sl], 5, **ink)
        a = look.ragged(a, fields["edge"][sl])
    return np.clip(c, 0, 1), a


def grain(c, g):
    return np.clip(c + g[..., None] * (.4 + .6 * (1 - np.abs(2 * c.mean(-1, keepdims=True) - 1))), 0, 1)


FAINT = .03  # light that all things together take from a wide surface; it is nobody's shadow


def shadows(clean, lit, a, r, box, loose, close=None, thing=lambda n: n, most=4):
    """{caster: RGBA of a Multiply layer} that turns the clean surface into the lit one. Whose shadow a pixel is comes
    from the small pictures with one caster each, how dark it is from the full ones. The fine dark line where two things
    touch is lost in the small ones: what they do not explain goes to the caster that lies right there (`close`)."""
    names = [k[5:] for k in r if k.startswith("cast_") and k[5:] in loose and (r[k] > .16).sum() >= 5]  # fainter ones only dim the sky's light a little
    if not names:
        return {}
    k = (np.minimum(lit, clean) + .012) / (clean + .012)
    k = np.stack([ndimage.median_filter(k[..., i], 3) for i in range(3)], -1)
    k = 1 - np.maximum(0, 1 - k - FAINT) / (1 - FAINT)
    x0, y0, x1, y1 = r["small_box"]
    scale = r["small"][2] / 100
    yy, xx = np.mgrid[box[1]:box[3], box[0]:box[2]].astype(np.float32)
    mx, my = ((xx + .5) * scale - x0 - .5).astype(np.float32), ((yy + .5) * scale - y0 - .5).astype(np.float32)
    share, plain = {}, {}
    for n in names:
        e = r[f"cast_{n}"].astype(np.float32)
        plain[n] = cv2.remap(np.where(e > .06, e, 0), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        e = np.where(e > .025, e, 0) + .03 * ndimage.gaussian_filter(e, 2.5) + .003 * ndimage.gaussian_filter(e, 9)
        share[n] = cv2.remap(e, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    need = -np.log(np.maximum(k.mean(-1), .004))
    here = {n: ndimage.gaussian_filter(close(n), 5) if close else np.zeros(k.shape[:2], np.float32) for n in names}
    lies = sum(here.values())
    # the small pictures speak in light, the layer in tones of the picture: how the one goes with the other is read where
    # nothing touches
    much = sum(share.values())
    free = (much > .1) & (lies < .02) & (a > .9)
    slope = float(np.clip(np.median(need[free] / much[free]), .3, 1.2)) if free.sum() > 200 else .55
    said = {n: 1.1 * slope * plain[n] for n in names}
    tint = -np.log(np.maximum(k, .004))[free].mean(0) if free.sum() > 200 else np.ones(3)
    tint = (tint / max(tint.mean(), 1e-6)).astype(np.float32)
    rest = np.maximum(need - sum(said.values()), 0)
    tight = (rest > 0) & (lies > .02)
    for n in names:
        share[n] = np.where(tight, said[n] + rest * here[n] / np.maximum(lies, 1e-6), share[n])
    much = sorted(names, key=lambda n: -float((share[n] / (sum(share.values()) + 1e-7) * need * a).sum()))
    for n in much[most:]:  # a weak one goes with the strongest of its own thing, or thirty pieces of one coat make thirty shadows
        to = next((m for m in much[:most] if thing(m) == thing(n)), None)
        if to:
            share[to] = share[to] + share.pop(n)
            said[to], here[to] = said[to] + said[n], here[to] + here[n]
    names = [n for n in names if n in share]
    total = sum(share.values()) + 1e-7
    out = {}
    deep = np.log(np.maximum(k, .004))
    left_over = np.minimum(deep + sum(said[n] for n in names)[..., None] * tint, 0)
    for n in names:
        # in the dark under a thing all colour of the darkness is that thing's own
        own = left_over * (here[n] / np.maximum(sum(here[m] for m in names), 1e-6))[..., None] - said[n][..., None] * tint
        t = np.exp(np.where(tight[..., None], own, deep * (share[n] / total)[..., None]))
        d = 1 - t.min(-1)
        if (d * a > .1).sum() < 50:
            continue
        d = np.where(d * a > .008, d, 0)
        c = np.where(d[..., None] > 0, (t - 1 + d[..., None]) / np.maximum(d[..., None], 1e-4), 0)
        out[n] = np.rint(np.dstack([np.clip(c, 0, 1), d * a]) * 255).astype(np.uint8)
    return out


def flat_place(z, dark, box, focal, W, H):
    """The rectangle, as four picture points and its size in metres, of the flat place a shadow falls on; None when the
    receiver is not flat there."""
    ys, xs = np.nonzero((dark > .1) & np.isfinite(z) & (z < FAR / 2))
    if len(ys) < 60:
        return None
    k = np.linspace(0, len(ys) - 1, min(4000, len(ys))).astype(int)
    d = z[ys[k], xs[k]].astype(float)
    p = np.c_[(xs[k] + box[0] + .5 - W / 2) / focal * d, (ys[k] + box[1] + .5 - H / 2) / focal * d, d]
    rng = np.random.default_rng(3)
    best = None
    for _ in range(160):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        on = np.abs((p - a) @ n) < .004 + .006 * d
        if best is None or on.sum() > best.sum():
            best = on
    if best is None or best.mean() < .7:
        return None
    q = p[best]
    o = q.mean(0)
    n = np.linalg.svd(q - o, full_matrices=False)[2][2]
    if abs(n @ (o / np.linalg.norm(o))) < .02:  # seen from its edge
        return None
    u = np.cross(n, [0, 1.0, 0]) if abs(n[1]) < .8 else np.cross(n, [0, 0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    s, t = (q - o) @ u, (q - o) @ v
    c = np.array([o + a * u + b * v for a, b in ((s.min(), t.min()), (s.max(), t.min()), (s.max(), t.max()), (s.min(), t.max()))])
    if (c[:, 2] < .05).any():
        return None
    quad = np.c_[c[:, 0] / c[:, 2] * focal + W / 2, c[:, 1] / c[:, 2] * focal + H / 2]
    size = [float(np.ptp(s)), float(np.ptp(t))]
    if min(size) < .01:
        return None
    return {"plane": [[round(float(x), 2) for x in w] for w in quad], "size": [round(x, 4) for x in size]}


def moved_truth(parts, work, dest, W, H, grade):
    """truth/moved/PART.npz: how dark each clean surface is once that joint has turned, measured in the render of it."""
    clean, lit, near, who = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32), np.full((H, W), np.inf, np.float32), np.full((H, W), -1, np.int16)
    for i, p in enumerate(parts):
        x0, y0, x1, y1 = p["box"]
        c = p["r"].get("clean_rgb", p["r"]["lit_rgb"]).astype(np.float32)
        m = (p["a"] > .97) & (p["z"] < near[y0:y1, x0:x1])
        lit[y0:y1, x0:x1][m] = p["r"]["lit_rgb"][m]
        clean[y0:y1, x0:x1][m], near[y0:y1, x0:x1][m], who[y0:y1, x0:x1][m] = c[m], p["z"][m], i
    (dest / "truth/moved").mkdir(exist_ok=True)
    for f in sorted((work / "raw").glob("moved.*.npz")):
        r = np.load(f)
        h, w = r["z"].shape
        c, z, k = clean[:2 * h:2, :2 * w:2], near[:2 * h:2, :2 * w:2], who[:2 * h:2, :2 * w:2]
        gone = [i for i, p in enumerate(parts) if p["name"] in set(r["family"].tolist())]
        # seen in both, and not the thing that turned
        same = (np.abs(r["z"] - z) < .012 * z) & ~np.isin(k, gone) & (k >= 0) & (c.mean(-1) > .01)
        c = look.tone(c, **grade).mean(-1)

        def dark(q):
            return np.where(same, 1 - (look.tone(q, **grade).mean(-1) + .01) / (c + .01), 0).clip(0, 1).astype(np.float16)
        np.savez_compressed(dest / "truth/moved" / f"{f.name.split('.')[1]}.npz", dark=dark(r["rgb"].astype(np.float32)),
                            rest=dark(lit[:2 * h:2, :2 * w:2]), seen=same, value=r["value"])


def main(work, dest):
    work, dest = Path(work), Path(dest)
    doc = json.loads((work / "raw/scene.json").read_text())
    twice = {r["name"] for r in doc["parts"]} & {g for r in doc["parts"] for g in r["group"]}
    for r in doc["parts"]:  # a folder and a layer of one name would be taken for each other
        r["group"] = [g + "_whole" if g in twice else g for g in r["group"]]
    doc["groups"] = {g + "_whole" if g in twice else g: v for g, v in doc.get("groups", {}).items()}
    W, H = doc["size"]
    style, grade = doc["style"], {k: v for k, v in doc["grade"].items() if k in ("exposure", "warm", "contrast", "sat")}
    parts = []
    for row in doc["parts"]:
        f = work / "raw" / f"{row['name']}.npz"
        if f.exists():
            r = {k: v for k, v in np.load(f).items() if k.startswith("lit_")}
            if (r["lit_a"] > .5).sum() < 12 and row["box"] != [0, 0, W, H]:
                continue
            g = work / "raw" / f"{row['name']}.clean.npz"
            if g.exists():
                q = dict(np.load(g))
                r["clean_rgb"] = q.pop("rgb")
                if "box" in q:
                    r["small_box"] = q.pop("box")
                r.update(q)
            parts.append({**row, "r": r, "a": r["lit_a"], "z": np.where(r["lit_z"] > FAR, FAR, r["lit_z"])})
    names, meet, wrong = order(parts)
    buried = bury(parts, names)
    fields = {}
    if style == "photo":
        fields["grain"] = look.grain((H, W), 3, .011)
    elif style == "painted":
        fields["relief"], fields["ang"] = look.strokes((H, W), 5, 13, 2.6)
        fields["edge"] = look.noise((H, W), 3.2, 9)
    by = {p["name"]: p for p in parts}
    focal = doc.get("focal_px") or next(p["joint"]["true"]["focal_px"] for p in parts if p.get("joint"))
    ls = layerset.LayerSet(W, H, profile="scene", background="transparent",
                           source={"kind": "blender", "scene": doc["scene"], "licence": "CC0-1.0"})
    inv = lambda z: 1 / np.maximum(z, 1e-3)
    solid = [p["z"][(p["a"] > .5) & (p["z"] < FAR)] for p in parts]
    near = max(float(inv(np.percentile(s, .5))) for s in solid if s.size)
    rows, exact = [], {}
    if dest.exists():
        for sub in ("layers", "masks", "depth", "truth"):
            for old in (dest / sub).rglob("*.*"):
                old.unlink()
    for sub in ("lit", "depth"):
        (dest / "truth" / sub).mkdir(parents=True, exist_ok=True)
    full = lambda x, box, fill=0: put(x, box, (H, W), fill)
    z = 0
    lowest = np.full((H, W), np.inf, np.float32)
    floor = np.zeros((H, W), np.float32)
    for p in parts:
        if p["role"] == "scene":
            v = floor[p["box"][1]:p["box"][3], p["box"][0]:p["box"][2]]
            np.maximum(v, p["a"], out=v)
    if (floor < .99).any():  # a crack or an opening behind which nothing was built: a dark room, so that it never shows a hole
        dark = np.zeros((H, W, 4), np.uint8)
        dark[:] = 38, 33, 30, 255
        ls.add("backdrop", dark, z=-1, role="background", depth=np.zeros((H, W), np.uint16))
        Image.fromarray(dark).save(dest / "truth/lit/backdrop.png")
        rows.append({"name": "backdrop", "say": "darkness behind everything", "role": "scene", "of": None, "parent": None, "depth": [0, 0]})
    for n in names:
        p = by[n]
        r, box = p["r"], p["box"]
        ink = {}
        if style == "flat":
            ink = dict(doc["grade"].get("ink", {}), **doc["grade"].get("inks", {}).get(n, {}))
        elif style == "painted":
            ink = dict(doc["grade"].get("brush", {}), **doc["grade"].get("brushes", {}).get(n, {}))
        lit, a = dress(style, grade, r, "lit", box, fields, focal, ink)
        if p["a"].min() > .99:  # a sky has no edge that a brush could move
            a = np.ones_like(a)
        clean = dress(style, grade, r, "clean", box, fields, focal, ink)[0] if "clean_rgb" in r else lit
        # what lies inside a lower layer, a sleeve's end in the shoulder, got no light at all; in the stack it lies on top and
        # must look like the cloth beside it
        low = lowest[box[1]:box[3], box[0]:box[2]]
        inside = (low < p["z"] - .0002) & (p["a"] > .02)
        lit = np.where(inside[..., None], clean, lit)
        np.minimum(low, np.where(p["a"] > .5, p["z"], np.inf), out=low)

        def close(c):
            f = full((by[c]["a"] > .5).astype(np.float32), by[c]["box"])
            return f[box[1]:box[3], box[0]:box[2]]
        dark = {c: v for c, v in shadows(clean, lit, a, r, box, {k for k, v in by.items() if v["role"] != "scene"}, close, lambda c: (by[c]["group"] or [c])[0]).items()}
        if style == "photo":
            g = fields["grain"][box[1]:box[3], box[0]:box[2]]
            clean, lit = grain(clean, g), grain(lit, g)
        a8 = np.rint(a * 255).astype(np.uint8)
        q = lambda c: np.where(a8[..., None] > 0, np.rint(c * 255), 0).astype(np.uint8)
        rgba = full(np.dstack([q(clean), a8]), box)
        dep = full(np.where(a > .02, p["z"], np.inf).astype(np.float32), box, np.inf)
        d16 = np.rint(np.clip(inv(np.where(np.isfinite(dep), dep, FAR)) / near, 0, 1) * 65535).astype(np.uint16)
        seen = d16[rgba[..., 3] > 127] / 65535
        span = [round(float(v), 4) for v in (np.percentile(seen, 2), np.percentile(seen, 98))] if seen.size else [0, 0]
        rows.append(tree_row(p, span))
        ls.add(n, rgba, group=p["group"], z=z, role=layer_tree.layer_role(p["role"], has_parent=bool(p["parent"])), depth=d16)
        z += 1
        f = work / "raw" / f"{n}.back.npz"
        if f.exists():
            ls.add(f"{n}_back_face", behind(np.load(f), p["joint"]["plane"], (style, grade, fields, focal, {**ink, "canvas": (H, W)})), group=p["group"], z=z - .5,
                   role="element", visible=False, depth=d16)
            rows[-1]["faces"] = {"back": f"{n}_back_face"}
        Image.fromarray(full(np.dstack([q(lit), a8]), box), "RGBA").save(dest / f"truth/lit/{n}.png")
        np.savez_compressed(dest / f"truth/depth/{n}.npz", depth=dep.astype(np.float32))
        if p.get("joint"):
            exact[n] = p["joint"]["true"]
        for c, v in sorted(dark.items(), key=lambda q: names.index(q[0])):
            m = f"shadow_{c}_on_{n}"[:62]
            ls.add(m, full(v, box), group=by[c]["group"], z=z, role="shadow", blend="multiply", depth=np.where(full(v, box)[..., 3] > 0, d16, 0))
            z += 1
            rows.append({"name": m, "say": f"shadow of the {by[c]['title']} on the {p['title']}", "role": "shadow", "of": c, "parent": n,
                         "over": [n], "depth": span, **(flat_place(p["z"], v[..., 3] / 255, box, focal, W, H) or {})})
    vis, hidden = ls.visible_masks(), ls.hidden_masks()
    owner = np.full((H, W), 65535, np.uint16)
    best = np.zeros((H, W), np.float32)
    for i, layer in enumerate(ls.ordered()):
        hid = (hidden[layer.name] | (not layer.visible)) & (layer.alpha > 0)
        layer.completed = hid
        if hid.any():
            layer.made, layer.ways = hid.astype(np.uint8), [{"way": "truth", "engine": "blender", "seed": 7, "why": "rendered with nothing in front"}]
        if layer.role != "shadow" and layer.visible:
            m = vis[layer.name] > best
            owner[m], best[m] = i, vis[layer.name][m]
    have = {r["name"] for r in rows}
    for r in list(rows):
        if r["parent"] not in have:
            r["parent"] = None
        gs = by[r["name"]]["group"] if r["name"] in by else []
        for i, g in enumerate(gs):
            if g not in have:
                have.add(g)
                rows.append({"name": g, "say": g.removesuffix("_whole").replace("_", " "), "role": doc.get("groups", {}).get(g, "object"),
                             "of": gs[i - 1] if i else None, "parent": None})
    for t in doc.get("twins", []):
        for r in rows:
            if r["name"] in t["names"]:
                r["twins"] = t
    for r in rows:
        r["over"] = [n for n in r.get("over", []) if n in have]
        if r["name"] in by or r["role"] == "shadow":
            layer = ls.get(r["name"])
            r["box"], r["area"] = layer.bbox(), int((layer.alpha > 127).sum())
        for k in [k for k in ("of", "over") if not r.get(k)]:
            r.pop(k)
    ls.tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "picture": [0, 0, W, H],
               "camera": {"focal_px": round(focal, 2), "by": "caller"}, "parts": rows,
               "orders": [{k: v for k, v in m.items() if k != "pixels"} for m in meet if m["pixels"] > 8 and m not in wrong], "questions": []}
    if doc.get("light"):
        ls.tree["light"] = doc["light"]
    for t in doc.get("twins", []):
        t["step"] = clockwise(ls, t)
    for r in rows:
        if (r.get("motion") or {}).get("kind") == "hinge":
            r["motion"]["range"] = before_edge(ls.tree, r)
    ls.save(dest)
    faults = layer_tree.problems(ls.tree, ls) + ls.validate()
    pic = ls.composite()
    Image.fromarray(pic[..., :3]).save(dest / "picture.png")
    Image.fromarray(owner).save(dest / "truth/owner.png")
    rep = {"scene": doc["scene"], "title": doc["title"], "style": style, "size": [W, H], "parts": len(names), "shadows": sum(r["role"] == "shadow" for r in rows), "shadow_planes": sum(r["role"] == "shadow" and "plane" in r for r in rows),
           "joints": sum(1 for p in parts if p.get("joint")), "opaque": bool((pic[..., 3] == 255).all()), "faults": faults[:20],
           "order_conflicts": wrong[:12], "conflict_pixels": sum(w["pixels"] for w in wrong), "buried_pixels": buried}
    f = work / "raw/direct.npz"
    if f.exists() and style == "photo":
        c8 = np.rint(grain(look.tone(np.load(f)["rgb"], **grade), fields["grain"]) * 255)
        diff = np.abs(c8 - pic[..., :3]).max(-1)
        rep["one_shot"] = {"mean": round(float(diff.mean()), 3), "over_24": round(float((diff > 24).mean()), 5)}
        Image.fromarray(c8.astype(np.uint8)).save(dest / "truth/one_shot.png")
        Image.fromarray(np.clip(diff * 4, 0, 255).astype(np.uint8)).save(work / "one_shot_diff.png")
    rep["hidden_share"] = {l.name: round(float(l.completed.sum() / max(1, (l.alpha > 0).sum())), 3) for l in ls.ordered()}
    moved_truth(parts, work, dest, W, H, grade)
    rep["lifted"] = lifted(ls, work, style, grade)
    (dest / "truth/facts.json").write_text(json.dumps(rep, indent=1))
    (dest / "truth/axes.json").write_text(json.dumps(exact, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("hidden_share", "order_conflicts", "buried_pixels")}, indent=1))


def behind(r, plane, how):
    """The other side of a leaf laid into the place of its drawn side."""
    style, grade, fields, focal, ink = how
    H, W = next(iter(fields.values())).shape[:2] if fields else how[-1]["canvas"]
    box = [int(v) for v in r["box"]]
    c, a = dress(style, grade, {k: r[k] for k in r.files}, "lit", box, fields, focal, {k: v for k, v in ink.items() if k != "canvas"})
    m = cv2.getPerspectiveTransform(np.float32(r["plane"] - [box[0], box[1]]), np.float32(plane))
    q = cv2.warpPerspective(np.dstack([c * a[..., None], a]).astype(np.float32), m, (W, H), flags=cv2.INTER_AREA)
    return np.rint(np.dstack([q[..., :3] / np.maximum(q[..., 3:], 1e-3), q[..., 3]]).clip(0, 1) * 255).astype(np.uint8)


def clockwise(ls, twins):
    """The step with the sign that brings the first twin onto the second as seen."""
    a, b = ([float(v.mean()) for v in np.nonzero(ls.get(n).alpha > 127)[::-1]] for n in twins["names"][:2])
    parts = {r["name"]: r for r in ls.tree["parts"]}
    k = twins["names"][0]
    while k and not parts[k].get("motion"):
        k = parts[k]["parent"]
    if not k:
        return twins["step"]
    go = lambda s: float(np.hypot(*(layer_motion.points(ls.tree, twins["names"][0], {k: s}, np.array([a]))[0] - b)))
    return min((twins["step"], -twins["step"]), key=go)


def before_edge(tree, row, step=.5, least=.16):
    """The part of a hinge's range that can be shown. Without a drawn back it ends where the leaf has become narrower than
    `least` of its true width. When something stands out from the leaf, a knob that was seen from the side, it also ends
    where the leaf is drawn out to more than 1.7 times its width."""
    back = bool(row.get("faces"))
    carries = any(r.get("parent") == row["name"] and r["role"] != "shadow" for r in tree["parts"])
    plane = np.array(row["motion"]["plane"], float)

    def wide(v):
        p = layer_motion.points(tree, row["name"], {row["name"]: v}, plane)
        d = p[[2, 3]] - p[[1, 0]]
        side = p[1] - p[0]
        return abs(side[0] * d.mean(0)[1] - side[1] * d.mean(0)[0]) / (side @ side)
    long = row["motion"]["size"][1] / row["motion"]["size"][0]
    rest, out = wide(0), []
    for end in row["motion"]["range"]:
        v = 0.0
        while abs(v) < abs(end):
            w = v + np.sign(end) * min(step, abs(end) - abs(v))
            try:
                q = wide(w)
            except ValueError:
                break
            front = layer_motion.facing(tree, row["name"], {row["name"]: w}) == "front"
            if not back and (not front or q < least * long) or carries and front and q > 1.7 * rest:
                break
            v = w
        out.append(round(float(v), 2))
    return out


def lifted(ls, work, style, grade):
    """Every thing taken away once with its shadows, beside a small render of the same: the sheet to look at, and for
    photographs the mean difference where something changed."""
    import layer_move

    s = layer_move.Stack(ls, ls.tree)
    cells, out = [], {}
    for t, members in s.things().items():
        f = work / "raw" / f"without.{t.removesuffix('_whole')}.npz"
        if s.still(t, members) or not f.exists():
            continue
        gone = s.gone(members)
        full = s.stack({}, [0, 0, s.w, s.h], drop=gone)
        im = full[..., :3] + (1 - full[..., 3:]) * [1, 0, 1]
        true = look.tone(np.load(f)["rgb"], **grade)
        h, w = true.shape[:2]
        im = cv2.resize(im.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        was = cv2.resize(s.rest()[..., :3], (w, h), interpolation=cv2.INTER_AREA)
        near = np.abs(was - im).max(-1) > .03
        if style == "photo" and near.any():
            out[t] = {"mean": round(float(np.abs(im - true).max(-1)[near].mean() * 255), 2),
                      "darker_40": round(float(((true - im).max(-1)[near] > 40 / 255).mean()), 4)}
        cells.append((t, im, true))
    if cells:
        h, w = cells[0][1].shape[:2]
        n = 3
        page = Image.new("RGB", (n * (2 * w + 14), -(-len(cells) // n) * (h + 24)), (245, 243, 238))
        d = ImageDraw.Draw(page)
        for i, (t, im, true) in enumerate(cells):
            x, y = i % n * (2 * w + 14), i // n * (h + 24)
            d.text((x + 4, y + 5), f"without {t}: layers, render", (20, 20, 20))
            for j, q in enumerate((im, true)):
                page.paste(Image.fromarray(np.rint(np.clip(q, 0, 1) * 255).astype(np.uint8)), (x + j * w, y + 22))
        page.save(work / "lifted.png")
    return out


def put(x, box, shape, fill=0):
    out = np.full(shape + x.shape[2:], fill, x.dtype)
    out[box[1]:box[3], box[0]:box[2]] = x
    return out


if __name__ == "__main__":
    main(*sys.argv[1:3])
