"""Planted defects and benign controls for the generate bench, made from stored renders.

A plant is a known-bad copy of a real render that only one check should catch (`targets`); a control is a harmless copy
(lossy re-encode, faint grain, a small gain, a 2 px shift) that every check must pass. Both are made on CPU from the render store
(`suite.RenderStore`); a source that already fails the targeted check, or a control source that fails any check, is `skipped`
and counts nowhere. Generic transforms only; nothing is drawn from a brief's subject.
"""
from __future__ import annotations

import hashlib
import io
import time

import cv2
import numpy as np
from PIL import Image

import gembed
import gmetrics
import gbriefs
from gbriefs import STYLES

BENIGN = ("jpeg90", "faint_grain", "gain3", "shift2")
import os
STYLE_CONTROLS = int(os.environ.get("GEN_STYLE_CONTROLS", "10"))  # extra control sources per style group


def _rng(uid: str):
    return np.random.default_rng(int(hashlib.sha1(uid.encode()).hexdigest()[:8], 16))


def _bg_colour(rgb, brief=None):
    bd = gmetrics.backdrop(rgb, thick=bool(brief) and brief["style"] in gmetrics.THIN)
    s = gmetrics.small(rgb, gmetrics.WORK)
    r = gmetrics.ring(*s.shape[:2])
    return np.median(s[r], axis=0).astype(np.uint8), bd


def _full_mask(bd, shape):
    return cv2.resize(bd["mask"].astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


# ---- transforms: (rgb, brief, rng, strength) -> rgb

def p_resize(rgb, brief, rng, k):
    h, w = rgb.shape[:2]
    return cv2.resize(rgb, (int(w * k) // 16 * 16, int(h * k) // 16 * 16), interpolation=cv2.INTER_AREA)


def p_solid(rgb, brief, rng, noise):
    level = int(rng.integers(80, 200))
    return np.clip(np.full(rgb.shape, level, np.float32) + rng.normal(0, noise, rgb.shape), 0, 255).astype(np.uint8)


def p_blur(rgb, brief, rng, frac):
    return cv2.GaussianBlur(rgb, (0, 0), frac * max(rgb.shape[:2]))


def p_noise(rgb, brief, rng, sigma):
    return np.clip(rgb.astype(np.float32) + rng.normal(0, sigma, rgb.shape), 0, 255).astype(np.uint8)


def p_dark_bg(rgb, brief, rng, level):
    bg, bd = _bg_colour(rgb, brief)
    m = _full_mask(bd, rgb.shape)
    out = rgb.copy()
    out[~m] = (level, level, level + 6)
    return out


def p_busy_bg(rgb, brief, rng, cell):
    bg, bd = _bg_colour(rgb, brief)
    m = cv2.dilate(_full_mask(bd, rgb.shape).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    h, w = rgb.shape[:2]
    pat = rng.integers(0, 255, (h // cell + 1, w // cell + 1, 3), np.uint8)
    pat = cv2.resize(pat, (w + cell, h + cell), interpolation=cv2.INTER_NEAREST)[:h, :w]
    out = rgb.copy()
    out[~m] = pat[~m]
    return out


def p_to_edge(rgb, brief, rng, side):
    """Roll the picture so the subject touches an edge (a cropped framing)."""
    _, bd = _bg_colour(rgb, brief)
    m = _full_mask(bd, rgb.shape)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return rgb
    h, w = rgb.shape[:2]
    dx = -int(xs.min()) if side in ("left", "both") else int(w - 1 - xs.max())
    dy = -int(ys.min()) if side == "top" else 0
    return np.roll(rgb, (dy, dx), axis=(0, 1))


def p_zoom(rgb, brief, rng, f):
    h, w = rgb.shape[:2]
    ch, cw = int(h * f), int(w * f)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(rgb[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_CUBIC)


def p_shrink(rgb, brief, rng, k):
    bg, _ = _bg_colour(rgb, brief)
    h, w = rgb.shape[:2]
    out = np.empty_like(rgb)
    out[:] = bg
    sh, sw = int(h * k), int(w * k)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    y0, x0 = (h - sh) // 2, (w - sw) // 2
    out[y0:y0 + sh, x0:x0 + sw] = small
    return out


def p_duplicate(rgb, brief, rng, k):
    """Two half-width copies side by side on the backdrop colour: a second subject of the same size."""
    bg, _ = _bg_colour(rgb, brief)
    h, w = rgb.shape[:2]
    out = np.empty_like(rgb)
    out[:] = bg
    sw, sh = w // 2, int(h * 0.5)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    y0 = (h - sh) // 2
    out[y0:y0 + sh, :sw] = small
    out[y0:y0 + sh, w - sw:] = small
    return out


def p_hue(rgb, brief, rng, deg):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.int32)
    hsv[..., 0] = (hsv[..., 0] + int(deg / 360.0 * 255)) % 256
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)


def p_grey(rgb, brief, rng, _):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.repeat(g[..., None], 3, axis=2)


def p_stretch(rgb, brief, rng, k):
    """Stretch the width a few per cent and crop back: a lattice that drifts across the picture."""
    h, w = rgb.shape[:2]
    return cv2.resize(rgb, (int(w * k), h), interpolation=cv2.INTER_NEAREST)[:, :w]


def p_gradient(rgb, brief, rng, amp):
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    field = (x / w * 0.7 + y / h * 0.3 - 0.5) * 2 * amp
    return np.clip(rgb.astype(np.float32) + field[..., None], 0, 255).astype(np.uint8)


def p_texture(rgb, brief, rng, amp):
    h, w = rgb.shape[:2]
    field = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.5)
    field = field / max(float(field.std()), 1e-6) * amp
    return np.clip(rgb.astype(np.float32) + field[..., None], 0, 255).astype(np.uint8)


def p_darken_paper(rgb, brief, rng, k):
    return np.clip(rgb.astype(np.float32) * k, 0, 255).astype(np.uint8)


def p_tint(rgb, brief, rng, alpha):
    tint = np.array([255, 190, 110], np.float32)
    return np.clip(rgb.astype(np.float32) * (1 - alpha) + (rgb.astype(np.float32) / 255.0) * tint * alpha, 0, 255).astype(np.uint8)


def p_erase_ink(rgb, brief, rng, k):
    return cv2.dilate(rgb, np.ones((k, k), np.uint8))


def p_light_bg(rgb, brief, rng, level):
    """Replace the (dark) backdrop with a light one: the opposite of `p_dark_bg`."""
    bg, bd = _bg_colour(rgb, brief)
    m = _full_mask(bd, rgb.shape)
    out = rgb.copy()
    out[~m] = (level, level, level - 6)
    return out


def p_colourise(rgb, brief, rng, amount):
    """Push the picture toward saturated colour: a mono pencil or ink picture that is not mono."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    h, w = rgb.shape[:2]
    hsv[..., 0] = (hsv[..., 0] + np.linspace(0, 255, w)[None, :]) % 256
    hsv[..., 1] = np.clip(hsv[..., 1] + amount, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)


def p_shade(rgb, brief, rng, depth):
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x / w - 0.5, y / h - 0.5)
    return np.clip(rgb.astype(np.float32) * (1 - depth * np.clip(r * 1.6, 0, 1))[..., None] , 0, 255).astype(np.uint8)


# check -> [(plant name, function, strength), ...]; the slots cycle through the list
PLANTS = {
    "size_exact": [("shrink90", p_resize, 0.9), ("shrink75", p_resize, 0.75)],
    "blank": [("solid", p_solid, 1.5), ("solid_grain", p_solid, 4.0)],
    "blur": [("gauss1", p_blur, 0.008), ("gauss2", p_blur, 0.014)],
    "grain": [("noise10", p_noise, 10.0), ("noise16", p_noise, 16.0)],
    "plain_bg": [("busy_cells", p_busy_bg, 24), ("busy_fine", p_busy_bg, 8)],
    "light_bg": [("dark", p_dark_bg, 25), ("dark_mid", p_dark_bg, 45)],
    "dark_bg": [("light", p_light_bg, 235), ("light_mid", p_light_bg, 200)],
    "mono_chroma": [("colourise", p_colourise, 120), ("colourise2", p_colourise, 180)],
    "framed": [("to_left_edge", p_to_edge, "left"), ("zoom", p_zoom, 0.6)],
    "subject_share": [("tiny", p_shrink, 0.22), ("tiny2", p_shrink, 0.18)],
    "single_subject": [("twin", p_duplicate, 0.5)],
    "colour_hit": [("hue120", p_hue, 120), ("hue180", p_hue, 180), ("grey", p_grey, 0)],
    "pixel_grid": [("blur", p_blur, 0.004), ("lattice_drift", p_stretch, 1.04)],
    "pixel_palette": [("gradient", p_gradient, 60), ("texture", p_texture, 10)],
    "line_paper": [("dark_paper", p_darken_paper, 0.45), ("dark_paper2", p_darken_paper, 0.3)],
    "line_colour": [("tint", p_tint, 0.7), ("tint2", p_tint, 0.9)],
    "line_ink": [("erase", p_erase_ink, 15), ("erase2", p_erase_ink, 21)],
    "line_tones": [("vignette", p_shade, 0.7), ("vignette2", p_shade, 0.9)],
    "flat_regions": [("texture", p_texture, 6), ("texture2", p_texture, 10)],
    "flat_colours": [("gradient", p_gradient, 60), ("gradient2", p_gradient, 90)],
}


def benign(name: str, rgb: np.ndarray, rng) -> np.ndarray:
    if name == "jpeg90":
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=90)
        return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    if name == "faint_grain":
        return np.clip(rgb.astype(np.float32) + rng.normal(0, 0.8, rgb.shape), 0, 255).astype(np.uint8)
    if name == "gain3":
        return np.clip(rgb.astype(np.float32) * 1.03 + 1, 0, 255).astype(np.uint8)
    if name == "shift2":
        return np.roll(rgb, (2, 2), axis=(0, 1))
    raise KeyError(name)


# ---------------------------------------------------------------- items

def _spread(pool: list[dict], key: str, n: int, check: str | None) -> list[dict]:
    """Deterministic, style- and subject-spread choice of n sources a check applies to (all checks when `check` is None)."""
    eligible = [s for s in pool if check is None or check in gmetrics.applicable(s["brief"])]
    eligible.sort(key=lambda s: hashlib.sha1(f"{key}:{s['key']}".encode()).hexdigest())
    groups: dict = {}
    for s in eligible:
        groups.setdefault((s["brief"]["style"], s["brief"]["subject"]), []).append(s)
    chosen, cycle = [], 0
    while len(chosen) < n and eligible and cycle < 50:
        for g in sorted(groups):
            if len(chosen) < n and cycle < len(groups[g]):
                chosen.append(groups[g][cycle])
        cycle += 1
    return chosen


def _row(src, variant, expect, vars_, params, **extra):
    # pixel plants run in parallel CPU workers (`zplants`); controls and wrong-subject or wrong-style swaps read SigLIP (`zlearned`, serial)
    engine = "zplants" if params.get("plant") in PLANTS else "zlearned"
    return {"case": "genbriefs/" + src["brief"]["id"], "variant": variant, "engine": engine, "expect": expect,
            "vars": {**vars_, "engine": engine}, "params": params, **extra}


def items(pool: list[dict], per_check: int, controls: int = int(os.environ.get("GEN_CONTROLS", "64"))):
    """Plant and control rows for the sources in the render store (none on a first run: rerun to add them)."""
    def vars_(src):
        b = src["brief"]
        return {"style": b["style"], "subject": b["subject"], "split": b["split"], "engine": "zplants",
                "colour": b["colour"] or "none", "canvas": "x".join(map(str, b["size"])), "wording": "plain",
                "cluster": b.get("cluster") or "none"}
    for check, kinds in PLANTS.items():
        for i, src in enumerate(_spread(pool, "plant:" + check, per_check, check)):
            name, _, strength = kinds[i % len(kinds)]
            yield _row(src, f"plant_{check}_{i:02d}_{src['brief']['id']}", "fail", vars_(src),
                       {"plant": check, "name": name, "strength": strength, "source": src["key"], "path": src["path"]},
                       targets=check)
    kinds = [("prompt_match", lambda s: s["brief"]["subject"] not in gbriefs.ROLE_SUBJECTS and s["brief"]["subject"] not in gbriefs.NO_PROMPT_MATCH),
             ("prompt_match_role", lambda s: s["brief"]["subject"] in gbriefs.ROLE_SUBJECTS),
             ("text_read", lambda s: bool(s["brief"].get("text")))]
    kinds += [(f"style_match_{st}", (lambda st: lambda s: s["brief"]["style"] == st)(st)) for st in STYLES]
    for check, keep in kinds:
        n = per_check if check.startswith(("prompt", "text")) else max(8, per_check // 2)
        for i, src in enumerate(_spread([s for s in pool if keep(s)], "plant:" + check, n, None)):
            b = src["brief"]
            # wrong subject: another noun of the same subject group; wrong style: another style of the same subject group
            donors = [d for d in pool if d["brief"]["subject"] == b["subject"] and (
                d["brief"]["noun"] != b["noun"] if check.startswith(("prompt_match", "text_read")) else d["brief"]["style"] != b["style"])]
            donors.sort(key=lambda d: hashlib.sha1(f"{check}:{src['key']}:{d['key']}".encode()).hexdigest())
            if not donors:
                continue
            d = donors[0]
            own = check if check.startswith(("prompt_match", "text_read")) else f"style_match_{d['brief']['style']}"
            yield _row(src, f"plant_{check}_{i:02d}_{b['id']}", "fail", vars_(src),
                       {"plant": check, "name": "swap", "swap": True, "source": d["key"], "path": d["path"],
                        "donor_brief": d["brief"]["id"], "own": own}, targets=check)
    refs = [s for s in pool if s.get("ref")]
    for i, src in enumerate(_spread(refs, "plant:ref_match", per_check, None)):
        donors = sorted((d for d in refs if d["brief"]["noun"] != src["brief"]["noun"]),
                        key=lambda d: hashlib.sha1(f"ref:{src['key']}:{d['key']}".encode()).hexdigest())
        if donors:
            yield _row(src, f"plant_ref_match_{i:02d}_{src['brief']['id']}", "fail", vars_(src),
                       {"plant": "ref_match", "name": "other_reference", "ref_swap": True, "source": src["key"],
                        "path": src["path"], "ref": src["ref"], "other_ref": donors[0]["ref"]}, targets="ref_match")
    chosen = _spread(pool, "control", controls, None)
    # every style also gets its own controls, so a style's checks have a clean pool of their own (a raw render that really fails
    # a style check is not a control for it: the row keeps only the checks its source passed)
    seen = {s["key"] for s in chosen}
    for st in STYLES:
        for src in _spread([s for s in pool if s["brief"]["style"] == st and s["key"] not in seen], "control:" + st, STYLE_CONTROLS * (3 if st == "pixel_art" else 1), None):
            chosen.append(src)
    for i, src in enumerate(chosen):
        for name in BENIGN:
            yield _row(src, f"control_{name}_{i:03d}_{src['brief']['id']}", "pass", vars_(src),
                       {"control": name, "source": src["key"], "path": src["path"], **({"ref": src["ref"]} if src.get("ref") else {})},
                       role="control")


def _extra(rgb_or_path, brief, key, ref=None):
    """prompt_match, style_match and (given a reference) ref_match of one image (a path, or an in-memory array) against a brief."""
    emb = gembed.image_embeddings([rgb_or_path]) if isinstance(rgb_or_path, str) else gembed.array_embeddings([rgb_or_path])
    out = gembed.extra_checks([None], [brief], [key], embs=emb, sources=[rgb_or_path])[0]
    if ref:
        cand = gembed.raw_embeddings([rgb_or_path]) if isinstance(rgb_or_path, str) else gembed.array_embeddings([rgb_or_path], raw=True)
        out.append(gembed.ref_check(cand[0], gembed.raw_embeddings([ref])[0]))
    return out


def run(items_list, ctx, score_image, store):
    """Score each plant and control; yields (item, result). A source that fails what the row needs is skipped."""
    for item in items_list:
        t0 = time.perf_counter()
        p = item["params"]
        brief = ctx["cases"][item["case"]]["brief"]
        if p.get("ref_swap"):
            cand = gembed.raw_embeddings([p["path"]])[0]
            if not gembed.ref_check(cand, gembed.raw_embeddings([p["ref"]])[0])["pass"]:
                yield item, {"checks": [], "skipped": True, "why": "render fails its own reference", "seconds": 0.0}
                continue
            yield item, {"checks": [gembed.ref_check(cand, gembed.raw_embeddings([p["other_ref"]])[0])],
                         "seconds": round(time.perf_counter() - t0, 4)}
            continue
        if p.get("swap"):
            # a wrong-subject or wrong-style image presented for this brief: the donor's own render must pass its own brief
            donor = ctx["cases"]["genbriefs/" + p["donor_brief"]]["brief"]
            own = {c["name"]: c["pass"] for c in _extra(p["path"], donor, p["source"])}
            if not own.get(p["own"]):
                yield item, {"checks": [], "skipped": True, "why": "donor fails its own brief", "seconds": 0.0}
                continue
            yield item, {"checks": [c for c in _extra(p["path"], brief, p["source"]) if c["name"] == p["plant"]],
                         "seconds": round(time.perf_counter() - t0, 4)}
            continue
        rgb = np.asarray(Image.open(p["path"]).convert("RGB"))
        learned = item["engine"] == "zlearned"
        base = gmetrics.score(rgb, brief) + (_extra(p["path"], brief, p["source"], p.get("ref")) if learned else [])
        rng = _rng(item["uid"])
        if "plant" in p:
            target = p["plant"]
            base_ok = {c["name"]: c["pass"] for c in base}
            if target not in base_ok or not base_ok[target]:
                yield item, {"checks": [], "skipped": True, "why": "source fails the targeted check", "seconds": 0.0}
                continue
            fn = {n: f for n, f, _ in PLANTS[target]}[p["name"]]
            out = fn(rgb, brief, rng, p["strength"])
            checks = gmetrics.score(out, brief)
        else:
            # a control keeps only the checks its source passed: a harmless copy must not break what the source had
            ok = {c["name"]: c["pass"] for c in base}
            if not any(ok.values()):
                yield item, {"checks": [], "skipped": True, "why": "source fails every check", "seconds": 0.0}
                continue
            var = benign(p["control"], rgb, rng)
            checks = [c for c in gmetrics.score(var, brief) + _extra(var, brief, p["source"], p.get("ref")) if ok.get(c["name"], True)]
        yield item, {"checks": checks, "seconds": round(time.perf_counter() - t0, 4)}
