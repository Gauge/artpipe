"""Scoring for the edit bench: the checks, their limits and which ones apply to which input."""
from __future__ import annotations

import numpy as np

import ecases
import emetrics as M

# Deciding checks: (op, limit, unit). Limits are what a person would reject, set against the clean controls and the
# planted defects by calibrate.py (never against engine outputs), and never loosened to pass an engine.
LIMITS = {
    "size_exact": ("<=", 0, "px"),
    "alpha_error": ("<=", 1.0, "levels"),
    "outside_changed": ("<=", 0.010, "share"),
    "backdrop_change": ("<=", 3.0, "dE76"),
    "subject_change": ("<=", 4.0, "dE76"),
    "structure_loss": ("<=", 0.06, "1-ssim"),
    "palette_drift": ("<=", 2.0, "Lab"),
    "edge_energy_dev": ("<=", 0.25, "log2"),
    "line_weight_dev": ("<=", 0.20, "log2"),
    "flat_noise": ("<=", 2.0, "levels"),
    "blockiness": ("<=", 0.60, "levels"),
    "recolour_hit": (">=", 0.75, "share"),
    "backdrop_hit": (">=", 0.85, "share"),
    "backdrop_flat": ("<=", 12.0, "levels"),
}
# Reported, never deciding: similarity to the ideal edit (a generative engine may differ from it legitimately).
ADVISORY = ("psnr_ideal", "ssim_ideal", "target_hit_hue", "outside_psnr", "aligned_margin", "aligned_outside")


def _check(name, value):
    op, lim, unit = LIMITS[name]
    return {"name": name, "value": None if value is None else round(float(value), 5), "op": op, "limit": lim, "unit": unit}


def _fact(name, value, unit="", op=">="):
    return {"name": name, "value": None if value is None else round(float(value), 4), "op": op, "limit": 0.0, "unit": unit}


def applicable(prep: dict, kind: str) -> tuple[str, ...]:
    out = ["size_exact", "alpha_error", "outside_changed", "subject_change", "structure_loss", "palette_drift",
           "edge_energy_dev", "line_weight_dev", "flat_noise", "blockiness"]
    if prep["instr"] == "recolour":
        out.append("recolour_hit")
        if prep["has_cutout"]:
            out.append("backdrop_change")
    else:
        out += ["backdrop_hit", "backdrop_flat"]
    return tuple(out)


def aligned_margin(prep: dict, out: np.ndarray, style: str | None, subject: str | None) -> dict:
    """Margins of tools/artpipe/aligned_review for the output as an edit of the input (> 0: a local defect is suspected).

    `aligned_margin` reads the whole picture, so the instructed change itself counts as a difference; `aligned_outside` reads the
    output with the named region put back from the input, so only what changed elsewhere counts. Preservation facts measured next to
    the deciding checks, never part of them: aligned review is not adopted as a gate."""
    try:
        import aligned_review as AR
    except ImportError:
        return {}
    global _AR_MODEL
    if _AR_MODEL is None:
        _AR_MODEL = AR.load_model()
    to8 = lambda a: np.clip(M.composite(a), 0, 255).astype(np.uint8)
    kind = "pixel_art" if style == "pixel_art" else {"character": "characters", "object": "objects", "scene": "scenes"}.get(subject)
    ref, cand = to8(prep["src"]), to8(out)
    keep = prep["regions"]["outside"][..., None]
    res = {}
    for name, kw in (("aligned_margin", {}), ("aligned_outside", {"region": ~keep.astype(bool)[..., 0], "ring": 0})):   # region mode: the named region plus its ring is read as expected change
        r = AR.review(ref, cand, _AR_MODEL, kind=kind, style=style, **kw)
        if r.get("applies"):
            res[name] = r["margin"]
    return res


_AR_MODEL = None


def score(prep: dict, kind: str, out: np.ndarray, ideal: np.ndarray | None = None, style: str | None = None,
          subject: str | None = None) -> list[dict]:
    """The checks for one output against its input (`prep["src"]`) and the named region."""
    inp = prep["src"]
    reg = prep["regions"]
    checks = [_check("size_exact", M.size_error(inp, out))]
    if checks[0]["value"]:
        return checks  # no further measure is meaningful at a wrong size
    vals = {}
    vals["alpha_error"] = M.alpha_error(inp, out)
    vals["outside_changed"] = M.changed_share(inp, out, reg["outside"] & (inp[..., 3] > 8))
    vals["subject_change"] = M.mean_de(inp, out, reg["subject_out"] & (inp[..., 3] > 8))
    vals["structure_loss"] = M.structure_loss(inp, out, reg["subject_out"] & (inp[..., 3] > 8))
    vals["palette_drift"] = M.palette_drift(inp, out, reg["outside"] & (inp[..., 3] > 8))
    vals["edge_energy_dev"] = M.edge_energy_dev(inp, out, reg["outside"] & (inp[..., 3] > 8))
    vals["line_weight_dev"] = M.line_weight_dev(inp, out, reg["outside"] & (inp[..., 3] > 8))
    vals["flat_noise"] = M.flat_noise(inp, out, reg["outside"] & (inp[..., 3] > 8))
    vals["blockiness"] = M.blockiness(inp, out, reg["outside"] & (inp[..., 3] > 8))
    t = ecases.erode(reg["target"], 1)
    if prep["instr"] == "recolour":
        vals["recolour_hit"] = M.hue_hit(out, t, prep["colour"])
        if prep["has_cutout"]:
            vals["backdrop_change"] = M.mean_de(inp, out, reg["backdrop_out"] & (inp[..., 3] > 8))
    else:
        t = ecases.erode(reg["target"], 3)
        vals["backdrop_hit"] = M.hue_hit(out, t, prep["colour"], 0.30, 0.20)
        vals["backdrop_flat"] = M.flat_std(out, t)
    for name in applicable(prep, kind):
        if name != "size_exact" and vals.get(name) is not None:
            checks.append(_check(name, vals[name]))
    if ideal is not None and ideal.shape == out.shape:
        checks.append(_fact("psnr_ideal", M.psnr(out, ideal), "dB"))
        checks.append(_fact("ssim_ideal", M.ssim_luma(out, ideal)))
    for name, margin in aligned_margin(prep, out, style, subject).items():
        checks.append(_fact(name, margin, "logit", op="<="))
    return checks
