"""Unified Building Block 6 (`repaint`, including `extend`).

Redraws inside a `mask`, `box`, or named `element`, or past the edges with `pad`:
1. Resolves selection (`mask`, `box`, `element` via `segment` / `element_masks`, or `pad` outpaint masks)
   and applies any `protect` mask.
2. Crops with `context` (via `transform.context_box` & `transform.window`), or pads canvas for `extend`,
   and scales to the engine's `work_pixels` area on a 16 px grid (via `transform.resize`).
3. Builds and renders the engine's ComfyUI graph (`sdxl`, `anime`, `zimage` native inpaint;
   `sdxl`, `anime` native extend; `klein`, `qwenedit` emulated crop/padded-canvas edit).
   Never makes automatic hardware, VRAM fallback, variant, or offload decisions.
4. Scales back, applies optional `keep_backdrop`, `match_edge`, `intended_colours`, and `grain` matching,
   feather-pastes through the compose block (`paste_layer`, `paste_masked`), and runs `paste_check` +
   `extend_check`.
5. Every pixel outside the mask (or protected core on `pad`), and source alpha, stays byte-identical.
   Writes `retouched.png`, `mask.png`, `paste.json`, and `inputs.json`.

Stdlib-only at import time so `./art check` and CLI discovery load zero heavy libraries.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import depth_map
import repair_families
from model_records import TUNED, component_filename, graph_defaults

KEYS = (
    "crop_context",
    "element",
    "feather",
    "ramp",
    "keep_backdrop",
    "match_edge",
    "reference_crops",
    "max_leak",
    "check_paste",
)
WORK_PIXELS = 1024 * 1024
REFERENCE_CROP_KEYS = {"box", "mask", "element", "scale", "mirror", "context"}
# What every pass of a step hands on, so that the model, its weights and its sampling stay the same.
OF_THE_MODEL = ("model", "variant", "checkpoint", "offload", *repair_families.FULL, "guidance", "lora", "lora_weight", "lora_clip_weight", "loras")
REPAINT_ENGINES = repair_families.ENGINES
NATIVE_INPAINT_ENGINES = repair_families.NATIVE
NATIVE_EXTEND_ENGINES = repair_families.EXTENDS
EMULATED_ENGINES = repair_families.EDITS
DEFAULT_ENGINE = "sdxl"
EXTEND_STYLE_WARNING = "Extending flat or pixel art can soften colours or break the pixel grid."

# Z-Image Turbo Fun ControlNet Union 2.1 (2602 build adds inpaint channels + gray control).
ZIMAGE_PATCH = component_filename("zimage.fun-controlnet-union-2.1")
ZIMAGE_CONTROL_TYPES = ("canny", "depth", "gray", "pose")

# Deciding paste limits (CIELAB dE, shares, pixels). Only measures validated on the repaint bench decide
# (output/blocks/repaint/REPORT.md: catch >= 90% of planted defects, <= 10% clean false fails); the others
# (seam_mean, seam_arc, boundary_grad_p90, backdrop_patch_px) are reported, and decide only when a caller
# passes a limit for them.
PASTE_LIMITS = {
    "seam_band": 3.5,
    "backdrop_patch_share": 0.025,
    "detached_island_px": 900,
    "foreign_share": 0.055,
    "detail_surge": 1.80,
}
PALETTE_DELTA_E = 15.5
REDRAW_ENDS = 0.5     # a thing ends at the mask when the redraw has this share of the step the paste has there
REDRAW_MARGIN = 6     # pixels around the mask that the redraw must reach, or the source beside it passes for the redraw
REDRAW_SPREAD = 1 / 3     # a redraw that gave this share of the surroundings the declared colour shows no end of the thing

# Representative sRGB swatches for colour names requested in a brief's prompt, so paste_check does not
# report a requested colour change as a foreign colour or seam while still catching unasked colour shifts.
PROMPT_COLOUR_SWATCHES = {
    "red": ("#c82828", "#9e1c24", "#e04838"),
    "crimson": ("#9e1828", "#c42236"),
    "scarlet": ("#d92b1e", "#c43020"),
    "maroon": ("#6e1a28", "#882234"),
    "burgundy": ("#6e1a28", "#882234"),
    "orange": ("#d96b20", "#e68532", "#b85018"),
    "amber": ("#d48a1c", "#b87414"),
    "coral": ("#e06858", "#d4584c"),
    "peach": ("#ebb292", "#dfa080"),
    "yellow": ("#e0c428", "#e8d250", "#c4a41e"),
    "gold": ("#c89b2c", "#d8b448", "#a47a1e"),
    "golden": ("#c89b2c", "#d8b448", "#a47a1e"),
    "mustard": ("#c49a24", "#a8821c"),
    "green": ("#2a7d3e", "#4e9a3c", "#1f5a3c", "#6cb252"),
    "emerald": ("#1c7d4c", "#2a9660"),
    "olive": ("#6b742c", "#828c3a"),
    "jade": ("#2c8a6c", "#42a484"),
    "mint": ("#6cc49c", "#88d4b0"),
    "sage": ("#7d9678", "#92aa8c"),
    "lime": ("#7cc428", "#96d440"),
    "teal": ("#1e7878", "#2c928e"),
    "cyan": ("#22a8c4", "#48c4d8"),
    "aqua": ("#22a8c4", "#48c4d8"),
    "turquoise": ("#2cb4a8", "#48c8bc"),
    "blue": ("#2855b8", "#3a78c8", "#1c3878", "#5898d8"),
    "navy": ("#1c2c58", "#243a70"),
    "cobalt": ("#2047bd", "#2c5cd0"),
    "azure": ("#2c84d8", "#489ce4"),
    "indigo": ("#3a3088", "#4c40a0"),
    "purple": ("#6e3298", "#8648b0", "#522274"),
    "violet": ("#7438b8", "#8c52cc"),
    "lavender": ("#a488c8", "#b89ed8"),
    "lilac": ("#a488c8", "#b89ed8"),
    "magenta": ("#d8289c", "#e838b0"),
    "pink": ("#df6898", "#e88cb0", "#c84c7c"),
    "salmon": ("#e07c6c", "#d46a5a"),
    "brown": ("#784c2c", "#94643c", "#58361e"),
    "tan": ("#c4a074", "#b28c60"),
    "beige": ("#d4c4a8", "#c4b294"),
    "khaki": ("#b4a474", "#9e8e60"),
    "ochre": ("#c4882c", "#b07420"),
    "rust": ("#a44224", "#8c341c"),
    "bronze": ("#946c38", "#7c582c"),
    "copper": ("#b8643c", "#9c502e"),
    "brass": ("#b89840", "#9e8030"),
    "black": ("#181818", "#2c2c2c"),
    "charcoal": ("#36383c", "#484a4e"),
    "white": ("#f2f2f2", "#e0e0e0"),
    "ivory": ("#f0ead8", "#e4dcc4"),
    "cream": ("#f0ead8", "#e4dcc4"),
    "grey": ("#808080", "#a0a0a0", "#606060"),
    "gray": ("#808080", "#a0a0a0", "#606060"),
    "silver": ("#b8bcc2", "#cfd4da"),
    "slate": ("#586878", "#6c7c8c"),
}


# A phrase with one of these protects what it names, so its colours were not asked for.
KEPT_WORDS = (r"\b(?:keep(?:s|ing)?|leav(?:e|ing)|preserv(?:e|es|ing)|retain(?:s|ing)?|protect(?:s|ing)?|stay(?:s|ing)?|"
              r"remain(?:s|ing)?|unchanged|unaltered|untouched|intact|alone|same|as (?:it|they) (?:is|are|was|were)|as before)\b")
NOT_WANTED = (r"\b(?:no|not|never|nor|neither|without|avoid|except|excluding|instead of|rather than|other than|apart from|"
              r"besides|cannot|[a-z]+n't)\b.*")
CHANGE_VERBS = r"(?:change|turn|recolou?r|repaint|convert|swap|replace|switch|dye|tint|shift|make|paint|colou?r|transform)"
TAKE_AWAY = r"\s*(?:please\s+)?(?:remove|erase|delete|clean|repair|mend|heal|fix)\b"
OWNED = r"(?:the|this|that|these|those|his|her|its|their|my|your)"


def prompt_colours(prompt: str | None = None, prompt_recipe: dict | None = None) -> list[str]:
    """Swatches of the colours a prompt or `prompt_recipe` asks for. When the words leave it open, the colour is left out
    and `paste_check` judges it as before: colours of what is kept, replaced, taken away or only pointed at ("the red
    door") are not asked for."""
    import re

    names = "|".join(PROMPT_COLOUR_SWATCHES)

    def swatches(text: str) -> list[str]:
        found = []
        for word in re.findall(r"#[0-9a-f]{6}\b|[a-z]+", text):
            found.extend([word] if word[0] == "#" else PROMPT_COLOUR_SWATCHES.get(word, ()))
        return found

    if isinstance(prompt_recipe, dict) and isinstance(prompt_recipe.get("colour"), str):
        if found := swatches(prompt_recipe["colour"].lower()):
            return list(dict.fromkeys(found))
    if not isinstance(prompt, str):
        return []
    out: list[str] = []
    beside = r"(?:next|close|adjacent|connected|attached|belonging) to"
    for sentence in re.split(r"[.!?;:\n]+", prompt.lower().replace("\u2019", "'")):
        # "Turn red, green and yellow parts into blue": only what follows the first "into" of the order is asked for.
        sentence = re.sub(rf"\b{CHANGE_VERBS}\b(?:(?!\b(?:but|while|whilst|{beside})\b|{KEPT_WORDS}|\b(?:not|never|without|except)\b|n't).)*?"
                          r"\b(?:in)?to\b", " ", sentence, count=1)
        sentence = re.sub(r"\b(?:replace|swap|cover|fill)\b(?:(?!\b(?:but|while|whilst)\b).)*?\bwith\b", " ", sentence, count=1)
        sentence = re.sub(r"\bfrom\b[^,]*?\bto\b", " ", sentence)
        for piece in re.split(rf",|\b(?:but|while|whilst|though|although|then)\b|\band\s+(?=(?:{OWNED}|do|don't|never|{CHANGE_VERBS}|"
                              rf"remove|erase|delete|clean|repair|mend|heal|fix)\b|{KEPT_WORDS})", sentence):
            if re.search(KEPT_WORDS, piece) or re.match(TAKE_AWAY, piece):
                continue
            piece = re.sub(NOT_WANTED, " ", piece)
            piece = re.sub(rf"\b{OWNED}\s+(?:(?!an?\b)[a-z]+\s+){{0,2}}?(?:{names})(?=\s+(?!(?:and|or|of|in|on|at|with|all)\b)[a-z])", " ", piece)
            out.extend(swatches(piece))
    return list(dict.fromkeys(out))

# Every paste_check measure a caller may set a limit for (`paste_limits`).
PASTE_MEASURES = ("seam_mean", "seam_arc", "boundary_grad_p90", "seam_band", "backdrop_patch_px",
                  "backdrop_patch_share", "detached_island_px", "foreign_share", "detail_surge")

# Block defaults, set from the repaint bench (output/blocks/repaint/REPORT.md). They fill only options the caller
# left unset and are recorded in inputs.json ("defaults"); the bench's render key includes them.
# Studies at seed 17 (20 inpaint, 16 extend cases):
# - sdxl inpaint: noise mask + differential 32 13/20; inpainting UNet 10/20 and ProMax repaint 9/20 (hard-mask
#   seams); inpainting UNet + differential 32 18/20, ProMax + differential 32 16/20.
# - sdxl extend (reflect prefill): noise mask 10/16, ProMax repaint 14/16, inpainting UNet 13/16.
# - klein: masked latent + differential 32 without the source reference latent: inpaint 18/20 (13/20 with it);
#   extend reflect 15/16 (grey 1/16: the band kept its prefill). Crop-edit-paste passed 3/112.
# Optional weights are caller-selected (fetch commands: capabilities/repaint/README.md).
INPAINT_UNET = {"sdxl": "sdxl-inpaint-01/diffusion_pytorch_model.fp16.safetensors"}
EXTEND_CONTROLNET = {"sdxl": "xinsir-union-promax"}
EXTEND_HELPER_FETCH = "./art install --component xinsir-union-promax"
KLEIN_LATENT = {"latent_mask": True, "differential": 32, "source_reference": False}
EXTEND_DEFAULTS = {"klein": {"prefill": "reflect", **KLEIN_LATENT}}
EXTEND_DEFAULT = {"prefill": "reflect"}
NATIVE_INPAINT_DEFAULTS = {"sdxl": {"differential": 32, "strength": 1.0}, "anime": {"differential": 32, "strength": 1.0},
                           "klein": dict(KLEIN_LATENT)}


def _installed_unet(name: str) -> bool:
    import model_profiles as profiles
    import paths as art_paths
    return art_paths.loader_path(Path(profiles.runtime_home), f"comfyui/models/diffusion_models/{name}").is_file()


def missing_model_note(step: dict, *, include_installed: bool = False) -> str | None:
    """Plan/run note for optional repaint helpers: missing weights, or installed choices when `include_installed`."""
    engine = step.get("engine") or "sdxl"
    helper = EXTEND_CONTROLNET.get(engine)
    if (step.get("pad") or step.get("mode") == "outpaint" or step.get("kind") == "outpaint") and helper:
        if any(step.get(k) for k in ("inpaint_model", "inpaint_controlnet", "control", "controlnet")):
            return None
        if _installed_controlnet(helper):
            return (f"Optional extend helper {helper} is installed for {engine}; "
                    f"set inpaint_controlnet=\"{helper}\" to use it.") if include_installed else None
        import ways
        return ways.left_out(step, helper, f"{engine} extends the picture without it and seams and repeated content are more likely",
                             EXTEND_HELPER_FETCH)
    unet = INPAINT_UNET.get(engine)
    if not unet or step.get("pad") or any(step.get(k) for k in ("inpaint_model", "inpaint_controlnet", "inpaint_latent")):
        return None
    if _installed_unet(unet):
        return (f"Optional inpainting model {unet.split('/')[0]} is installed for {engine}; "
                f"set inpaint_model=\"{unet}\" to use it (replaces checkpoint and LoRAs).") if include_installed else None
    return (f"The inpainting model {unet.split('/')[0]} is not installed, so {engine} paints with its base model, which "
            f"fits a patch to its surroundings much worse. ./art install --component sdxl-inpaint fetches it "
            f"(then set inpaint_model=\"{unet}\"), or use engine klein.")


def _installed_controlnet(profile_id: str) -> bool:
    import model_profiles as profiles
    import paths as art_paths
    try:
        rel = profiles.metadata(profile_id)["files"]["controlnet"]
    except (ValueError, KeyError):
        return False
    return art_paths.loader_path(Path(profiles.runtime_home), f"comfyui/models/controlnet/{rel}").is_file()


def block_defaults(step: dict, engine: str) -> dict:
    """Options `run_repaint` fills in when the caller left them unset (none override a caller's choice or check disk)."""
    if step.get("pad"):
        out = dict(EXTEND_DEFAULTS.get(engine, EXTEND_DEFAULT))
    else:
        out = dict(NATIVE_INPAINT_DEFAULTS.get(engine, {}))
    if step.get("strength") is not None or step.get("denoise") is not None:
        out.pop("strength", None)
    if native_fill(step):
        out["inpaint_latent"] = "noise_mask"
    if step.get("inpaint_latent") == "vae_inpaint":
        out.pop("differential", None)
    if step.get("latent_mask") is False:
        out = {k: v for k, v in out.items() if k not in KLEIN_LATENT}
    return {k: v for k, v in out.items() if step.get(k) is None}


EXTEND_LIMITS = {
    "extend_seam_ratio": 1.35,
    "grey_fill_share": 0.12,
    "tile_repeat_score": 0.55,
}


def _number(v) -> bool:
    return type(v) in (int, float) and not isinstance(v, bool) and math.isfinite(float(v))


def _valid_box(b) -> bool:
    return (
        isinstance(b, list)
        and len(b) == 4
        and all(type(v) is int for v in b)
        and b[0] >= 0
        and b[1] >= 0
        and b[2] > b[0]
        and b[3] > b[1]
    )


def _valid_pad(p) -> bool:
    return isinstance(p, (list, tuple)) and len(p) == 4 and all(type(v) is int and v >= 0 for v in p) and any(p)


@lru_cache(maxsize=1)
def load_engine_table() -> dict:
    from paths import code_root

    p = Path(code_root) / "workflows/artpipe/engines.json"
    table = json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else {"engines": {}}
    for name in repair_families.PICTURES:
        table["engines"].setdefault(name, _family_engine(name))
    return table


def _family_engine(name: str) -> dict:
    """The capability row of a family whose abilities the family table holds already."""
    import model_profiles as profiles
    import model_records

    row = repair_families.ROWS[name]
    terms = [model_records.component_terms(model_records.components()[entry["component"]])
             for entry in model_records.shipped()[name]["files"].values()]
    others = [{"engine": "klein", "support": "native"}, {"engine": "sdxl", "support": "emulated"}]
    named = {"identity": ("references", others), "guides": ("control", [{"engine": "sdxl", "support": "native"}, {"engine": "zimage", "support": "native"}])}
    return {"family": name, "license": profiles.metadata(name)["license"],
            "commercial_use": min((term["commercial_use"] for term in terms), key=("no", "unknown", "conditional", "yes").index),
            "capabilities": {**{key: {"support": "native"} for key in ("negative", "cfg", "loras", "repaint", "extend", "partial_strength")},
                             **{key: {"support": "native"} if row[needed] is True else
                                {"support": "unsupported", "facts": f"{name} {row[needed]}.", "alternatives": instead}
                                for key, (needed, instead) in named.items()}}}


def resolve_engine(step: dict) -> str:
    """Resolve the requested engine explicitly or from `model`/`variant`, never by VRAM or hardware."""
    import model_profiles as profiles

    if step.get("engine"):
        eng = str(step["engine"])
        if eng not in REPAINT_ENGINES:
            raise ValueError(f"Choose repaint engine from {REPAINT_ENGINES}, got {eng!r}")
        return eng
    for key in ("variant", "model"):
        if step.get(key):
            prof = profiles.metadata(step[key])
            fam = prof.get("family", "")
            if fam in REPAINT_ENGINES:
                return fam
            raise ValueError(f"{step[key]!r} uses family {fam!r}, incompatible with repaint")
    return DEFAULT_ENGINE


def unsupported_error(engine: str, field: str, cap_entry: dict | None = None) -> ValueError:
    table = load_engine_table().get("engines", {})
    e_doc = table.get(engine, {})
    cap = cap_entry or (e_doc.get("capabilities") or {}).get(field, {})
    facts = cap.get("facts") or f"Engine {engine!r} does not support {field!r} in repaint."
    alts = cap.get("alternatives") or []
    payload = {
        "ok": False,
        "unsupported": {"engine": engine, "field": field},
        "facts": facts,
        "alternatives": alts,
    }
    alt_names = ", ".join(f"{a['engine']} ({a['support']})" for a in alts)
    hint = f" Alternatives: {alt_names}." if alt_names else ""
    err = ValueError(f"Unsupported repaint option {field!r} on engine={engine!r}: {facts}{hint}")
    err.unsupported_payload = payload  # type: ignore[attr-defined]
    return err


def check_repaint_capabilities(step: dict) -> dict:
    """Validate engine capability table (`workflows/artpipe/engines.json`) before any GPU work.

    Returns the `inputs.json` provenance summary describing how each input is applied (`native` or `emulated`).
    """
    import model_profiles as profiles

    if step.get("method") == "remove":
        check_method(step)
    eng = resolve_engine(step)
    table = load_engine_table().get("engines", {})
    e_doc = table.get(eng, {})
    caps = e_doc.get("capabilities", {})
    is_extend = bool(step.get("pad"))
    mode_key = "extend" if is_extend else "repaint"
    mode_cap = caps.get(mode_key, {"support": "native" if eng in NATIVE_INPAINT_ENGINES else "emulated"})
    if mode_cap.get("support") == "unsupported":
        raise unsupported_error(eng, mode_key, mode_cap)

    applied: dict[str, dict] = {
        mode_key: {
            "support": mode_cap.get("support", "native"),
            **({"method": mode_cap["method"]} if mode_cap.get("method") else {}),
        }
    }
    if step.get("latent_mask") and eng == "klein":
        applied[mode_key] = {"support": "native", "method": "latent_noise_mask"}

    distilled = profiles.is_distilled({**step, "engine": eng, "kind": step.get("kind", "repaint")})
    if step.get("negative") and eng in ("klein", "qwenedit") and distilled:
        raise unsupported_error(eng, "negative")
    if step.get("negative") and eng == "zimage" and float(step.get("cfg", 1.0)) <= 1.0:
        raise unsupported_error(eng, "negative", {
            "facts": "Z-Image Turbo repairs run at CFG 1.0 without negative conditioning.",
            "alternatives": [{"engine": "sdxl", "support": "native"}, {"engine": "anime", "support": "native"}],
        })
    if "cfg" in step and step["cfg"] is not None:
        if eng == "zimage" and float(step["cfg"]) != 1.0:
            raise unsupported_error(eng, "cfg", {
                "facts": "Z-Image Turbo repairs require cfg=1.0.",
                "alternatives": [{"engine": "sdxl", "support": "native"}],
            })
        if eng in ("klein", "qwenedit") and distilled and float(step["cfg"]) != 1.0:
            raise unsupported_error(eng, "cfg")

    if step.get("latent_mask") and eng != "klein":
        raise unsupported_error(eng, "latent_mask", {
            "facts": "latent_mask switches klein from the emulated crop edit to a noise-masked latent; sdxl, anime "
                     "and zimage are native already.",
            "alternatives": [{"engine": "klein", "support": "native"}],
        })
    if step.get("differential") and eng not in NATIVE_EXTEND_ENGINES and not (eng == "klein" and step.get("latent_mask")):
        raise unsupported_error(eng, "differential", {
            "facts": "Differential diffusion needs a noise-masked native latent (sdxl, anime, flux1, krea2, chroma, sd15, or klein with latent_mask).",
            "alternatives": [{"engine": "sdxl", "support": "native"}, {"engine": "anime", "support": "native"}],
        })
    if (step.get("inpaint_model") or step.get("inpaint_controlnet")) and eng != "sdxl":
        raise unsupported_error(eng, "inpaint_model" if step.get("inpaint_model") else "inpaint_controlnet", {
            "facts": "Inpainting denoisers and the ProMax repaint ControlNet are SDXL-base components.",
            "alternatives": [{"engine": "sdxl", "support": "native"}],
        })
    if step.get("differential") and step.get("inpaint_latent") == "vae_inpaint":
        raise ValueError("differential needs inpaint_latent noise_mask (vae_inpaint greys the masked pixels)")
    if step.get("fill_draft"):
        if not native_fill(step) or step.get("inpaint_latent") == "vae_inpaint":
            raise ValueError("fill_draft needs a masked SDXL fill with inpaint_latent noise_mask")
        applied["fill_draft"] = {"support": "native", "method": "prefill selection from a registered draft"}
    strength = step.get("strength", step.get("denoise"))
    if strength is not None and float(strength) < 1.0 and eng in ("klein", "qwenedit") and step.get("kind") == "repaint":
        raise unsupported_error(eng, "partial_strength")

    if step.get("references"):
        id_cap = caps.get("identity", {})
        if id_cap.get("support") == "unsupported":
            raise unsupported_error(eng, "references", id_cap)
        if eng == "qwenedit" and len(step["references"]) > 2:
            raise ValueError("qwenedit accepts at most 3 images total (input + up to 2 references)")
        applied["references"] = {
            "support": id_cap.get("support", "native"),
            **({"method": id_cap["method"]} if id_cap.get("method") else {}),
        }

    if step.get("control") or step.get("control_type"):
        g_cap = caps.get("guides", {})
        if g_cap.get("support") == "unsupported":
            raise unsupported_error(eng, "control", g_cap)
        applied["control"] = {
            "support": g_cap.get("support", "native"),
            **({"method": g_cap["method"]} if g_cap.get("method") else {}),
        }

    if step.get("intended_colours"):
        applied["intended_colours"] = {
            "support": "emulated",
            "method": "recolour_lock" if step.get("colour_mode") == "lock" else "paste_check_palette",
        }

    mid = step.get("variant") or step.get("model") or eng
    return {
        "schema": "artpipe.inputs/1",
        "block": "repaint",
        "mode": "extend" if is_extend else "inpaint",
        "engine": eng,
        "model": mid,
        "license": e_doc.get("license", "unknown"),
        "commercial_use": e_doc.get("commercial_use", "unknown"),
        "applied": applied,
    }


def tuned_profile_record(step: dict) -> dict | None:
    """Return any promoted/local tuned profile metadata for `paste.json` without requiring one."""
    import model_profiles as profiles

    eng = resolve_engine(step)
    mid = step.get("variant") or step.get("model") or eng
    loader = getattr(profiles, "load_tuned_profile", None)
    if callable(loader):
        doc = loader(mid)
        if isinstance(doc, dict):
            return {
                "profile_id": mid,
                "promoted": bool(doc.get("promoted", False)),
                "confidence": doc.get("confidence"),
                "recommended_settings": doc.get("recommended_settings"),
            }
    cand = Path(profiles.runtime_home) / TUNED / f"{mid}.json"
    if cand.is_file():
        try:
            doc = json.loads(cand.read_text(encoding="utf-8-sig"))
            if isinstance(doc, dict):
                return {
                    "profile_id": mid,
                    "promoted": bool(doc.get("promoted", False)),
                    "confidence": doc.get("confidence"),
                    "recommended_settings": doc.get("recommended_settings"),
                }
        except (OSError, ValueError):
            return None
    return None


# ---------------------------------------------------------------------------
# Geometry & mask primitives (built on `transform` and `checks.colour`/`figure`)
# ---------------------------------------------------------------------------


def work_size(w: int, h: int, area: int = WORK_PIXELS) -> list[int]:
    """Scale a crop to about `area` pixels on a 16 px grid, up or down."""
    if not area or area <= 0:
        return [max(16, round(w / 16) * 16), max(16, round(h / 16) * 16)]
    s = (area / max(1, w * h)) ** 0.5
    return [max(64, round(w * s / 16) * 16), max(64, round(h * s / 16) * 16)]


def area_of(step: dict) -> int:
    """The pixels a step samples at: its own `work_pixels`, else the size its model was trained near."""
    named = step.get("work_pixels")
    return int(named) if named is not None else repair_families.area(step.get("engine")) or WORK_PIXELS


def repair_work_size(j: dict, mode: str, size: tuple[int, int]) -> tuple[int, int]:
    """Sample small repair canvases near the model's training area."""
    import model_profiles as profiles

    if mode not in profiles.REPAIR_ALIASES:
        return size
    area = area_of(j)
    scale = (area / (size[0] * size[1])) ** 0.5 if area else 1
    if scale <= 1:
        return size
    return tuple(max(16, round(v * scale / 16) * 16) for v in size)


def resize_pil(im, size: tuple[int, int] | list[int], *, filter_name: str = "lanczos"):
    """Resize a PIL image through `transform.resize` (Pillow 8-bit sRGB / premultiplied RGBA)."""
    import transform

    target = (int(size[0]), int(size[1]))
    if im.size == target:
        return im.copy()
    r = transform.from_pil(im, exif="ignore")
    out_r, _ = transform.resize(r, target, filter=filter_name)
    return transform.to_pil(out_r)


def box(mask, context: float, minimum: int = 64) -> tuple[int, int, int, int]:
    """Bounding box of nonzero mask pixels plus context on every side, clipped to the image."""
    import transform

    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError("mask is empty")
    w, h = mask.size
    x0, y0, x1, y1 = transform.context_box(list(bbox), (w, h), context, minimum)
    dx = max(0, -x0) - max(0, x1 - w)
    dy = max(0, -y0) - max(0, y1 - h)
    x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def soften(mask, feather: int):
    """Feather inward only: smoothstep from 0 at the mask edge to full strength `feather` px inside."""
    if not feather:
        return mask
    try:
        import numpy as np
        from PIL import Image
        from scipy import ndimage

        m = np.asarray(mask, np.float32)
        dist = ndimage.distance_transform_edt(m > 0)
        t = np.clip(dist / (feather + 1.0), 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        return Image.fromarray(np.minimum(m, np.rint(m * smooth)).astype(np.uint8))
    except ImportError:
        from PIL import ImageChops, ImageFilter

        inner = mask.filter(ImageFilter.MinFilter(2 * feather + 1))
        return ImageChops.darker(inner.filter(ImageFilter.GaussianBlur(feather / 2)), mask)


def write_inpaint_control(dest: Path, work_rgb, work_mask) -> None:
    """ControlNet repaint guide: the work-size source with the selected pixels (mask >= 128) set to black."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(work_rgb.convert("RGB")).copy()
    arr[np.asarray(work_mask.convert("L")) >= 128] = 0
    Image.fromarray(arr, "RGB").save(dest / "inpaint_control.png")


def soft_model_mask(mask, width: int):
    """Differential-diffusion mask: smoothstep from 0 at the selection edge to full strength `width` px inside.
    Unlike `soften` it ramps from the binarised selection, so a bilinear-scaled mask edge does not add a step."""
    import numpy as np
    from PIL import Image

    hard = Image.fromarray(np.where(np.asarray(mask.convert("L")) >= 128, 255, 0).astype(np.uint8))
    return soften(hard, max(1, int(width)))


# A crease, scratch or fold is a mask a few pixels wide. The soft edges meant for an area leave most of such a mark
# standing, the model takes its colour from what is left, and a prompt that names the mark makes it paint one.
MEND_STRENGTH = 0.75
MEND_BAND = 12  # pixels drawn beside the line: on the line alone (one latent cell) the model paints a line, at any strength


def line_width(mask) -> float:
    """Half the width in pixels of a line-shaped mask (long, and narrow for the picture), else 0."""
    import numpy as np
    from scipy import ndimage

    hole = np.asarray(mask) > 0
    half = float(ndimage.distance_transform_edt(np.pad(hole, 1)).max())
    if not half or half > max(6.0, 0.012 * max(hole.shape)):
        return 0.0
    return half if float(hole.sum()) >= 8 * (2 * half) ** 2 else 0.0


def mark_past_mask(rgb, mask, reach: int = 8) -> int:
    """Pixels by which a mark goes on past its mask, 0 when the mask covers it: the ground beside the mask keeps the
    mark's lightness, falling off outward."""
    import numpy as np
    from scipy import ndimage

    hole = np.asarray(mask) > 0
    light = rgb2lab(np.asarray(rgb)[..., :3])[..., 0]
    far = ndimage.distance_transform_edt(~hole)
    ground = (far > reach) & (far <= 2 * reach)
    if not ground.any():
        return 0
    base = ndimage.gaussian_filter(np.where(ground, light, 0.0), reach) / np.maximum(
        ndimage.gaussian_filter(ground.astype(float), reach), 1e-3)
    over = light - base
    core = float(np.median(over[hole & (ndimage.distance_transform_edt(hole) >= 0.6 * line_width(mask))]))
    if abs(core) < 8:
        return 0
    wide = 0
    for step in range(1, reach + 1):
        ring = over[(far > step - 1) & (far <= step)]
        if not ring.size or float(np.median(ring)) / core < 0.3:
            break
        wide = step
    return wide


def mend_plan(step: dict, mask, filled=()) -> dict | None:
    """Choose the redraw band and strength for a thin line mask when `method` is mend.
    `filled` names options set by the block, so only the caller's own strength counts as a choice."""
    half = line_width(mask)
    if not half:
        return None
    plan = {"width": round(2 * half, 1)}
    if step.get("method") == "mend":
        plan["prompt"] = step["prompt"]
        if all(step.get(k) is None or k in filled for k in ("strength", "denoise")):
            plan["strength"] = MEND_STRENGTH
    return plan


SHAPE_PROMPT = "{prompt} Keep everything else exactly the same."
SHAPE_OF = "Turn the {element} into this: {prompt}"
# "Lettering" in this sentence made the model engrave letters on plain things; "detail" keeps a label without that.
SURFACE_PROMPT = ("Give what is already there this look: {prompt} Only the colour and the surface texture change, drawn in the "
                  "same style as the rest of the picture. Keep its exact shape, every part and detail, all edges, "
                  "the lighting and the background as they are. Add nothing.")
FLAW_PROMPT = ("{prompt} Repair the damaged spot in this picture: remove every stain, scratch, tear, patch and mark, so that what "
               "lies underneath runs on naturally. Keep everything else exactly the same.")
# The hole is painted a colour the picture lacks and named so. On six holes in five looks magenta was filled every time; a grey
# hole was left standing in a grey wall.
FILL_PROMPT = ("The flat {colour} area is a hole in the picture. Fill the whole hole with this: {prompt} It continues the picture "
               "around it in the same style, light and perspective. No {colour} is left. Keep everything outside the hole exactly the same.")
# The same for an extension: the new area is the hole.
EXTEND_PROMPT = ("The flat {colour} area at the edge is missing from the picture. Continue the picture into the whole {colour} area: "
                 "{prompt} Everything runs on across the border in the same style, light, scale and perspective. No {colour} is left. "
                 "Keep everything outside the {colour} area exactly the same.")
EXTEND_OVERLAP = 24     # source pixels a filled extension blends into; the caller's `overlap` overrides it
BLUR_PROMPT = ("Continue the picture seamlessly into the softly blurred outer margins around the edges, matching the exact style, "
               "colours, lines, spacing and proportions of the original picture: {prompt} Leave no blank border or seam line.")
HOLE_COLOURS = {"magenta": (255, 0, 255), "bright green": (0, 255, 0), "cyan": (0, 255, 255)}
# flaw_check, set on 14 flaws: undamaged and repaired pictures reach 0.15 strange and keep 0.43 of the detail. Of 16 bad
# results (flaw kept, smeared, a new object) it caught 11; the rest had colours the picture also has beside the mask.
STRANGE_DE, STRANGE_SHARE, SMOOTH_SHARE = 8.0, 0.2, 0.4
KEPT_SHARE = 0.07       # of the flaw's colours still in place: scratches left standing kept 0.12, a button or badge under a flaw 0.04
# How a masked paint is done. The caller names one; neither the prompt's wording nor what is installed changes it.
METHODS = {
    "paint": "the engine paints what the prompt describes inside the mask, over the old picture",
    "fill": "new content in place of what is there; the old thing is blanked first, so nothing of it shows through. With pad it draws the new area of an extension",
    "mend": "a stain, tear or other flaw goes and what lies under it runs on",
    "surface": "a new material or colour on a thing that keeps its shape",
    "reshape": "another thing, or the same thing in another shape; it may leave the mask (opaque pictures only)",
}
METHOD_ENGINE = "klein"     # every method but paint: a whole-picture edit held to the mask
# What a step with such a method may hold. Anything else is a setting of the paint method.
METHOD_KEYS = frozenset({
    "id", "kind", "seed", "goal", "variants", "integrity", "health", "input", "mask", "element", "element_grow", "box",
    "fault_box", "fault_mask",
    "protect", "prompt", "mode", "context", "crop_context", "feather", "ramp", "keep_backdrop", "match_edge", "intended_colours", "colour_mode",
    "check_paste", "paste_limits", "max_leak", "use_tuned_profile", "method", "added_words", "engine", "model", "variant", "checkpoint",
    "offload", "weight_dtype", "references", "work_pixels", "latent_mask"})
# What a named method also takes: how its model samples and what tunes it. Without a name they still select paint.
METHOD_TUNING = frozenset({"steps", "sampler", "scheduler", "cfg", "negative", "lora", "lora_weight", "lora_clip_weight", "loras", "style"})
# The fields a whole-picture edit gets from its repaint.
EDIT_KEYS = ("model", "variant", "checkpoint", "offload", "weight_dtype", "steps", "lora", "lora_weight", "lora_clip_weight",
             "loras", "style", "distill", "use_tuned_profile")


def edit_fields(step: dict) -> dict:
    """What the edit inside a repaint takes over. Sampler, scheduler, cfg and negative count for a named method only:
    a paint always ran without them on an edit model."""
    keys = EDIT_KEYS + (("sampler", "scheduler", "cfg", "negative") if step.get("method") not in (None, "paint") else ())
    return {key: step[key] for key in keys if step.get(key) is not None}


def line_fill_only(step, engine):
    """Run CPU line-fill on thin masks only for explicit mend on emulated engines without latent_mask."""
    return engine in EMULATED_ENGINES and not step.get("latent_mask") and step.get("method") == "mend"

LINE_FILL_NOTE = ("The thin line will be filled from both sides on the CPU. The prompt will not be sent to a model. "
                  "For drawn texture, use method=paint and engine=sdxl and describe what should be there.")


def line_fill_candidate(step):
    """The crop edit that could finish without drawing, if the selection proves thin."""
    if not step.get("mask") or ("hand_repair" in step and step["hand_repair"] is not False):
        return None
    if step["kind"] != "repaint":
        step = repair_recipe(step)
        if not step:
            return None
    engine = resolve_engine(step)
    if engine not in EMULATED_ENGINES or not line_fill_only({**step, **block_defaults(step, engine)}, engine):
        return None
    return step


def line_fill_note(step, resolve):
    """Use the same protected selection and engine defaults as the runner when the mask is available."""
    step = line_fill_candidate(step)
    if not step:
        return None
    try:
        from PIL import Image
        with Image.open(resolve(step["mask"])) as image:
            mask = resolve_selection(step, resolve, image.size)
        if "prompt" in (mend_plan(step, mask) or {}):
            return LINE_FILL_NOTE
    except (ImportError, OSError, ValueError, TypeError):
        return None


def native_fill(step):
    """A masked fill on an SDXL checkpoint uses its own noise-masked latent."""
    return (step.get("method") == "fill" and any(step.get(key) for key in ("engine", "model", "variant", "checkpoint"))
            and resolve_engine(step) == "sdxl"
            and step.get("kind") in ("repaint", "repair", "inpaint")
            and not extends(step) and step.get("mode", "inpaint") == "inpaint"
            and any(step.get(key) for key in ("mask", "box", "element")))


def removed_method_message(step: dict) -> str:
    """The valid edit form for a caller that still names repaint method remove."""
    edit = {
        "goal": "edit", "operation": "remove", "keep_unchanged": True,
        "model": "klein-base-4b", "input": step.get("input") or "input/PICTURE.png",
        "behind": "the surrounding surface continues naturally",
    }
    if step.get("mask"):
        edit["remove_target"] = step["mask"]
    if step.get("box"):
        edit["box"] = step["box"]
    if step.get("element") or step.get("mask") or not step.get("box"):
        edit["element"] = step.get("element") or "name of the thing"
    if step.get("prompt"):
        edit["prompt"] = step["prompt"]
    return ('repaint has no method "remove", so describe the actual background in "behind", '
            'fill in any example names, and plan this edit: ' + json.dumps(edit, ensure_ascii=False))


def check_method(step: dict) -> None:
    """Refuse a `method` that does not take the step's other fields."""
    method = step.get("method")
    if method == "remove":
        raise ValueError(removed_method_message(step))
    if step.get("added_words") is not None and type(step["added_words"]) is not bool:
        raise ValueError("added_words is true or false")
    if method is None or method == "paint" or native_fill(step):
        return
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    extending = extends(step)
    if extending and method != "fill" or step.get("mode", "inpaint") not in ("inpaint", "outpaint"):
        raise ValueError(f"method {method} works on a mask, box or element, not on an extension or a whole picture")
    if step.get("engine", METHOD_ENGINE) != METHOD_ENGINE:
        raise ValueError(f"method {method} runs on engine {METHOD_ENGINE}; leave engine out, or use method paint with {step['engine']}")
    if wrong := sorted(k for k in step.keys() - METHOD_KEYS - METHOD_TUNING - ({"pad", "overlap", "seam_cut"} if extending else set()) if step[k] is not None):
        raise ValueError(f"method {method} does not use {wrong}; omit those fields, or set method=paint to keep them")
    if step.get("latent_mask"):
        raise ValueError(f"method {method} edits the whole picture; latent_mask belongs to method paint")


def set_method(step: dict) -> None:
    """Check `method` and fill what it fixes. Without one, or with "paint", the step stays as the caller wrote it."""
    check_method(step)
    if step.get("method") in (None, "paint") or native_fill(step):
        return
    step["engine"] = METHOD_ENGINE
    if step["kind"] == "repaint":
        step["latent_mask"] = False


PAINT_ONLY_FIELDS = frozenset({
    "strength", "denoise", "inpaint_latent", "inpaint_model", "inpaint_controlnet", "inpaint_control_strength",
    "latent_mask", "source_reference", "differential", "control", "controlnet", "control_type", "grow", "hand_repair",
})


def needs_method(step: dict) -> bool:
    """True when a masked repaint/inpaint/repair omits `method` and choosing it would change the result."""
    import model_profiles as profiles

    if (step.get("method") is not None or step.get("outline_only") or step.get("pad") or step.get("look")
            or str(step.get("engine", "")).startswith("graph:")
            or step.get("kind") not in ("repaint", "inpaint", "repair")
            or profiles.repair_mode(step) != "inpaint"
            or not (step.get("mask") or step.get("element") or step.get("box"))):
        return False
    if any(step.get(k) is not None for k in PAINT_ONLY_FIELDS):
        return False
    eng = step.get("engine")
    if eng is not None and eng != METHOD_ENGINE:
        return False
    if any(step.get(k) for k in ("model", "variant", "checkpoint")) and eng is None:
        try:
            if profiles.metadata(profiles.model_id(step))["family"] != METHOD_ENGINE:
                return False
        except (ValueError, KeyError):
            return False
    return True


def choose_method(step: dict, local=Path) -> str | None:
    """Never guess `method` from English prompt words or blank a selection by guess."""
    return None


def extends(step: dict) -> bool:
    return bool(step.get("pad")) or "outpaint" in (step.get("mode"), step["kind"])


def worded(step: dict, colour: str | None = None, *, kept_colour=None) -> str:
    """The prompt the model gets: the caller's words, and round them what the method adds unless `added_words` is false."""
    asked, method = step.get("prompt"), step.get("method")
    if method in (None, "paint") or native_fill(step) or step.get("added_words") is False or not isinstance(asked, str):
        return asked
    asked = asked.strip().rstrip(".") + "."
    if method == "fill":
        if extends(step):
            if colour in (None, "blur"):
                return BLUR_PROMPT.format(prompt=asked)
            return EXTEND_PROMPT.format(prompt=asked, colour=colour)
        return FILL_PROMPT.format(prompt=asked, colour=colour or "magenta")
    if method != "reshape":
        return {"mend": FLAW_PROMPT, "surface": SURFACE_PROMPT}[method].format(prompt=asked)
    if isinstance(step.get("element"), str):
        asked = SHAPE_OF.format(element=step["element"], prompt=asked)
    if kept_colour:
        asked += f" Keep the colour {kept_colour} and the material as they were."
    return SHAPE_PROMPT.format(prompt=asked)


OPENINGS_NOTE = (
    "A named selection can cover background seen through openings. Review mask.png. Supply protect as a "
    "source-sized grayscale PNG with white where the background should stay. Leave highlights and patterns black."
)


def large_mask_note(path: Path, method: str | None = None) -> str | None:
    """Warn about the scope of an inpaint when its mask can already be read."""
    try:
        from PIL import Image
    except ImportError:
        return "Mask coverage not checked. Install Pillow for this check."

    try:
        with Image.open(path) as mask:
            unselected = mask.convert("L").histogram()[0]
            coverage = 1 - unselected / (mask.width * mask.height)
    except OSError:
        return None
    if coverage >= 0.25:
        return (f"The mask covers {coverage:.0%} of the image. Everything under the mask is redrawn, people included, "
                "along with any other details you want to keep. "
                + ("" if method == "reshape" else "Pixels outside the mask stay unchanged. ") + "Tighten the mask around the edit. "
                "For separate protection, use repaint with a source-sized grayscale protect PNG, white where pixels must stay unchanged.")
    return None


def silhouette_fill_note(step: dict, local=Path) -> str | None:
    """Warn at plan time when a caller passes a tight silhouette mask for `method: fill` (e.g. after removal)."""
    if step.get("method") != "fill":
        return None
    mask_ref = step.get("mask")
    if not isinstance(mask_ref, str) or not mask_ref.strip():
        return None
    lower_ref = mask_ref.lower()
    looks_like_target = lower_ref.endswith("/target.png") or lower_ref == "target.png" or "outline_01_target" in lower_ref
    fill_ratio = None
    try:
        from PIL import Image
        import numpy as np

        p = local(mask_ref) if callable(local) else Path(mask_ref)
        if p is not None and Path(p).is_file():
            with Image.open(p) as m_im:
                arr = np.asarray(m_im.convert("L"), dtype=np.uint8) > 0
            ys, xs = np.nonzero(arr)
            if ys.size >= 64:
                bw = int(xs.max()) - int(xs.min()) + 1
                bh = int(ys.max()) - int(ys.min()) + 1
                fill_ratio = float(ys.size) / float(max(1, bw * bh))
    except Exception:
        pass
    is_silhouette = looks_like_target or (fill_ratio is not None and fill_ratio < 0.80)
    if not is_silhouette:
        return None
    ratio_txt = f" (fill ratio {fill_ratio:.0%})" if fill_ratio is not None else ""
    return (
        f"This fill mask is a tight silhouette{ratio_txt}: filling a tight silhouette after a removal tends to "
        "paint a cut-out figure in that shape. Give a wider box with protect around everything that stays instead "
        "(use fault_box or fault_mask to change only a small local fault while keeping the rest of the box exact, "
        "and add feather or ramp on smooth water or sky so no rectangular border shows)."
    )


def _resolve_fault_paste_mask(step: dict, resolve, size: tuple[int, int], hard_mask, feather_px: int):
    """If `fault_box` or `fault_mask` is supplied, return a tight paste mask (fault + small rim) inside `hard_mask`."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    if step.get("fault_box") is None and step.get("fault_mask") is None:
        return None
    w, h = size
    fault = np.zeros((h, w), dtype=bool)
    if step.get("fault_box") is not None:
        x0, y0, x1, y1 = (int(v) for v in step["fault_box"])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            fault[y0:y1, x0:x1] = True
    if step.get("fault_mask") is not None:
        with Image.open(resolve(step["fault_mask"])) as fm:
            if fm.size != (w, h):
                raise ValueError("fault_mask must match the input image size.")
            fault |= np.asarray(fm.convert("L"), dtype=np.uint8) >= 128
    if not fault.any():
        raise ValueError("fault_box / fault_mask selected no pixels inside the image.")
    rim = max(4, min(10, int(feather_px) + 2))
    k = ndi.generate_binary_structure(2, 2)
    fault_rim = ndi.binary_dilation(fault, structure=k, iterations=rim)
    hard_b = np.asarray(hard_mask.convert("L"), dtype=np.uint8) > 0
    if not (fault & hard_b).any():
        raise ValueError("fault_box / fault_mask must intersect the editable area.")
    clipped = fault_rim & hard_b
    return Image.fromarray(clipped.astype(np.uint8) * 255, "L")


def _build_compare_200(before_im, after_im, paste_mask):
    """Build a 200% before-and-after comparison sheet centered on the repaired place."""
    import numpy as np
    from PIL import Image, ImageDraw

    w, h = before_im.size
    m = np.asarray(paste_mask.convert("L"), dtype=np.uint8) > 0
    ys, xs = np.nonzero(m)
    if ys.size:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    side = max(x1 - x0, y1 - y0)
    pad = max(48, min(160, side))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
    # Cap crop before 2x zoom so sheet stays crisp and readable without growing huge on full-frame edits
    max_crop = 560
    if (cx1 - cx0) > max_crop:
        mid_x = (x0 + x1) // 2
        cx0 = max(0, min(w - max_crop, mid_x - max_crop // 2))
        cx1 = min(w, cx0 + max_crop)
    if (cy1 - cy0) > max_crop:
        mid_y = (y0 + y1) // 2
        cy0 = max(0, min(h - max_crop, mid_y - max_crop // 2))
        cy1 = min(h, cy0 + max_crop)
    b_crop = before_im.convert("RGB").crop((cx0, cy0, cx1, cy1))
    a_crop = after_im.convert("RGB").crop((cx0, cy0, cx1, cy1))
    zw, zh = b_crop.width * 2, b_crop.height * 2
    b2 = b_crop.resize((zw, zh), Image.Resampling.NEAREST)
    a2 = a_crop.resize((zw, zh), Image.Resampling.NEAREST)
    header = 26
    sheet = Image.new("RGB", (zw * 2 + 6, zh + header), (22, 22, 26))
    dr = ImageDraw.Draw(sheet)
    sheet.paste(b2, (0, header))
    sheet.paste(a2, (zw + 6, header))
    dr.text((6, 5), f"Before (before.png) 200% [{cx0},{cy0},{cx1},{cy1}]", fill=(242, 242, 246))
    dr.text((zw + 12, 5), "After (retouched.png) 200% - keep before if worse", fill=(242, 242, 246))
    return sheet


def way_note(step: dict, local=Path) -> str | None:
    """The method that was tested for what the prompt seems to ask, when the caller named none. The step is not changed."""
    if "img2img" in (step["kind"], step.get("mode")):
        if any(step.get(k) is not None for k in ("denoise", "input_tint", "control")) or (step.get("engine") or "sdxl") != "sdxl":
            return None
        return ("At its default strength of 0.45 img2img redraws the fine texture and little else: none of 8 pictures took the "
                "medium, light or colours the prompt asked for. Goal edit did that in 8 of 8 and kept the layout. "
                "Name denoise to keep this without the note.")
    if pad := step.get("pad"):
        try:
            from PIL import Image

            with Image.open(local(step["input"])) as source:
                border = pale_rim(source)
                overlap = extension_overlap(step, source.size)
                widths = {side: border[side] for side, amount in zip(RIM_SIDES, pad) if amount and side in border}
        except (ImportError, OSError, ValueError, KeyError):
            return None
        feather = min(overlap, 24 if step.get("feather") is None else step["feather"])
        if widths and (step.get("method") != "fill" or step.get("overlap") is None or overlap - feather < max(widths.values())):
            return rim_note(widths, overlap)
        return None
    return None


def hole_colour(image, area) -> str:
    """The first hole colour that the picture around the hole hardly has."""
    import numpy as np

    seen = rgb2lab(np.asarray(image.convert("RGB")))[np.asarray(area.convert("L")) == 0]
    share = {name: float((np.linalg.norm(seen - rgb2lab(np.array([[rgb]], np.uint8))[0, 0], axis=-1) < 40).mean()) if len(seen) else 0.0
             for name, rgb in HOLE_COLOURS.items()}
    return next((name for name, part in share.items() if part < 0.002), min(share, key=share.get))


def check_hole_colour(step, filling, original, done, mask):
    """Measure the painted guide in the final paste. Klein can turn it into a muted tint."""
    import numpy as np

    colour = filling["hole"]
    visible = (np.asarray(mask.convert("L")) > 127) & (np.asarray(done.convert("RGBA"))[:, :, 3] > 0)
    if not visible.any():
        return

    def tinted(image):
        r, g, b = np.asarray(image.convert("RGB"))[visible].astype(np.int16).T
        if colour == "magenta":
            x, y = r - g, b - g
        elif colour == "cyan":
            x, y = g - r, b - r
        else:
            x, y = g - r, g - b
        # Two similar channel differences retain the guide hue even when light and saturation change.
        low = np.minimum(x, y)
        return (low >= 20) & (np.maximum(x, y) < 1.8 * low)

    left = tinted(done)
    share = float(left.mean())
    filling["hole_colour_share"] = round(share, 4)
    names = {"magenta": ("pink", "magenta", "fuchsia", "purple", "violet", "lilac", "mauve", "rose"),
             "bright green": ("green", "lime", "grass", "leaf", "leaves", "foliage"),
             "cyan": ("cyan", "turquoise", "aqua", "teal", "blue")}
    if (share < .03 or left.sum() < 16 or step.get("intended_colours")
            or any(word in step["prompt"].lower() for word in (*names[colour], "#"))
            or tinted(original).mean() >= .01):
        return
    filling["hole_note"] = (f"The hole was not filled. {share:.1%} of the patch still looks {colour}, "
                            "the colour used to mark the hole. For a background, name the material or scene you want there.")


CUT_SHARE = 0.05


def cut_share(before, after, mask) -> float:
    """How much of the mask's edge the new content crosses in one piece. It is pasted inside the mask only, so what runs on
    outside is cut off. Good fills reach 0.03, a bowl and a frame that were cut 0.09 and more (six pictures)."""
    import numpy as np
    from scipy import ndimage

    hole = np.asarray(mask.convert("L")) > 127
    far = ndimage.distance_transform_edt(~hole)
    ring = (far >= 4) & (far <= 8)
    if not ring.any():
        return 0.0
    old, new = (ndimage.gaussian_filter(rgb2lab(np.asarray(im.convert("RGB"))), (1.5, 1.5, 0)) for im in (before, after))
    pieces, count = ndimage.label(ring & (np.linalg.norm(new - old, axis=-1) > 12))
    return float(np.bincount(pieces.ravel())[1:].max() / ring.sum()) if count else 0.0


def flaw_check(before, after, mask) -> dict | None:
    """Did the flaw go, and did nothing else take its place? `strange` is the share of the mask in a colour the picture
    hardly has beside it (first the start, then the result), `detail` the fine detail inside against that beside."""
    import numpy as np
    from scipy import ndimage, spatial

    hole = np.asarray(mask.convert("L")) > 127
    if not hole.any():
        return None
    size = max(7, round(max(hole.shape) * 0.012) | 1)
    reach = 5 * size
    y, x = np.nonzero(hole)
    cut = np.s_[max(0, y.min() - reach):y.max() + reach, max(0, x.min() - reach):x.max() + reach]
    hole = hole[cut]
    far = ndimage.distance_transform_edt(~hole)
    ring = (far > 4) & (far <= reach)
    if ring.sum() < 300:
        return None
    start, end = (rgb2lab(np.asarray(im.convert("RGB"))[cut]) for im in (before, after))
    smooth = [ndimage.uniform_filter(lab, (5, 5, 0)) for lab in (start, end)]
    pick = np.random.default_rng(0).permutation(int(ring.sum()))[:10000]
    beside = spatial.cKDTree(smooth[0][ring][pick])
    known = max(1, round(0.01 * beside.n))     # a colour counts as known when 1 % of the surroundings have it
    stride = max(1, int(hole.sum()) // 8000)
    inside = [lab[hole][::stride] for lab in smooth]
    foreign = [beside.query(pts, k=[known])[0][:, 0] > STRANGE_DE for pts in inside]
    if all(pts.mean() >= STRANGE_SHARE for pts in foreign):
        # An unusual colour can be a second surface crossing the selection. Require it to
        # persist in place and connect to a broad strip of unchanged source beyond the mask.
        stable = (far <= 4) & (np.linalg.norm(smooth[1] - smooth[0], axis=-1) <= STRANGE_DE)
        stable[stable] = beside.query(smooth[0][stable], k=[known])[0][:, 0] > STRANGE_DE
        labels, count = ndimage.label(ndimage.binary_opening(stable, iterations=2))
        outside = np.bincount(labels[~hole], minlength=count + 1)
        outside[0] = 0
        continuing = outside[labels[hole][::stride]] >= 25
        foreign = [pts & ~continuing for pts in foreign]
    strange = [round(float(pts.mean()), 3) for pts in foreign]
    uncommon = [pts[marked] for pts, marked in zip(inside, foreign)]
    light = end[..., 0]
    fine = ndimage.grey_closing(light, size) - ndimage.grey_opening(light, size)
    around = float(np.median(fine[ring]))
    doc = {"strange": strange, "detail": round(float(np.median(fine[hole])) / around, 2) if around >= 2 else None}
    change = np.linalg.norm(end - start, axis=-1)
    unchanged = change[hole].mean() < 2
    if unchanged:
        # A large box can dilute the removal of a small, distinct mark.
        # Check that its old colour is gone and the new one continues beyond it.
        pieces, count = ndimage.label(hole & (change > STRANGE_DE))
        if count:
            sizes = np.bincount(pieces.ravel())[1:]
            if sizes.max() >= max(25, 0.01 * hole.sum()):
                patch = pieces == sizes.argmax() + 1
                mark = np.median(start[patch], axis=0)
                ground = np.median(end[patch], axis=0)
                rim = end[ndimage.binary_dilation(patch) & ~patch]
                unchanged = (np.any(np.linalg.norm(rim - mark, axis=-1) <= STRANGE_DE)
                             or np.median(np.linalg.norm(rim - ground, axis=-1)) > STRANGE_DE)
                if not unchanged:
                    # The rim misses disconnected marks. Ignore a matching surface
                    # that continues outside the box, and isolated noise.
                    same = (change <= STRANGE_DE) & (np.linalg.norm(end - mark, axis=-1) <= STRANGE_DE)
                    labels, _ = ndimage.label(same)
                    sizes = np.bincount(labels.ravel())
                    sizes[0] = 0
                    sizes[labels[~hole]] = 0
                    unchanged = sizes.max() >= 25
    if unchanged:
        doc["note"] = "The patch looks almost the same as before: the flaw is still there."
    elif strange[1] >= STRANGE_SHARE:
        doc["note"] = (f"{strange[1]:.0%} of the patch has a colour the picture hardly has beside it: the flaw is still "
                       "there or something new took its place.")
    elif strange[0] >= STRANGE_SHARE and strange[1] >= strange[0] / 2:
        match = spatial.cKDTree(uncommon[0]).query(uncommon[1])[0]
        if float((match <= STRANGE_DE).mean()) >= .5:
            doc["note"] = ("Unusual colours from the original flaw still cover part of the patch. "
                           "Check whether the flaw stayed or became another object.")
    if "note" not in doc and strange[0] >= STRANGE_SHARE:
        # Part of the flaw can stay while most of it goes: the same unusual colour in the same place.
        odd = np.zeros(hole.shape, bool)
        odd[hole] = beside.query(smooth[0][hole], k=[known])[0][:, 0] > STRANGE_DE
        kept = odd & (np.linalg.norm(smooth[1] - smooth[0], axis=-1) <= STRANGE_DE)
        pieces, count = ndimage.label(kept, np.ones((3, 3)))
        sizes = np.bincount(pieces.ravel())
        kept &= sizes[pieces] >= 25
        if kept.sum() >= KEPT_SHARE * odd.sum():
            rows, columns = np.nonzero(kept)
            top, left = cut[0].start, cut[1].start
            doc["kept_box"] = [int(columns.min() + left), int(rows.min() + top), int(columns.max() + left) + 1, int(rows.max() + top) + 1]
            doc["note"] = (f"{kept.sum() / odd.sum():.0%} of the unusual colours are still where they were: look in kept_box "
                           "whether part of the flaw stayed.")
    if "note" not in doc and doc["detail"] is not None and doc["detail"] < SMOOTH_SHARE:
        doc["note"] = "The patch is much smoother than the picture around it: look at it before use."
    return doc



def surface_check(before, after, mask):
    """Measure changed colour and texture inside a surface selection."""
    import numpy as np
    from scipy import ndimage

    hole = np.asarray(mask.convert("L")) > 127
    core = ndimage.binary_erosion(hole, iterations=2)
    if not core.any():
        core = hole
    if not core.any():
        return {"assessment": "the selection has no measurable interior"}
    original = rgb2lab(np.asarray(before.convert("RGB"))[core])
    result = rgb2lab(np.asarray(after.convert("RGB"))[core])
    delta = np.linalg.norm(result - original, axis=-1)
    median = float(np.median(delta))
    doc = {"median_delta_e": round(median, 2), "assessment": "requested material and colour need visual review"}
    if median < 2:
        doc["note"] = "Most of the selected surface looks almost unchanged. Check the mask and the requested material or colour."
    return doc


def ramp(mask, width: int):
    """Linear inward blend: 0 at the mask edge, full strength `width` pixels inside (never grows it)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    a = np.asarray(mask, np.float32) / 255
    dist = ndimage.distance_transform_edt(a > 0)
    return Image.fromarray(np.rint(a * np.clip(dist / width, 0, 1) * 255).astype(np.uint8))


RIM_SIDES = ("left", "top", "right", "bottom")


def pale_rim(source):
    """Width of a nearly blank paper border on adjacent sides of an opaque picture."""
    import numpy as np

    w, h = source.size
    reach = min(h, w) // 12
    if reach < 6:
        return {}

    def share(bounds, axis):
        pixels = np.asarray(source.crop(bounds).convert("RGBA"))
        rgb = pixels[..., :3]
        pale = (rgb.min(axis=-1) >= 240) & (np.ptp(rgb, axis=-1) <= 10) & (pixels[..., 3] == 255)
        return pale.mean(axis=axis)

    # Trim corners when deciding whether a strip crosses a whole edge.
    x, y = w // 12, h // 12
    strips = (share((0, y, reach, h - y), 0), share((x, 0, w - x, reach), 1),
              share((w - reach, y, w, h - y), 0)[::-1], share((x, h - reach, w - x, h), 1)[::-1])
    widths = {}
    for side, strip in zip(RIM_SIDES, strips):
        edge = np.flatnonzero(strip < .80)
        if min(strip[:3]) >= .96 and edge.size and edge[0] >= 3:
            widths[side] = int(edge[0])
    if any(a in widths and b in widths for a, b in zip(RIM_SIDES, (*RIM_SIDES[1:], RIM_SIDES[0]))):
        return widths
    return {}


def extension_overlap(step, size) -> int:
    """How far an extension blends into the source: as asked, else a wide overlap (10-25% of the padded axis)
    that lets the model bridge the join cleanly and blend back along a seam cut through quiet places.
    Pass `overlap: 0` to keep every old pixel untouched (higher risk of a visible line at the old edge)."""
    if step.get("overlap") is not None:
        return int(step["overlap"])
    if step.get("method") == "fill" and min(size) <= 256:
        return min(EXTEND_OVERLAP, min(size) // 4)
    if pad := step.get("pad"):
        import extend_blend
        return extend_blend.default_overlap(size, pad)
    return min(EXTEND_OVERLAP, min(size) // 4) if step.get("method") == "fill" else 0


def rim_note(widths, overlap):
    covered = max(widths.values())
    return (f"The source has a pale border up to {covered} px on the extended sides. "
            f"With overlap {overlap} it can stay inside the picture as a frame. "
            "Crop the border first, or use method fill with enough overlap and feather clearance to redraw it.")


def outpaint_masks(size: tuple[int, int], pad: tuple[int, int, int, int] | list[int], overlap: int, feather: int):
    """Return `(edit_mask, blend_mask)` for canvas extension (`pad = [left, top, right, bottom]`).

    Only padded sides encroach on the source. The untouched rectangle inside those margins is the
    protected core (`blend_mask == 0`), regardless of latent mask grow.
    """
    from PIL import Image, ImageChops

    w, h = size
    left, top, right, bottom = (int(v) for v in pad)
    margins = [n + overlap if n else 0 for n in (left, top, right, bottom)]
    width, height = w + left + right, h + top + bottom
    if margins[0] + margins[2] >= width or margins[1] + margins[3] >= height:
        raise ValueError("outpaint overlap leaves no protected core")
    if any(0 < n < feather for n in margins):
        raise ValueError("feather must fit each padded side including overlap")
    edit = Image.new("L", (width, height), 255)
    edit.paste(0, (margins[0], margins[1], width - margins[2], height - margins[3]))
    if not feather:
        return edit, edit

    def _axis_ramp(length: int, start: int, end: int):
        line = Image.new("L", (length, 1))
        for i in range(length):
            distance = max(start - i, i + 1 - (length - end), 0)
            t = min(1.0, distance / (feather + 1))
            line.putpixel((i, 0), round(255 * t * t * (3 - 2 * t)))
        return line

    x = _axis_ramp(width, margins[0], margins[2])
    y = _axis_ramp(height, margins[1], margins[3]).transpose(Image.Transpose.TRANSPOSE)
    return edit, ImageChops.lighter(x.resize(edit.size), y.resize(edit.size))


def _extend_protect(step, resolve, size):
    if step.get("protect") is None:
        return None
    from PIL import Image

    with Image.open(resolve(step["protect"])) as image:
        protect = image.convert("L")
    if protect.size != size:
        raise ValueError("Protect must match the source picture's size.")
    return protect


def _protect_extend_mask(mask, protect, pad):
    if protect is None:
        return mask
    from PIL import ImageChops, ImageOps

    left, top = pad[:2]
    box = (left, top, left + protect.width, top + protect.height)
    result = mask.copy()
    result.paste(ImageChops.multiply(mask.crop(box), ImageOps.invert(protect)), box)
    return result


def level_join(source, fresh, pad, reach: int = 96):
    """Take the colour step out of the join. The model redrew the source too, so its shift is known beside the edge; it is
    measured there and faded out over `reach` pixels of the new area."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    left, top = pad[:2]
    new = np.asarray(fresh.convert("RGBA")).copy()
    inside = np.zeros(new.shape[:2], bool)
    inside[top:top + source.height, left:left + source.width] = True
    if inside.all():
        return fresh
    old = np.asarray(source.convert("RGBA"), np.float32)
    band = inside & (ndimage.distance_transform_edt(inside) <= 8)
    known = band.astype(np.float32)
    known[top:top + source.height, left:left + source.width] *= old[..., 3] > 250
    step = np.zeros((*inside.shape, 3), np.float32)
    step[top:top + source.height, left:left + source.width] = old[..., :3] - new[top:top + source.height, left:left + source.width, :3]
    weight = ndimage.gaussian_filter(known, 12)[..., None]
    step = ndimage.gaussian_filter(step * known[..., None], (12, 12, 0)) / np.maximum(weight, 1e-3)
    # The redrawn source beside the edge moves along: an overlap blends with it, and the step must not come back there.
    far, at = ndimage.distance_transform_edt(~(inside & (ndimage.distance_transform_edt(np.pad(inside, 1, mode="edge"))[1:-1, 1:-1] <= 1)),
                                             return_indices=True)
    fade = np.where(inside, 1, np.clip(1 - far / reach, 0, 1) ** 2)
    shift = np.clip(step[at[0], at[1]], -20, 20) * fade[..., None]
    new[..., :3] = np.clip(np.rint(new[..., :3] + shift), 0, 255).astype(np.uint8)
    return Image.fromarray(new, "RGBA")


def align_join(source, fresh, pad, band: int = 48, reach: int = 192):
    """Bend the new area so that its lines meet the source, and return it with the largest shift in pixels.

    An edit model draws the whole picture anew and moves it by a few pixels. How far is measured on the source beside the
    edge, where both pictures exist and flow runs the same way back, and faded out over `reach` pixels of the new area."""
    import cv2
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    left, top = pad[:2]
    new, old = np.asarray(fresh.convert("RGBA")), np.asarray(source.convert("RGBA"))
    h, w = old.shape[:2]
    core = np.zeros(new.shape[:2], bool)
    here = (slice(top, top + h), slice(left, left + w))
    core[here] = True
    if core.all() or min(h, w) < 32:
        return fresh, 0.0
    was, now = (cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_RGB2GRAY) for im in (old, new[here]))
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow, back = finder.calc(was, now, None), finder.calc(now, was, None)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    there = cv2.remap(back, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
    detail = ndimage.gaussian_filter(np.hypot(*np.gradient(ndimage.gaussian_filter(was.astype(np.float32), 1))), 2)
    sure = (np.minimum(detail / 4, 1) ** 2 * (np.linalg.norm(flow + there, axis=-1) < 1.5) * (np.linalg.norm(flow, axis=-1) < 16)
            * (old[..., 3] > 250))
    move, weight = np.zeros((*core.shape, 2), np.float32), np.zeros(core.shape, np.float32)
    move[here], weight[here] = flow, sure
    deep = ndimage.distance_transform_edt(core)
    weight *= np.where(core & (deep <= band), np.exp(-deep / 16), 0)
    known = weight > 0.02
    if known.sum() <= 200:
        return fresh, 0.0
    mean = np.array([np.average(move[..., i][known], weights=weight[known]) for i in (0, 1)], np.float32)
    total = ndimage.gaussian_filter(weight, 10)
    near = np.stack([ndimage.gaussian_filter(move[..., i] * weight, 10) / np.maximum(total, 1e-9) for i in (0, 1)], -1)
    trust = (total / (total + 0.004))[..., None]
    far, at = ndimage.distance_transform_edt(~core, return_indices=True)
    fade = np.clip(1 - far / reach, 0, 1)
    shift = ((near * trust + mean * (1 - trust))[at[0], at[1]] * (fade * fade * (3 - 2 * fade))[..., None]).astype(np.float32)
    yy, xx = np.mgrid[0:core.shape[0], 0:core.shape[1]].astype(np.float32)
    bent = cv2.remap(new, xx + shift[..., 0], yy + shift[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(bent, "RGBA"), float(np.linalg.norm(shift[(far > 0) & (far < 2)], axis=-1).max())


REDRAWN_SHARE = 0.15


def redrawn_share(source, fresh, pad, band: int = 48) -> float:
    """How much of the source beside the padded edges the model drew as something else, after `align_join`. What it draws
    past the edge belongs to its own picture, so a figure it drew smaller is cut there. Good extensions reach 0.03, one
    with a smaller man 0.44 (six pictures)."""
    import numpy as np
    from scipy import ndimage

    left, top, right, bottom = pad
    w, h = source.size
    old, new = (ndimage.gaussian_filter(rgb2lab(np.asarray(im.convert("RGB"))), (2, 2, 0))
                for im in (source, fresh.crop((left, top, left + w, top + h))))
    yy, xx = np.mgrid[0:h, 0:w]
    beside = ((left > 0) & (xx < band) | (top > 0) & (yy < band) | (right > 0) & (xx >= w - band) | (bottom > 0) & (yy >= h - band))
    beside &= np.asarray(source.convert("RGBA"))[..., 3] > 250
    return float((np.linalg.norm(old - new, axis=-1)[beside] > 20).mean()) if beside.any() else 0.0


def extend_edges(image, pad: tuple[int, int, int, int] | list[int]):
    """Continue edge pixels into the padded bands via `transform.window(..., fill='edge')`."""
    if not any(pad):
        return image
    import transform

    left, top, right, bottom = (int(v) for v in pad)
    w, h = image.size
    r = transform.from_pil(image, exif="ignore")
    padded = transform.window(r, [-left, -top, w + right, h + bottom], fill="edge")
    return transform.to_pil(padded)


def pad_prefill(source_rgba, pad: tuple[int, int, int, int] | list[int], prefill: str = "grey"):
    """Expand `source_rgba` by `pad = (left, top, right, bottom)` using `'grey'`, `'edge'`, `'reflect'`, `'blur'`, or `'pattern'`."""
    import numpy as np
    from PIL import Image
    import transform

    left, top, right, bottom = (int(v) for v in pad)
    w, h = source_rgba.size
    if prefill == "blur":
        import extend_blend

        out = extend_blend.blur_prefill(source_rgba, (left, top, right, bottom))
        return out if source_rgba.mode == "RGBA" else out.convert("RGB")
    if prefill == "pattern":
        import pattern_guide

        rgb_out, _ = pattern_guide.build_pattern_prefill(source_rgba, (left, top, right, bottom))
        if source_rgba.mode == "RGBA":
            rgba_out = rgb_out.convert("RGBA")
            arr = np.asarray(rgba_out, dtype=np.uint8).copy()
            arr[top : top + h, left : left + w] = np.asarray(source_rgba, dtype=np.uint8)
            return Image.fromarray(arr, "RGBA")
        return rgb_out
    if prefill == "reflect":
        arr = np.asarray(source_rgba)
        return Image.fromarray(np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="reflect"))
    if prefill == "edge":
        return extend_edges(source_rgba, (left, top, right, bottom))
    r = transform.from_pil(source_rgba, exif="ignore")
    fill = [128, 128, 128, 255] if r.has_alpha else [128, 128, 128]
    return transform.to_pil(transform.window(r, [-left, -top, w + right, h + bottom], fill=fill))


def edit_mask_from_path(path: Path, size: tuple[int, int]):
    """Load an inpaint mask (`visual._edit_mask` semantics: grayscale L, white repaints)."""
    from PIL import Image

    with Image.open(path) as image:
        mask = image.convert("L")
    if mask.size != size or mask.getbbox() is None:
        raise ValueError("mask must match the input, white to repaint")
    return mask


def box_to_mask(rect: list[int] | tuple[int, int, int, int], size: tuple[int, int]):
    """Build a binary `'L'` mask for `rect = [x0, y0, x1, y1]` inside `size = (w, h)`."""
    from PIL import Image

    w, h = int(size[0]), int(size[1])
    if not _valid_box(list(rect)):
        raise ValueError("box must be [x0, y0, x1, y1] integers with 0 <= x0 < x1 and 0 <= y0 < y1")
    x0, y0, x1, y1 = (int(v) for v in rect)
    if x1 > w or y1 > h:
        raise ValueError(f"box {[x0, y0, x1, y1]} exceeds input size {[w, h]}")
    m = Image.new("L", (w, h), 0)
    m.paste(255, (x0, y0, x1, y1))
    return m


def resolve_element_mask(
    image_path: Path,
    element_phrase: str,
    dest: Path,
    *,
    grow: int = 4,
    predictor=None,
):
    """Segment a named `element` via `segment` (if landed) or `element_masks` (SAM 3; `'foreground'` -> `cutout`)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    if isinstance(element_phrase, dict):
        if not element_phrase:
            raise ValueError("element must be a nonempty part name or segment spec object")
        phrase = ""
    else:
        phrase = str(element_phrase).strip()
        if not phrase:
            raise ValueError("element must be a nonempty part or subject name")

    if phrase.lower() in ("foreground", "subject", "figure"):
        import cutout
        from checks import figure as fig

        with Image.open(image_path) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        if fig.has_transparency(rgba):
            fg = rgba[..., 3] >= 128
        else:
            fg_m, bg = fig.foreground(rgba, inner_sheet=True, fill_holes=False, fallback=False)
            if fg_m is not None and bg is not None:
                fg = fg_m
            else:
                tmp_cut = dest / "_cutout_fg.png"
                cutout.extract_batch(
                    [{"input": str(image_path), "out_cutout": str(tmp_cut), "despill": False}],
                    engine="birefnet",
                    priority=1,
                )
                with Image.open(tmp_cut) as cim:
                    fg = np.asarray(cim.convert("RGBA"), dtype=np.uint8)[..., 3] >= 128
                tmp_cut.unlink(missing_ok=True)
        if grow > 0:
            fg = ndimage.binary_dilation(fg, iterations=int(grow))
        return Image.fromarray((fg.astype(np.uint8) * 255), "L")

    import segment

    seg_dir = dest / "_segment"
    seg_dir.mkdir(parents=True, exist_ok=True)
    try:
        mpath = segment.segment_element_mask(image_path, element_phrase, seg_dir, predictor=predictor)
    except ValueError:
        mpath = None
    mask_bool = None
    if mpath is not None:
        with Image.open(mpath) as mim:
            mask_bool = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128

    if mask_bool is None or not bool(mask_bool.any()):
        raise ValueError(f"Named element {phrase or element_phrase!r} was not found in {Path(image_path).name}. "
                         "Look at the picture and name what it shows, or use box [x0, y0, x1, y1]")
    if grow > 0:
        mask_bool = ndimage.binary_dilation(mask_bool, iterations=int(grow))
    return Image.fromarray((mask_bool.astype(np.uint8) * 255), "L")


def resolve_selection(
    job: dict,
    resolve,
    size: tuple[int, int],
    *,
    dest: Path | None = None,
    predictor=None,
):
    """Resolve `mask`, `box`, or `element` combined with optional `protect` into a source-sized `'L'` mask."""
    from PIL import Image, ImageChops, ImageOps

    selectors = [k for k in ("mask", "box", "element", "pad") if job.get(k) is not None]
    if len(selectors) > 1:
        raise ValueError(f"Supply only one selection mode from mask, box, element or pad; got {selectors}")

    mask = None
    if job.get("mask") is not None:
        with Image.open(resolve(job["mask"])) as im:
            mask = im.convert("L")
            if SHEET_KEY in im.info:        # its greys are the numbers of the sheet
                mask = mask.point(lambda value: 255 if value else 0)
        if mask.size != size or not mask.getbbox():
            raise ValueError("mask must match the input, white marks the selected pixels")
    elif job.get("box") is not None:
        mask = box_to_mask(job["box"], size)
    elif job.get("element") is not None:
        if dest is None:
            mask = Image.new("L", size, 255)
        else:
            mask = resolve_element_mask(
                resolve(job["input"]),
                job["element"],
                dest,
                grow=int(job.get("element_grow", 4)),
                predictor=predictor,
            )

    if job.get("protect") is not None:
        with Image.open(resolve(job["protect"])) as pim:
            prot = pim.convert("L")
        if prot.size != size:
            raise ValueError("protect must match the input, white marks the selected pixels")
        inv = ImageOps.invert(prot)
        mask = ImageChops.multiply(mask, inv) if mask is not None else inv

    if mask is None or not mask.getbbox():
        raise ValueError("Repaint selection mask is empty")
    return mask


_SPLIT_ELEMENTS = frozenset({"face", "faces", "hand", "hands"})
SHEET_KEY = "artpipe.instances"     # the note in a target.png that its greys are numbers: 255 is #1, 254 is #2
SHEET_MOST = 255
SPECK_PIXELS = 16


def _is_face_element(step: dict) -> bool:
    elem = step.get("element")
    return isinstance(elem, str) and elem.strip().lower() in ("face", "faces")


def wants_instance_split(step: dict) -> bool:
    """Only split for detail (method paint/None) on face/hand, or when `instances` is explicitly given."""
    if step.get("pad"):
        return False
    if step.get("instances") is not None:
        return True
    elem = step.get("element")
    return (
        step.get("method") in (None, "paint")
        and isinstance(elem, str)
        and elem.strip().lower() in _SPLIT_ELEMENTS
    )


def _cpu_face_boxes(step: dict, resolve) -> list[list[int]]:
    """Fast CPU face boxes for separating touching faces inside a mask; never adds faces outside it."""
    if not _is_face_element(step):
        return []
    src = step.get("input")
    if not isinstance(src, str) or not src or src.startswith(("$",)):
        return []
    try:
        path = Path(resolve(src))
        if not path.is_file():
            return []
        import face_find
        doc = face_find.find(path, words=False)
    except Exception:
        return []
    return [
        [int(round(v)) for v in f["box"]]
        for f in (doc.get("faces") or ())
        if isinstance(f.get("box"), (list, tuple)) and len(f["box"]) == 4
    ]


def _box_of(bool_mask) -> list[int]:
    import numpy as np
    ys, xs = np.nonzero(bool_mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _merge_hair_cut_faces(comps: list) -> list:
    """Merge two pieces of one face cut by a narrow hair strand while keeping separate faces apart."""
    import numpy as np
    from scipy import ndimage

    merged = list(comps)
    changed = True
    while changed and len(merged) >= 2:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                ax0, ay0, ax1, ay1 = _box_of(a)
                bx0, by0, bx1, by1 = _box_of(b)
                ux0, uy0, ux1, uy1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
                uw, uh = ux1 - ux0, uy1 - uy0
                if not (0.55 <= uw / max(1, uh) <= 1.45):
                    continue
                ar_a = (ax1 - ax0) / max(1, ay1 - ay0)
                ar_b = (bx1 - bx0) / max(1, by1 - by0)
                if min(ar_a, ar_b) >= 0.65 and max(ar_a, ar_b) <= 1.55:
                    continue
                gap = float(ndimage.distance_transform_edt(~a)[b].min())
                if gap <= max(16.0, 0.18 * min(uw, uh)):
                    merged[i] = a | b
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return merged


def _dropped_pieces_note(dropped: list[dict]) -> str | None:
    if not dropped:
        return None
    listed = ", ".join(f"{d['pixels']} px at {d['box']}" for d in dropped)
    return f"Ignored {len(dropped)} tiny mask piece{'s' * (len(dropped) != 1)} under 1% of the largest: {listed}."


def find_instances(mask, *, face_boxes: list[list[int]] | None = None, is_face: bool = False, small: bool = False) -> tuple[list[dict], list[dict]]:
    """One mask-based instance finder shared by plan and run.

    Every pixel belongs to at most one instance, nothing outside `mask` is ever included, and
    `face_boxes` may only separate touching faces or merge a hair-cut face inside `mask`.
    Returns `(instances_left_to_right, dropped_tiny_pieces)`. With `small` the tiny pieces from 16 px on follow with the next numbers.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    arr = np.asarray(mask.convert("L"), dtype=np.uint8) > 0
    if not arr.any():
        return [], []
    h, w = arr.shape
    labels, count = ndimage.label(arr)
    areas = ndimage.sum(arr, labels, index=range(1, count + 1)) if count else []
    max_area = float(max(areas)) if len(areas) else 0.0
    floor = max(SPECK_PIXELS, int(0.01 * max_area))

    kept, dropped, tiny = [], [], []
    for idx, area in enumerate(areas, start=1):
        comp = (labels == idx)
        if small and SPECK_PIXELS <= int(area) < floor:
            tiny.append(comp)
        elif int(area) < floor:
            dropped.append({"box": _box_of(comp), "pixels": int(area)})
        else:
            kept.append(comp)
    if not kept:
        return [], dropped

    # Filter face boxes strictly to those that meaningfully overlap `mask` (never add an outside face).
    valid_boxes = []
    for box in (face_boxes or ()):
        x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
        if x1 <= x0 or y1 <= y0:
            continue
        overlap = int(arr[y0:y1, x0:x1].sum())
        if overlap >= max(16, int(0.10 * (x1 - x0) * (y1 - y0))):
            valid_boxes.append([x0, y0, x1, y1])

    if valid_boxes:
        # 1. Merge components that lie primarily inside the same face box (face cut by hair).
        by_box: dict[int, list] = {}
        unassigned = []
        for comp in kept:
            hits = []
            c_area = int(comp.sum())
            for bi, (x0, y0, x1, y1) in enumerate(valid_boxes):
                ov = int(comp[y0:y1, x0:x1].sum())
                if ov >= max(16, int(0.5 * c_area)):
                    hits.append((ov, bi))
            if len(hits) == 1:
                by_box.setdefault(hits[0][1], []).append(comp)
            else:
                unassigned.append(comp)
        merged = []
        for group in by_box.values():
            acc = np.zeros_like(arr)
            for c in group:
                acc |= c
            merged.append(acc)
        merged.extend(unassigned)

        # 2. Split any single component covered by 2+ face boxes by Voronoi nearest center (strictly disjoint, inside mask).
        final_comps = []
        for comp in merged:
            covering = [
                b for b in valid_boxes
                if int(comp[b[1]:b[3], b[0]:b[2]].sum()) >= max(16, int(0.10 * (b[2] - b[0]) * (b[3] - b[1])))
            ]
            if len(covering) < 2:
                final_comps.append(comp)
                continue
            # A face the finder missed between two it saw: what lies in no box and is as large as a face is one of its own.
            left = comp.copy()
            for x0, y0, x1, y1 in covering:
                left[y0:y1, x0:x1] = False
            small = min((b[2] - b[0]) * (b[3] - b[1]) for b in covering)
            rim = max(1, round(0.1 * small ** 0.5))        # the grown rim round the boxes is no face either
            parts, n = ndimage.label(ndimage.binary_opening(left, iterations=rim))
            covering += [_box_of(parts == i) for i in range(1, n + 1) if int((parts == i).sum()) >= 0.5 * small]
            ys, xs = np.nonzero(comp)
            dists = np.stack([
                ((xs - 0.5 * (b[0] + b[2])) / max(1.0, b[2] - b[0])) ** 2
                + ((ys - 0.5 * (b[1] + b[3])) / max(1.0, b[3] - b[1])) ** 2
                for b in covering
            ], axis=0)
            owner = np.argmin(dists, axis=0)
            for bi in range(len(covering)):
                sel = owner == bi
                if int(sel.sum()) >= floor:
                    sub = np.zeros_like(arr)
                    sub[ys[sel], xs[sel]] = True
                    final_comps.append(sub)
        kept = final_comps
    elif is_face and len(kept) >= 2:
        kept = _merge_hair_cut_faces(kept)

    def listed(comps):
        rows = [{"box": _box_of(c), "mask": Image.fromarray((c.astype(np.uint8) * 255), "L")} for c in comps]
        return sorted(rows, key=lambda item: (item["box"][0], item["box"][1]))

    items = [*listed(kept), *listed(tiny)]
    dropped.sort(key=lambda item: (item["box"][0], item["box"][1]))
    return [{"number": i, **item} for i, item in enumerate(items, start=1)], dropped


def sheet_instances(step: dict, resolve) -> list[dict] | None:
    """The numbered instances of a `mask` that is the target.png of an outline_only step, or None for any other mask."""
    from PIL import Image

    if not isinstance(step.get("mask"), str) or step["mask"].startswith("$"):
        return None
    path = Path(resolve(step["mask"]))
    if not path.is_file():
        return None
    with Image.open(path) as im:
        if SHEET_KEY not in im.info:
            return None
        greys = im.convert("L")
    found = [(256 - value, greys.point(lambda v, value=value: 255 if v == value else 0))
             for value in range(255, 0, -1) if greys.histogram()[value]]
    return [{"number": number, "box": list(mask.getbbox()), "mask": mask} for number, mask in found]


def _largest_first(rows) -> str:
    size = lambda row: (row["box"][2] - row["box"][0], row["box"][3] - row["box"][1])  # noqa: E731
    ordered = sorted(rows, key=lambda row: -size(row)[0] * size(row)[1])
    return ", ".join(f"#{row['number']} {row['box']} ({size(row)[0]}x{size(row)[1]})" for row in ordered)


def _instance_sheet(source, found):
    """The picture with a numbered box round each instance, and under it each one enlarged with its number."""
    from PIL import Image, ImageDraw, ImageFont

    picture = source.convert("RGB")
    text = max(14, round(max(picture.size) / 55))
    font, line, yellow, dark = ImageFont.load_default(text), max(2, text // 8), (255, 225, 60), (20, 24, 30)

    def tag(draw, x, y, label):
        left, top, right, bottom = draw.textbbox((x, y), label, font=font)
        draw.rectangle([left - 3, top - 3, right + 3, bottom + 3], fill=dark)
        draw.text((x, y), label, fill=yellow, font=font)

    cell = max(140, min(260, picture.width // 4))
    columns = max(1, picture.width // cell)
    rows = -(-len(found) // columns)
    sheet = Image.new("RGB", (picture.width, picture.height + rows * (cell + 2 * text)), dark)
    sheet.paste(picture)
    draw = ImageDraw.Draw(sheet)
    for index, item in enumerate(found):
        x0, y0, x1, y1 = item["box"]
        draw.rectangle([x0 - line, y0 - line, x1 + line - 1, y1 + line - 1], outline=yellow, width=line)
        above = y0 - line - text - 8
        tag(draw, min(max(3, x0), picture.width - 2 * text), above if above > 0 else min(y1 + line + 4, picture.height - text - 8), f"#{item['number']}")
        half = max(x1 - x0, y1 - y0) * .9
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        crop = picture.crop((max(0, round(cx - half)), max(0, round(cy - half)),
                             min(picture.width, round(cx + half)), min(picture.height, round(cy + half))))
        scale = min((cell - 8) / crop.width, (cell - 8) / crop.height)
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
        x, y = index % columns * cell + 4, picture.height + index // columns * (cell + 2 * text) + 4
        sheet.paste(crop, (x, y))
        tag(draw, x + 4, y + cell, f"#{item['number']}  {x1 - x0}x{y1 - y0}")
    return sheet


def _run_outline(step, hard_mask, source, dest, resolve):
    """`outline_only`: number what the search found, paint nothing. `target.png` keeps the numbers for the next call."""
    import numpy as np
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    import artifacts

    found = sheet_instances(step, resolve)
    dropped = []
    if found is None:
        found, dropped = find_instances(hard_mask, face_boxes=_cpu_face_boxes(step, resolve), is_face=_is_face_element(step), small=True)
    if not found:
        raise ValueError("Only specks under 16 px were found. Name another part, or use box [x0, y0, x1, y1]")
    dropped += [{"box": item["box"], "pixels": item["mask"].histogram()[255]} for item in found[SHEET_MOST:]]
    found = found[:SHEET_MOST]
    target = np.zeros((source.height, source.width), dtype=np.uint8)
    for item in found:
        target[np.asarray(item["mask"]) > 0] = 256 - item["number"]
    note = PngInfo()
    note.add_text(SHEET_KEY, str(len(found)))
    Image.fromarray(target, "L").save(dest / "target.png", pnginfo=note)
    out_path = dest / "outline-preview.png"
    _instance_sheet(source, found).save(out_path)
    rows = [{"number": item["number"], "box": item["box"], "pixels": item["mask"].histogram()[255]} for item in found]
    label = step.get("element") or "mask"
    run = dest.parent.name if artifacts.RUN_ID.fullmatch(dest.parent.name) else "RUN"
    text = (f"Nothing was painted. Found {len(rows)} {label} instance{'s' * (len(rows) != 1)}, largest first: {_largest_first(rows)}. "
            f"Look at the numbers in outline-preview.png. The next call takes mask \"@{run}:{step.get('id', 'STEP')}/target.png\" instead of "
            "part, with instances such as [2] or {\"2\": \"words\"}; it does not search again.")
    drop_note = f"Not numbered: {len(dropped)} pieces, specks under 16 px or past the {SHEET_MOST} numbers." if dropped else None
    (dest / "instances.json").write_text(json.dumps({"element": step.get("element"), "count": len(rows), "instances": rows, "dropped": dropped}, indent=2) + "\n")
    (dest / "paste.json").write_text(json.dumps({
        "schema": "artpipe.paste/1", "mode": "outline_only", "outside_changed": 0, "outside_max": 0, "alpha_max": 0,
        "instances": rows, "instances_note": text, **({"dropped_note": drop_note} if drop_note else {})}, indent=2) + "\n")
    return out_path


def split_mask_instances(mask) -> list[dict]:
    """Compatibility wrapper returning the left-to-right mask instances from `find_instances`."""
    return find_instances(mask)[0]


def validate_instances(raw) -> None:
    """Validate `instances`: int >= 1, list of ints / {number, prompt?}, or {number: prompt}."""
    if raw is None:
        return
    if type(raw) is int:
        if raw < 1:
            raise ValueError("instances must be a 1-based positive integer")
        return
    if isinstance(raw, list):
        if not raw:
            raise ValueError("instances list must not be empty")
        for item in raw:
            if type(item) is int and item >= 1:
                continue
            if (isinstance(item, dict) and type(item.get("number")) is int and item["number"] >= 1
                    and set(item) <= {"number", "prompt"}
                    and ("prompt" not in item or (isinstance(item["prompt"], str) and item["prompt"].strip()))):
                continue
            raise ValueError("instances list entries must be positive integers or {number, prompt?} objects")
        return
    if isinstance(raw, dict):
        if not raw:
            raise ValueError("instances object must not be empty")
        for key, val in raw.items():
            skey = str(key).strip()
            if not skey.isdigit() or int(skey) < 1:
                raise ValueError(f"instances key {key!r} must be a 1-based positive integer")
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"instances[{key!r}] must be a nonempty prompt string")
        return
    raise ValueError("instances must be an integer, list, or {number: prompt} object")


def select_instances(found: list[dict], raw, default_prompt: str) -> list[tuple[dict, str]]:
    """Resolve `instances` against left-to-right `found` items into [(instance, prompt)]."""
    by_num = {item["number"]: item for item in found}
    if raw is None:
        return [(item, default_prompt) for item in found]
    wanted: list[tuple[int, str]] = []
    if type(raw) is int:
        wanted = [(raw, default_prompt)]
    elif isinstance(raw, list):
        for entry in raw:
            if type(entry) is int:
                wanted.append((entry, default_prompt))
            else:
                wanted.append((entry["number"], entry.get("prompt") or default_prompt))
    elif isinstance(raw, dict):
        for key, prompt in sorted(raw.items(), key=lambda kv: int(str(kv[0]))):
            wanted.append((int(str(key)), prompt))
    missing = [num for num, _ in wanted if num not in by_num]
    if missing:
        raise ValueError(f"instances {missing} out of range; found {len(found)}, largest first: {_largest_first(found)}")
    return [(by_num[num], prompt) for num, prompt in wanted]


def planned_instance_count(step: dict, resolve=None) -> int:
    """How many instances are known to be painted at plan time (for scaling planned duration)."""
    if step.get("outline_only") or not wants_instance_split(step):
        return 1
    raw = step.get("instances")
    if type(raw) is int:
        return 1
    if isinstance(raw, (list, dict)) and raw:
        return len(raw)
    if step.get("mask") and resolve is not None:
        found, _ = plan_instances(step, resolve)
        return max(1, len(found))
    return 1


def plan_instances(step: dict, resolve) -> tuple[list[dict], str | None]:
    """Plan-time instance summary using the same `find_instances` when a mask exists, else 'counted when it runs'."""
    if step.get("outline_only"):
        return [], "Only the search runs: it numbers what it finds on one sheet and paints nothing."
    if not wants_instance_split(step):
        return [], None
    if numbered := sheet_instances(step, resolve):
        chosen = {item["number"] for item, _ in select_instances(numbered, step.get("instances"), "")}
        rows = [{"number": item["number"], "box": item["box"]} for item in numbered]
        return rows, "Takes the numbers of the sheet: " + _largest_first([row for row in rows if row["number"] in chosen]) + "."
    mask_ref = step.get("mask")
    if isinstance(mask_ref, str) and mask_ref and not mask_ref.startswith("$"):
        try:
            mpath = Path(resolve(mask_ref))
            if mpath.is_file():
                from PIL import Image
                with Image.open(mpath) as mim:
                    found, dropped = find_instances(mim.convert("L"), face_boxes=_cpu_face_boxes(step, resolve), is_face=_is_face_element(step))
                rows = [{"number": item["number"], "box": item["box"]} for item in found]
                parts = []
                if len(rows) >= 2 or step.get("instances") is not None:
                    listed = ", ".join(f"#{r['number']} {r['box']}" for r in rows)
                    parts.append(f"Found {len(rows)} instances left to right: {listed}.")
                if drop_note := _dropped_pieces_note(dropped):
                    parts.append(drop_note)
                return rows, (" ".join(parts) if parts else None)
        except Exception:
            pass
    elem = step.get("element") or "mask"
    raw = step.get("instances")
    if raw is not None:
        n = 1 if type(raw) is int else len(raw)
        return [], (f"Instances of {elem!r} are counted when it runs (time shown for {n} selected instance{'s' * (n != 1)}). Small faces far behind "
                    "count too, so the numbers can fall on others: outline_only: true first gives a sheet with the numbers.")
    return [], (f"Instances of {elem!r} are counted when it runs; time shown is for one instance and grows with each one found. "
                "With several people, outline_only: true first gives a sheet with their numbers.")


def rgb2lab(rgb):
    """sRGB uint8/float [0..255] -> CIELAB (D65, 2-degree) via shared `checks.colour`."""
    import numpy as np
    from checks import colour

    return colour.srgb_to_lab(rgb, scale="byte").astype(np.float32)


def paths(job: dict):
    """Yield `(container, key)` pairs for any mask paths inside `reference_crops`."""
    rc = job.get("reference_crops")
    if isinstance(rc, list):
        for item in rc:
            if isinstance(item, dict) and "mask" in item:
                yield item, "mask"


def wanted(job: dict) -> bool:
    return not job.get("keep_unchanged") and "crop_context" in job and bool(job.get("mask") or job.get("box") or job.get("element"))


def repair_recipe(job: dict) -> dict | None:
    """Translate a repair that repaint can render without losing its options."""
    import model_profiles as profiles

    if job["kind"] not in profiles.REPAIR or job.get("batch_size", 1) != 1 or "tile_size" in job:
        return None
    mode = profiles.repair_mode(job)
    engine = job.get("engine") or profiles.default_engine(job)
    step = {**job, "kind": "repaint", "engine": engine}
    if mode == "outpaint" and (engine in NATIVE_EXTEND_ENGINES or job.get("method") == "fill"):
        step.setdefault("pad", [128, 0, 128, 0])
        if job.get("method") == "fill":
            return {**step, "latent_mask": False}
        if step.get("prefill") == "gray":
            step["prefill"] = "grey"
        return step
    if mode == "inpaint" and job.get("mask") and engine == "klein":
        return {**step, "latent_mask": False}
    if mode == "inpaint" and job.get("mask") and engine in NATIVE_INPAINT_ENGINES:
        if "grow" in job and "inpaint_latent" not in job and not native_fill(step):
            amount = job.get("denoise", profiles.REPAIR_DENOISE[mode])
            if amount >= 0.8:
                step["inpaint_latent"] = "vae_inpaint"
        return step
    return None


def run_repair_recipe(step: dict, dest: Path, resolve, render) -> Path:
    """Run repaint while delivering the repair source and result names. `source.png` and `mask.png` show the whole picture;
    the model used the files in `crop/` or `extend_work/` and the extension edit mask."""
    from PIL import Image

    result = run_repaint(step, dest, resolve, render, repair_canvas=True)
    if not step.get("pad"):
        with Image.open(resolve(step["input"])) as given:
            given.convert("RGBA" if given.has_transparency_data else "RGB").save(dest / "source.png")
    return result


def _border_rgb(im):
    from checks import figure as fig

    return fig.border_colour(im, width=1, method="median")


def _crop_clamped_or_padded(im, wx0: int, wy0: int, wx1: int, wy1: int, keep_box=None):
    """Cut `[wx0, wy0, wx1, wy1]` from `im`, shifting inside bounds and filling overhang with border colour."""
    import transform

    win = transform.shift_inside([wx0, wy0, wx1, wy1], im.size, keep_box)
    raster = transform.from_pil(im, exif="ignore")
    fill = list(_border_rgb(im)) + ([255] if im.mode == "RGBA" else [])
    if raster.mode != im.mode or im.mode not in ("RGB", "RGBA"):
        raise ValueError(f"reference crops take RGB or RGBA images, not {im.mode}")
    return transform.to_pil(transform.window(raster, win, fill)), win


def cut_reference(ref_path, spec, input_size, mask_bbox, crop_box, target_size, dest_path, resolve):
    """Cut a reference image to the matching element at the same scale as the input crop in `target_size`."""
    from PIL import Image

    if spec in (None, "full"):
        return resolve(ref_path), {"mode": "full"}

    with Image.open(resolve(ref_path)) as opened:
        ref_im = opened.convert("RGBA") if "A" in opened.getbands() else opened.convert("RGB")
    rw, rh = ref_im.size
    iw, ih = input_size
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)

    if spec == "same":
        sx, sy = rw / max(1, iw), rh / max(1, ih)
        wx0, wy0 = round(cx0 * sx), round(cy0 * sy)
        wx1, wy1 = max(wx0 + 16, round(cx1 * sx)), max(wy0 + 16, round(cy1 * sy))
        cut, rbox = _crop_clamped_or_padded(ref_im, wx0, wy0, wx1, wy1)
        resize_pil(cut, target_size).save(dest_path)
        return dest_path, {"mode": "same", "box": rbox, "size": list(target_size), "scale": round(rh / max(1, ih), 4)}

    cfg = {"box": spec} if isinstance(spec, list) else dict(spec)
    rm = None
    if "element" in cfg and "mask" not in cfg:
        import segment

        seg_out = Path(dest_path).parent / (Path(dest_path).stem + "_seg")
        mpath = segment.segment_element_mask(resolve(ref_path), cfg["element"], seg_out, predictor=cfg.get("_predictor"))
        with Image.open(mpath) as m_im:
            rm = m_im.convert("L")
        if rm.size != ref_im.size or rm.getbbox() is None:
            raise ValueError("reference_crops segmented element mask is empty")
        ex0, ey0, ex1, ey1 = rm.getbbox()
    elif "mask" in cfg:
        with Image.open(resolve(cfg["mask"])) as m_im:
            rm = m_im.convert("L")
        if rm.size != ref_im.size or rm.getbbox() is None:
            raise ValueError("reference_crops mask must match its reference image and be nonempty")
        ex0, ey0, ex1, ey1 = rm.getbbox()
    else:
        ex0, ey0, ex1, ey1 = cfg["box"]
        if ex1 > rw or ey1 > rh:
            raise ValueError(f"reference_crops box {cfg['box']} exceeds reference size {[rw, rh]}")

    mirror = bool(cfg.get("mirror", False))
    if mirror:
        ref_im = ref_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rm is not None:
            rm = rm.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ex0, ex1 = rw - ex1, rw - ex0

    pad = round(max(ex1 - ex0, ey1 - ey0) * float(cfg.get("context", 0.0)))
    bx0, by0 = max(0, ex0 - pad), max(0, ey0 - pad)
    bx1, by1 = min(rw, ex1 + pad), min(rh, ey1 + pad)
    swatch = ref_im.crop((bx0, by0, bx1, by1))
    fill = _border_rgb(ref_im) + ((255,) if ref_im.mode == "RGBA" else ())
    if rm is not None and pad == 0:
        bg_patch = Image.new(swatch.mode, swatch.size, fill)
        swatch = Image.composite(swatch, bg_patch, rm.crop((bx0, by0, bx1, by1)))

    mx0, my0, mx1, my1 = mask_bbox
    mw, mh = max(1, mx1 - mx0), max(1, my1 - my0)
    ew, eh = max(1, ex1 - ex0), max(1, ey1 - ey0)
    scale_mode = cfg.get("scale", "canvas")
    if scale_mode == "canvas":
        ref_to_input = ih / max(1, rh)
    elif scale_mode == "element":
        ref_to_input = max(mw, mh) / max(ew, eh)
    else:
        ref_to_input = float(scale_mode) * (ih / max(1, rh))

    tw, th = int(target_size[0]), int(target_size[1])
    px_scale_x = (tw / cw) * ref_to_input
    px_scale_y = (th / ch) * ref_to_input
    sw_w = max(16, round((bx1 - bx0) * px_scale_x))
    sw_h = max(16, round((by1 - by0) * px_scale_y))
    if sw_w > tw or sw_h > th:
        fit = min(tw / sw_w, th / sw_h)
        sw_w, sw_h = max(16, round(sw_w * fit)), max(16, round(sw_h * fit))

    scaled_swatch = resize_pil(swatch, (sw_w, sw_h))
    framed = Image.new(ref_im.mode, (tw, th), fill)
    framed.paste(scaled_swatch, ((tw - sw_w) // 2, (th - sw_h) // 2))
    framed.save(dest_path)
    return dest_path, {
        "mode": "element" if scale_mode == "element" else "box",
        "element_box": [int(ex0), int(ey0), int(ex1), int(ey1)],
        "box": [int(bx0), int(by0), int(bx1), int(by1)],
        "swatch_size": [int(sw_w), int(sw_h)],
        "size": [tw, th],
        "scale": round(float(ref_to_input), 4),
        "mirror": mirror,
    }


# ---------------------------------------------------------------------------
# Masked paste through the compose block (one W3C layer with a mask over the protected source)
# ---------------------------------------------------------------------------


def paste_layer(source, fresh, mask, *, preserve_alpha: bool = True):
    """Composite `fresh` over `source` through `'L'` `mask` with `compose.compose_layers`.

    Pixels where `mask == 0` are protected (byte-identical). With `preserve_alpha` the source alpha is kept
    exactly; this is byte-identical to the former `Image.composite` + `putalpha` path (bench parity test).
    Without it the layer is composited W3C "normal" over the source, so on transparent source pixels the
    fresh colour is not mixed with the hidden RGB of transparent pixels (identical on opaque sources).
    """
    import numpy as np
    from PIL import Image
    import compose

    src_rgba = source.convert("RGBA") if source.mode != "RGBA" else source
    fr = fresh.convert("RGBA") if fresh.mode != "RGBA" else fresh
    if fr.size != src_rgba.size:
        fr = resize_pil(fr, src_rgba.size)
    m = mask.convert("L") if mask.mode != "L" else mask
    raster, _, _ = compose.compose_layers(
        [{"image": fr.convert("RGB"), "mask": m, "blend": "normal", "opacity": 1.0}],
        size=src_rgba.size,
        base=src_rgba,
        protect=np.asarray(m, dtype=np.uint8) == 0,
        space="srgb",
        alpha="straight",
        keep_base_alpha=preserve_alpha,
        exif="ignore",
    )
    out = Image.fromarray(raster.px, "RGBA")
    if source.mode == "RGB" and not preserve_alpha:
        return out.convert("RGB")
    return out


def paste_masked(folder: Path, source, fresh, mask, leaf: str, names=()):
    """Write `changes.png`, `outside-diff.png`, `changes.json` and `leaf` via `compose.finish_masked_edit`,
    which raises if any pixel outside the mask or any source alpha changed."""
    import compose

    return compose.finish_masked_edit(folder, source, fresh, mask, leaf, names)


def paste_patch(img, patch, box_xyxy, mask, feather: int = 6):
    """Paste an edited close-up `patch` into `box_xyxy` of `img`, blended through its feathered mask."""
    import numpy as np
    from PIL import Image, ImageFilter

    size = (box_xyxy[2] - box_xyxy[0], box_xyxy[3] - box_xyxy[1])
    small = resize_pil(patch.convert(img.mode), size)
    m_arr = np.asarray(mask)
    m_u8 = (m_arr.astype(np.uint8) * 255) if m_arr.dtype == bool else np.asarray(m_arr, dtype=np.uint8)
    m = resize_pil(Image.fromarray(m_u8, "L"), size)
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    out = img.copy()
    out.paste(small, box_xyxy[:2], m)
    return out


# ---------------------------------------------------------------------------
# Post-redraw adjustments (`keep_backdrop`, `match_edge`, `intended_colours`)
# ---------------------------------------------------------------------------


def keep_backdrop(redraw, before, mask, levels: int):
    """Undo the redraw's drift on a flat backdrop inside the mask."""
    import numpy as np
    from PIL import Image

    r = np.asarray(redraw.convert("RGB"), np.float32)
    c = np.asarray(before.convert("RGB"), np.float32)
    m = np.asarray(mask) > 0
    cols, counts = np.unique(c.reshape(-1, 3), axis=0, return_counts=True)
    ref = cols[counts.argmax()]
    flat = (np.abs(c - ref).max(2) < 6) & m
    if flat.sum() < 200:
        return redraw, None
    near = flat & (np.abs(r - np.median(r[flat], 0)).max(2) < levels)
    if near.sum() < 100:
        return redraw, None
    shift = r[near].mean(0)
    v = shift - ref
    t = np.clip(((r - ref) @ v) / max(float(v @ v), 1e-6), 0, 1)[..., None]
    a = (np.clip(1 - np.abs(r - (ref + t * v)).max(2) / levels, 0, 1) * m)[..., None]
    out = np.clip(np.rint(r * (1 - a) + ref * a), 0, 255).astype(np.uint8)
    fixed = Image.fromarray(out).convert("RGBA")
    fixed.putalpha(redraw.convert("RGBA").getchannel("A"))
    return fixed, [round(float(val), 2) for val in ref - shift]


def undo_drift(redraw, before, mask, reach: int = 64):
    """Take an edit model's own colour drift out of a repair. The model shifts a colour the same way inside and beside the
    mask, and beside it the right value is known: each masked pixel gets the mean shift of the pixels there that the
    model painted in the same colour. A colour not found beside the mask stays."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage, spatial

    new = np.array(redraw.convert("RGBA"))
    old = np.asarray(before.convert("RGB"), np.float32)
    hole = np.asarray(mask.convert("L")) > 0
    far = ndimage.distance_transform_edt(~hole)
    ring = (far > 2) & (far <= reach) & (np.asarray(before.convert("RGBA"))[..., 3] > 250)
    if not hole.any() or ring.sum() < 64:
        return redraw
    flat = [ndimage.uniform_filter(a.astype(np.float32), (5, 5, 0)) for a in (new[..., :3], old)]  # no fine detail
    ring &= np.abs(flat[1] - flat[0]).max(-1) <= 24       # more than that is something new, not drift
    if ring.sum() < 64:
        return redraw
    seen, shift = flat[0][ring], (flat[1] - flat[0])[ring]
    pick = np.random.default_rng(0).permutation(len(seen))[:20000]
    near, at = spatial.cKDTree(seen[pick]).query(flat[0][hole], k=min(32, len(pick)))
    weight = np.exp(-(near / 10.0) ** 2)[..., None]
    move = (shift[pick][at] * weight).sum(1) / (weight.sum(1) + 1.0)
    layer = np.zeros_like(old)
    layer[hole] = np.clip(move, -20, 20)
    share = ndimage.gaussian_filter(hole.astype(np.float32), 2)[..., None]
    layer = ndimage.gaussian_filter(layer, (2, 2, 0)) / np.maximum(share, 1e-3)
    new[hole, :3] = np.clip(np.rint(new[hole, :3] + layer[hole]), 0, 255).astype(np.uint8)
    return Image.fromarray(new, "RGBA")



def restore_flat_fill_ground(redraw, before, mask):
    """Match an edit model's flat paper tint to an opaque, solid source backdrop.

    Only act when the original ground outside the selection is essentially one
    colour and the model lays one similarly flat colour across both sides of
    the edge. Use the aligned candidate for cut detection as well as the paste.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    hole = np.asarray(mask.convert("L")) > 127
    inner, outer = (ndimage.distance_transform_edt(region) for region in (hole, ~hole))
    inside, outside = (distance > 3 for distance in (inner, outer))
    inside &= inner <= 12
    outside &= outer <= 12
    if min(np.count_nonzero(inside), np.count_nonzero(outside)) < 200:
        return redraw, None
    original = np.asarray(before.convert("RGBA"))[outside].astype(np.float32)
    ground = np.median(original[:, :3], axis=0)
    known = (np.abs(original[:, :3] - ground).max(axis=1) <= 2) & (original[:, 3] == 255)
    if known.mean() < .99:
        return redraw, None
    candidate = np.array(redraw.convert("RGBA"))
    rgb = candidate[..., :3].astype(np.float32)
    paper = np.median(rgb[outside], axis=0)
    distance = np.abs(rgb - paper).max(axis=2)
    if min((distance[inside] <= 8).mean(), (distance[outside] <= 8).mean()) < .95:
        return redraw, None
    shift = ground - paper
    if np.abs(shift).max() <= 2:
        return redraw, None
    # A light object can be the same colour as the paper. Work only on
    # ground connected to the outside band, with a soft edge into its shading.
    near_paper = distance <= 12
    connected = ndimage.binary_propagation(outside & near_paper, mask=near_paper)
    to_ground = ndimage.distance_transform_edt(~connected)
    fade = np.clip((24 - distance) / 18, 0, 1) * np.clip(1 - to_ground / 3, 0, 1)
    corrected = rgb + fade[..., None] * shift
    corrected[connected & (distance <= 6)] = ground
    candidate[..., :3] = np.clip(np.rint(corrected), 0, 255).astype(np.uint8)
    return Image.fromarray(candidate), {"source_rgb": ground.tolist(), "candidate_rgb": paper.tolist()}


RESHAPE_DE = 9.0     # colour distance that counts as redrawn, above the edit model's own drift and noise


def changed_area(before, after, mask, protect=None) -> tuple:
    """Where an edit of the whole picture really drew the new thing: the changed areas that meet the selection, closed
    and a little wider. Returns the mask and its facts, or None when nothing there changed."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    hole = np.asarray(mask.convert("L")) > 127
    old, new = (np.asarray(im.convert("RGB")) for im in (before, after))
    lab = [ndimage.gaussian_filter(rgb2lab(x), (1.5, 1.5, 0)) for x in (old, new)]
    unit = max(1, round(max(hole.shape) / 512))
    round_ = ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), unit)
    moved = np.linalg.norm(lab[1] - lab[0], axis=-1) > RESHAPE_DE
    moved = ndimage.binary_opening(moved, round_)
    moved = ndimage.binary_closing(np.pad(moved, 8 * unit), round_, iterations=4)[8 * unit:-8 * unit, 8 * unit:-8 * unit]
    parts, _ = ndimage.label(moved)
    meets = np.bincount(parts[ndimage.binary_dilation(hole, round_, iterations=2)], minlength=parts.max() + 1)
    meets[0] = 0
    area = np.isin(parts, np.nonzero(meets >= 16 * unit * unit)[0])
    if not area.any():
        return None, {}
    # The selected thing comes from the edit as a whole: where old and new share a colour, only scraps of it changed.
    chosen, _ = ndimage.label(hole)
    touched = np.unique(chosen[area & hole])
    area = ndimage.binary_dilation(ndimage.binary_fill_holes(area | np.isin(chosen, touched[touched > 0])), round_, iterations=3)
    if protect is not None:
        area &= np.asarray(protect.convert("L")) < 128
    facts = {"selected": round(float(hole.mean()), 4), "painted": round(float(area.mean()), 4),
             "outside_selection": round(float((area & ~hole).sum() / area.sum()), 3)}
    return Image.fromarray(area.astype(np.uint8) * 255), facts


def match_edge(redraw, before, mask, band: int):
    """Shift the redrawn element's CIELAB colour so it continues the element it joins at the mask edge."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    from checks import colour

    m = np.asarray(mask) > 127
    r = np.asarray(redraw.convert("RGB"))
    c = np.asarray(before.convert("RGB"))
    lr = colour.srgb_to_lab(r, scale="byte").astype(np.float32)
    lc = colour.srgb_to_lab(c, scale="byte").astype(np.float32)
    edge = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    cols, counts = np.unique(edge, axis=0, return_counts=True)
    bg = cols[counts.argmax()].astype(int)
    fg = np.abs(c.astype(int) - bg).max(2) > 12
    ring_out = ndimage.binary_dilation(m, iterations=band) & ~m & fg
    ring_in = m & ~ndimage.binary_erosion(m, iterations=band)
    if ring_out.sum() < 50:
        return redraw, None
    bins = np.round(lc[ring_out] / 6).astype(int)
    keys, counts = np.unique(bins, axis=0, return_counts=True)
    centre = lc[ring_out][(bins == keys[counts.argmax()]).all(1)].mean(0)
    out_px = lc[ring_out][np.linalg.norm(lc[ring_out] - centre, axis=1) < 20]
    fg_r = np.abs(r.astype(int) - bg).max(2) > 12
    near_in = ring_in & fg_r & (np.linalg.norm(lr - centre, axis=2) < 20)
    if len(out_px) < 50 or near_in.sum() < 50:
        return redraw, None
    inner = lr[near_in].mean(0)
    offset = out_px.mean(0) - inner
    w = (np.clip(1 - np.linalg.norm(lr - inner, axis=2) / 30, 0, 1) * m * fg_r)[..., None]
    rgb = colour.lab_to_srgb(lr + offset * w)
    image = Image.fromarray(rgb).convert("RGBA")
    image.putalpha(redraw.convert("RGBA").getchannel("A"))
    return image, [round(float(val), 2) for val in offset]


# ---------------------------------------------------------------------------
# Measured Paste & Extend Checks (`paste_check`, `extend_check`, `measure_leak`)
# ---------------------------------------------------------------------------


def measure_leak(raw_piece, before_crop, hard_mask_crop, *, level_tol: int = 32, min_blob: int = 32) -> dict:
    """Measure structural redraw changes that spilled outside the edit mask inside the crop window."""
    import numpy as np
    from scipy import ndimage

    m = np.asarray(hard_mask_crop) > 0
    out = ~ndimage.binary_dilation(m, iterations=3)
    if not out.any():
        return {"leak_share": 0.0, "outside_share": 0.0, "border_share": 0.0, "leak_pixels": 0}
    ring = ndimage.binary_dilation(m, iterations=14) & out
    r = np.asarray(raw_piece.convert("RGB"), np.float32)
    b = np.asarray(before_crop.convert("RGB"), np.float32)
    drift = np.median(r[out] - b[out], axis=0) if int(out.sum()) >= 64 else np.zeros(3, np.float32)
    diff = (np.abs((r - b) - drift).max(axis=2) > level_tol) & out
    labels, n = ndimage.label(diff)
    if n > 0:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        leaked = np.isin(labels, np.nonzero(sizes >= min_blob)[0])
    else:
        leaked = np.zeros_like(out)
    out_sh = float(leaked[out].mean())
    bnd_sh = float(leaked[ring].mean()) if ring.any() else 0.0
    leak_sh = max(out_sh, bnd_sh)
    return {
        "leak_share": round(leak_sh, 4),
        "outside_share": round(out_sh, 4),
        "border_share": round(bnd_sh, 4),
        "leak_pixels": int(leaked.sum()),
    }


def _as_rgba_array(image_or_path, size=None):
    import numpy as np
    from PIL import Image

    if isinstance(image_or_path, np.ndarray):
        arr = np.asarray(image_or_path, np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
        elif arr.shape[2] == 3:
            arr = np.dstack([arr, np.full(arr.shape[:2], 255, dtype=np.uint8)])
        if size and (arr.shape[1], arr.shape[0]) != tuple(size):
            arr = np.asarray(resize_pil(Image.fromarray(arr, "RGBA"), size), np.uint8)
        return arr
    if isinstance(image_or_path, Image.Image):
        im = image_or_path.convert("RGBA")
        if size and im.size != tuple(size):
            im = resize_pil(im, size)
        return np.asarray(im, np.uint8)
    with Image.open(image_or_path) as opened:
        im = opened.convert("RGBA")
        if size and im.size != tuple(size):
            im = resize_pil(im, size)
        return np.asarray(im, np.uint8)


def _as_mask_array(mask_or_path, size=None):
    import numpy as np
    from PIL import Image

    if isinstance(mask_or_path, np.ndarray):
        arr = mask_or_path
        if arr.dtype == bool:
            out = arr.astype(np.uint8) * 255
        elif arr.ndim == 3:
            out = np.asarray(arr[..., 0], np.uint8)
        else:
            out = np.asarray(arr, np.uint8)
        if size and (out.shape[1], out.shape[0]) != tuple(size):
            out = np.asarray(Image.fromarray(out, "L").resize(tuple(size), Image.Resampling.NEAREST), np.uint8)
        return out
    if isinstance(mask_or_path, Image.Image):
        im = mask_or_path.convert("L")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.NEAREST)
        return np.asarray(im, np.uint8)
    with Image.open(mask_or_path) as opened:
        im = opened.convert("L")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.NEAREST)
        return np.asarray(im, np.uint8)


def seam_band(lab_a, lab_b, mask, feather: int, *, arc: int = 0, ref_outer: bool = False,
              intended_lab=None, paint_lab=None, locate: bool = False, redraw_lab=None) -> dict:
    """Colour step the paste added at its boundary, without trusting `before` inside the mask.

    Along each ordered contour point's inward normal, three bands of equal width W = feather + 3 are read:
    the boundary band (1 px outside to feather + 2 px inside, spanning the feathered blend), the band just
    inside it and the band just outside it. Over arcs of `arc` points (an eighth of the perimeter, 24 to
    96) the band steps are averaged as signed CIELAB vectors. A band's excess is its mean step's norm minus
    the larger neighbouring band's: content that crosses the boundary at random crosses the neighbours too,
    a colour or brightness mismatch of the redraw does not. The excess of `before` (an outline that was
    already on the boundary) is subtracted. Returns the largest arc excess (dE) and the share of arcs above
    6 dE.

    `ref_outer`: the excess of `before` is its boundary step minus its outside band only. Use it when `before`
    is the input whose inside the paste replaces (its inner band carries no information about the boundary).
    A declared `intended_lab` palette can account for the contrast at an aligned old outline; `paint_lab` are
    the declared colours without their shades.
    `redraw_lab` is the whole redraw of a model that never saw the mask. A step it has at the contour as well is
    its picture, not the paste: only the colour difference between the two steps can be a join. Where it has no such
    step, as when the paint runs on past the mask, the thing does not end there, and neither a declared colour nor
    an old outline excuses the contrast.
    With `locate`, report the image-space box of the strongest positive arc."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from checks import colour

    m = mask > 0
    h, w = m.shape
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    dist = ndi.distance_transform_edt(m).astype(np.float32) - ndi.distance_transform_edt(~m).astype(np.float32)
    gy, gx = np.gradient(ndi.gaussian_filter(dist, sigma=2.0))
    gnorm = np.hypot(gx, gy) + 1e-6
    nx, ny = gx / gnorm, gy / gnorm
    i1 = float(max(2, int(feather) + 2))
    width = i1 + 1.0
    offsets = (-1.0 - width, -1.0, i1, i1 + width)
    palette = cKDTree(intended_lab) if intended_lab is not None else None
    paints = cKDTree(paint_lab) if paint_lab is not None else palette
    declared = False
    if palette is not None:     # over the whole subject: its rim can have a colour of its own
        repainted = lab_a[(mask > 192) & (np.linalg.norm(lab_a - lab_b, axis=-1) > 6.0)][::5]
        declared = len(repainted) > 0 and (palette.query(repainted)[0] <= PALETTE_DELTA_E).mean() >= .25
    out = []
    peak, peak_box = 0.0, None
    for cnt in contours:
        pts = cnt[:, 0, :]
        n = len(pts)
        if n < 16:
            continue
        cx, cy = pts[:, 0], pts[:, 1]
        ys = [np.clip(np.rint(cy + o * ny[cy, cx]).astype(int), 0, h - 1) for o in offsets]
        xs = [np.clip(np.rint(cx + o * nx[cy, cx]).astype(int), 0, w - 1) for o in offsets]
        on_frame = (cx <= 1) | (cy <= 1) | (cx >= w - 2) | (cy >= h - 2)
        valid = ~on_frame & ~m[ys[0], xs[0]] & ~m[ys[1], xs[1]] & m[ys[2], xs[2]] & m[ys[3], xs[3]]

        def bands(lab):
            v = [lab[ys[k], xs[k]] for k in range(4)]
            return v[2] - v[1], v[1] - v[0], v[3] - v[2]

        bands_a, bands_b = bands(lab_a), bands(lab_b)
        plain_a = [band.copy() for band in bands_a]
        beyond = across_a = across_r = None
        if redraw_lab is not None:
            # A colour difference, not one of sizes: old paint left along the contour is no part of the redraw.
            beyond = bands_a[0] - bands(redraw_lab)[0]
            # A few pixels out, past a rim the mask may have left on the thing.
            oy = np.clip(np.rint(cy - 5 * ny[cy, cx]).astype(int), 0, h - 1)
            ox = np.clip(np.rint(cx - 5 * nx[cy, cx]).astype(int), 0, w - 1)
            across_a, across_r = (np.linalg.norm(lab[ys[2], xs[2]] - lab[oy, ox], axis=-1) for lab in (lab_a, redraw_lab))
        stepped = old_outline = halo = np.zeros(n, dtype=bool)
        if palette is not None:
            # A declared colour can change the contrast of an existing outline without adding
            # a join. Require the old edge at the contour and the new colour beyond the blend.
            iy = np.clip(np.rint(cy + 2 * ny[cy, cx]).astype(int), 0, h - 1)
            ix = np.clip(np.rint(cx + 2 * nx[cy, cx]).astype(int), 0, w - 1)
            old_inside = lab_b[iy, ix]
            old_edge = old_inside - lab_b[ys[1], xs[1]]
            old_inner = old_inside - lab_b[ys[2], xs[2]]
            new_inside = lab_a[ys[3], xs[3]]
            paint_rgb = colour.lab_to_srgb_unit(new_inside)
            matches_blend = np.ones(n, dtype=bool)
            for y, x in ((iy, ix), (ys[2], xs[2])):
                alpha = mask[y, x, None] / 255.0
                base_rgb = colour.lab_to_srgb_unit(lab_b[y, x])
                mixed = colour.srgb_to_lab(base_rgb * (1 - alpha) + paint_rgb * alpha, scale="unit")
                matches_blend &= np.linalg.norm(lab_a[y, x] - mixed, axis=-1) <= PASTE_LIMITS["seam_band"]
            expected = (m[iy, ix] & (np.linalg.norm(old_edge, axis=-1) >= 8.0)
                        & (np.linalg.norm(old_inner, axis=-1) <= PASTE_LIMITS["seam_band"])
                        & matches_blend
                        & (palette.query(new_inside)[0] <= PALETTE_DELTA_E)
                        & (paints.query(new_inside)[0] <= 1.75 * PALETTE_DELTA_E))
            for band in (*bands_a, *bands_b):
                band[expected] = 0
            # A mask rarely follows a photographed outline to the pixel, and shade and reflections leave the
            # palette. So also ask where the strongest new edge across the contour lies: a recoloured subject
            # has it where the old picture already had one, a join has it where the old picture was calm.
            steps = np.arange(-6, i1 + 8)
            across = [(np.clip(np.rint(cy + o * ny[cy, cx]).astype(int), 0, h - 1),
                       np.clip(np.rint(cx + o * nx[cy, cx]).astype(int), 0, w - 1)) for o in steps]
            edge_a, edge_b = (np.stack([np.linalg.norm(lab[outer] - lab[inner], axis=-1)
                                        for inner, outer in zip(across, across[3:])], axis=1) for lab in (lab_a, lab_b))
            strongest = edge_a.argmax(axis=1)
            nearby = np.abs(np.arange(edge_b.shape[1]) - strongest[:, None]) <= 1
            stepped = edge_a.max(axis=1) > 12.0
            # A halo has a second new edge further in and between the two a foreign colour or the old paint;
            # shade and reflections inside the subject stay near the declared colour.
            second = np.abs(np.arange(edge_b.shape[1]) - strongest[:, None]) > 4
            fresh = np.where(second, edge_a - ndi.maximum_filter1d(edge_b, 5, axis=1), 0)
            middle = np.clip((strongest + fresh.argmax(axis=1) + 3) // 2, 0, len(across) - 1)
            between, old_paint = (np.stack([lab[y, x] for y, x in across], axis=1)[np.arange(n), middle]
                                  for lab in (lab_a, lab_b))
            foreign = paints.query(between)[0] > 1.75 * PALETTE_DELTA_E
            foreign |= np.linalg.norm(between - old_paint, axis=-1) < 6.0
            halo = (fresh.max(axis=1) > 12.0) & foreign
            old_outline = np.where(nearby, edge_b, 0).max(axis=1) >= np.maximum(4.0, 1.5 * np.median(edge_b, axis=1))
        L = min(n, arc or int(max(24, min(96, n // 8))))
        for s0 in range(0, n, max(1, L // 2)):
            win = (s0 + np.arange(L)) % n
            win = win[valid[win]]
            if len(win) < max(12, L // 2):
                continue

            def excess(bd, outer_only=False):
                norms = [float(np.linalg.norm(x[win].mean(axis=0))) for x in bd]
                return norms[0] - (norms[1] if outer_only else max(norms[1], norms[2]))

            ends_here = beyond is None or across_r[win].mean() >= REDRAW_ENDS * across_a[win].mean()
            value = max(0.0, excess(bands_a if ends_here else plain_a) - max(0.0, excess(bands_b, ref_outer)))
            if beyond is not None and value:
                value = min(value, float(np.linalg.norm(beyond[win].mean(axis=0))))
            if declared and ends_here and value and stepped[win].sum() >= max(6, len(win) // 4):
                if old_outline[win][stepped[win]].mean() >= .45 and halo[win].mean() < .5:
                    value = 0.0
            out.append(value)
            if locate and value > peak:
                peak = value
                x = np.concatenate([coords[win] for coords in xs])
                y = np.concatenate([coords[win] for coords in ys])
                peak_box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
    if not out:
        return {"seam_band": 0.0, "seam_band_share": 0.0}
    arr = np.asarray(out)
    return {"seam_band": round(float(arr.max()), 3), "seam_band_share": round(float((arr > 6.0).mean()), 3),
            **({"seam_band_box": peak_box} if peak_box is not None else {})}


def spread_share(redraw_lab, before_lab, mask, paint_lab) -> float:
    """Share of the redrawn surroundings, 12 px and more from the mask, that moved towards a declared colour."""
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    moved = np.linalg.norm(redraw_lab - before_lab, axis=-1)
    rows, columns = np.nonzero(moved.max(axis=1))[0], np.nonzero(moved.max(axis=0))[0]
    if not len(rows):
        return 0.0
    drawn = np.s_[rows[0]:rows[-1] + 1:2, columns[0]:columns[-1] + 1:2]
    far = (ndi.distance_transform_edt(~mask) > 12)[drawn]
    if far.sum() < 200:
        return 0.0
    paints = cKDTree(paint_lab)
    nearer = paints.query(redraw_lab[drawn][far])[0] < paints.query(before_lab[drawn][far])[0] - 4.0
    return float((nearer & (moved[drawn][far] > 8.0)).mean())


def _outside_stats(before, after, mask) -> dict:
    """Count pixels changed outside `mask > 0` and max alpha delta (shared by paste_check and sub-runners)."""
    import numpy as np

    bef = _as_rgba_array(before)
    h, w = bef.shape[:2]
    aft = _as_rgba_array(after, (w, h))
    outside = _as_mask_array(mask, (w, h)) == 0
    rgb_diff = np.abs(aft[..., :3].astype(np.int16) - bef[..., :3].astype(np.int16)).max(axis=2)
    return {
        "outside_changed": int((rgb_diff[outside] > 0).sum()) if outside.any() else 0,
        "outside_max": int(rgb_diff[outside].max()) if outside.any() else 0,
        "alpha_max": int(np.abs(aft[..., 3].astype(np.int16) - bef[..., 3].astype(np.int16)).max()),
    }


def paste_check(
    after,
    before,
    mask,
    *,
    feather: int = 6,
    limits: dict | None = None,
    intended_colours: list[str] | None = None,
    prompt: str | None = None,
    check_outside: bool = False,
    seam_ref_outer: bool = False,
    redraw=None,
) -> dict:
    """Measured final-pixel paste check across all 8 styles & 3 subjects.

    Catches:
    - `outside_changed` / `alpha_max`: any leak outside `mask == 0` or source alpha change (when `check_outside=True`).
    - `seam_mean`, `seam_arc`, `boundary_grad_p90`: boundary paste seams (hard or feathered).
    - `backdrop_patch_px`, `backdrop_patch_share`: flat backdrop holes punched inside foreground.
    - `detached_island_px`: newly created disconnected floating islands.
    - `foreign_share`: off-palette colours absent from `before` context and `intended_colours`.
    - `detail_surge`: anomalous high-frequency internal noise / miniature-figure detail surge.

    `redraw`: what the paste took its pixels from, at the picture's size, from a model that never saw the mask
    (see `seam_band`). Leave it out when the model saw the mask or a hole: its picture can hold the join itself.
    It is not used on transparent pictures, nor when it gave the surroundings the declared colour too.
    """
    import numpy as np
    from PIL import ImageColor
    from scipy import ndimage as ndi
    from checks import colour

    lim = {**PASTE_LIMITS, **(limits if isinstance(limits, dict) else {})}
    bef_rgba = _as_rgba_array(before)
    h, w = bef_rgba.shape[:2]
    aft_rgba = _as_rgba_array(after, (w, h))
    bef_rgb = bef_rgba[..., :3]
    aft_rgb = aft_rgba[..., :3]
    mask_u8 = _as_mask_array(mask, (w, h))

    outside = _outside_stats(bef_rgba, aft_rgba, mask_u8)
    outside_changed = outside["outside_changed"]
    outside_max = outside["outside_max"]
    alpha_max = outside["alpha_max"]

    m = mask_u8 > 16
    m_core = mask_u8 > 192
    if not m_core.any():
        m_core = mask_u8 > 127
    if not m.any() or not m_core.any():
        reasons = []
        if check_outside and (outside_changed > 0 or alpha_max > 0):
            reasons.append(f"outside_leak {outside_changed}px (max={outside_max}, alpha_max={alpha_max})")
        return {
            "ok": not reasons,
            "reasons": reasons,
            "outside_changed": outside_changed,
            "outside_max": outside_max,
            "alpha_max": alpha_max,
            "seam_mean": 0.0,
            "seam_p90": 0.0,
            "seam_arc": 0.0,
            "seam_band": 0.0,
            "seam_band_share": 0.0,
            "boundary_grad_mean": 0.0,
            "boundary_grad_p90": 0.0,
            "backdrop_patch_px": 0,
            "backdrop_patch_share": 0.0,
            "detached_island_px": 0,
            "foreign_share": 0.0,
            "detail_surge": 1.0,
        }

    if bef_rgba[..., 3].min() < 255 or aft_rgba[..., 3].min() < 255:
        a_b = (bef_rgba[..., 3:4].astype(np.float32)) / 255.0
        a_a = (aft_rgba[..., 3:4].astype(np.float32)) / 255.0
        bg_ref = np.array([[[232.0, 232.0, 232.0]]], dtype=np.float32)
        vis_b = np.clip(np.rint(bef_rgb.astype(np.float32) * a_b + bg_ref * (1.0 - a_b)), 0, 255).astype(np.uint8)
        vis_a = np.clip(np.rint(aft_rgb.astype(np.float32) * a_a + bg_ref * (1.0 - a_a)), 0, 255).astype(np.uint8)
    else:
        vis_b = bef_rgb
        vis_a = aft_rgb

    lab_a = colour.srgb_to_lab(vis_a, scale="byte").astype(np.float32)
    lab_b = colour.srgb_to_lab(vis_b, scale="byte").astype(np.float32)
    redraw_lab = None
    if redraw is not None and aft_rgba[..., 3].min() == 255 and bef_rgba[..., 3].min() == 255:
        redraw_lab = colour.srgb_to_lab(_as_rgba_array(redraw, (w, h))[..., :3], scale="byte").astype(np.float32)
    intended_lab = paint_lab = None
    allowed_colours = list(intended_colours) if intended_colours else prompt_colours(prompt)
    if allowed_colours:
        rgb = np.array([[ImageColor.getrgb(c.strip())[:3] for c in allowed_colours]], dtype=np.uint8)
        shades = colour.srgb_to_lab(rgb, scale="byte").astype(np.float32)
        paint_lab = shades.reshape(-1, 3)
        # Include natural highlights and shadows, without randomly dropping explicit references.
        intended_lab = np.repeat(shades, 5, axis=0)
        intended_lab[:, :, 0] = np.clip(intended_lab[:, :, 0] + np.linspace(-18, 18, 5)[:, None], 0, 100)
        # The same paint in shade or in light keeps its hue and changes its strength: velvet, folds, a dark side.
        lit = np.clip(colour.srgb_to_linear(rgb, scale="byte").reshape(-1, 1, 3)
                      * np.array([.08, .15, .3, .5, .75, 1.4, 2.])[:, None], 0, 1)
        intended_lab = np.concatenate([intended_lab.reshape(-1, 3), colour.srgb_to_lab(
            colour.linear_to_srgb_unit(lit), scale="unit").reshape(-1, 3)])

    if redraw_lab is not None and paint_lab is not None and spread_share(redraw_lab, lab_b, m, paint_lab) > REDRAW_SPREAD:
        redraw_lab = None

    # 1. Contour-normal CIELAB step directly across the paste boundary (spans feathering up to d_in px).
    dist_in = ndi.distance_transform_edt(m).astype(np.float32)
    dist_out = ndi.distance_transform_edt(~m).astype(np.float32)
    gy, gx = np.gradient(ndi.gaussian_filter(dist_in - dist_out, sigma=1.5))
    gnorm = np.hypot(gx, gy) + 1e-6
    nx, ny = gx / gnorm, gy / gnorm

    contour = m & ~ndi.binary_erosion(m, iterations=1)
    contour[:4, :] = contour[-4:, :] = contour[:, :4] = contour[:, -4:] = False
    cy, cx = np.nonzero(contour)

    d_out = 3.0
    d_in = float(max(4, min(14, int(feather) + 3)))
    seam_mean = seam_p90 = seam_arc = 0.0
    if len(cy) >= 16:
        iy = np.clip(np.rint(cy + d_in * ny[cy, cx]).astype(int), 0, h - 1)
        ix = np.clip(np.rint(cx + d_in * nx[cy, cx]).astype(int), 0, w - 1)
        oy = np.clip(np.rint(cy - d_out * ny[cy, cx]).astype(int), 0, h - 1)
        ox = np.clip(np.rint(cx - d_out * nx[cy, cx]).astype(int), 0, w - 1)
        keep = m[iy, ix] & (~m[oy, ox])
        if int(keep.sum()) < 16:
            iy = np.clip(np.rint(cy + 2.0 * ny[cy, cx]).astype(int), 0, h - 1)
            ix = np.clip(np.rint(cx + 2.0 * nx[cy, cx]).astype(int), 0, w - 1)
            keep = m[iy, ix] & (~m[oy, ox])
        if int(keep.sum()) >= 12:
            iy, ix, oy, ox = iy[keep], ix[keep], oy[keep], ox[keep]
            step_b = np.linalg.norm(lab_b[iy, ix] - lab_b[oy, ox], axis=-1)
            step_a = np.linalg.norm(lab_a[iy, ix] - lab_a[oy, ox], axis=-1)
            ex = np.maximum(0.0, step_a - step_b)
            seam_mean = float(ex.mean())
            seam_p90 = float(np.percentile(ex, 90))
            smooth_b = step_b < 8.0
            if int(smooth_b.sum()) >= 12:
                seam_arc = float((ex[smooth_b] > 10.0).mean())
            else:
                seam_arc = float((ex > 12.0).mean())


    band = seam_band(lab_a, lab_b, mask_u8, int(feather), ref_outer=seam_ref_outer,
                     intended_lab=intended_lab, paint_lab=paint_lab, locate=True, redraw_lab=redraw_lab)
    del redraw, redraw_lab

    # 2. Multi-span (4 px) boundary gradient excess over BOTH `before` and the adjacent outer/inner rings.
    def _grad_span(lab, span_px: int):
        g = np.zeros(lab.shape[:2], dtype=np.float32)
        if lab.shape[1] > span_px:
            gx_s = np.linalg.norm(lab[:, span_px:] - lab[:, :-span_px], axis=-1)
            g[:, span_px // 2 : span_px // 2 + gx_s.shape[1]] += gx_s
        if lab.shape[0] > span_px:
            gy_s = np.linalg.norm(lab[span_px:, :] - lab[:-span_px, :], axis=-1)
            g[span_px // 2 : span_px // 2 + gy_s.shape[0], :] += gy_s
        return g * 0.5

    span = min(4, max(1, min(h, w) // 8))
    g4_a = _grad_span(lab_a, span)
    g4_b = _grad_span(lab_b, span)
    bnd = ndi.binary_dilation(m, iterations=2) & ~ndi.binary_erosion(m, iterations=max(3, int(feather) + 1))
    ext_ring = ndi.binary_dilation(m, iterations=18) & ~ndi.binary_dilation(m, iterations=3)
    int_ring = ndi.binary_erosion(m, iterations=max(3, int(feather) + 1)) & ~ndi.binary_erosion(m, iterations=max(14, int(feather) + 12))
    if bnd.any():
        raw_p90 = float(np.percentile(np.maximum(0.0, g4_a[bnd] - g4_b[bnd]), 90))
        bnd_a_p90 = float(np.percentile(g4_a[bnd], 90))
        ref_p90 = max(
            float(np.percentile(g4_b[bnd], 90)),
            1.15 * float(np.percentile(g4_a[ext_ring], 90)) if int(ext_ring.sum()) >= 32 else 0.0,
            1.15 * float(np.percentile(g4_a[int_ring], 90)) if int(int_ring.sum()) >= 32 else 0.0,
        )
        ref_mean = max(
            float(g4_b[bnd].mean()),
            float(g4_a[ext_ring].mean()) if int(ext_ring.sum()) >= 32 else 0.0,
            float(g4_a[int_ring].mean()) if int(int_ring.sum()) >= 32 else 0.0,
        )
        bnd_grad_mean = float(max(0.0, float(g4_a[bnd].mean()) - ref_mean))
        bnd_grad_p90 = min(raw_p90, max(0.0, bnd_a_p90 - ref_p90))
    else:
        bnd_grad_mean = 0.0
        bnd_grad_p90 = 0.0

    # 3. Backdrop holes/patches inside interior foreground + newly detached islands.
    def _local_grad1(lab):
        gx1 = np.zeros(lab.shape[:2], dtype=np.float32)
        gy1 = np.zeros(lab.shape[:2], dtype=np.float32)
        if lab.shape[1] > 1:
            gx1[:, 1:] = np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1)
        if lab.shape[0] > 1:
            gy1[1:, :] = np.linalg.norm(lab[1:, :] - lab[:-1, :], axis=-1)
        return np.maximum(gx1, gy1)

    g1_a = _local_grad1(lab_a)
    g1_b = _local_grad1(lab_b)
    bw = min(6, max(1, min(h, w) // 8))
    border = np.concatenate(
        [
            lab_b[:bw].reshape(-1, 3),
            lab_b[-bw:].reshape(-1, 3),
            lab_b[:, :bw].reshape(-1, 3),
            lab_b[:, -bw:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    has_flat_bg = float(np.percentile(np.linalg.norm(border - bg_med, axis=-1), 75)) < 5.0

    # Also check local exterior ring around `m` when global frame is a scene/gradient
    ctx_ring = ndi.binary_dilation(m, iterations=20) & ~ndi.binary_dilation(m, iterations=2)
    local_bg_med = bg_med
    has_local_flat_bg = has_flat_bg
    if not has_flat_bg and int(ctx_ring.sum()) >= 64:
        # Check if >= 35% of local context ring forms a tight flat backdrop cluster (e.g. sky or studio wall)
        ring_pts = lab_b[ctx_ring]
        q_bins = np.round(ring_pts / 4.0).astype(int)
        ukeys, ucnts = np.unique(q_bins, axis=0, return_counts=True)
        dom_idx = int(np.argmax(ucnts))
        if ucnts[dom_idx] >= max(48, int(0.30 * len(ring_pts))):
            dom_pts = ring_pts[(q_bins == ukeys[dom_idx]).all(axis=1)]
            cand_med = np.median(dom_pts, axis=0)
            if float(np.percentile(np.linalg.norm(dom_pts - cand_med, axis=-1), 80)) < 4.5:
                local_bg_med = cand_med
                has_local_flat_bg = True

    backdrop_patch_px = 0
    backdrop_patch_share = 0.0
    detached_island_px = 0
    is_bg_b = np.zeros((h, w), dtype=bool)
    has_alpha_fg = bool((bef_rgba[..., 3] < 250).any())

    if has_local_flat_bg or has_alpha_fg:
        flat_a = ndi.maximum_filter(g1_a, size=3) < 2.0
        flat_b = ndi.maximum_filter(g1_b, size=3) < 2.0
        is_bg_a = (np.linalg.norm(lab_a - local_bg_med, axis=-1) < 4.5) & flat_a
        if has_alpha_fg and not has_local_flat_bg:
            is_bg_b = bef_rgba[..., 3] < 32
        else:
            is_bg_b = (np.linalg.norm(lab_b - local_bg_med, axis=-1) < 4.5) & flat_b

        # Border-connected exterior background in `after` (background connected to outside `m` is genuine
        # exterior backdrop, not an interior hole; also check if unmasked foreground naturally uses paper-white fills).
        ext_bg_seed = is_bg_a & (~m)
        lbl_bg_a, n_bg_a = ndi.label(is_bg_a)
        if n_bg_a > 0:
            ext_bg_ids = np.unique(lbl_bg_a[ext_bg_seed])
            ext_bg_ids = ext_bg_ids[ext_bg_ids > 0]
            enclosed_bg_a = is_bg_a & (~np.isin(lbl_bg_a, ext_bg_ids))
        else:
            enclosed_bg_a = np.zeros_like(is_bg_a)

        # Detect paper-filled styles (e.g. black ink line art on paper) where enclosed paper regions exist outside `m`
        ext_enclosed_share = 0.0
        if n_bg_a > 0:
            border_seed = np.zeros((h, w), dtype=bool)
            border_seed[0, :] = border_seed[-1, :] = border_seed[:, 0] = border_seed[:, -1] = True
            b_ids = np.unique(lbl_bg_a[is_bg_a & border_seed])
            b_ids = b_ids[b_ids > 0]
            paper_holes_out = is_bg_a & (~m) & (~np.isin(lbl_bg_a, b_ids))
            non_border_out = (~m) & (~np.isin(lbl_bg_a, b_ids))
            if int(non_border_out.sum()) >= 256:
                ext_enclosed_share = float(paper_holes_out.sum() / int(non_border_out.sum()))

        fg_b = ~is_bg_b
        ero = min(8, max(1, min(h, w) // 16))
        deep_fg_b = ndi.binary_erosion(fg_b, iterations=ero) & m_core
        # Styles that fill parts of the subject with the backdrop colour (paper-white eyes, highlights) keep the
        # measure but need larger components: a missing subject part is large, a redrawn highlight is small.
        paper = ext_enclosed_share >= 0.12
        new_bg = enclosed_bg_a & deep_fg_b
        min_patch = min(64, max(12, int(m_core.sum()) // 16)) * (4 if paper else 1)
        lbl, n = ndi.label(new_bg)
        if n > 0:
            sz = np.bincount(lbl.ravel())
            sz[0] = 0
            big = np.isin(lbl, np.nonzero(sz >= min_patch)[0])
            backdrop_patch_px = int(big.sum())
            if int(deep_fg_b.sum()) >= min_patch:
                backdrop_patch_share = float(backdrop_patch_px / int(deep_fg_b.sum()))

        # Detached islands: bridge thin 1-3 px ink/hair lines with dilation(2) before testing connectivity
        # to exterior foreground; an island is a newly created foreground blob completely disconnected from
        # all exterior foreground outside `m`.
        raw_fg_b = np.linalg.norm(lab_b - local_bg_med, axis=-1) > 6.0
        raw_fg_a = np.linalg.norm(lab_a - local_bg_med, axis=-1) > 6.0
        bridged_a = ndi.binary_dilation(raw_fg_a, iterations=2)
        lbl_a, na = ndi.label(bridged_a)
        if na > 1:
            sa = np.bincount((lbl_a * raw_fg_a).ravel())
            sa[0] = 0
            main_id = int(np.argmax(sa))
            ext_fg_ids = set(np.unique(lbl_a[bridged_a & (~ndi.binary_dilation(m, iterations=1))]).tolist()) - {0}
            anchored_ids = ext_fg_ids | {main_id}
            det_a = raw_fg_a & (~np.isin(lbl_a, list(anchored_ids))) & (~raw_fg_b) & ndi.binary_dilation(m, iterations=2)
            detached_island_px = int(det_a.sum())
    else:
        # Non-flat scene/texture: detect dead-flat uniform holes (`g1_a < 1.0`, matching frame/border median)
        # punched into an actively textured interior (`g1_b` local mean > 4.0), AND high-contrast isolated blobs
        # surrounded by locally smooth context inside `m_core`.
        flat_dead_a = ndi.maximum_filter(g1_a, size=5) < 1.1
        tex_b = ndi.uniform_filter(g1_b, size=9) > 3.2
        hole_cand = flat_dead_a & tex_b & m_core & (np.linalg.norm(lab_a - lab_b, axis=-1) > 12.0)
        min_patch = min(96, max(16, int(m_core.sum()) // 14))
        lbl_h, nh = ndi.label(hole_cand)
        if nh > 0:
            sz = np.bincount(lbl_h.ravel())
            sz[0] = 0
            big = np.isin(lbl_h, np.nonzero(sz >= min_patch)[0])
            backdrop_patch_px = int(big.sum())
            backdrop_patch_share = float(backdrop_patch_px / max(1, int(m_core.sum())))

        # Locally enclosed high-contrast island inside `m_core`: a changed blob (`<= 35%` of `m_core`)
        # whose immediate 4px exterior moat is smooth and differs from the blob by `> 18` Lab units.
        delta_ab = np.linalg.norm(lab_a - lab_b, axis=-1)
        isl_cand = ndi.binary_opening((delta_ab > 18.0) & m_core, iterations=1)
        lbl_i, ni = ndi.label(isl_cand)
        if ni > 0:
            szi = np.bincount(lbl_i.ravel())
            for k_i in range(1, ni + 1):
                area_i = int(szi[k_i])
                if 48 <= area_i <= max(96, int(0.35 * m_core.sum())):
                    comp = lbl_i == k_i
                    # Must not touch non-background foreground structure outside the moat
                    moat = ndi.binary_dilation(comp, iterations=4) & (~comp)
                    if int(moat.sum()) >= 24:
                        moat_lab = lab_a[moat]
                        moat_spread = float(np.percentile(np.linalg.norm(moat_lab - np.median(moat_lab, axis=0), axis=-1), 80))
                        sep = float(np.linalg.norm(np.median(lab_a[comp], axis=0) - np.median(moat_lab, axis=0)))
                        if moat_spread < 6.5 and sep > 22.0:
                            detached_island_px += area_i

    # 4. Foreign palette share + internal fine-edge detail surge.
    ctx = ndi.binary_dilation(m, iterations=40) & ~m
    ref_chunks = [lab_b[m | ctx]]
    if (~(m | ctx)).any():
        outer_pts = lab_b[~(m | ctx)]
        step_stride = max(1, len(outer_pts) // 3200)
        ref_chunks.append(outer_pts[::step_stride])
    ref_pool = np.concatenate([ch for ch in ref_chunks if len(ch) > 0], axis=0)

    changed = m_core & (np.linalg.norm(lab_a - lab_b, axis=-1) > 6.0)
    foreign_share = 0.0
    if len(ref_pool) > 0 and int(changed.sum()) >= 16:
        rng = np.random.default_rng(0)
        sample = ref_pool[rng.choice(len(ref_pool), size=min(2800, len(ref_pool)), replace=False)]
        if intended_lab is not None:
            sample = np.concatenate((sample, intended_lab))
        pts = lab_a[changed]
        # Weight lightness by 0.65 so shading/highlights of an existing hue are not misclassified as foreign hues
        w_vec = np.array([[0.65, 1.0, 1.0]], dtype=np.float32)
        pts_w = pts * w_vec
        smp_w = sample * w_vec
        from scipy.spatial import cKDTree

        # Exact nearest-sample distances (same values as the brute-force search, O(n log m)).
        dmin = cKDTree(smp_w).query(pts_w, k=1)[0].astype(np.float32)
        foreign_share = float((dmin > PALETTE_DELTA_E).sum() / max(1, int(m_core.sum())))

    inner = ndi.binary_erosion(m_core, iterations=4)
    if int(inner.sum()) < 32:
        inner = m_core
    if aft_rgba[..., 3].min() < 255:
        inner_vis = inner & (aft_rgba[..., 3] >= 32)
        if int(inner_vis.sum()) >= 24:
            inner = inner_vis
    edge_in_a = float((g1_a[inner] > 6.0).mean())
    edge_in_b = float((g1_b[inner] > 6.0).mean())
    ctx_fg = ctx & (~is_bg_b if (has_local_flat_bg or has_alpha_fg) else (ndi.maximum_filter(g1_b, size=5) > 2.5))
    edge_ctx = float((g1_b[ctx_fg] > 6.0).mean()) if int(ctx_fg.sum()) >= 32 else edge_in_b
    global_fg = (~m) & (~is_bg_b if (has_local_flat_bg or has_alpha_fg) else (ndi.maximum_filter(g1_b, size=5) > 2.5))
    edge_glob = float((g1_b[global_fg] > 6.0).mean()) if int(global_fg.sum()) >= 64 else edge_ctx
    binary_surge = edge_in_a / max(0.04, max(edge_in_b, edge_ctx, edge_glob * 0.85))

    # Continuous high-frequency gradient ratio (catches noise surges even when binary >6.0 is already dense)
    gmean_in_a = float(g1_a[inner].mean())
    gmean_in_b = float(g1_b[inner].mean())
    gmean_ctx = float(g1_b[ctx_fg].mean()) if int(ctx_fg.sum()) >= 32 else gmean_in_b
    gmean_glob = float(g1_b[global_fg].mean()) if int(global_fg.sum()) >= 64 else gmean_ctx
    energy_surge = gmean_in_a / max(2.5, max(gmean_in_b, gmean_ctx, gmean_glob * 0.90))
    detail_surge = max(binary_surge, energy_surge)

    reasons = []
    if check_outside and (outside_changed > 0 or alpha_max > 0):
        reasons.append(f"outside_leak {outside_changed}px (max={outside_max}, alpha_max={alpha_max})")
    measured = {"seam_mean": seam_mean, "seam_arc": seam_arc, "boundary_grad_p90": bnd_grad_p90,
                "seam_band": band["seam_band"], "backdrop_patch_px": backdrop_patch_px,
                "backdrop_patch_share": backdrop_patch_share, "detached_island_px": detached_island_px,
                "foreign_share": foreign_share, "detail_surge": detail_surge}
    for key, value in measured.items():
        if key in lim and value > lim[key]:
            reasons.append(f"{key} {value:.3f} > {lim[key]}")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "outside_changed": outside_changed,
        "outside_max": outside_max,
        "alpha_max": alpha_max,
        "seam_mean": round(seam_mean, 2),
        "seam_p90": round(seam_p90, 2),
        "seam_arc": round(seam_arc, 3),
        **band,
        "boundary_grad_mean": round(bnd_grad_mean, 2),
        "boundary_grad_p90": round(bnd_grad_p90, 2),
        "backdrop_patch_px": backdrop_patch_px,
        "backdrop_patch_share": round(backdrop_patch_share, 3),
        "detached_island_px": detached_island_px,
        "foreign_share": round(foreign_share, 3),
        "detail_surge": round(detail_surge, 2),
    }


def _exact_extension_period(source, extension, side: str) -> int | None:
    """Find a repeated RGB period that continues across the join without any changed samples."""
    import numpy as np

    if side in ("top", "bottom"):
        source = source.transpose(1, 0, 2)
        extension = extension.transpose(1, 0, 2)
    if side in ("left", "top"):
        extension = extension[:, ::-1]
    else:
        source = source[:, ::-1]
    # Search up to half this window, so each candidate must occur at least twice.
    window = source[:, :512]
    candidates = (window[:, 1:window.shape[1] // 2 + 1] == window[:, :1]).all(axis=(0, 2))
    for offset in np.flatnonzero(candidates):
        period = int(offset) + 1
        if not np.array_equal(window[:, period:], window[:, :-period]):
            continue
        for start in range(0, extension.shape[1], 256):
            end = min(start + 256, extension.shape[1])
            expected = window[:, (-1 - np.arange(start, end)) % period]
            if not np.array_equal(extension[:, start:end], expected):
                break
        else:
            return period
    return None


def extend_check(
    after,
    source,
    pad: tuple[int, int, int, int] | list[int],
    *,
    overlap: int = 0,
    feather: int = 0,
    limits: dict | None = None,
    protect=None,
) -> dict:
    """Measured outpaint/extend check (`pad = [left, top, right, bottom]`).

    Catches:
    - `outside_changed` / `core_max_diff`: any changed pixel inside the protected core (`== 0`).
    - `extend_seam_ratio`: straight-edge step across the extended boundary vs nearby parallel lines (`<= 1.35`).
    - `grey_fill_share`: un-denoised neutral grey fill at extended edges disagreeing with adjacent source edge.
    - `tile_repeat_score`: mirror-reflection or periodic-tile copy collapse in extended bands.
    """
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    lim = {**EXTEND_LIMITS, **(limits if isinstance(limits, dict) else {})}
    src_rgba = _as_rgba_array(source)
    sh, sw = src_rgba.shape[:2]
    left, top, right, bottom = (int(v) for v in pad)
    ew, eh = sw + left + right, sh + top + bottom
    aft_rgba = _as_rgba_array(after)
    if aft_rgba.shape[:2] != (eh, ew):
        raise ValueError(f"Extension has the wrong size; expected {ew} by {eh} pixels")

    x0, x1 = overlap if left else 0, sw - (overlap if right else 0)
    y0, y1 = overlap if top else 0, sh - (overlap if bottom else 0)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Extension overlap leaves no protected core")
    outside_changed = core_max_diff = alpha_max = 0
    locked = np.asarray(protect) == 255 if protect is not None else None
    cx0, cx1 = (x0, x1) if locked is None else (0, sw)
    cy0, cy1 = (y0, y1) if locked is None else (0, sh)
    for y in range(cy0, cy1, 256):
        end = min(y + 256, cy1)
        before = src_rgba[y:end, cx0:cx1]
        pasted = aft_rgba[top + y:top + end, left + cx0:left + cx1]
        diff = np.abs(before.astype(np.int16) - pasted)
        if locked is not None:
            keep = locked[y:end].copy()
            keep[max(0, y0-y):max(0, min(y1, end)-y), x0:x1] = True
            diff[~keep] = 0
        outside_changed += int(np.count_nonzero(np.any(diff, axis=2)))
        core_max_diff = max(core_max_diff, int(diff[..., :3].max()))
        alpha_max = max(alpha_max, int(diff[..., 3].max()))

    aft_rgb = aft_rgba[..., :3]
    lab_a = colour.srgb_to_lab(aft_rgb, scale="byte").astype(np.float32)

    seam_ratios: list[float] = []
    grey_shares: list[float] = []
    repeat_scores: list[float] = []

    # Evaluate each active padded side: (side_name, ext_slice_rgb, adj_src_slice_rgb, ext_slice_lab, adj_src_slice_lab, seam_line_spec)
    sides = []
    if left > 0:
        w_b = min(left, sw)
        sides.append((
            "left",
            aft_rgb[top : top + sh, :left],
            src_rgba[:, :w_b, :3],
            lab_a[top : top + sh, :left],
            lab_a[top : top + sh, left : left + min(32, sw)],
            ("v", left + overlap, top, top + sh),
            True,  # horizontal axis mirror
        ))
    if right > 0:
        w_b = min(right, sw)
        sides.append((
            "right",
            aft_rgb[top : top + sh, left + sw :],
            src_rgba[:, sw - w_b :, :3],
            lab_a[top : top + sh, left + sw :],
            lab_a[top : top + sh, left + sw - min(32, sw) : left + sw],
            ("v", left + sw - overlap, top, top + sh),
            True,
        ))
    if top > 0:
        h_b = min(top, sh)
        sides.append((
            "top",
            aft_rgb[:top, left : left + sw],
            src_rgba[:h_b, :, :3],
            lab_a[:top, left : left + sw],
            lab_a[top : top + min(32, sh), left : left + sw],
            ("h", top + overlap, left, left + sw),
            False,
        ))
    if bottom > 0:
        h_b = min(bottom, sh)
        sides.append((
            "bottom",
            aft_rgb[top + sh :, left : left + sw],
            src_rgba[sh - h_b :, :, :3],
            lab_a[top + sh :, left : left + sw],
            lab_a[top + sh - min(32, sh) : top + sh, left : left + sw],
            ("h", top + sh - overlap, left, left + sw),
            False,
        ))

    aft_f = aft_rgb.astype(np.float32)
    for sname, ext_rgb, adj_src_rgb, ext_lab, adj_lab, (axis, at_idx, s0, s1), is_horiz in sides:
        # (a) Seam ratio: the largest line-to-line step inside the join (the feathered blend plus 2 lines) over
        # the largest step in equal-width windows just outside it on each side (mean of the two). Max against
        # max keeps the ratio near 1 on a true continuation; the earlier max-against-median failed 20/32
        # known answers.
        limit_idx = ew if axis == "v" else eh
        if 2 <= at_idx <= limit_idx - 2:
            sub = aft_f[s0:s1, :] if axis == "v" else aft_f[:, s0:s1]

            def _step(k: int) -> float:
                if axis == "v":
                    return float(np.abs(sub[:, k] - sub[:, k - 1]).max(axis=-1).mean())
                return float(np.abs(sub[k, :] - sub[k - 1, :]).max(axis=-1).mean())

            join_lo = max(1, at_idx - max(1, feather) - 1)
            join_hi = min(limit_idx - 1, at_idx + 2)
            n_j = join_hi - join_lo + 1
            join_step = max(_step(k) for k in range(join_lo, join_hi + 1))
            refs = []
            lo = [k for k in range(join_lo - n_j, join_lo) if k >= 1]
            hi = [k for k in range(join_hi + 1, join_hi + 1 + n_j) if k <= limit_idx - 1]
            for side_lines in (lo, hi):
                if len(side_lines) >= max(3, n_j // 2):
                    refs.append(max(_step(k) for k in side_lines))
            ref_step = float(np.mean(refs)) if refs else 2.5
            seam_ratios.append(join_step / max(ref_step, 2.5))

        # (b) Grey fill at extended edge: low-chroma, locally flat grey slab differing from adjacent source edge
        if ext_lab.size > 0 and adj_lab.size > 0:
            chroma_ext = np.hypot(ext_lab[..., 1], ext_lab[..., 2])
            gx = np.zeros(ext_lab.shape[:2], dtype=np.float32)
            gy = np.zeros(ext_lab.shape[:2], dtype=np.float32)
            if ext_lab.shape[1] > 1:
                gx[:, 1:] = np.linalg.norm(ext_lab[:, 1:] - ext_lab[:, :-1], axis=-1)
            if ext_lab.shape[0] > 1:
                gy[1:, :] = np.linalg.norm(ext_lab[1:, :] - ext_lab[:-1, :], axis=-1)
            flat_ext = ndi.uniform_filter(np.maximum(gx, gy), size=5) < 1.35
            neutral_grey = (chroma_ext < 4.5) & (ext_lab[..., 0] >= 36.0) & (ext_lab[..., 0] <= 72.0) & flat_ext

            adj_med = np.median(adj_lab.reshape(-1, 3), axis=0)
            adj_chroma = float(np.hypot(adj_med[1], adj_med[2]))
            adj_gx = np.linalg.norm(adj_lab[:, 1:] - adj_lab[:, :-1], axis=-1) if adj_lab.shape[1] > 1 else np.zeros((1,))
            adj_gy = np.linalg.norm(adj_lab[1:, :] - adj_lab[:-1, :], axis=-1) if adj_lab.shape[0] > 1 else np.zeros((1,))
            adj_textured = max(float(np.percentile(adj_gx, 75)), float(np.percentile(adj_gy, 75))) > 3.0
            # Exclude pixels that legitimately continue an untextured neutral grey source backdrop of the same lightness
            diff_from_adj = (np.linalg.norm(ext_lab - adj_med, axis=-1) > (5.5 if adj_chroma < 4.5 else 7.5)) | adj_textured
            grey_mask = neutral_grey & diff_from_adj
            lbl_g, ng = ndi.label(grey_mask)
            if ng > 0:
                szg = np.bincount(lbl_g.ravel())
                szg[0] = 0
                min_g = max(64, int(0.04 * grey_mask.size))
                big_g = np.isin(lbl_g, np.nonzero(szg >= min_g)[0])
                grey_shares.append(float(big_g.mean()))
            else:
                grey_shares.append(0.0)

        # (c) Repeated tile / exact mirror-reflection collapse in extended band
        bh = min(ext_rgb.shape[0], adj_src_rgb.shape[0])
        bw_c = min(ext_rgb.shape[1], adj_src_rgb.shape[1])
        if bh >= 16 and bw_c >= 16:
            # Align the strip closest to the boundary
            if sname == "left":
                e_sub = ext_rgb[:bh, -bw_c:].astype(np.float32).mean(axis=2)
                s_sub = adj_src_rgb[:bh, :bw_c].astype(np.float32).mean(axis=2)
                s_mir = s_sub[:, ::-1]
            elif sname == "right":
                e_sub = ext_rgb[:bh, :bw_c].astype(np.float32).mean(axis=2)
                s_sub = adj_src_rgb[:bh, -bw_c:].astype(np.float32).mean(axis=2)
                s_mir = s_sub[:, ::-1]
            elif sname == "top":
                e_sub = ext_rgb[-bh:, :bw_c].astype(np.float32).mean(axis=2)
                s_sub = adj_src_rgb[:bh, :bw_c].astype(np.float32).mean(axis=2)
                s_mir = s_sub[::-1, :]
            else:
                e_sub = ext_rgb[:bh, :bw_c].astype(np.float32).mean(axis=2)
                s_sub = adj_src_rgb[-bh:, :bw_c].astype(np.float32).mean(axis=2)
                s_mir = s_sub[::-1, :]

            hp_e = e_sub - ndi.gaussian_filter(e_sub, sigma=10.0, mode="nearest")
            hp_s = s_sub - ndi.gaussian_filter(s_sub, sigma=10.0, mode="nearest")
            hp_m = s_mir - ndi.gaussian_filter(s_mir, sigma=10.0, mode="nearest")
            std_s = float(hp_s.std())
            std_e = float(hp_e.std())
            if std_s >= 1.2 and std_e >= 1.0:
                ncc_trans = float(((hp_e - hp_e.mean()) * (hp_s - hp_s.mean())).mean() / max(1e-5, std_e * std_s))
                std_m = float(hp_m.std())
                ncc_mir = (
                    float(((hp_e - hp_e.mean()) * (hp_m - hp_m.mean())).mean() / max(1e-5, std_e * std_m))
                    if std_m >= 1.0
                    else 0.0
                )
                # Also check half-period repeated tile inside ext_rgb itself when pad >= 48
                ncc_self = 0.0
                if is_horiz and bw_c >= 48:
                    half = bw_c // 2
                    a1, a2 = hp_e[:, :half], hp_e[:, half : 2 * half]
                    if float(a1.std()) >= 1.2 and float(a2.std()) >= 1.2:
                        ncc_self = float(((a1 - a1.mean()) * (a2 - a2.mean())).mean() / (float(a1.std()) * float(a2.std())))
                elif (not is_horiz) and bh >= 48:
                    half = bh // 2
                    a1, a2 = hp_e[:half, :], hp_e[half : 2 * half, :]
                    if float(a1.std()) >= 1.2 and float(a2.std()) >= 1.2:
                        ncc_self = float(((a1 - a1.mean()) * (a2 - a2.mean())).mean() / (float(a1.std()) * float(a2.std())))
                repeat_scores.append(max(0.0, ncc_trans, ncc_mir, ncc_self))
            else:
                repeat_scores.append(0.0)

    seam_ratio = float(max(seam_ratios)) if seam_ratios else 0.0
    grey_share = float(max(grey_shares)) if grey_shares else 0.0
    tile_score = float(max(repeat_scores)) if repeat_scores else 0.0

    import extend_blend
    import flat_pixel
    import pattern_guide

    line_m = extend_blend.measure_extend_seam(aft_rgb, src_rgba, (left, top, right, bottom), overlap=int(overlap), feather=int(feather))
    cross_m = extend_blend.check_crossing_lines(aft_rgb, src_rgba[..., :3], (left, top, right, bottom), overlap=int(overlap))
    style_info = flat_pixel.analyze_style(src_rgba[..., :3])
    old_m = np.zeros((eh, ew), dtype=bool)
    old_m[top : top + sh, left : left + sw] = True
    fp_check = flat_pixel.check_flat_pixel_match(src_rgba[..., :3], aft_rgb, old_m, ~old_m, style_info, mode="extend")
    pat_check = pattern_guide.check_pattern_and_band_continuity(aft_rgb, src_rgba[..., :3], (left, top, right, bottom), overlap=int(overlap))
    extra_warnings = (
        list(cross_m.get("warnings") or [])
        + list(fp_check.get("warnings") or [])
        + list(pat_check.get("warnings") or [])
    )

    line_bad = bool(line_m.get("warning")) and line_m["line_seam_ratio"] >= 1.25
    seam_bad = seam_ratio > lim["extend_seam_ratio"]
    tile_bad = tile_score > lim["tile_repeat_score"]
    period = None
    if (seam_bad or tile_bad or line_bad) and len(sides) == 1 and overlap == 0 and outside_changed == 0:
        if src_rgba[..., 3].min() == 255 and aft_rgba[..., 3].min() == 255:
            period = _exact_extension_period(src_rgba[..., :3], sides[0][1], sides[0][0])

    reasons = []
    if outside_changed > 0:
        reasons.append(f"outside_changed {outside_changed}px > 0")
    if seam_bad and period is None:
        reasons.append(f"extend_seam_ratio {seam_ratio:.3f} > {lim['extend_seam_ratio']}")
    if grey_share > lim["grey_fill_share"]:
        reasons.append(f"grey_fill_share {grey_share:.3f} > {lim['grey_fill_share']}")
    if tile_bad and period is None:
        reasons.append(f"tile_repeat_score {tile_score:.3f} > {lim['tile_repeat_score']}")
    if line_bad and period is None:
        reasons.append(f"line_seam_ratio {line_m['line_seam_ratio']:.2f} ({line_m['worst_side']})")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "outside_changed": outside_changed,
        "core_max_diff": core_max_diff,
        "alpha_max": alpha_max,
        "extend_seam_ratio": round(seam_ratio, 4),
        "tone_seam_ratio": line_m["tone_seam_ratio"],
        "structure_seam_ratio": line_m["structure_seam_ratio"],
        "line_seam_ratio": line_m["line_seam_ratio"],
        "worst_side": line_m["worst_side"],
        "line_sides": line_m["sides"],
        **({"line_warning": line_m["warning"]} if line_m.get("warning") and period is None else {}),
        **({"exact_continuation_period": period} if period is not None else {}),
        "crossing_lines": cross_m["sides"],
        "style_match": {k: v for k, v in fp_check.items() if k != "warnings"},
        "continuity": pat_check["sides"],
        **({"continuity_warnings": extra_warnings} if extra_warnings else {}),
        "grey_fill_share": round(grey_share, 4),
        "tile_repeat_score": round(tile_score, 4),
    }


# ---------------------------------------------------------------------------
# Z-Image & Native Inpaint/Outpaint ComfyUI Graph Builders
# ---------------------------------------------------------------------------


def _has_hand_pose_control(job: dict) -> bool:
    hr = job.get("hand_repair")
    return bool(hr) and (not isinstance(hr, dict) or float(hr.get("control_strength", 1.0)) > 0)


def validate_zimage(job: dict) -> None:
    import model_profiles as profiles

    v = job.get("control_strength", 1.0)
    if "control_strength" in job and (type(v) not in (int, float) or isinstance(v, bool) or not 0 <= v <= 2):
        raise ValueError("control_strength is 0 to 2")
    if job.get("engine") != "zimage":
        if {k for k in ("control", "controlnet", "control_type", "control_strength") if job.get(k) is not None} and job["kind"] in (
            "repair",
            "inpaint",
            "img2img",
            "repaint",
        ):
            if job.get("engine", "sdxl") != "sdxl" or not ("control" in job or _has_hand_pose_control(job)):
                raise ValueError("control_type and control_strength need engine zimage or an SDXL control image")
            profiles.controlnet(job)
        return
    if "controlnet" in job:
        raise ValueError("controlnet applies to SDXL only")
    if job.get("mode") == "outpaint" or job["kind"] == "outpaint" or job.get("pad"):
        raise ValueError("zimage repairs take mode inpaint or img2img")
    ct = job.get("control_type", "pose" if "control" in job else "canny")
    if ct not in ZIMAGE_CONTROL_TYPES:
        raise ValueError(f"control_type is one of {ZIMAGE_CONTROL_TYPES}")
    if ct == "pose" and "control" not in job and not _has_hand_pose_control(job):
        raise ValueError("zimage pose control needs a control image or hand_repair")
    if job["kind"] in ("repair", "inpaint", "img2img") and (job.get("negative") or "cfg" in job):
        raise ValueError("zimage repairs use cfg 1 and no negative")
    if job.get("negative") or ("cfg" in job and job["cfg"] is not None and float(job["cfg"]) != 1.0):
        raise ValueError("zimage repairs use cfg 1 and no negative")


def zimage_graph(g, j: dict, dest: Path, mode: str, model, clip, vae, pos, pixels, amount: float):
    from visual import depth_image, sampling

    defaults = graph_defaults("zimage")
    model = g("ModelSamplingAuraFlow", model=model, shift=defaults["shift"])
    patch = g("ModelPatchLoader", name=ZIMAGE_PATCH)
    links = {}
    if mode != "img2img":
        links["mask"] = g("ImageToMask", image=g.load(dest / "mask.png"), channel="red")
        links["inpaint_image"] = pixels
    if "control" in j or j.get("control_type") == "pose":
        links["image"] = g.load(dest / "control.png")
    elif "control_type" in j and j["control_type"] is not None:
        if j["control_type"] == "canny":
            links["image"] = g("Canny", image=pixels, low_threshold=0.2, high_threshold=0.5)
        elif j["control_type"] == "gray":
            links["image"] = g("MaskToImage", mask=g("ImageToMask", image=pixels, channel="green"))
        else:
            links["image"] = depth_image(g, pixels, j)
    model = g(
        "ZImageFunControlnet",
        model=model,
        model_patch=patch,
        vae=vae,
        strength=j.get("control_strength", 1.0),
        **links,
    )
    neg = g("ConditioningZeroOut", conditioning=pos)
    latent = g("VAEEncode", pixels=pixels, vae=vae)
    if mode != "img2img":
        latent = g("SetLatentNoiseMask", samples=latent, mask=links["mask"])
    if j.get("batch_size", 1) > 1:
        latent = g("RepeatLatentBatch", samples=latent, amount=j["batch_size"])
    settings = {
        **defaults,
        **{k: v for k, v in j.items() if v is not None},
        "cfg": defaults["cfg"],
    }
    s = sampling(g, settings, model, pos, neg, latent, "zimage", amount)
    return g.save(g("VAEDecode", vae=vae, samples=s))


def klein_mask_graph(j: dict, dest: Path):
    """Klein redraw in its own latent under the mask (`latent_mask`): the work-size source is encoded with a noise
    mask (a soft one with DifferentialDiffusion when `differential` is set) and also attached as a reference
    latent, so pixels outside the mask condition the redraw instead of being re-imagined by a whole-crop edit."""
    import model_profiles as profiles
    from visual import Graph, _prompt

    g = Graph()
    model, clip, vae = g.weights("klein", j)
    if j.get("differential"):
        model = g("DifferentialDiffusion", model=model)
    distilled = profiles.is_distilled({**j, "engine": "klein"})
    psamp = profiles.profile_sampling({**j, "engine": "klein"})
    pos = g("CLIPTextEncode", clip=clip, text=_prompt(j))
    neg = (g("CLIPTextEncode", clip=clip, text=j.get("negative", "")) if not distilled
           else g("ConditioningZeroOut", conditioning=pos))
    encoded = g("VAEEncode", pixels=g.load(dest / "source.png"), vae=vae)
    if j.get("source_reference", True):
        pos = g("ReferenceLatent", conditioning=pos, latent=encoded)
        neg = g("ReferenceLatent", conditioning=neg, latent=encoded)
    m = g("ImageToMask", image=g.load(dest / "mask.png"), channel="red")
    latent = g("SetLatentNoiseMask", samples=encoded, mask=m)
    w, h = 1024, 1024  # preflight without files
    if (dest / "source.png").is_file():
        from PIL import Image

        with Image.open(dest / "source.png") as im:
            w, h = im.size
    defaults = graph_defaults("klein")
    steps = j.get("steps", psamp.get("steps", defaults["steps" if distilled else "base_steps"]))
    cfg = defaults["cfg"] if distilled else float(j.get("cfg", psamp.get("cfg", defaults["base_cfg"])))
    sig = g("Flux2Scheduler", steps=steps, width=w, height=h)
    amount = j.get("strength") if j.get("strength") is not None else j.get("denoise")
    if amount is not None and float(amount) < 1.0:
        sig = [g("SplitSigmasDenoise", sigmas=sig, denoise=float(amount))[0], 1]
    guide = g("CFGGuider", model=model, positive=pos, negative=neg, cfg=cfg)
    samples = g("SamplerCustomAdvanced", noise=g("RandomNoise", noise_seed=j["seed"]), guider=guide,
                sampler=g("KSamplerSelect", sampler_name=j.get("sampler", "euler")), sigmas=sig, latent_image=latent)
    return g.save(g("VAEDecode", vae=vae, samples=samples))


def repair_graph(j: dict, dest: Path, scale: float = 1.0, *, resolve=None):
    """Build the ComfyUI graph of a family that repairs in its own latent: inpaint, outpaint or img2img."""
    import model_profiles as profiles
    import regions
    from visual import Graph, _prompt, conditioned, sampling

    mode = profiles.repair_mode(j) if j.get("kind") in profiles.REPAIR else ("outpaint" if j.get("pad") else "inpaint")
    engine = j.get("engine") or resolve_engine(j)
    if engine == "klein":
        return klein_mask_graph(j, dest)
    g = Graph()
    model, clip, vae = g.weights(engine, j)
    if mode != "img2img" and j.get("inpaint_model"):
        # Caller-chosen inpainting denoiser (9-channel UNet) in place of the checkpoint's; text encoders and VAE
        # stay the checkpoint's. It is conditioned on the masked image below (InpaintModelConditioning).
        model = g("UNETLoader", unet_name=j["inpaint_model"], weight_dtype="default")
    pos = g("CLIPTextEncode", clip=clip, text=_prompt(j))
    if engine in repair_families.PICTURES:
        model, pos, neg = conditioned(g, {k: v for k, v in j.items() if v is not None}, engine, model, clip, pos)
    else:
        neg = g("CLIPTextEncode", clip=clip, text=j.get("negative") or "")
    pixels = g.load(dest / "source.png")
    raw_amount = j.get("strength") if j.get("strength") is not None else j.get("denoise")
    prefill = (j.get("prefill") or EXTEND_DEFAULT["prefill"]) if mode == "outpaint" else None
    amount = raw_amount if raw_amount is not None else (
        1.0 if prefill in ("gray", "grey") else profiles.REPAIR_DENOISE[mode]
    )
    if engine == "zimage":
        return zimage_graph(g, j, dest, mode, model, clip, vae, pos, pixels, amount)
    if engine == "sdxl" and j.get("control"):
        pos, neg = regions.control(
            g,
            {
                "controlnet": j.get("controlnet") or profiles.DEFAULT_CONTROLNET,
                "control_type": j.get("control_type") or "pose",
                "strength": j.get("control_strength", 1.0),
            },
            dest / "control.png",
            pos,
            neg,
        )
    if engine == "sdxl" and j.get("references"):
        # Emulate identity/style reference on SDXL via IP-Adapter
        ref_spec = {"reference": j["references"][0], "weight": j.get("weight", 0.55)}
        model = regions.reference(g, model, ref_spec, resolve or (lambda p: p))
    if mode != "img2img" and j.get("inpaint_controlnet"):
        # ControlNet Union ProMax in repaint mode: the control image is the source with the masked pixels black.
        cn_profile = profiles.metadata(j["inpaint_controlnet"])
        if cn_profile.get("family") != "xinsir-union":
            raise ValueError("inpaint_controlnet must be an xinsir-union (ProMax) controlnet profile")
        cn = g("ControlNetLoader", control_net_name=cn_profile["files"]["controlnet"])
        cn = g("SetUnionControlNetType", control_net=cn, type="repaint")
        pair = g("ControlNetApplyAdvanced", control_net=cn, image=g.load(dest / "inpaint_control.png"), positive=pos,
                 negative=neg, strength=float(j.get("inpaint_control_strength", 1.0)), start_percent=0.0,
                 end_percent=1.0, vae=vae)
        pos, neg = pair, [pair[0], 1]
    if mode != "img2img" and j.get("differential"):
        # Differential diffusion: mask.png is a soft ramp (soft_model_mask) read as per-pixel denoise strength,
        # so the redraw continues the pixels at the mask edge. Only valid on noise-masked latents.
        model = g("DifferentialDiffusion", model=model)
    if mode != "img2img":
        m = g("ImageToMask", image=g.load(dest / "mask.png"), channel="red")
        # `inpaint_latent` (caller's choice): "vae_inpaint" greys the masked pixels before encoding (made for
        # inpainting checkpoints at full denoise); "noise_mask" encodes the pixels as they are and denoises
        # only under the mask. Keep the source as context for SDXL repairs. An explicitly
        # requested grow on a legacy repair uses the VAE path, where grow is applied.
        preserve_context = prefill in ("reflect", "edge", "pattern", "blur") or (
            mode == "inpaint" and engine == "sdxl" and "grow" not in j
        )
        latent_mode = j.get("inpaint_latent") or (
            "vae_inpaint" if amount >= 0.8 and not preserve_context and not j.get("differential")
            and not j.get("inpaint_controlnet") else "noise_mask")
        if j.get("inpaint_model"):
            cond = g("InpaintModelConditioning", positive=pos, negative=neg, vae=vae, pixels=pixels, mask=m,
                     noise_mask=True)
            pos, neg, latent = cond, [cond[0], 1], [cond[0], 2]
        elif latent_mode == "vae_inpaint":
            latent = g(
                "VAEEncodeForInpaint",
                pixels=pixels,
                vae=vae,
                mask=m,
                grow_mask_by=min(64, round(j.get("grow", 8) * scale)),
            )
        else:
            latent = g(
                "SetLatentNoiseMask",
                samples=g("VAEEncode", pixels=pixels, vae=vae),
                mask=m,
            )
    else:
        latent = g("VAEEncode", pixels=pixels, vae=vae)
    if j.get("batch_size", 1) > 1:
        latent = g("RepeatLatentBatch", samples=latent, amount=j["batch_size"])
    clean_j = {k: v for k, v in j.items() if v is not None}
    s = sampling(g, clean_j, model, pos, neg, latent, engine, amount)
    return g.save(g("VAEDecode", vae=vae, samples=s))


# ---------------------------------------------------------------------------
# Repair callers and crop runners
# ---------------------------------------------------------------------------


def _valid_element(el) -> bool:
    if isinstance(el, str):
        return bool(el.strip())
    if isinstance(el, dict) and el:
        import segment

        try:
            segment.normalize_parts({"element": el})
        except ValueError:
            return False
        return True
    return False


def validate_crop_options(job: dict) -> None:
    if "element" in job and job["element"] is not None and not _valid_element(job["element"]):
        raise ValueError("element must be a non-empty part prompt string or segment spec object")
    if "crop_context" in job:
        v = job["crop_context"]
        if not _number(v) or not 0 <= v <= 4:
            raise ValueError("crop_context is a fraction of the mask's larger side from 0 to 4")
        if not (job.get("mask") or job.get("box") or job.get("element")):
            raise ValueError("crop_context needs a mask, box or element")
        if job.get("batch_size", 1) != 1 or "tile_size" in job:
            raise ValueError("crop_context takes a single take and no tile_size")
        if job.get("regions") or job.get("pose") or job.get("keypoints") or "size" in job:
            raise ValueError("crop_context sets the size itself and takes no regions or pose")
    if "ramp" in job and job["ramp"] is not None:
        v = job["ramp"]
        has_ctx = ("crop_context" in job) or (job.get("kind") == "repaint")
        if type(v) is not int or not 1 <= v <= 256 or not has_ctx:
            raise ValueError("ramp is 1 to 256 pixels and needs crop_context")
        if job.get("feather"):
            raise ValueError("use feather or ramp, not both")
    if "keep_backdrop" in job and job["keep_backdrop"] is not None:
        v = job["keep_backdrop"]
        has_ctx = ("crop_context" in job) or (job.get("kind") == "repaint")
        if type(v) is not int or not 1 <= v <= 64 or not has_ctx:
            raise ValueError("keep_backdrop is 1 to 64 levels and needs crop_context")
    if "match_edge" in job and job["match_edge"] is not None:
        v = job["match_edge"]
        has_ctx = ("crop_context" in job) or (job.get("kind") == "repaint")
        if type(v) is not int or not 2 <= v <= 64 or not has_ctx:
            raise ValueError("match_edge is a 2 to 64 pixel band and needs crop_context")
    if "feather" in job and job["feather"] is not None and (job["kind"] in ("edit", "repaint") or "crop_context" in job):
        v = job["feather"]
        if type(v) is not int or v < 0 or (job["kind"] != "repaint" and not (job.get("mask") or job.get("element"))):
            raise ValueError("feather is a nonnegative pixel count and needs a mask or element")
    if "reference_crops" in job and job["reference_crops"] is not None:
        has_ctx = ("crop_context" in job) or (job.get("kind") == "repaint")
        if not has_ctx or not job.get("references"):
            raise ValueError("reference_crops needs crop_context and references")
        rc = job["reference_crops"]
        refs = job["references"]
        if rc in ("same", "full"):
            pass
        elif isinstance(rc, list) and len(rc) == len(refs):
            for entry in rc:
                if entry in (None, "full", "same") or _valid_box(entry):
                    continue
                if isinstance(entry, dict) and not (entry.keys() - REFERENCE_CROP_KEYS):
                    if sum(k in entry for k in ("box", "mask", "element")) != 1:
                        raise ValueError("reference_crops dict entry needs exactly one of box, mask or element")
                    if "box" in entry and not _valid_box(entry["box"]):
                        raise ValueError("reference_crops box is [x0, y0, x1, y1] in reference pixels")
                    if "mask" in entry and (not isinstance(entry["mask"], str) or not entry["mask"].strip()):
                        raise ValueError("reference_crops mask must be a path")
                    if "element" in entry and not _valid_element(entry["element"]):
                        raise ValueError("reference_crops element must be a non-empty string or object")
                    sc = entry.get("scale", "canvas")
                    if sc not in ("canvas", "element") and not (_number(sc) and 0.1 <= sc <= 10.0):
                        raise ValueError("reference_crops scale is 'canvas', 'element' or 0.1..10")
                    ctx = entry.get("context", 0.0)
                    if not _number(ctx) or not 0.0 <= ctx <= 2.0:
                        raise ValueError("reference_crops context is 0..2")
                    if type(entry.get("mirror", False)) is not bool:
                        raise ValueError("reference_crops mirror must be boolean")
                    continue
                raise ValueError(
                    "each reference_crops entry is null, 'full', 'same', [x0,y0,x1,y1] or {box|mask|element, scale?, mirror?}"
                )
        else:
            raise ValueError("reference_crops is 'same', 'full' or a list matching references")
    if "max_leak" in job and job["max_leak"] is not None:
        v = job["max_leak"]
        has_ctx = ("crop_context" in job) or (job.get("kind") == "repaint")
        if not has_ctx or not _number(v) or not 0 <= v <= 1:
            raise ValueError("max_leak is a fraction from 0 to 1 and needs crop_context")
    if "check_paste" in job and job["check_paste"] is not None:
        v = job["check_paste"]
        has_ctx = ("crop_context" in job) or (job.get("kind") == "repaint")
        if not has_ctx:
            raise ValueError("check_paste needs crop_context")
        if isinstance(v, bool):
            pass
        elif isinstance(v, dict) and v and not (v.keys() - PASTE_LIMITS.keys()) and all(
            _number(x) and x >= 0 for x in v.values()
        ):
            pass
        else:
            raise ValueError(f"check_paste is boolean or a dict of limits from {sorted(PASTE_LIMITS)}")


def run_cropped(job: dict, dest: Path, resolve, render, inner, leaf: str, *, hard_mask_override=None, facts=None):
    """Core cropped element repaint (`element_crop.run` unified implementation).

    `facts` (a dict) receives `redraw`: the redraw in place on the source, before colours were corrected inside
    the mask. It is None when the model saw a mask or hole, or when the crop ends right beside the mask."""
    from PIL import Image
    import pixel_edits

    with Image.open(resolve(job["input"])) as image:
        source = image.convert("RGBA")
    if hard_mask_override is not None:
        hard_mask = hard_mask_override
    elif not job.get("mask") and job.get("element"):
        import segment

        mpath = segment.segment_element_mask(resolve(job["input"]), job["element"], dest / "segment", predictor=job.get("_predictor"))
        hard_mask = pixel_edits.selection(dict(job, mask=str(mpath)), lambda p: mpath if str(p) == str(mpath) else resolve(p), source.size)
    else:
        hard_mask = pixel_edits.selection(job, resolve, source.size)
    mask_bbox = hard_mask.getbbox()
    if mask_bbox is None:
        raise ValueError("mask is empty")
    feather_px = int(job.get("feather") or 0)
    ramp_px = int(job.get("ramp") or 0)
    paste_mask = ramp(hard_mask, ramp_px) if ramp_px else soften(hard_mask, feather_px)
    ctx_frac = float(job["crop_context"])
    crop = box(hard_mask, ctx_frac)
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    target_work = work_size(cw, ch, area_of(job) or WORK_PIXELS)

    folder = dest / "crop"
    folder.mkdir(parents=True, exist_ok=True)
    before_crop = source.crop(crop)
    hard_crop = hard_mask.crop(crop)
    names = {"input": folder / "input.png", "mask": folder / "mask.png"}
    before_crop.save(names["input"])
    hard_crop.save(names["mask"])

    sub = {k: v for k, v in job.items() if k not in KEYS + ("protect", "box", "element", "context", "intended_colours", "colour_mode")}
    if job["kind"] == "edit":
        sub.pop("mask", None)
        sub["input"] = str(names["input"])
        sub["size"] = target_work
    else:
        sub.update(input=str(names["input"]), mask=str(names["mask"]))

    paths_map = {str(p): p for p in names.values()}
    ref_records = []
    if job.get("references") and job.get("reference_crops") is not None:
        rc = job["reference_crops"]
        specs = [rc] * len(job["references"]) if isinstance(rc, str) else rc
        sub_refs = []
        for idx, (rpath, rspec) in enumerate(zip(job["references"], specs)):
            cut_dest = folder / f"ref-{idx + 1:02d}.png"
            out_ref, rec = cut_reference(
                rpath, rspec, source.size, mask_bbox, crop, target_work, cut_dest, resolve
            )
            paths_map[str(out_ref)] = Path(out_ref)
            sub_refs.append(str(out_ref))
            ref_records.append(rec)
        sub["references"] = sub_refs

    if job.get("fill_draft"):
        with Image.open(resolve(job["fill_draft"])) as draft:
            if draft.size != source.size:
                raise ValueError("fill_draft must have the source image's canvas size")
            draft_path = folder / "fill-draft.png"
            draft.convert("RGBA").crop(crop).save(draft_path)
        sub["fill_draft"] = str(draft_path)
        paths_map[str(draft_path)] = draft_path
    raw = Path(inner(sub, folder, lambda p: paths_map.get(str(p)) or resolve(p), render))
    with Image.open(raw) as image:
        model_size = list(image.size)
        raw_piece = resize_pil(image.convert("RGBA"), (cw, ch))
    if (folder / "source.png").is_file():
        # Native inpaint returns the crop at its own size; the model worked on the scaled source.png.
        with Image.open(folder / "source.png") as worked:
            model_size = list(worked.size)

    piece = raw_piece
    if facts is not None and (fill := facts.get("native_fill")) is not None:
        from draft_join import join

        piece, _, _, fill["join"] = join(before_crop, raw_piece, exclude=hard_crop)
    shift = None
    if job.get("keep_backdrop"):
        piece, shift = keep_backdrop(piece, before_crop, paste_mask.crop(crop), int(job["keep_backdrop"]))

    leak = None
    try:
        unmasked = raw_piece
        if job["kind"] != "edit" and (folder / "pass-01.png").is_file():
            with Image.open(folder / "pass-01.png") as p01:
                unmasked = resize_pil(p01.convert("RGBA"), (cw, ch))
        leak = measure_leak(piece if job["kind"] == "edit" else unmasked, before_crop, hard_crop)
    except ImportError:
        if job.get("max_leak") is not None:
            raise
    if job.get("max_leak") is not None and leak is not None and leak["leak_share"] > float(job["max_leak"]):
        raise ValueError(f"Crop redraw left the mask (leak_share {leak['leak_share']:.4f} > {job['max_leak']})")

    offset = None
    if job.get("match_edge"):
        piece, offset = match_edge(piece, before_crop, hard_crop, int(job["match_edge"]))

    if job.get("intended_colours") and job.get("colour_mode") == "lock":
        import numpy as np
        from PIL import Image as _PILImage
        import recolour as rc

        pal_rgb = rc.parse_palette(list(job["intended_colours"]), max_colors=256, label="intended_colours")
        locked = rc.lock_palette(
            np.asarray(piece.convert("RGBA"), dtype=np.uint8),
            pal_rgb,
            mask=np.asarray(hard_crop, dtype=np.uint8),
        )
        piece = _PILImage.fromarray(locked, "RGBA")

    fresh = source.copy()
    fresh.paste(piece, crop[:2])
    redraw = None
    around = zip(mask_bbox, crop, (0, 0, *source.size))
    if job["kind"] == "edit" and not (folder / "hole.png").is_file() and all(
            edge == end or abs(inner_edge - edge) >= REDRAW_MARGIN for inner_edge, edge, end in around):
        redraw = fresh
        if piece is not raw_piece:      # colours corrected inside the mask are ours, and can be the join
            redraw = source.copy()
            redraw.paste(raw_piece, crop[:2])
    if facts is not None:
        facts["redraw"] = redraw

    if job.get("grain_patches"):
        from grain import Matcher

        gm = Matcher(job, source)
        fresh = gm.apply(paste_layer(source, fresh, paste_mask), paste_mask)
        gm.write(dest)

    out_path = paste_masked(dest, source, fresh, paste_mask, leaf)

    pcheck = None
    try:
        plimits = job.get("paste_limits") or (job["check_paste"] if isinstance(job.get("check_paste"), dict) else None)
        pcheck = paste_check(
            out_path,
            source,
            paste_mask,
            feather=ramp_px or feather_px,
            limits=plimits,
            intended_colours=job.get("intended_colours") or prompt_colours(job.get("prompt"), job.get("prompt_recipe")) or None,
            check_outside=True,
            redraw=redraw,
        )
    except ImportError:
        if job.get("check_paste"):
            raise
    if job.get("check_paste") and pcheck is not None and not pcheck["ok"]:
        raise ValueError(f"Crop paste check failed: {'; '.join(pcheck['reasons'])}")

    crop_doc = {
        "box": list(crop),
        "context": ctx_frac,
        "model_size": model_size,
        "feather": feather_px,
        "ramp": ramp_px,
        "backdrop_shift": shift,
        "edge_offset_lab": offset,
    }
    if ref_records:
        crop_doc["reference_crops"] = ref_records
    if leak is not None:
        crop_doc["leak"] = leak
    if pcheck is not None:
        crop_doc["paste_check"] = pcheck
    (dest / "crop.json").write_text(json.dumps(crop_doc, indent=2) + "\n")
    return out_path


def run_legacy_repair(j: dict, dest: Path, resolve, render, *, fill=None):
    """Implement `visual.repair` for the three repair modes."""
    from PIL import Image, ImageOps
    from contract import batch_dirs
    import model_profiles as profiles
    import pixel_edits

    batch_size = j.get("batch_size", 1)
    model_dest = dest
    if batch_size > 1:
        model_dest = dest / "model"
        model_dest.mkdir(exist_ok=True)
    mode = profiles.repair_mode(j)
    engine = j.get("engine", "sdxl")
    if engine not in NATIVE_INPAINT_ENGINES and not (engine == "klein" and j.get("latent_mask")):
        raise ValueError(f"repair engine must be one of {', '.join(NATIVE_INPAINT_ENGINES)}")
    if why := repair_families.cannot(engine, mode):
        raise ValueError(f"{engine} {why}")
    original = Image.open(resolve(j["input"])).convert("RGBA")
    mask = pixel_edits.selection(j, resolve, original.size) if mode == "img2img" else None
    grain = None
    if mode == "inpaint":
        mask = edit_mask_from_path(resolve(j["mask"]), original.size)
        if "grain_patches" in j:
            from grain import Matcher

            grain = Matcher(j, original)
    if mode == "outpaint":
        if j.get("seam_cut") or j.get("two_pass"):
            raise ValueError("Seam cut and two-pass extension require separate takes; use variants rather than batch_size.")
        import flat_pixel

        pad = tuple(j.get("pad", [128, 0, 128, 0]))
        if len(pad) != 4 or min(pad) < 0 or not any(pad):
            raise ValueError("pad is [left, top, right, bottom] in pixels")
        overlap, feather = j.get("overlap", 0), j.get("feather", 0)
        mask, blend = outpaint_masks(original.size, pad, overlap, feather)
        protect = _extend_protect(j, resolve, original.size)
        mask = _protect_extend_mask(mask, protect, pad)
        blend = _protect_extend_mask(blend, protect, pad)
        source = original
        kind = flat_pixel.analyze_style(source)["kind"]
        if kind in ("flat_art", "pixel_art"):
            (dest / "paste.json").write_text(json.dumps({"warnings": [EXTEND_STYLE_WARNING]}) + "\n")
        prefill = j.get("prefill") or EXTEND_DEFAULT["prefill"]
        original = pad_prefill(source, pad, prefill=prefill)
    size0 = original.size
    extend = (0, 0, (-original.width) % 16, (-original.height) % 16)
    base = original.convert("RGB")
    if mode == "img2img" and "input_tint" in j:
        import recolour as rc

        base = rc.tint_image(base, j["input_tint"])
    base = extend_edges(base, extend)
    padded = base.size
    work = repair_work_size(j, mode, padded)
    work_rgb = resize_pil(base, work)
    if mask is not None and mode != "img2img":
        model_mask = resize_pil(ImageOps.expand(mask, extend, fill=0), work, filter_name="bilinear")
        if fill is not None:
            import numpy as np
            from layer_fill import fill_pixels

            hole = np.asarray(model_mask) > 0
            if (~hole).any():
                rgb, fill["prefill"] = fill_pixels(np.asarray(work_rgb), ~hole, hole, "pushpull")
                work_rgb = Image.fromarray(rgb)
            else:
                fill["prefill"] = "no surrounding pixels in the crop"
            if j.get("fill_draft"):
                with Image.open(resolve(j["fill_draft"])) as draft:
                    initial = resize_pil(extend_edges(draft.convert("RGBA"), extend), work)
                mixed = Image.alpha_composite(work_rgb.convert("RGBA"), initial)
                work_rgb.paste(mixed.convert("RGB"), (0, 0), Image.fromarray(hole.astype(np.uint8) * 255))
                fill["draft"] = "prefilled the masked area with the registered draft"
        if j.get("inpaint_controlnet"):
            write_inpaint_control(model_dest, work_rgb, model_mask)
        if j.get("differential"):
            model_mask = soft_model_mask(model_mask, round(int(j["differential"]) * work[0] / padded[0]))
        model_mask.save(model_dest / "mask.png")
    work_rgb.save(model_dest / "source.png")
    if "control" in j:
        with Image.open(resolve(j["control"])) as cim:
            ctrl = depth_map.eight_bit(cim).convert("RGB")
        if ctrl.size == size0 and any(extend):
            ctrl = ImageOps.expand(ctrl, extend, fill=(0, 0, 0))
        resize_pil(ctrl, work, filter_name="bilinear").save(model_dest / "control.png")
    raw = render(repair_graph(j, model_dest, work[0] / padded[0], resolve=resolve))
    if mode == "outpaint":
        mask = blend
        if feather > overlap and prefill not in ("reflect", "pattern", "blur"):
            original = extend_edges(source, pad)
    for index, folder in enumerate(batch_dirs(dest, batch_size)):
        with Image.open(raw if folder == dest else folder / raw.name) as image:
            if image.size != padded:
                image = resize_pil(image, padded)
            fresh = image.crop((0, 0, *size0)).convert("RGBA")
        if mode == "img2img" and mask is not None:
            paste_masked(folder, original, fresh, mask, "retouched.png")
            continue
        if mode != "outpaint":
            fresh.putalpha(original.getchannel("A"))
        if mask is not None and fill is None:
            fresh = paste_layer(original, fresh, mask, preserve_alpha=(mode != "outpaint"))
        if mode == "inpaint" and "grain_patches" in j:
            if index:
                from grain import Matcher

                grain = Matcher(dict(j, seed=(j["seed"] + index) % (2**63)), original)
            fresh = grain.apply(fresh, mask)
            grain.write(folder)
        fresh.save(folder / "retouched.png")
    if batch_size > 1:
        original.save(dest / "source.png")
        (mask if mask is not None else Image.new("L", size0, 255)).save(dest / "mask.png")
    return dest / "retouched.png"


def finish_masked_selection(dest: Path, source, raw: Path, mask, leaf: str = "edited.png", *, batch_size: int = 1) -> Path:
    """Finish a full-canvas masked edit (`visual.py` edit-with-selection path), preserving exact outside & alpha."""
    from PIL import Image
    from contract import batch_dirs

    for folder in batch_dirs(dest, batch_size):
        with Image.open(raw if folder == dest else folder / raw.name) as image:
            fresh = resize_pil(image.convert("RGBA"), source.size)
        paste_masked(folder, source, fresh, mask, leaf)
    return dest / leaf


def portraitset_paste(source, raw_path: Path, mask, *, alpha, outside, dest_file: Path, blink_dest: Path | None, drift_fn):
    """Unified masked facial-expression composite for `capabilities/portraitset/run.py`."""
    from PIL import Image

    with Image.open(raw_path) as image:
        fresh = resize_pil(image.convert("RGBA"), source.size)
    fresh.putalpha(alpha)
    raw_outside = drift_fn(source, fresh, outside)
    if blink_dest is not None:
        layer = fresh.copy()
        layer.putalpha(mask)
        layer.save(blink_dest)
    final = paste_layer(source, fresh, mask, preserve_alpha=True)
    final.save(dest_file)
    protected = (not drift_fn(source, final, outside)["changed"]) and (final.getchannel("A").tobytes() == alpha.tobytes())
    return final, raw_outside, protected


def fill_joint_ring(step: dict, prompt: str, frame, ring, work: Path, render):
    """Unified masked joint-overlap fill & composite for `capabilities/maskparts/run.py`."""
    from PIL import Image

    work.mkdir(exist_ok=True)
    frame.convert("RGB").save(work / "frame.png")
    ring.save(work / "region.png")
    job = {
        "kind": "inpaint",
        "seed": step["seed"],
        "prompt": prompt,
        "input": "frame.png",
        "mask": "region.png",
        "engine": step["engine"],
    }
    job.update({k: step[k] for k in ("steps", "denoise", "grow") if k in step})
    if job.get("denoise", 1) >= 0.8:  # nothing is painted in the ring yet, so its black must not guide the fill
        job["inpaint_latent"] = "vae_inpaint"
    # The whole aligned ring is new paint. The final joint composite owns its feather.
    path = run_legacy_repair(job, work, work.joinpath, render)
    with Image.open(path) as painted:
        return painted.convert("RGBA")


def repaint_hand_patches(
    image_path: Path,
    patches: dict,
    seed: int,
    work: Path,
    resolve,
    render,
    *,
    engine: str = "klein",
    refs: dict | None = None,
    hand_prompt: str = "",
    hand_ref_prompt: str = "",
    feather: int = 6,
) -> Path:
    """Unified close-up masked hand-patch redraw and paste for `capabilities/refset/run.py`."""
    import numpy as np
    from PIL import Image
    import visual

    with Image.open(image_path) as im:
        img = im.convert("RGB")
    for k, (side, (patch_box, patch_mask)) in enumerate(patches.items()):
        crop_path, mask_path = work / f"hand_{side}.png", work / f"hand_{side}_mask.png"
        resize_pil(img.crop(patch_box), (1024, 1024)).save(crop_path)
        Image.fromarray((patch_mask * 255).astype(np.uint8)).save(mask_path)
        sub = work / f"hand_{side}"
        sub.mkdir(exist_ok=True)
        job = {
            "kind": "edit",
            "engine": engine,
            "seed": seed + 1 + k,
            "input": str(crop_path),
            "mask": str(mask_path),
            "size": [1024, 1024],
            "prompt": hand_prompt,
        }
        if (refs or {}).get(side):
            job.update(references=[str(refs[side])], prompt=hand_ref_prompt)
        out = visual.visual(job, sub, resolve, render)
        with Image.open(out) as patch:
            img = paste_patch(img, patch, patch_box, patch_mask, feather=feather)
    dst = work / "hands.png"
    img.save(dst)
    return dst


def run_arms_repaint(
    arms: dict,
    size: tuple[int, int] | list[int],
    seed: int,
    prompt: str,
    work: Path,
    resolve,
    render,
    *,
    engine: str = "klein",
    feather: int = 4,
    sampling: dict | None = None,
) -> Path:
    """Unified masked arm-repose redraw for `capabilities/refset/run.py`."""
    import visual

    work.mkdir(exist_ok=True)
    job = {
        "kind": "edit",
        "engine": engine,
        "seed": seed,
        "input": arms["input"],
        "references": [arms["skeleton"]],
        "mask": arms["mask"],
        "size": list(size),
        "feather": feather,
        "prompt": prompt,
        **(sampling or {}),
    }
    return visual.visual(job, work, resolve, render)


# ---------------------------------------------------------------------------
# Unified Block 6 (`kind="repaint"`) Preflight & Execution Runner
# ---------------------------------------------------------------------------


def preflight_graph(step: dict):
    """Build the no-IO preflight ComfyUI graph for `./art doctor` and `comfy_graphs.build`."""
    import visual

    eng = check_repaint_capabilities(step)["engine"]
    step = {**step, **block_defaults(step, eng)}
    inputs_doc = check_repaint_capabilities(step)
    is_extend = bool(step.get("pad"))
    if eng in EMULATED_ENGINES and not step.get("latent_mask"):
        ejob = {
            "id": step.get("id", "repaint_preflight"),
            "kind": "edit",
            "engine": eng,
            "input": step["input"],
            "prompt": step["prompt"],
            "seed": int(step.get("seed", 17)),
            "size": [1024, 1024],
        }
        ejob.update(edit_fields(step))
        if step.get("references") is not None:
            ejob["references"] = step["references"]
        if step.get("control"):
            refs = list(ejob.get("references") or [])
            refs.append(step["control"])
            ejob["references"] = refs
        return visual.visual(ejob, None, lambda p: Path(p), lambda g: g)

    rjob = {
        "id": step.get("id", "repaint_preflight"),
        "kind": "outpaint" if is_extend else "inpaint",
        "mode": "outpaint" if is_extend else "inpaint",
        "engine": eng,
        "input": step["input"],
        "prompt": step["prompt"],
        "seed": int(step.get("seed", 17)),
    }
    strength = step.get("strength") if step.get("strength") is not None else step.get("denoise")
    if strength is not None:
        rjob["denoise"] = float(strength)
    for k in (
        *OF_THE_MODEL,
        "style", "grow", "prefill", "inpaint_latent", "differential", "latent_mask", "source_reference",
        "inpaint_model", "inpaint_controlnet", "inpaint_control_strength", "control", "controlnet", "control_type",
        "control_strength", "references", "weight", "use_tuned_profile",
    ):
        if step.get(k) is not None:
            rjob[k] = step[k]
    return repair_graph(rjob, Path("."))


def own_colour(image, area):
    """The CIELAB colour of the lit part of an area, or None where it has no single one."""
    import numpy as np

    lab = rgb2lab(np.asarray(image.convert("RGB"))[np.asarray(area.convert("L")) > 127][None])[0]
    if len(lab) < 64:
        return None
    low, high = np.percentile(lab[:, 0], [60, 90])      # above the shadows, below the glints
    lit = lab[(lab[:, 0] >= low) & (lab[:, 0] <= high)]
    middle = np.median(lit, 0)
    seen = lab[lab[:, 0] > 30]      # ink lines and deep folds show no colour
    alike = np.linalg.norm(seen[:, 1:] - middle[1:], axis=1) < 16
    return middle if not len(seen) or alike.mean() > 0.6 else None


def colour_name(lab) -> str | None:
    """A plain word for a colour, or None for a pale warm tone, which may be wood, straw or cream."""
    import math

    light, chroma, hue = float(lab[0]), math.hypot(lab[1], lab[2]), math.degrees(math.atan2(lab[2], lab[1])) % 360
    if chroma < 9:
        return next(name for top, name in ((18, "black"), (38, "dark grey"), (62, "grey"), (77, "light grey"), (101, "white to very light grey"))
                    if light < top)
    if 25 <= hue < 90 and chroma < 32:
        return "brown" if light < 50 else None
    name = next(name for top, name in ((15, "pink"), (47, "red"), (72, "orange"), (108, "yellow"), (190, "green"),
                                       (235, "turquoise"), (300, "blue"), (335, "purple"), (361, "pink")) if hue < top)
    if name == "red" and light > 68:
        return "pink"
    return f"{'dark ' if light < 32 else 'light ' if light > 80 and name != 'yellow' else ''}{name}"


def redraw_shape(step: dict, source, mask, dest: Path, resolve, render):
    """Draw another thing where the selection is. Its outline is not known before it is drawn, so Klein edits the
    picture around the selection, and the area to paste is read off the result."""
    from PIL import Image
    import visual

    x0, y0, x1, y1 = mask.getbbox()
    side = max(x1 - x0, y1 - y0)
    crop = box(mask, max(1.0, (WORK_PIXELS ** 0.5 - side) / (2 * side)))
    folder = dest / "reshape"
    folder.mkdir(parents=True, exist_ok=True)
    source.crop(crop).convert("RGB").save(folder / "input.png")
    prompt = worded(step)
    if worded(step, kept_colour="[colour]") != prompt:
        was = own_colour(source, mask)
        if was is not None and (name := colour_name(was)):
            prompt = worded(step, kept_colour=name)
    job = {"id": step.get("id", "reshape"), "kind": "edit", "engine": step["engine"], "input": str(folder / "input.png"),
           "prompt": prompt, "seed": int(step["seed"]), "size": work_size(crop[2] - crop[0], crop[3] - crop[1])}
    raw = visual.visual(job, folder, lambda p: Path(p) if Path(p).is_absolute() else resolve(p), render)
    drawn = source.copy()
    with Image.open(raw) as im:
        drawn.paste(resize_pil(im.convert("RGBA"), (crop[2] - crop[0], crop[3] - crop[1])), crop[:2])
    drawn.save(folder / "edited.png")
    protect = None
    if step.get("protect") is not None:
        with Image.open(resolve(step["protect"])) as im:
            protect = im.convert("L")
    area, facts = changed_area(source, drawn, mask, protect)
    if area is None or not area.getbbox():
        facts = {"note": "The edit changed nothing at the selected place. Name the new thing more plainly or change the seed."}
        area = mask
    else:
        facts["way"] = "The new thing needs its own outline: the picture was edited and only the area where it was drawn was pasted."
        if facts["painted"] > 0.6:
            facts["note"] = f"The change covers {facts['painted']:.0%} of the picture: check that nothing else moved."
        drawn = undo_drift(drawn, source, area)
    facts["prompt"] = prompt
    drawn.save(folder / "drawn.png")
    return area, facts


def run_repaint(step: dict, dest: Path, resolve, render, *, predictor=None, repair_canvas=False) -> Path:
    """Execute Building Block 6 (`repaint` or `extend`) and write `retouched.png`, `mask.png`, `paste.json`, `inputs.json`."""
    import numpy as np
    from PIL import Image, ImageChops, ImageOps
    import extend_layer
    import visual

    eng = check_repaint_capabilities(step)["engine"]
    if extend_layer.wanted(step):
        inputs = check_repaint_capabilities(step)
        (dest / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
        return extend_layer.run({**step, "engine": eng}, dest, resolve, render, run_repaint)
    model_note = missing_model_note({**step, "engine": eng})
    filled = block_defaults(step, eng)
    step = {**step, **filled}
    # Checked again with the defaults so "applied" describes the path actually taken.
    inputs_doc = check_repaint_capabilities(step)
    if filled:
        inputs_doc["defaults"] = filled
    is_extend = bool(step.get("pad"))
    tuned_info = tuned_profile_record(step)
    (dest / "inputs.json").write_text(json.dumps(inputs_doc, indent=2) + "\n")

    with Image.open(resolve(step["input"])) as opened:
        source = opened.convert("RGBA")

    # ------------------------------------------------------------------
    # Path A: Canvas Extension (`pad = [left, top, right, bottom]`)
    # ------------------------------------------------------------------
    if is_extend:
        pad = tuple(int(v) for v in step["pad"])
        if not _valid_pad(pad):
            raise ValueError("pad must be [left, top, right, bottom] nonnegative integers with at least one positive side")
        filling = {} if step.get("method") == "fill" else None
        overlap = extension_overlap(step, source.size)
        # The blend runs only over source the caller lets go (overlap). Past the edge there is nothing but the prefill, and
        # blending with that drew a mirrored strip along the join.
        feather_px = min(24 if step.get("feather") is None else int(step["feather"]), overlap)
        edit_m, blend_m = outpaint_masks(source.size, pad, overlap, feather_px)
        protect = _extend_protect(step, resolve, source.size)
        edit_m = _protect_extend_mask(edit_m, protect, pad)
        blend_m = _protect_extend_mask(blend_m, protect, pad)
        blend_m.save(dest / "mask.png")
        border = pale_rim(source)
        paper_rim = {side: border[side] for side, amount in zip(RIM_SIDES, pad) if amount and side in border}
        blank_rim = bool(paper_rim and filling is not None and "overlap" in step
                         and max(paper_rim.values()) <= overlap - feather_px)
        join_source, join_pad = source, pad
        if blank_rim:
            drop = tuple(paper_rim.get(side, 0) for side in RIM_SIDES)
            join_source = source.crop((drop[0], drop[1], source.width - drop[2], source.height - drop[3]))
            join_pad = tuple(amount + extra for amount, extra in zip(pad, drop))

        import flat_pixel
        import pattern_guide

        style_info = flat_pixel.analyze_style(source)
        prefill_mode = "grey" if filling is not None else step["prefill"]
        pattern_prefill_info = None
        second_passes = 0
        if filling is None and prefill_mode == "reflect" and "prefill" in filled and pattern_guide.has_regular_edge_pattern(source, pad):
            # Upgrade default mirror-reflect prefill to periodic/translation pattern continuation when a regular
            # repeating edge structure (railings, fences, bricks, tiles) is present!
            padded_rgb, pattern_prefill_info = pattern_guide.build_pattern_prefill(source, pad)
            padded_arr = np.asarray(padded_rgb.convert("RGBA"), dtype=np.uint8).copy()
            padded_arr[pad[1] : pad[1] + source.height, pad[0] : pad[0] + source.width] = np.asarray(source, dtype=np.uint8)
            padded_src = Image.fromarray(padded_arr, "RGBA")
        else:
            padded_src = pad_prefill(source, pad, prefill=prefill_mode)
        size0 = padded_src.size
        work_area = area_of({**step, "engine": eng})
        fill_prompt = None

        if eng in EMULATED_ENGINES and not step.get("latent_mask"):
            target_work = work_size(size0[0], size0[1], work_area)
            work_dir = dest / "extend_work"
            work_dir.mkdir(parents=True, exist_ok=True)
            in_file = work_dir / "input.png"
            given = padded_src.convert("RGB")
            if filling is not None:
                new_area = outpaint_masks(join_source.size, join_pad, 0, 0)[0]
                if blank_rim:
                    # Only blank explicit pale paper borders with a guide colour when requested
                    filling["hole"] = hole_colour(given, new_area)
                    given.paste(HOLE_COLOURS[filling["hole"]], (0, 0), new_area)
                    fill_prompt = worded(step, filling["hole"])
                else:
                    # No coloured guide in anything the model sees: supply continued blur + plain-English continuation
                    import extend_blend
                    given = extend_blend.blur_prefill(join_source, join_pad).convert("RGB")
                    filling["hole"] = "blur"
                    fill_prompt = worded(step, "blur")
            else:
                fill_prompt = worded(step, "magenta")
            given.save(in_file)
            ejob = {
                "id": step.get("id", "repaint_extend"),
                "kind": "edit",
                "engine": eng,
                "input": str(in_file),
                "prompt": fill_prompt,
                "seed": int(step["seed"]),
                "size": target_work,
            }
            ejob.update(edit_fields(step))
            if step.get("references") is not None:
                ejob["references"] = step["references"]
            if step.get("control"):
                refs = list(ejob.get("references") or [])
                refs.append(str(resolve(step["control"])))
                ejob["references"] = refs
            raw = visual.visual(ejob, work_dir, lambda p: Path(p) if Path(p).is_absolute() else resolve(p), render)
            with Image.open(raw) as rim:
                model_size = list(rim.size)
                fresh = resize_pil(rim.convert("RGBA"), size0)
        else:
            ext16 = (0, 0, (-size0[0]) % 16, (-size0[1]) % 16)
            base_rgb = extend_edges(padded_src.convert("RGB"), ext16)
            padded16 = base_rgb.size
            if work_area > 0:
                target_work_t = tuple(work_size(padded16[0], padded16[1], work_area))
            else:
                target_work_t = padded16
            resize_pil(base_rgb, target_work_t).save(dest / "source.png")
            resize_pil(ImageOps.expand(edit_m, ext16, fill=0), target_work_t, filter_name="bilinear").save(dest / "ext_edit_mask.png")
            # repair_graph loads dest / "mask.png", so write the scaled model edit mask during graph render, then restore dest / "mask.png"
            model_mask = resize_pil(ImageOps.expand(edit_m, ext16, fill=0), target_work_t, filter_name="bilinear")
            if step.get("inpaint_controlnet"):
                # Black out ONLY the newly padded area in the ControlNet guide so source pixels inside overlap stay visible!
                pad_only_m = outpaint_masks(source.size, pad, 0, 0)[0]
                ctrl_mask = resize_pil(ImageOps.expand(pad_only_m, ext16, fill=0), target_work_t, filter_name="bilinear")
                write_inpaint_control(dest, resize_pil(base_rgb, target_work_t), ctrl_mask)
            # On native extend with wide overlap, default to a differential mask spanning the overlap so denoise
            # ramps smoothly from 0 at the protected core to 1 at the old edge instead of cutting in latent space.
            eff_diff = step.get("differential")
            if eff_diff is None and overlap >= 16 and eng in NATIVE_EXTEND_ENGINES and step.get("inpaint_latent") != "vae_inpaint":
                eff_diff = overlap
            if eff_diff:
                model_mask = soft_model_mask(model_mask, round(int(eff_diff) * target_work_t[0] / padded16[0]))
            model_mask.save(dest / "mask.png")
            if step.get("control"):
                with Image.open(resolve(step["control"])) as cim:
                    ctrl = depth_map.eight_bit(cim).convert("RGB")
                if ctrl.size == size0 and any(ext16):
                    ctrl = ImageOps.expand(ctrl, ext16, fill=(0, 0, 0))
                resize_pil(ctrl, target_work_t, filter_name="bilinear").save(dest / "control.png")
            rjob = {
                "id": step.get("id", "repaint_extend"),
                "kind": "outpaint",
                "mode": "outpaint",
                "engine": eng,
                "prompt": step["prompt"],
                "seed": int(step["seed"]),
                "prefill": prefill_mode,
            }
            strength = step.get("strength") if step.get("strength") is not None else step.get("denoise")
            if strength is None and eff_diff and eng in NATIVE_EXTEND_ENGINES:
                strength = 1.0
            if strength is not None:
                rjob["denoise"] = float(strength)
            for k in (
                *OF_THE_MODEL,
                "style", "grow", "inpaint_latent", "differential", "latent_mask", "source_reference", "inpaint_model", "inpaint_controlnet", "inpaint_control_strength", "control", "controlnet", "control_type",
                "control_strength", "references", "weight", "use_tuned_profile",
            ):
                if step.get(k) is not None:
                    rjob[k] = step[k]
            if eff_diff and "differential" not in rjob:
                rjob["differential"] = int(eff_diff)
            raw = render(repair_graph(rjob, dest, target_work_t[0] / max(1, padded16[0]), resolve=resolve))
            blend_m.save(dest / "mask.png")
            with Image.open(raw) as rim:
                model_size = list(rim.size)
                scaled_back = resize_pil(rim, padded16) if rim.size != padded16 else rim
                fresh = scaled_back.crop((0, 0, *size0)).convert("RGBA")

            # Optional Pass 2: native-resolution detail refinement on each padded side + overlap
            if step.get("two_pass") and target_work_t[0] < size0[0] * 0.98 and eng in NATIVE_EXTEND_ENGINES:
                left_p, top_p, right_p, bottom_p = pad
                sw_p, sh_p = source.size
                p2_dir = dest / "extend_pass2"
                p2_dir.mkdir(parents=True, exist_ok=True)
                # Build canvas with exact source in core and pass-1 composition in new/overlap area
                canvas = fresh.convert("RGB").copy()
                core_x0 = left_p + (overlap if left_p else 0)
                core_x1 = left_p + sw_p - (overlap if right_p else 0)
                core_y0 = top_p + (overlap if top_p else 0)
                core_y1 = top_p + sh_p - (overlap if bottom_p else 0)
                if core_x1 > core_x0 and core_y1 > core_y0:
                    canvas.paste(
                        source.convert("RGB").crop((core_x0 - left_p, core_y0 - top_p, core_x1 - left_p, core_y1 - top_p)),
                        (core_x0, core_y0),
                    )
                side_boxes = []
                if left_p > 0:
                    ctx_in = min(sw_p, max(overlap + 192, left_p))
                    side_boxes.append(("left", (0, 0, min(size0[0], left_p + ctx_in), size0[1])))
                if right_p > 0:
                    ctx_in = min(sw_p, max(overlap + 192, right_p))
                    side_boxes.append(("right", (max(0, size0[0] - right_p - ctx_in), 0, size0[0], size0[1])))
                if top_p > 0:
                    ctx_in = min(sh_p, max(overlap + 192, top_p))
                    side_boxes.append(("top", (0, 0, size0[0], min(size0[1], top_p + ctx_in))))
                if bottom_p > 0:
                    ctx_in = min(sh_p, max(overlap + 192, bottom_p))
                    side_boxes.append(("bottom", (0, max(0, size0[1] - bottom_p - ctx_in), size0[0], size0[1])))
                for s_idx, (sname, sbox) in enumerate(side_boxes):
                    sdir = p2_dir / sname
                    sdir.mkdir(exist_ok=True)
                    crop_im = canvas.crop(sbox)
                    crop_m = edit_m.crop(sbox)
                    cw_s, ch_s = crop_im.size
                    cext = (0, 0, (-cw_s) % 16, (-ch_s) % 16)
                    cbase = extend_edges(crop_im, cext)
                    cpad = cbase.size
                    cwork = tuple(work_size(cpad[0], cpad[1], work_area)) if (work_area > 0 and cpad[0] * cpad[1] > work_area * 1.15) else cpad
                    resize_pil(cbase, cwork).save(sdir / "source.png")
                    cmask = resize_pil(ImageOps.expand(crop_m, cext, fill=0), cwork, filter_name="bilinear")
                    diff_w = max(16, int(step.get("differential") or overlap or 32))
                    cmask = soft_model_mask(cmask, round(diff_w * cwork[0] / max(1, cpad[0])))
                    cmask.save(sdir / "mask.png")
                    p2_job = {
                        k: v for k, v in rjob.items()
                        if k not in ("inpaint_controlnet", "inpaint_control_strength", "inpaint_model", "prefill")
                    }
                    p2_job.update(
                        id=f"{rjob['id']}_p2_{sname}",
                        kind="inpaint",
                        mode="inpaint",
                        denoise=0.42,
                        differential=diff_w,
                        inpaint_latent="noise_mask",
                        seed=(int(step["seed"]) + 101 + s_idx) % (2**31),
                    )
                    p2_raw = render(repair_graph(p2_job, sdir, cwork[0] / max(1, cpad[0]), resolve=resolve))
                    second_passes += 1
                    with Image.open(p2_raw) as p2_im:
                        p2_back = resize_pil(p2_im.convert("RGB"), cpad) if p2_im.size != cpad else p2_im.convert("RGB")
                        p2_crop = p2_back.crop((0, 0, cw_s, ch_s))
                    # Paste refined side back into fresh using soft edit mask for this side
                    p2_soft = soften(crop_m, min(16, max(4, overlap // 3))) if overlap else crop_m
                    fresh_rgb = fresh.convert("RGB")
                    fresh_rgb.paste(p2_crop, sbox[:2], p2_soft)
                    fresh = fresh_rgb.convert("RGBA")

        import extend_blend

        if filling is not None:
            fresh, moved = align_join(join_source, fresh, join_pad)
            filling["moved_px"] = round(moved, 1)
            filling["redrawn_share"] = round(redrawn_share(join_source, fresh, join_pad), 3)
            if filling["redrawn_share"] > REDRAWN_SHARE:
                filling["note"] = ("The model drew your picture anew in another size or place, so things are cut off or doubled at "
                                   "the edge. Try another seed.")
        use_seam_cut = (
            not blank_rim
            and ((step.get("seam_cut") is True and overlap >= 8) or (step.get("seam_cut") is None and overlap >= 16))
        )
        tone_info = None
        if overlap >= 16 or step.get("seam_cut") is True:
            fresh, tone_info = extend_blend.match_overlap_tone(
                join_source, fresh, join_pad, overlap,
                reach=max(256, 2 * max(join_pad)) if filling is None else max(400, 2 * max(join_pad)),
                max_shift=32.0,
            )
        else:
            # An edit model tints its whole picture, so its shift goes on for longer: at 96 px a flat sky turned hazy again.
            fresh = level_join(join_source, fresh, join_pad, reach=96 if filling is None else 400)

        # Gentle style-preserving alignment ONLY (NEVER per-pixel palette snapping or posterization filters!):
        # - On flat_art: match whole uniform flat regions touching the join to their exact neighbour colour.
        # - On exact_grid pixel art: cleanly area-average exact s x s cells without colour quantization.
        flat_restore_info = None
        if style_info["kind"] == "flat_art":
            fresh_rgb_arr = np.asarray(fresh.convert("RGB"), dtype=np.uint8)
            matched_rgb, flat_restore_info = flat_pixel.match_flat_region_tone(
                np.asarray(source.convert("RGB"), dtype=np.uint8),
                fresh_rgb_arr,
                pad,
                overlap,
                style_info,
            )
            fresh = Image.fromarray(matched_rgb, "RGB").convert("RGBA")
        elif style_info.get("exact_grid"):
            edit_arr_m = np.asarray(edit_m, dtype=np.uint8) > 0
            fresh_rgb_arr = np.asarray(fresh.convert("RGB"), dtype=np.uint8)
            gridded_rgb, flat_restore_info = flat_pixel.downsample_pixel_grid(
                fresh_rgb_arr,
                edit_arr_m,
                style_info,
                origin_offset=(pad[0], pad[1]),
            )
            fresh = Image.fromarray(gridded_rgb, "RGB").convert("RGBA")

        core_canvas = padded_src
        # Guarantee protected core matches `source` byte-for-byte (RGB and alpha)
        left, top, right, bottom = pad
        sw, sh = source.size
        core_arr = np.asarray(core_canvas.convert("RGBA"), dtype=np.uint8).copy()
        core_arr[top : top + sh, left : left + sw] = np.asarray(source, dtype=np.uint8)
        core_canvas_exact = Image.fromarray(core_arr, "RGBA")

        if repair_canvas:
            model_source = dest / "source.png"
            if model_source.is_file():
                work_dir = dest / "extend_work"
                work_dir.mkdir(exist_ok=True)
                model_source.replace(work_dir / "source.png")
            core_canvas_exact.save(model_source)

        fresh.putalpha(255)
        seam_cut_info = None
        if use_seam_cut:
            out_im, cut_mask, seam_cut_info = extend_blend.seam_cut_blend(
                source, fresh, pad, overlap,
                high_feather=min(12, max(4, feather_px // 3 if feather_px else 6)),
                style_kind=style_info["kind"],
            )
            if protect is not None:
                src_box = (left, top, left + sw, top + sh)
                out_im.paste(Image.composite(source, out_im.crop(src_box), protect), src_box)
                cut_mask = _protect_extend_mask(cut_mask, protect, pad)
            cut_mask.save(dest / "mask.png")
        else:
            result = paste_layer(core_canvas_exact, fresh, blend_m, preserve_alpha=False)
            res_arr = np.asarray(result.convert("RGBA"), dtype=np.uint8).copy()
            blend_arr = np.asarray(blend_m, dtype=np.uint8)
            core_zero = blend_arr == 0
            src_placed = np.asarray(core_canvas_exact, dtype=np.uint8)
            res_arr[core_zero] = src_placed[core_zero]
            out_im = Image.fromarray(res_arr, "RGBA")
        out_path = dest / "retouched.png"
        out_im.save(out_path)

        echeck = extend_check(
            out_im,
            source,
            pad,
            overlap=overlap,
            feather=feather_px,
            limits=step.get("paste_limits") or (step["check_paste"] if isinstance(step.get("check_paste"), dict) else None),
            protect=protect,
        )
        if step.get("check_paste") and not echeck["ok"]:
            raise ValueError(f"Extend paste check failed: {'; '.join(echeck['reasons'])}")

        rim_report = None
        if paper_rim:
            remaining = pale_rim(out_im.crop((left, top, left + sw, top + sh)))
            rim_report = {"widths": paper_rim, "blanked_in_guide": blank_rim,
                          "remaining": {side: remaining[side] for side in paper_rim if side in remaining}}
            if rim_report["remaining"]:
                rim_report["note"] = rim_note(rim_report["remaining"], overlap)
        paste_doc = {
            "schema": "artpipe.paste/1",
            "mode": "extend",
            **({"warnings": [EXTEND_STYLE_WARNING]} if style_info["kind"] in ("flat_art", "pixel_art") else {}),
            "engine": eng,
            "support": inputs_doc["applied"]["extend"]["support"],
            "method": inputs_doc["applied"]["extend"].get("method", "native_outpaint"),
            "pad": list(pad),
            "overlap": overlap,
            "feather": feather_px,
            **({} if filling is not None else {"prefill": prefill_mode}),
            **({"seam_cut": seam_cut_info} if seam_cut_info else {}),
            **({"tone_match": tone_info} if tone_info else {}),
            **({"pattern_prefill": pattern_prefill_info} if pattern_prefill_info else {}),
            **({"flat_pixel_restore": flat_restore_info} if flat_restore_info and flat_restore_info.get("applied") else {}),
            **({"two_pass": bool(second_passes), "second_passes": second_passes} if step.get("two_pass") else {}),
            "model_size": model_size,
            "output_size": list(size0),
            "outside_changed": echeck["outside_changed"],
            "outside_max": echeck["core_max_diff"],
            "alpha_max": echeck["alpha_max"],
            "extend_check": echeck,
            **({"source_rim": rim_report} if rim_report else {}),
            "tuned_profile": tuned_info,
            "way": step.get("method") or "paint",
            **({"fill": filling, "painted_prompt": fill_prompt} if filling is not None else {}),
            **({"model_note": model_note} if model_note else {}),
        }
        (dest / "paste.json").write_text(json.dumps(paste_doc, indent=2) + "\n")
        return out_path

    # ------------------------------------------------------------------
    # Path B: Masked / Box / Named-Element Inpaint
    # ------------------------------------------------------------------
    hard_mask = resolve_selection(step, resolve, source.size, dest=dest, predictor=predictor)
    if step.get("outline_only"):
        return _run_outline(step, hard_mask, source, dest, resolve)
    if wants_instance_split(step):
        found_instances, dropped_pieces = sheet_instances(step, resolve), []
        if found_instances is None:
            found_instances, dropped_pieces = find_instances(
                hard_mask, face_boxes=_cpu_face_boxes(step, resolve), is_face=_is_face_element(step),
            )
        elif step.get("protect") is not None:
            found_instances = [{**item, "mask": ImageChops.multiply(item["mask"], hard_mask)} for item in found_instances]
        if len(found_instances) >= 2:
            return _run_multi_instance(step, found_instances, dropped_pieces, source, eng, dest, resolve, render)
        if step.get("instances") is not None:
            _, selected_prompt = select_instances(found_instances, step["instances"], step["prompt"])[0]
            step = {**step, "prompt": selected_prompt}
    if _hand_repair_wanted(step):
        return _run_hand_repair(step, hard_mask, source, eng, dest, resolve, render, inputs_doc, tuned_info, model_note)
    filling = {} if step.get("method") == "fill" else None
    fill_native = native_fill(step) and step.get("inpaint_latent") == "noise_mask"
    if fill_native and step.get("feather") is None and not step.get("ramp"):
        from checks import scale

        step["feather"] = scale.px(8, (source.height, source.width), floor=1)
    # The blend shows the old picture under the new one: a fill keeps it as thin as the edge needs.
    feather_px = int(step["feather"]) if step.get("feather") is not None else (0 if step.get("ramp") else 6 if filling is None else 2)
    ramp_px = int(step.get("ramp") or 0)
    original, model_input_path = source, step["input"]
    asked = {"mend": "plain"}.get(step.get("method"))      # for the flaw check
    mend = mend_plan(step, hard_mask, filled) if step.get("mask") is not None and step.get("method") != "fill" else None
    if mend:
        import layer_fill
        from scipy import ndimage

        hole = np.asarray(hard_mask) > 0
        pixels = np.array(source)
        if past := mark_past_mask(pixels, hard_mask):
            mend["mark_past_mask"] = past
            mend["note"] = f"The mark goes on about {past} px past the mask on each side. Widen the mask by that much."
        fill_only = "prompt" in mend and line_fill_only(step, eng)
        if fill_only or eng not in EMULATED_ENGINES or step.get("latent_mask"):
            known = ~hole & (pixels[..., 3] > 0)
            pixels[..., :3], mend["fill"] = layer_fill.fill_pixels(pixels[..., :3], known, hole, "telea")
            source = Image.fromarray(pixels, "RGBA")
            source.save(dest / "filled.png")
            model_input_path = str(dest / "filled.png")
        if fill_only:       # a whole-picture edit leaves a pale band on a line, so the fill is the result
            for k in ("prompt", "strength"):
                mend.pop(k, None)
            mend["drawn"] = False
            mend.setdefault("note", "The mark is a thin line: it was filled from both sides, nothing was drawn. "
                                    "For drawn texture on it name engine sdxl.")
        step = {**step, **{k: mend[k] for k in ("prompt", "strength") if k in mend}}
        inside = max(1, int(mend["width"] / 4))
        if "prompt" in mend:  # draw a band around the line; only the line itself is pasted at the end
            mend["band"] = MEND_BAND
            far = ndimage.distance_transform_edt(~hole)
            hard_mask = Image.fromarray(((far <= MEND_BAND) * 255).astype(np.uint8))
            inside = MEND_BAND // 4
        feather_px, ramp_px = min(feather_px, inside), min(ramp_px, inside)
        if step.get("differential"):
            step["differential"] = min(int(step["differential"]), 8 if "band" in mend else inside)
    reshape = None
    if step.get("method") == "reshape":
        if source.getchannel("A").getextrema()[0] < 255:
            reshape = {"note": "This picture is a cutout, so the new thing stays inside the old outline. Reshape it on an "
                               "opaque picture and cut it out afterwards."}
        else:
            hard_mask, reshape = redraw_shape(step, source, hard_mask, dest, resolve, render)
    fault_hard = _resolve_fault_paste_mask(step, resolve, source.size, hard_mask, feather_px)
    outer_bbox = hard_mask.getbbox()
    if fault_hard is not None:
        # Everything in the wider box outside fault + small rim is shown unblanked to the model and stays byte-exact.
        hard_mask = fault_hard
    paste_mask = ramp(hard_mask, ramp_px) if ramp_px else soften(hard_mask, feather_px)
    paste_mask.save(dest / "mask.png")

    ctx_raw = step.get("context") if "context" in step else step.get("crop_context")
    ctx_frac = 0.5 if ctx_raw is None else float(ctx_raw)
    work_area = area_of({**step, "engine": eng})
    if fault_hard is not None and outer_bbox is not None and hard_mask.getbbox() is not None:
        fx0, fy0, fx1, fy1 = hard_mask.getbbox()
        ox0, oy0, ox1, oy1 = outer_bbox
        f_side = max(1, max(fx1 - fx0, fy1 - fy0))
        need_pad = max(fx0 - ox0, fy0 - oy0, ox1 - fx1, oy1 - fy1, 0)
        ctx_frac = max(ctx_frac, need_pad / float(f_side))
    if ctx_raw is None and (fill_native or (eng == "klein" and not step.get("latent_mask"))):
        # Show as much usable context as fits in the model's native area.
        # An edit model reads the picture around the region: show as much of it as fits without scaling it down.
        x0, y0, x1, y1 = hard_mask.getbbox()
        side = max(x1 - x0, y1 - y0)
        ctx_frac = max(ctx_frac, (work_area ** 0.5 - side) / (2 * side))

    if (dest / "reshape" / "drawn.png").is_file():
        ctx_frac = 2.0 * max(source.size)

    # If `source` has transparency (e.g. an RGBA cutout), composite over a neutral matte for the
    # model's RGB crop so transparent (0,0,0,0) regions do not appear as a harsh black backdrop
    # to the VAE/denoiser, then unmix fractional-alpha edges before pasting back onto `source`.
    src_arr = np.asarray(source, dtype=np.uint8)
    has_alpha_bg = bool(src_arr[..., 3].min() < 255)
    alpha_matte_rgb = None
    if has_alpha_bg:
        opaque_px = src_arr[src_arr[..., 3] >= 200, :3]
        mean_luma = float(opaque_px.mean()) if opaque_px.size else 128.0
        matte_val = 72 if mean_luma > 212.0 else 232
        alpha_matte_rgb = np.array([matte_val, matte_val, matte_val], dtype=np.float32)
        a_f = src_arr[..., 3:4].astype(np.float32) / 255.0
        comp_rgb = np.clip(
            np.rint(src_arr[..., :3].astype(np.float32) * a_f + alpha_matte_rgb[None, None, :] * (1.0 - a_f)),
            0,
            255,
        ).astype(np.uint8)
        matted_file = dest / "_matted_input.png"
        Image.fromarray(comp_rgb, "RGB").save(matted_file)
        model_input_path = str(matted_file)

    raw_size: list = []

    # Build inner runner for `run_cropped` (either emulated `edit` or native `inpaint` on the crop)
    def _inner_runner(sub_job: dict, crop_folder: Path, sub_resolve, sub_render):
        if mend and mend.get("drawn") is False:
            return Path(sub_job["input"])
        if (dest / "reshape" / "drawn.png").is_file():         # drawn already: the crop is the whole picture
            return dest / "reshape" / "drawn.png"
        if eng in EMULATED_ENGINES and not step.get("latent_mask"):
            ejob = {
                "id": step.get("id", "repaint_crop"),
                "kind": "edit",
                "engine": eng,
                "input": sub_job["input"],
                "prompt": worded(step),
                "seed": int(step["seed"]),
                "size": sub_job["size"],
            }
            ejob.update(edit_fields(step))
            refs = list(sub_job.get("references") or [])
            if step.get("control"):
                refs.append(str(sub_resolve(step["control"])))
            if refs:
                ejob["references"] = refs
            if filling is not None:
                with Image.open(sub_resolve(ejob["input"])) as was, Image.open(crop_folder / "mask.png") as area:
                    area = resize_pil(area.convert("L"), was.size).point(lambda v: 255 * (v > 0))
                    filling["hole"] = colour = hole_colour(was, area)
                    blank = was.convert("RGB")
                    blank.paste(HOLE_COLOURS[colour], (0, 0), area)
                    blank.save(crop_folder / "hole.png")
                ejob.update(input=str(crop_folder / "hole.png"), prompt=worded(step, colour))
            raw = visual.visual(ejob, crop_folder, sub_resolve, sub_render)
            if step.get("method") not in ("fill", "mend"):
                return raw
            with Image.open(sub_job["input"]) as was, Image.open(crop_folder / "mask.png") as area, Image.open(raw) as im:
                level = undo_drift(resize_pil(im.convert("RGBA"), was.size), was, area)
                if filling is not None:
                    level, ground = restore_flat_fill_ground(level, was, area)
                    if ground is not None:
                        filling["flat_ground"] = ground
                    if (cut := cut_share(was, level, area)) > CUT_SHARE:
                        filling["note"] = (f"Something in the redraw runs past the mask ({cut:.0%} of the edge in one piece). "
                                           "If the new object is clipped, widen the mask or use method reshape. "
                                           "For a flat backdrop colour shift, use keep_backdrop with crop_context.")
                level.save(crop_folder / "drift.png")
                raw_size.append(list(im.size))
            return crop_folder / "drift.png"

        rjob = {
            "id": step.get("id", "repaint_crop"),
            "kind": "inpaint",
            "mode": "inpaint",
            "engine": eng,
            "input": sub_job["input"],
            "mask": sub_job["mask"],
            "prompt": step["prompt"],
            "seed": int(step["seed"]),
            "work_pixels": work_area,
            "denoise": float(step["strength"]) if step.get("strength") is not None else (
                float(step["denoise"]) if step.get("denoise") is not None else 0.95
            ),
        }
        for k in (
            *OF_THE_MODEL,
            "style", "grow", "inpaint_latent", "differential", "latent_mask", "source_reference", "inpaint_model", "inpaint_controlnet", "inpaint_control_strength", "control", "controlnet", "control_type",
            "control_strength", "references", "weight", "use_tuned_profile",
        ):
            if step.get(k) is not None:
                rjob[k] = step[k]
        if fill_native:
            if sub_job.get("fill_draft"):
                rjob["fill_draft"] = sub_job["fill_draft"]
            return run_legacy_repair(rjob, crop_folder, sub_resolve, sub_render, fill=filling)
        return run_legacy_repair(rjob, crop_folder, sub_resolve, sub_render)

    crop_job = {
        **step,
        "input": model_input_path,
        "kind": "edit" if eng in EMULATED_ENGINES and not step.get("latent_mask") else "inpaint",
        "engine": eng,
        "crop_context": ctx_frac,
        "work_pixels": work_area,
        "feather": 0 if ramp_px else feather_px,
        **({"ramp": ramp_px} if ramp_px else {}),
    }
    def sub_resolve_top(value):
        return Path(value) if model_input_path != step["input"] and str(value) == model_input_path else resolve(value)
    # check_paste is decided below on the block's own seam definition (after RGBA unmixing when present).
    crop_job["check_paste"] = False
    facts: dict = {"native_fill": filling} if fill_native else {}
    out_path = run_cropped(
        crop_job, dest, sub_resolve_top, render, _inner_runner, "retouched.png", hard_mask_override=hard_mask, facts=facts
    )
    if has_alpha_bg and alpha_matte_rgb is not None:
        with Image.open(out_path) as raw_matted:
            matted_rgb = np.asarray(raw_matted.convert("RGB"), dtype=np.float32)
        a_chan = src_arr[..., 3:4].astype(np.float32) / 255.0
        # Unmix the redraw's change against the matted source: exact where alpha >= 0.25, and at lower alpha the
        # change is damped (divided by 0.25) instead of the colour, so a kept pixel keeps its source colour.
        src_rgb_f = src_arr[..., :3].astype(np.float32)
        matted_src = src_rgb_f * a_chan + alpha_matte_rgb[None, None, :] * (1.0 - a_chan)
        unmixed = np.where(
            a_chan >= 0.04,
            np.clip(src_rgb_f + (matted_rgb - matted_src) / np.maximum(a_chan, 0.25), 0.0, 255.0),
            src_rgb_f,
        )
        fresh_unmixed = Image.fromarray(
            np.concatenate([np.rint(unmixed).astype(np.uint8), src_arr[..., 3:4]], axis=-1),
            "RGBA",
        )
        out_path = paste_masked(dest, source, fresh_unmixed, paste_mask, "retouched.png")
        (dest / "_matted_input.png").unlink(missing_ok=True)
    if mend:        # Paste only the original line, including when the model redrew a wider band.
        with Image.open(out_path) as mended:
            fresh = mended.convert("RGBA")
        line = Image.fromarray(hole.astype(np.uint8) * 255)
        out_path = paste_masked(dest, original, fresh, line, "retouched.png")
        if "band" in mend:
            paste_mask, feather_px, ramp_px = line, 0, 0
    if fault_hard is not None:
        # Some paths fill or unmix before the final paste. Restore the original
        # outside the authorized repair, including hidden RGB and alpha.
        from PIL import ImageChops

        paste_mask = ImageChops.darker(paste_mask, fault_hard)
        authorized_pixels = paste_mask.point(lambda opacity: 255 if opacity else 0)
        with Image.open(out_path) as repaired:
            final_fault = Image.composite(repaired.convert("RGBA"), original, authorized_pixels)
        final_fault.save(out_path)
    # Save the version before as an equal candidate and build a 200% before/after sheet of the repaired place.
    before_path = dest / "before.png"
    original.save(before_path)
    with Image.open(out_path) as final_after:
        compare_im = _build_compare_200(original, final_after, paste_mask)
    compare_path = dest / "compare-200.png"
    compare_im.save(compare_path)
    # Re-write dest / "mask.png" in case crop or inner step touched anything (dest/crop is separate, but keep deterministic)
    paste_mask.save(dest / "mask.png")

    crop_doc = json.loads((dest / "crop.json").read_text())
    changes_doc = json.loads((dest / "changes.json").read_text())
    # Seam: the output's step across the boundary minus the step the input already had against its outside band
    # (the input's inside is what the paste replaces), as validated on the bench.
    plimits = step.get("paste_limits") or (step["check_paste"] if isinstance(step.get("check_paste"), dict) else None)
    pcheck = paste_check(
        out_path,
        source,
        paste_mask,
        feather=ramp_px or feather_px,
        limits=plimits,
        intended_colours=step.get("intended_colours") or prompt_colours(step.get("prompt"), step.get("prompt_recipe")) or None,
        check_outside=True,
        seam_ref_outer=True,
        redraw=facts.pop("redraw"),       # a whole picture: not kept for the checks below
    )
    flaw = surface = None
    if asked == "plain":
        with Image.open(out_path) as done:
            flaw = flaw_check(original, done, hard_mask if not mend else Image.fromarray(hole.astype(np.uint8) * 255))
    if step.get("method") == "surface" or asked == "surface":
        with Image.open(out_path) as done:
            surface = surface_check(original, done, hard_mask)
    if filling is not None and "hole" in filling:
        with Image.open(out_path) as done:
            check_hole_colour(step, filling, original, done, paste_mask)
        if filling.get("hole_note") and flaw:
            flaw.pop("note", None)
    if step.get("check_paste") and not pcheck["ok"]:
        if filling and filling.get("hole_note"):
            raise ValueError(filling["hole_note"])
        raise ValueError(f"Crop paste check failed: {'; '.join(pcheck['reasons'])}")
    paste_doc = {
        "schema": "artpipe.paste/1",
        "mode": "inpaint",
        "selection": (
            "element" if step.get("element") is not None else ("box" if step.get("box") is not None else "mask")
        ),
        "engine": eng,
        "support": inputs_doc["applied"]["repaint"]["support"],
        "method": inputs_doc["applied"]["repaint"].get("method", "native_inpaint"),
        "box": crop_doc["box"],
        "context": crop_doc["context"],
        "model_size": raw_size[-1] if raw_size else crop_doc["model_size"],
        "feather": feather_px,
        "ramp": ramp_px,
        "backdrop_shift": crop_doc.get("backdrop_shift"),
        "edge_offset_lab": crop_doc.get("edge_offset_lab"),
        "outside_changed": changes_doc["outside_changed"],
        "outside_max": changes_doc["outside_max"],
        "alpha_max": changes_doc["alpha_max"],
        "leak": crop_doc.get("leak"),
        "paste_check": pcheck,
        "tuned_profile": tuned_info,
        **({"mend": mend} if mend else {}),
        **({"flaw_check": flaw} if flaw else {}),
        **({"surface_check": surface} if surface else {}),
        **({"reshape": reshape} if reshape else {}),
        **({"fill": filling} if filling else {}),
        **({"model_note": model_note} if model_note else {}),
        **({"painted_prompt": worded(step, (filling or {}).get("hole", "magenta"))} if not fill_native and worded(step) != step["prompt"] else {}),
        "way": step.get("method") or "paint",
        "before": "before.png",
        "after": "retouched.png",
        "compare_sheet": "compare-200.png",
        "candidates": [
            {"id": "before", "path": "before.png"},
            {"id": "after", "path": "retouched.png"},
        ],
        **({"fault_only": True} if fault_hard is not None else {}),
    }
    (dest / "paste.json").write_text(json.dumps(paste_doc, indent=2) + "\n")
    return out_path


def _hand_repair_wanted(step: dict) -> bool:
    import hand_repair
    return hand_repair.wanted(step)


def _run_hand_repair(step, hard_mask, source, eng, dest, resolve, render, inputs_doc, tuned_info, model_note):
    """Delegate a masked/boxed/element repaint with `hand_repair` to `hand_repair.run`."""
    import hand_repair
    import numpy as np
    from PIL import Image
    import visual

    mask_path = dest / "_hand_mask.png"
    hard_mask.save(mask_path)
    hr_kind = "edit" if eng in EMULATED_ENGINES else "inpaint"      # their hand guide is a second picture to an edit
    hr_job = {
        "id": step.get("id", "repaint_hand"),
        "kind": hr_kind,
        "engine": eng,
        "input": step["input"],
        "mask": str(mask_path),
        "prompt": step["prompt"],
        "seed": int(step["seed"]),
        "hand_repair": step["hand_repair"],
    }
    if hr_kind == "inpaint":
        hr_job["mode"] = "inpaint"
        hr_job["denoise"] = float(step["strength"]) if step.get("strength") is not None else float(step.get("denoise", 0.5))
    for k in (*OF_THE_MODEL, "style", "grow", "references", "weight", "control", "controlnet", "control_type", "control_strength"):
        if step.get(k) is not None:
            hr_job[k] = step[k]

    def sub_resolve(val):
        return mask_path if str(val) == str(mask_path) else resolve(val)

    out_path = hand_repair.run(hr_job, dest, sub_resolve, render, visual.visual, "retouched.png")
    hard_mask.save(dest / "mask.png")
    with Image.open(out_path) as out_im:
        outside = _outside_stats(source, out_im, hard_mask)
    hr_report = json.loads((dest / "hand_repair.json").read_text(encoding="utf-8")) if (dest / "hand_repair.json").is_file() else {}
    paste_doc = {
        "schema": "artpipe.paste/1",
        "mode": "inpaint",
        "way": "hand_repair",
        "engine": eng,
        "support": inputs_doc["applied"]["repaint"]["support"],
        **outside,
        "hand_repair": hr_report,
        "tuned_profile": tuned_info,
        **({"model_note": model_note} if model_note else {}),
    }
    (dest / "paste.json").write_text(json.dumps(paste_doc, indent=2) + "\n")
    return out_path


def _run_multi_instance(step, found_instances, dropped_pieces, source, eng, dest, resolve, render):
    """Repair each selected face/hand instance in its own disjoint crop, left to right, never painting over earlier ones."""
    import numpy as np
    from PIL import Image
    import shutil

    selected = select_instances(found_instances, step.get("instances"), step["prompt"])
    selected_map = {inst["number"]: prompt for inst, prompt in selected}
    drop_note = _dropped_pieces_note(dropped_pieces)
    # Record what was found BEFORE painting the first instance.
    (dest / "instances.json").write_text(json.dumps({
        "element": step.get("element"),
        "count": len(found_instances),
        "instances": [{"number": i["number"], "box": i["box"], "selected": i["number"] in selected_map}
                      for i in found_instances],
        "dropped": dropped_pieces,
        **({"dropped_note": drop_note} if drop_note else {}),
    }, indent=2) + "\n")

    current_path = Path(resolve(step["input"]))
    painted_so_far = np.zeros((source.height, source.width), dtype=bool)
    union_mask = np.zeros((source.height, source.width), dtype=np.uint8)
    instance_records, notes = [], {}
    for inst in found_instances:
        num = inst["number"]
        if num not in selected_map:
            instance_records.append({"number": num, "box": inst["box"], "repaired": False})
            continue
        prompt = selected_map[num]
        sub_dir = dest / f"instance-{num:02d}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        inst_arr = (np.asarray(inst["mask"].convert("L"), dtype=np.uint8) > 0) & (~painted_so_far)
        if not inst_arr.any():
            instance_records.append({"number": num, "box": inst["box"], "repaired": False})
            continue
        inst_mask_path = sub_dir / "instance_mask.png"
        Image.fromarray((inst_arr.astype(np.uint8) * 255), "L").save(inst_mask_path)
        union_mask = np.maximum(union_mask, inst_arr.astype(np.uint8) * 255)
        prev_rgba = None
        if painted_so_far.any():
            with Image.open(current_path) as prev_im:
                prev_rgba = np.asarray(prev_im.convert("RGBA"))
        sub_step = {k: v for k, v in step.items() if k not in ("element", "instances", "box")}
        sub_step.update(input=str(current_path), mask=str(inst_mask_path), prompt=prompt, seed=int(step["seed"]) + num - 1)

        def sub_resolve(val, cur=current_path, mp=inst_mask_path):
            s = str(val)
            if s == str(cur):
                return cur
            if s == str(mp):
                return mp
            return resolve(val)

        current_path = run_repaint(sub_step, sub_dir, sub_resolve, render)
        if prev_rgba is not None:
            with Image.open(current_path) as cur_im:
                cur_rgba = np.asarray(cur_im.convert("RGBA")).copy()
            cur_rgba[painted_so_far] = prev_rgba[painted_so_far]
            Image.fromarray(cur_rgba, "RGBA").save(current_path)
        painted_so_far |= inst_arr
        sub_doc = json.loads((sub_dir / "paste.json").read_text(encoding="utf-8")) if (sub_dir / "paste.json").is_file() else {}
        kept_source = bool((sub_doc.get("hand_repair") or {}).get("kept_source"))
        for note in warnings(sub_dir):
            notes.setdefault(note, []).append(num)
        instance_records.append({"number": num, "box": inst["box"], "repaired": not kept_source, "prompt": prompt})

    out_path = dest / "retouched.png"
    shutil.copyfile(current_path, out_path)
    union_im = Image.fromarray(union_mask, "L")
    union_im.save(dest / "mask.png")
    source.save(dest / "before.png")        # one picture before and one sheet for all of them
    with Image.open(out_path) as out_im:
        outside = _outside_stats(source, out_im, union_im)
        _build_compare_200(source, out_im, union_im).save(dest / "compare-200.png")
    listed = ", ".join(f"#{r['number']} {r['box']}" for r in instance_records)
    label = step.get("element") or "mask"
    corners = [tuple(r["box"][:2]) for r in instance_records]
    order = "left to right" if corners == sorted(corners) else "by the numbers of the sheet"
    paste_doc = {
        "schema": "artpipe.paste/1",
        "mode": "inpaint",
        "selection": "element" if step.get("element") else "mask",
        "engine": eng,
        "way": step.get("method") or "paint",
        "before": "before.png",
        "after": "retouched.png",
        "compare_sheet": "compare-200.png",
        "instances": instance_records,
        "instances_note": f"Found {len(instance_records)} {label} instances {order}: {listed}.",
        **({"dropped_pieces": dropped_pieces, "dropped_note": drop_note} if drop_note else {}),
        **({"instance_notes": [f"{', '.join(f'#{n}' for n in nums)}: {note}" for note, nums in notes.items()]} if notes else {}),
        **outside,
    }
    (dest / "paste.json").write_text(json.dumps(paste_doc, indent=2) + "\n")
    return out_path


def warnings(dest: Path) -> list[str]:
    """The facts a finished repaint gives its caller."""
    path = dest / "paste.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    ec = doc.get("extend_check") or {}
    seam = ec.get("extend_seam_ratio") or 0
    join = ec.get("line_warning") or (
        (f"The join may show: the step at the edge is {seam:.1f} times what the picture has beside it. Look at it, and try "
         "another seed.") if seam > EXTEND_LIMITS["extend_seam_ratio"] and not ec.get("exact_continuation_period") else None
    )
    hole = (doc.get("fill") or {}).get("hole_note")
    cut = (doc.get("fill") or {}).get("note")
    paste = doc.get("paste_check") or {}
    fill_join = None
    if doc.get("way") == "fill" and paste.get("reasons") and not cut and not hole:
        fill_join = ("The fill did not pass the paste check: " + "; ".join(paste["reasons"])
                     + ". Inspect the join and cover the entire old object and its shadow if they should disappear.")
    two_pass_note = "The detail pass did not run; it needs a native extension with a downscaled first pass." if doc.get("two_pass") is False else None
    protected_note = (f"The extension changed {ec['outside_changed']} protected pixels."
                      if ec.get("outside_changed") else None)
    grey_note = ("An area of flat grey may be unpainted. Check the extension against the source."
                 if ec.get("grey_fill_share", 0) > EXTEND_LIMITS["grey_fill_share"] else None)
    repeat_note = ("A repeated pattern or a mirror copy may show at the join. Check the pattern at full size."
                   if ec.get("tile_repeat_score", 0) > EXTEND_LIMITS["tile_repeat_score"]
                   and not ec.get("exact_continuation_period") else None)
    hr = doc.get("hand_repair") or {}
    notes = [note for note in (*(doc.get("warnings") or ()), doc.get("instances_note"), doc.get("dropped_note"), *(doc.get("instance_notes") or ()),
                             hr.get("guide_note"), hr.get("note"), two_pass_note, protected_note, grey_note, repeat_note,
                             doc.get("model_note"), join, (doc.get("mend") or {}).get("note"),
                             (doc.get("flaw_check") or {}).get("note"), (doc.get("surface_check") or {}).get("note"),
                             hole, cut, fill_join, (doc.get("source_rim") or {}).get("note"),
                             (doc.get("reshape") or {}).get("way"), (doc.get("reshape") or {}).get("note")) if note]
    for cw in ec.get("continuity_warnings") or []:
        if cw not in notes:
            notes.append(cw)
    return notes
